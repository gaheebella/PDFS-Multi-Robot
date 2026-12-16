# [CURRENT] 분산 Backtracking에서 Anchor 공통 작업 상태와 개별 이웃 상태를
# 별도 broadcast로 전달하고, 수신 메시지의 유효성과 Hop 정보를 검사한다.
# final_pdfs.update_distributed_backtracking_states()의 순서:
# Anchor 메시지 생성 → 여러 relay round → 개별 관측과 직접 연결 설정 →
# Robot.update_communication()으로 초기 Hop/자세 계산 → 동기식 이웃 메시지
# 생성·전달·수신·갱신 반복 → Robot.update_state()로 FSM 평가.
# Robot은 유효 이웃 메시지로 backtracking_shepherd의 Hop 계산과
# relative_pose의 상대 자세 합성을 수행하고, 결과를 RecruitmentInformation에
# 담는다. Following에서도 유효 이웃 Hop을 별도로 추출한다.
#
# 이 구현은 실제 네트워크가 아니라 시뮬레이터의 world 위치 거리와 범위로
# 전달을 모사하며 메시지 객체를 직접 넘긴다. 지연·손실 모델은 이 relay에 없다.
# Neighbor의 바이트 직렬화 함수는 별도로 있으나 현재 relay에서 호출하지 않는다.
# [SHARED] robot_fsm의 mode, phase 및 모집 정보 자료형을 사용한다.

from dataclasses import dataclass
from enum import Enum
import math
import struct

from .robot_fsm import (
    RobotMode,
    BacktrackingPhase,
    RecruitmentInformation,
    TreeState,
)


# =========================================================
# Legacy Individual Robot Information [LEGACY]
# 기존 수신기 전환을 위해 남겨둔 호환 자료형이다. 저장소 Python 호출 검색에서
# 생성/사용 지점은 확인되지 않았다. 역할 판정에 사용하는 현재 정보는 Robot이
# 로컬 계산으로 만드는 RecruitmentInformation이다.
# =========================================================

@dataclass(frozen=True)
class RobotHopInformation:
    """Compatibility type retained while receivers migrate to local messages."""

    # robot_id: 로봇 식별자, hop: Anchor까지 Hop 수,
    # visible_from_anchor: 가시성, is_behind_anchor: Anchor 후방 여부.
    robot_id: int
    hop: float
    visible_from_anchor: bool
    is_behind_anchor: bool


# =========================================================
# Fixed-size Broadcast Messages [CURRENT]
# 두 frozen dataclass는 생성 후 필드를 재할당할 수 없다. 로봇 수에 따라
# 필드 수가 늘지 않는다. Anchor 메시지의 바이트 직렬화 형식은 여기서 정의하지 않는다.
# =========================================================

@dataclass(frozen=True)
class AnchorBroadcastMessage:
    """Anchor-wide task state; its payload does not scale with robot count."""

    # session_id: 작업 세션 구분, sequence: 세션 내 공통 상태 갱신 순번.
    # timestamp: 생성 시각(시뮬레이션 시간, 초), mode/phase: 공통 작업 상태,
    # max_hop: 모집에 허용할 Hop 상한. 로봇별 목록은 포함하지 않는다.
    session_id: int
    sequence: int
    timestamp: float
    mode: RobotMode
    phase: BacktrackingPhase
    max_hop: int


@dataclass(frozen=True)
class NeighborBroadcastMessage:
    """A robot's fixed-size, locally computed distributed-state message."""

    # sender_id: 발신 로봇 ID. session_id/sequence는 대응 Anchor 상태의 식별자,
    # timestamp는 생성 시각(초), hop은 발신자가 계산한 Anchor까지의 Hop 수.
    # anchor_relative_x/y는 발신자 local 좌표계에서 본 Anchor 위치(시뮬레이터
    # 거리 단위), anchor_relative_heading은 상대 heading(도), pose_valid는
    # 이 자세를 사용할 수 있는지 나타낸다. 수신자는 자신의 관측과 이를 합성한다.
    sender_id: int
    session_id: int
    sequence: int
    timestamp: float
    hop: float
    anchor_relative_x: float
    anchor_relative_y: float
    anchor_relative_heading: float
    pose_valid: bool


# Network byte order makes the packet layout and size deterministic on every host.
# uint32 sender/session/sequence + float64 timestamp + four float32 values + uint8 flag
_NEIGHBOR_BROADCAST_FORMAT = "!IIIdffffB"
# [SHARED] 네트워크 바이트 순서(big-endian)이며 패딩 없이 3×4 + 8 +
# 4×4 + 1 = 37바이트다. 실제 무선 패킷의 헤더나 전송 비용은 포함하지 않는다.
NEIGHBOR_BROADCAST_SIZE = struct.calcsize(_NEIGHBOR_BROADCAST_FORMAT)


def serialize_neighbor_broadcast(
    message: NeighborBroadcastMessage,
) -> bytes:
    """Encode a NeighborBroadcastMessage into its 37-byte wire representation."""

    # [UNVERIFIED] 저장소 Python 호출자와 현재 Main Loop 연결은 확인되지 않았다.
    # 필드를 형식 순서대로 pack하고 bool을 0/1 정수로 변환하여 bytes를 반환한다.
    # struct가 허용하지 않는 값은 pack 예외가 호출자에게 전달된다.
    return struct.pack(
        _NEIGHBOR_BROADCAST_FORMAT,
        message.sender_id,
        message.session_id,
        message.sequence,
        message.timestamp,
        message.hop,
        message.anchor_relative_x,
        message.anchor_relative_y,
        message.anchor_relative_heading,
        int(message.pose_valid),
    )


def deserialize_neighbor_broadcast(
    payload: bytes,
) -> NeighborBroadcastMessage:
    """Decode exactly one fixed-size NeighborBroadcastMessage packet."""

    # [UNVERIFIED] 저장소 Python 호출자와 현재 Main Loop 연결은 확인되지 않았다.
    # 정확히 37바이트가 아니면 ValueError를 발생시키고, 맞으면 같은 순서로
    # unpack하여 마지막 정수를 bool로 바꾼 새 메시지 객체를 반환한다.
    if len(payload) != NEIGHBOR_BROADCAST_SIZE:
        raise ValueError(
            "invalid NeighborBroadcastMessage payload size: "
            f"expected {NEIGHBOR_BROADCAST_SIZE}, got {len(payload)}"
        )

    (
        sender_id,
        session_id,
        sequence,
        timestamp,
        hop,
        anchor_relative_x,
        anchor_relative_y,
        anchor_relative_heading,
        pose_valid,
    ) = struct.unpack(_NEIGHBOR_BROADCAST_FORMAT, payload)

    return NeighborBroadcastMessage(
        sender_id=sender_id,
        session_id=session_id,
        sequence=sequence,
        timestamp=timestamp,
        hop=hop,
        anchor_relative_x=anchor_relative_x,
        anchor_relative_y=anchor_relative_y,
        anchor_relative_heading=anchor_relative_heading,
        pose_valid=bool(pose_valid),
    )


# =========================================================
# Message Validation and Sequence [SHARED]
# =========================================================

def is_message_valid(
    message,
    current_time,
    timeout,
    session_id=None,
    sequence=None,
):

    # [CURRENT] relay와 Robot 수신/갱신에서 호출한다. message가 없거나 지정된
    # session/sequence와 다르면 거부한다. 경과 시간 current_time - timestamp가
    # 0~timeout초 범위(양 끝 포함)여야 하므로 미래 및 만료 메시지도 거부된다.
    if message is None:
        return False

    if session_id is not None and message.session_id != session_id:
        return False

    if sequence is not None and message.sequence != sequence:
        return False

    elapsed_time = current_time - message.timestamp
    return 0.0 <= elapsed_time <= timeout


def is_new_message(
    incoming_message,
    previous_message,
):

    # [CURRENT] Anchor relay와 Robot 수신에서 호출한다. 이전 메시지가 없으면
    # 수락하고, 있으면 (session_id, sequence)를 사전식으로 비교한다.
    # 같은 순번의 더 최근 timestamp만으로는 새 메시지가 되지 않는다. 시간 유효성은
    # 이 함수가 검사하지 않으므로 호출 측에서 is_message_valid()를 사용한다.
    if incoming_message is None:
        return False

    if previous_message is None:
        return True

    incoming_key = (
        incoming_message.session_id,
        incoming_message.sequence,
    )
    previous_key = (
        previous_message.session_id,
        previous_message.sequence,
    )
    return incoming_key > previous_key


# =========================================================
# Individual Recruitment and Neighbor State
# =========================================================

def get_own_recruitment_info(
    robot_id,
    message,
    current_time,
    timeout,
):
    """Read locally advertised information; Anchor messages carry no robot list."""

    # [UNVERIFIED] 저장소 Python 호출자는 확인되지 않았다. 자기 ID의 유효한
    # Neighbor 메시지만 읽고, 그 외에는 기본 RecruitmentInformation을 반환한다.
    # 유효 메시지에서도 뒤쪽/가시성은 False이고 relative_pose_valid는 기본값이다.
    # 현재 Robot 경로는 update_recruitment_info()에서 로컬 자세로 별도 생성한다.
    if not isinstance(message, NeighborBroadcastMessage):
        return RecruitmentInformation()

    if message.sender_id != robot_id or not is_message_valid(
        message,
        current_time,
        timeout,
    ):
        return RecruitmentInformation()

    return RecruitmentInformation(
        hop=message.hop,
        visible_from_anchor=False,
        is_behind_anchor=False,
        is_valid=(
            message.pose_valid
            and math.isfinite(message.hop)
            and message.hop >= 1
        ),
    )


def get_neighbor_hop_information(
    message,
    current_time,
    timeout,
    session_id=None,
    sequence=None,
):
    """Return valid neighbor Hop values from fixed-size local broadcasts."""

    # [CURRENT] Robot.update_following()에서 현재 session/sequence의 이웃 Hop을
    # 추출해 Parent 선택에 넘긴다. 단일 메시지, dict 값, iterable을 받으며
    # None/Anchor 메시지는 빈 후보로 취급한다.
    if isinstance(message, NeighborBroadcastMessage):
        candidates = (message,)
    elif isinstance(message, dict):
        candidates = message.values()
    elif message is None or isinstance(message, AnchorBroadcastMessage):
        candidates = ()
    else:
        candidates = message

    # 메시지 형식·시간·세션·순번을 확인하고 1 이상 유한 Hop만 사용한다.
    # 동일 sender가 여러 번 있으면 최소 Hop을 저장해 {sender_id: hop}을 반환한다.
    neighbor_hops = {}
    for message in candidates:
        if not isinstance(message, NeighborBroadcastMessage):
            continue
        if not is_message_valid(
            message,
            current_time,
            timeout,
            session_id,
            sequence,
        ):
            continue
        if not (1 <= message.hop < float("inf")):
            continue

        previous = neighbor_hops.get(message.sender_id)
        if previous is None or message.hop < previous:
            neighbor_hops[message.sender_id] = message.hop

    return neighbor_hops


# =========================================================
# Anchor Common Broadcast Generation [CURRENT]
# =========================================================

def build_anchor_broadcast(
    observation,
    hops,
    session_id,
    sequence,
    current_time,
    mode,
    phase,
    max_hop,
):
    """Build the common Anchor packet.

    ``observation`` and ``hops`` remain accepted temporarily so existing callers
    can migrate independently; neither is serialized into the packet.
    """

    # Main Loop의 update_distributed_backtracking_states()가 호출한다.
    # observation과 hops는 호환 인자로만 받고 메시지에 담지 않는다.
    # current_time을 timestamp로 복사한 고정 필드의 공통 상태 객체를 반환한다.
    del observation, hops
    return AnchorBroadcastMessage(
        session_id=session_id,
        sequence=sequence,
        timestamp=current_time,
        mode=mode,
        phase=phase,
        max_hop=max_hop,
    )


def build_neighbor_broadcast(
    sender_id,
    session_id,
    sequence,
    current_time,
    hop,
    anchor_relative_x,
    anchor_relative_y,
    anchor_relative_heading,
    pose_valid,
):
    """Build one robot's fixed-size local-state packet."""

    # [CURRENT] Robot.build_neighbor_broadcast()가 현재 Anchor 메시지의
    # session/sequence와 자신의 Hop·상대 자세를 전달한다. 이 함수는 계산이나
    # 유효성 판정을 수행하지 않고 입력을 메시지에 담는다.
    return NeighborBroadcastMessage(
        sender_id=sender_id,
        session_id=session_id,
        sequence=sequence,
        timestamp=current_time,
        hop=hop,
        anchor_relative_x=anchor_relative_x,
        anchor_relative_y=anchor_relative_y,
        anchor_relative_heading=anchor_relative_heading,
        pose_valid=pose_valid,
    )


# =========================================================
# Broadcast Relay [CURRENT]
# =========================================================

def relay_broadcast_round(
    anchor,
    robots,
    anchor_message,
    comm_range,
    current_time,
    timeout,
):
    """Relay the Anchor's common task message only."""

    # 한 round 시작 시 유효 메시지를 가진 Anchor와 로봇을 송신자로 모은다.
    # 각 수신자는 자기 자신을 제외하고 거리 <= comm_range인 송신자 중 가장
    # 새로운 session/sequence를 선택한다. Robot.receive_anchor_broadcast()가
    # 자신의 기존 메시지와 비교해 실제 수락한 ID 집합을 반환한다.
    # 송신자 목록은 round 시작 시 고정되므로 새 수신자의 재전파는 다음 round다.
    participants = [
        robot for robot in robots
        if robot.robot_id != anchor.robot_id
    ]
    transmitters = []

    if is_message_valid(anchor_message, current_time, timeout):
        transmitters.append((anchor, anchor_message))

    for robot in participants:
        message = robot.latest_anchor_message
        if is_message_valid(message, current_time, timeout):
            transmitters.append((robot, message))

    received_ids = set()
    for receiver in participants:
        newest_message = None
        for sender, message in transmitters:
            if sender.robot_id == receiver.robot_id:
                continue
            if (sender.position - receiver.position).length() > comm_range:
                continue
            if is_new_message(message, newest_message):
                newest_message = message

        if newest_message is None:
            continue
        if receiver.receive_anchor_broadcast(
            newest_message,
            current_time,
            timeout,
        ):
            received_ids.add(receiver.robot_id)

    return received_ids



def relay_neighbor_broadcast_round(
    robots,
    outgoing_messages,
    comm_range,
    current_time,
    timeout,
    session_id=None,
    sequence=None,
):
    """Deliver local broadcasts by range, separately from the Anchor relay.

    The return value maps receiver IDs to valid neighboring packets received in
    this round. Robot instances own persistence and sequence replacement.
    """

    # 각 송신자의 이번 round 메시지 스냅샷을 읽는다. 자신에게 보내지 않고,
    # Neighbor 형식·시간·선택된 session/sequence가 유효하며 거리 <= 범위인
    # 메시지만 수신자별 tuple에 넣는다. 단위는 위치와 같은 시뮬레이터 거리 단위.
    # 반환 dict는 {수신자 ID: 메시지 tuple}; 저장과 중복 판정은 Robot이 담당한다.
    # Main Loop는 전체 수신을 마친 뒤 각 Robot을 갱신하여 순서 편향을 줄인다.
    transmitters = [
        (robot, outgoing_messages.get(robot.robot_id))
        for robot in robots
    ]
    deliveries = {}
    for receiver in robots:
        received = []
        for sender, message in transmitters:
            if sender.robot_id == receiver.robot_id:
                continue
            if not isinstance(message, NeighborBroadcastMessage):
                continue
            if not is_message_valid(
                message,
                current_time,
                timeout,
                session_id,
                sequence,
            ):
                continue
            if (sender.position - receiver.position).length() <= comm_range:
                received.append(message)
        deliveries[receiver.robot_id] = tuple(received)

    return deliveries


# =========================================================
# DMLST 고정 크기 메시지: 현재 Main Loop에는 연결되지 않음
# =========================================================
# Branch ID는 NUL이 없는 1~16바이트 UTF-8이며 남은 바이트는 NUL로 채운다.
# 현재 B0 등의 식별자는 수용하지만 전역 Branch 고유성은 별도 관리가 필요하다.
# ID/sequence는 uint32, 선택적 Parent와 Hop에는 0xffffffff를 미결정으로 예약한다.
# 유효 ID는 0~0xfffffffe, sequence는 0~0xffffffff이며 wrap-around는 미지원이다.
_DMLST_NONE = 0xffffffff
_DMLST_BRANCH_BYTES = 16
_DMLST_PHASE_TO_CODE = {
    BacktrackingPhase.INITIAL_RECRUITMENT: 1,
    BacktrackingPhase.REPOSITIONING: 2,
    BacktrackingPhase.HOP_REINITIALIZATION: 3,
    BacktrackingPhase.ACTIVE_BACKTRACKING: 4,
    BacktrackingPhase.RETURN_COMPLETE: 5,
    BacktrackingPhase.FAILED: 6,
    BacktrackingPhase.DMLST_INITIALIZATION: 7,
    BacktrackingPhase.DMLST_RECOVERY: 8,
}
_DMLST_TREE_TO_CODE = {
    TreeState.INACTIVE: 0,
    TreeState.ROOT: 1,
    TreeState.UNDECIDED: 2,
    TreeState.INTERNAL: 3,
    TreeState.LEAF: 4,
}
_DMLST_CODE_TO_PHASE = {code: phase for phase, code in _DMLST_PHASE_TO_CODE.items()}
_DMLST_CODE_TO_TREE = {code: state for state, code in _DMLST_TREE_TO_CODE.items()}
# session: uint32×2, float64, branch[16], uint32, uint8 = 37 bytes.
_DMLST_SESSION_FORMAT = '!IId16sIB'
# neighbor: uint32×3, float64, branch[16], uint32×3, uint8,
# uint32×2, uint8×4 = 61 bytes. 무선 헤더·재전송 비용은 미포함이다.
_DMLST_NEIGHBOR_FORMAT = '!IIId16sIIIBIIBBBB'
DMLST_SESSION_BROADCAST_SIZE = struct.calcsize(_DMLST_SESSION_FORMAT)
DMLST_NEIGHBOR_BROADCAST_SIZE = struct.calcsize(_DMLST_NEIGHBOR_FORMAT)


@dataclass(frozen=True)
class DMLSTSessionMessage:
    session_id: int
    sequence: int
    timestamp: float
    branch_id: str
    root_id: int
    phase: BacktrackingPhase


@dataclass(frozen=True)
class DMLSTNeighborMessage:
    sender_id: int
    session_id: int
    sequence: int
    timestamp: float
    branch_id: str
    root_id: int
    recovery_hop: float
    hop_valid: bool
    children_count: int
    selected_parent_id: int | None
    pending_parent_id: int | None
    parent_valid: bool
    stationary: bool
    tree_state: TreeState
    recovery_complete: bool


def _dmlst_uint(value, name, maximum=_DMLST_NONE - 1):
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f'invalid {name}')
    return value


def _dmlst_branch_encode(branch_id):
    if not isinstance(branch_id, str) or '\0' in branch_id:
        raise ValueError('invalid branch ID')
    try:
        data = branch_id.encode('utf-8')
    except UnicodeEncodeError as exc:
        raise ValueError('invalid branch ID encoding') from exc
    if not 1 <= len(data) <= _DMLST_BRANCH_BYTES:
        raise ValueError('branch ID must occupy 1 to 16 UTF-8 bytes')
    return data.ljust(_DMLST_BRANCH_BYTES, b'\0')


def _dmlst_branch_decode(data):
    raw, separator, padding = data.partition(b'\0')
    if separator and any(padding):
        raise ValueError('invalid branch ID padding')
    try:
        branch_id = raw.decode('utf-8')
    except UnicodeDecodeError as exc:
        raise ValueError('invalid branch ID encoding') from exc
    _dmlst_branch_encode(branch_id)
    return branch_id


def _dmlst_timestamp(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError('invalid timestamp')
    try:
        valid = math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError('invalid timestamp')


def _validate_dmlst_message(message):
    if not isinstance(message, (DMLSTSessionMessage, DMLSTNeighborMessage)):
        raise ValueError('invalid DMLST message type')
    _dmlst_uint(message.session_id, 'session ID')
    _dmlst_uint(message.sequence, 'sequence', _DMLST_NONE)
    _dmlst_timestamp(message.timestamp)
    _dmlst_branch_encode(message.branch_id)
    _dmlst_uint(message.root_id, 'root ID')
    if isinstance(message, DMLSTSessionMessage):
        if not isinstance(message.phase, BacktrackingPhase) or message.phase not in _DMLST_PHASE_TO_CODE:
            raise ValueError('invalid phase')
        return

    _dmlst_uint(message.sender_id, 'sender ID')
    _dmlst_uint(message.children_count, 'children count', _DMLST_NONE)
    for name in ('hop_valid', 'parent_valid', 'stationary', 'recovery_complete'):
        if type(getattr(message, name)) is not bool:
            raise ValueError(f'invalid {name}')
    if not isinstance(message.tree_state, TreeState) or message.tree_state == TreeState.INACTIVE:
        raise ValueError('invalid active tree state')
    for parent in (message.selected_parent_id, message.pending_parent_id):
        if parent is not None:
            _dmlst_uint(parent, 'parent ID')
            if parent == message.sender_id:
                raise ValueError('sender cannot be its own parent')
    if message.hop_valid:
        hop = message.recovery_hop
        if isinstance(hop, bool) or not isinstance(hop, (int, float)) or not math.isfinite(hop) or hop != int(hop) or not 0 <= hop < _DMLST_NONE:
            raise ValueError('invalid recovery hop')
    elif message.recovery_hop != float('inf'):
        raise ValueError('unresolved hop must be positive infinity')
    if message.sender_id == message.root_id:
        if (message.tree_state != TreeState.ROOT or not message.hop_valid or message.recovery_hop != 0
                or message.selected_parent_id is not None or message.pending_parent_id is not None or message.parent_valid):
            raise ValueError('invalid root state')
    elif message.tree_state == TreeState.ROOT or (message.hop_valid and message.recovery_hop < 1):
        raise ValueError('invalid non-root state or hop')
    if message.parent_valid and message.selected_parent_id is None:
        raise ValueError('valid parent requires an ID')


def serialize_dmlst_session_broadcast(message) -> bytes:
    if not isinstance(message, DMLSTSessionMessage):
        raise ValueError('expected DMLST session message')
    _validate_dmlst_message(message)
    return struct.pack(_DMLST_SESSION_FORMAT, message.session_id, message.sequence,
                       message.timestamp, _dmlst_branch_encode(message.branch_id),
                       message.root_id, _DMLST_PHASE_TO_CODE[message.phase])


def deserialize_dmlst_session_broadcast(payload):
    if len(payload) != DMLST_SESSION_BROADCAST_SIZE:
        raise ValueError('invalid DMLST session payload size')
    session, seq, timestamp, branch, root, phase = struct.unpack(_DMLST_SESSION_FORMAT, payload)
    if phase not in _DMLST_CODE_TO_PHASE:
        raise ValueError('invalid phase code')
    message = DMLSTSessionMessage(session, seq, timestamp, _dmlst_branch_decode(branch), root, _DMLST_CODE_TO_PHASE[phase])
    _validate_dmlst_message(message)
    return message


def serialize_dmlst_neighbor_broadcast(message) -> bytes:
    if not isinstance(message, DMLSTNeighborMessage):
        raise ValueError('expected DMLST neighbor message')
    _validate_dmlst_message(message)
    return struct.pack(
        _DMLST_NEIGHBOR_FORMAT, message.sender_id, message.session_id, message.sequence,
        message.timestamp, _dmlst_branch_encode(message.branch_id), message.root_id,
        int(message.recovery_hop) if message.hop_valid else _DMLST_NONE,
        message.children_count, int(message.hop_valid),
        message.selected_parent_id if message.selected_parent_id is not None else _DMLST_NONE,
        message.pending_parent_id if message.pending_parent_id is not None else _DMLST_NONE,
        int(message.parent_valid), int(message.stationary), _DMLST_TREE_TO_CODE[message.tree_state],
        int(message.recovery_complete),
    )


def deserialize_dmlst_neighbor_broadcast(payload):
    if len(payload) != DMLST_NEIGHBOR_BROADCAST_SIZE:
        raise ValueError('invalid DMLST neighbor payload size')
    (sender, session, seq, timestamp, branch, root, hop, count, hop_valid,
     parent, pending, parent_valid, stationary, state, complete) = struct.unpack(_DMLST_NEIGHBOR_FORMAT, payload)
    if any(flag not in (0, 1) for flag in (hop_valid, parent_valid, stationary, complete)):
        raise ValueError('invalid boolean code')
    if state not in _DMLST_CODE_TO_TREE:
        raise ValueError('invalid tree state code')
    if bool(hop_valid) == (hop == _DMLST_NONE):
        raise ValueError('invalid hop sentinel')
    message = DMLSTNeighborMessage(
        sender, session, seq, timestamp, _dmlst_branch_decode(branch), root,
        hop if hop_valid else float('inf'), bool(hop_valid), count,
        None if parent == _DMLST_NONE else parent, None if pending == _DMLST_NONE else pending,
        bool(parent_valid), bool(stationary), _DMLST_CODE_TO_TREE[state], bool(complete),
    )
    _validate_dmlst_message(message)
    return message


def is_dmlst_message_valid(message, current_time, timeout, session_id=None, branch_id=None, root_id=None):
    try:
        _validate_dmlst_message(message)
        _dmlst_timestamp(current_time)
        _dmlst_timestamp(timeout)
        if timeout < 0:
            return False
        if session_id is not None and message.session_id != session_id:
            return False
        if branch_id is not None and message.branch_id != branch_id:
            return False
        if root_id is not None and message.root_id != root_id:
            return False
        return 0 <= current_time - message.timestamp <= timeout
    except (ValueError, TypeError, OverflowError):
        return False


def is_new_dmlst_message(incoming_message, previous_message):
    try:
        _validate_dmlst_message(incoming_message)
        if previous_message is None:
            return True
        _validate_dmlst_message(previous_message)
        if type(incoming_message) is not type(previous_message):
            return False
        if (incoming_message.session_id, incoming_message.branch_id, incoming_message.root_id) != (
                previous_message.session_id, previous_message.branch_id, previous_message.root_id):
            return False
        if isinstance(incoming_message, DMLSTNeighborMessage) and incoming_message.sender_id != previous_message.sender_id:
            return False
        return incoming_message.sequence > previous_message.sequence
    except (ValueError, TypeError, OverflowError):
        return False


def build_dmlst_session_broadcast(**fields):
    message = DMLSTSessionMessage(**fields)
    _validate_dmlst_message(message)
    return message


def build_dmlst_neighbor_broadcast(**fields):
    message = DMLSTNeighborMessage(**fields)
    _validate_dmlst_message(message)
    return message


def relay_dmlst_neighbor_broadcast_round(
    robots, outgoing_messages, comm_range, current_time, timeout,
    session_id, branch_id, root_id, anchor_id,
):
    # 인스턴스의 명시적 활성 세션과 역할을 확인한다. Branch 소속 판정은 별도다.
    if isinstance(comm_range, bool) or not isinstance(comm_range, (int, float)) or not math.isfinite(comm_range) or comm_range < 0:
        raise ValueError('invalid communication range')
    participants = []
    for robot in robots:
        if robot.robot_id == anchor_id or not getattr(robot, 'dmlst_active', False):
            continue
        if (robot.dmlst_session_id, robot.dmlst_branch_id, robot.dmlst_root_id) != (session_id, branch_id, root_id):
            continue
        if robot.robot_id == root_id:
            if robot.role != 'MARKER':
                continue
        elif robot.role not in ('NORMAL', 'SHEPHERD') or getattr(robot, 'role_frozen', False):
            continue
        participants.append(robot)
    # 송신 스냅샷을 고정하고 수신·순번 갱신은 호출자에게 맡긴다.
    transmitters = tuple((robot, outgoing_messages.get(robot.robot_id)) for robot in participants)
    deliveries = {}
    for receiver in participants:
        received = []
        for sender, message in transmitters:
            if sender.robot_id == receiver.robot_id or not isinstance(message, DMLSTNeighborMessage):
                continue
            if message.sender_id != sender.robot_id or not is_dmlst_message_valid(
                    message, current_time, timeout, session_id, branch_id, root_id):
                continue
            if (sender.position - receiver.position).length() <= comm_range:
                received.append(message)
        deliveries[receiver.robot_id] = tuple(received)
    return deliveries


# =========================================================
# DMLST Handover Broadcast [UNVERIFIED: 아직 실제 FSM에 연결되지 않음]
# =========================================================
# 향후 make-before-break 순서: REQUEST → ACK → COMMIT → COMMIT_ACK →
# RELEASE → RELEASE_ACK. ACK만으로 이전 의존성을 해제하지 않는다.
# COMMIT_ACK도 실제 정지나 Root 경로의 안전성을 증명하지 않는다. Timeout이나
# 메시지 누락은 의존성 해제가 아니며 COMMIT 후 단순 CANCEL로 등록을 지우지 않는다.
# 현재는 구조 검사와 broadcast 모사만 구현한다. 단계 검증, 정지 확인, 승인,
# 의존 관계 등록/해제, 중복 응답과 재전송, 동시 작업 충돌 및 오래된 transaction
# 방지, 동적 Hop 무효화, 충돌·통신 안전은 후속 단계에서 다루어야 한다.
class DMLSTHandoverType(str, Enum):
    REQUEST = "REQUEST"
    ACK = "ACK"
    COMMIT = "COMMIT"
    COMMIT_ACK = "COMMIT_ACK"
    RELEASE = "RELEASE"
    RELEASE_ACK = "RELEASE_ACK"
    REJECT = "REJECT"
    CANCEL = "CANCEL"


@dataclass(frozen=True)
class DMLSTHandoverMessage:
    sender_id: int
    session_id: int
    sequence: int
    timestamp: float
    branch_id: str
    root_id: int
    transaction_id: int
    message_type: DMLSTHandoverType
    child_id: int
    old_parent_id: int | None
    new_parent_id: int


# 고정 Enum 코드는 선언 순서와 무관하다. ID/session/transaction은
# 0~0xfffffffe, sequence는 0~0xffffffff이며 old Parent의 None은 0xffffffff다.
_DMLST_HANDOVER_TO_CODE = {
    DMLSTHandoverType.REQUEST: 1,
    DMLSTHandoverType.ACK: 2,
    DMLSTHandoverType.COMMIT: 3,
    DMLSTHandoverType.COMMIT_ACK: 4,
    DMLSTHandoverType.RELEASE: 5,
    DMLSTHandoverType.RELEASE_ACK: 6,
    DMLSTHandoverType.REJECT: 7,
    DMLSTHandoverType.CANCEL: 8,
}
_DMLST_CODE_TO_HANDOVER = {code: kind for kind, code in _DMLST_HANDOVER_TO_CODE.items()}
# Network byte order: uint32×3, float64, branch[16], uint32×2,
# uint8 type, uint32×3 = 57바이트. 무선 헤더·재전송 비용은 포함하지 않는다.
_DMLST_HANDOVER_BROADCAST_FORMAT = '!IIId16sIIBIII'
DMLST_HANDOVER_BROADCAST_SIZE = struct.calcsize(_DMLST_HANDOVER_BROADCAST_FORMAT)


def _validate_dmlst_handover_message(message):
    """형식과 송신자 역할만 확인하며 transaction 단계의 적법성은 확인하지 않는다."""
    if not isinstance(message, DMLSTHandoverMessage):
        raise ValueError('invalid DMLST handover message type')
    _dmlst_uint(message.sender_id, 'sender ID')
    _dmlst_uint(message.session_id, 'session ID')
    _dmlst_uint(message.sequence, 'sequence', _DMLST_NONE)
    _dmlst_timestamp(message.timestamp)
    _dmlst_branch_encode(message.branch_id)
    _dmlst_uint(message.root_id, 'root ID')
    _dmlst_uint(message.transaction_id, 'transaction ID')
    _dmlst_uint(message.child_id, 'child ID')
    _dmlst_uint(message.new_parent_id, 'new parent ID')
    if message.old_parent_id is not None:
        _dmlst_uint(message.old_parent_id, 'old parent ID')
    if not isinstance(message.message_type, DMLSTHandoverType):
        raise ValueError('invalid handover message type')
    if (message.child_id == message.root_id or message.child_id == message.new_parent_id
            or message.child_id == message.old_parent_id
            or (message.old_parent_id is not None and message.old_parent_id == message.new_parent_id)):
        raise ValueError('invalid child or parent IDs')
    kind = message.message_type
    if kind in (DMLSTHandoverType.RELEASE, DMLSTHandoverType.RELEASE_ACK) and message.old_parent_id is None:
        raise ValueError('release requires an old parent')
    if kind in (DMLSTHandoverType.REQUEST, DMLSTHandoverType.COMMIT,
                DMLSTHandoverType.RELEASE, DMLSTHandoverType.CANCEL):
        expected_sender = message.child_id
    elif kind in (DMLSTHandoverType.ACK, DMLSTHandoverType.COMMIT_ACK, DMLSTHandoverType.REJECT):
        expected_sender = message.new_parent_id
    else:
        expected_sender = message.old_parent_id
    if message.sender_id != expected_sender:
        raise ValueError('sender does not match handover message type')


def serialize_dmlst_handover_broadcast(message) -> bytes:
    _validate_dmlst_handover_message(message)
    return struct.pack(
        _DMLST_HANDOVER_BROADCAST_FORMAT,
        message.sender_id, message.session_id, message.sequence, message.timestamp,
        _dmlst_branch_encode(message.branch_id), message.root_id, message.transaction_id,
        _DMLST_HANDOVER_TO_CODE[message.message_type], message.child_id,
        _DMLST_NONE if message.old_parent_id is None else message.old_parent_id,
        message.new_parent_id,
    )


def deserialize_dmlst_handover_broadcast(payload):
    if len(payload) != DMLST_HANDOVER_BROADCAST_SIZE:
        raise ValueError('invalid DMLST handover payload size')
    (sender, session, sequence, timestamp, branch, root, transaction, kind,
     child, old_parent, new_parent) = struct.unpack(_DMLST_HANDOVER_BROADCAST_FORMAT, payload)
    if kind not in _DMLST_CODE_TO_HANDOVER:
        raise ValueError('invalid handover type code')
    message = DMLSTHandoverMessage(
        sender, session, sequence, timestamp, _dmlst_branch_decode(branch), root,
        transaction, _DMLST_CODE_TO_HANDOVER[kind], child,
        None if old_parent == _DMLST_NONE else old_parent, new_parent,
    )
    _validate_dmlst_handover_message(message)
    return message


def is_dmlst_handover_message_valid(
    message, current_time, timeout, session_id=None, branch_id=None, root_id=None,
):
    try:
        _validate_dmlst_handover_message(message)
        _dmlst_timestamp(current_time)
        _dmlst_timestamp(timeout)
        if timeout < 0:
            return False
        if session_id is not None and message.session_id != session_id:
            return False
        if branch_id is not None and message.branch_id != branch_id:
            return False
        if root_id is not None and message.root_id != root_id:
            return False
        return 0 <= current_time - message.timestamp <= timeout
    except (ValueError, TypeError, OverflowError):
        return False


def get_dmlst_handover_transaction_key(message):
    """유효 메시지의 세션·Branch·Root·Child·transaction 키를 반환한다."""
    _validate_dmlst_handover_message(message)
    return (message.session_id, message.branch_id, message.root_id, message.child_id, message.transaction_id)


def is_same_dmlst_handover_transaction(first, second):
    """키와 양쪽 Parent가 같은지 검사한다. 송신자와 type은 달라도 된다."""
    try:
        return (get_dmlst_handover_transaction_key(first) == get_dmlst_handover_transaction_key(second)
                and first.old_parent_id == second.old_parent_id
                and first.new_parent_id == second.new_parent_id)
    except (ValueError, TypeError, OverflowError):
        return False


def is_new_dmlst_handover_message(incoming_message, previous_message):
    """같은 sender와 세션 범위의 순번만 비교한다. 시간·transaction 검사는 별도다.

    중복 요청에 대한 멱등 처리와 응답 재전송은 향후 Handover FSM이 담당한다.
    """
    try:
        _validate_dmlst_handover_message(incoming_message)
        if previous_message is None:
            return True
        _validate_dmlst_handover_message(previous_message)
        if (incoming_message.sender_id, incoming_message.session_id, incoming_message.branch_id, incoming_message.root_id) != (
                previous_message.sender_id, previous_message.session_id, previous_message.branch_id, previous_message.root_id):
            return False
        return incoming_message.sequence > previous_message.sequence
    except (ValueError, TypeError, OverflowError):
        return False


def build_dmlst_handover_broadcast(**fields):
    message = DMLSTHandoverMessage(**fields)
    _validate_dmlst_handover_message(message)
    return message


def relay_dmlst_handover_broadcast_round(
    robots, outgoing_messages, comm_range, current_time, timeout,
    session_id, branch_id, root_id, anchor_id,
):
    """참가자별 단일 메시지 또는 iterable snapshot을 범위 내 모든 이웃에게 전달한다.

    메시지당 크기는 고정이나 round의 메시지 개수는 고정되지 않는다. 수신·순번
    저장과 대상 판단은 Robot의 향후 FSM이 담당하며 여기서는 상태를 변경하지 않는다.
    """
    if isinstance(comm_range, bool) or not isinstance(comm_range, (int, float)) or not math.isfinite(comm_range) or comm_range < 0:
        raise ValueError('invalid communication range')
    participants = []
    for robot in robots:
        if robot.robot_id == anchor_id or not getattr(robot, 'dmlst_active', False):
            continue
        if (robot.dmlst_session_id, robot.dmlst_branch_id, robot.dmlst_root_id) != (session_id, branch_id, root_id):
            continue
        if robot.robot_id == root_id:
            if robot.role != 'MARKER':
                continue
        elif robot.role not in ('NORMAL', 'SHEPHERD') or getattr(robot, 'role_frozen', False):
            continue
        participants.append(robot)
    transmitters = []
    for robot in participants:
        outgoing = outgoing_messages.get(robot.robot_id, ())
        if isinstance(outgoing, DMLSTHandoverMessage):
            outgoing = (outgoing,)
        elif outgoing is None:
            outgoing = ()
        for message in tuple(outgoing):
            transmitters.append((robot, message))
    deliveries = {}
    for receiver in participants:
        received = []
        for sender, message in transmitters:
            if sender.robot_id == receiver.robot_id or not isinstance(message, DMLSTHandoverMessage):
                continue
            if message.sender_id != sender.robot_id or not is_dmlst_handover_message_valid(
                    message, current_time, timeout, session_id, branch_id, root_id):
                continue
            if (sender.position - receiver.position).length() <= comm_range:
                received.append(message)
        deliveries[receiver.robot_id] = tuple(received)
    return deliveries


# 별도 V2 형식: 기존 57바이트 메시지와 API는 보존하며 실제 FSM에는 미연결이다.
# 외부 Child 송신자의 RELEASE가 전달하는 정보는 새 Parent가 생성했다고 주장되는
# COMMIT_ACK 식별자다. 암호학적 인증, 단계 적법성 및 현재 Root 연결 증거가 아니다.
# 정상 Robot이 알고리즘을 따른다는 신뢰 모델이며 Byzantine 안전성은 제공하지 않는다.
@dataclass(frozen=True)
class DMLSTCommitAckEvidence:
    session_id: int
    branch_id: str
    root_id: int
    child_id: int
    transaction_id: int
    old_parent_id: int
    new_parent_id: int
    old_connection_transaction_id: int
    original_sender_id: int
    original_message_type: DMLSTHandoverType
    original_sequence: int
    original_timestamp: float


@dataclass(frozen=True)
class DMLSTHandoverV2Message:
    message: DMLSTHandoverMessage
    old_connection_transaction_id: int | None = None
    commit_ack_evidence: DMLSTCommitAckEvidence | None = None


# 기본 57바이트 + 기존 연결 세대 uint32 + ACK type uint8 + ACK 순번 uint32 +
# ACK 시각 float64 = 74바이트. 기본 메시지의 동일 필드는 중복 전송하지 않는다.
# ACK 부재는 type=0, sequence=0, timestamp=0.0으로 정규화한다.
_DMLST_HANDOVER_V2_FORMAT = '!IIId16sIIBIIIIBId'
DMLST_HANDOVER_V2_BROADCAST_SIZE = struct.calcsize(_DMLST_HANDOVER_V2_FORMAT)


def _validate_dmlst_handover_v2(message):
    if not isinstance(message, DMLSTHandoverV2Message):
        raise ValueError('invalid DMLST handover V2 message')
    base = message.message
    _validate_dmlst_handover_message(base)
    generation = message.old_connection_transaction_id
    if base.old_parent_id is None:
        if generation is not None:
            raise ValueError('initial connection cannot have an old generation')
    else:
        _dmlst_uint(generation, 'old connection transaction ID')
        if generation >= base.transaction_id:
            raise ValueError('old connection generation must precede the transaction')
    evidence = message.commit_ack_evidence
    if base.message_type != DMLSTHandoverType.RELEASE:
        if evidence is not None:
            raise ValueError('COMMIT_ACK evidence is only valid on RELEASE')
        return
    if not isinstance(evidence, DMLSTCommitAckEvidence):
        raise ValueError('RELEASE requires COMMIT_ACK evidence')
    if (evidence.session_id, evidence.branch_id, evidence.root_id, evidence.child_id,
            evidence.transaction_id, evidence.old_parent_id, evidence.new_parent_id,
            evidence.old_connection_transaction_id) != (
            base.session_id, base.branch_id, base.root_id, base.child_id,
            base.transaction_id, base.old_parent_id, base.new_parent_id, generation):
        raise ValueError('COMMIT_ACK evidence transaction mismatch')
    if (type(evidence.original_sender_id) is not int or evidence.original_sender_id != base.new_parent_id
            or evidence.original_message_type is not DMLSTHandoverType.COMMIT_ACK):
        raise ValueError('invalid COMMIT_ACK evidence origin or type')
    _dmlst_uint(evidence.original_sequence, 'COMMIT_ACK sequence', _DMLST_NONE)
    _dmlst_timestamp(evidence.original_timestamp)
    if evidence.original_timestamp > base.timestamp:
        raise ValueError('COMMIT_ACK evidence is newer than RELEASE')


def build_dmlst_handover_v2_broadcast(message, old_connection_transaction_id=None, commit_ack_evidence=None):
    result = DMLSTHandoverV2Message(message, old_connection_transaction_id, commit_ack_evidence)
    _validate_dmlst_handover_v2(result)
    return result


def build_dmlst_commit_ack_evidence(commit_ack):
    """검증된 V2 COMMIT_ACK의 식별 정보를 추출한다. 인증이나 수신 사실은 증명하지 않는다."""
    _validate_dmlst_handover_v2(commit_ack)
    m = commit_ack.message
    if m.message_type is not DMLSTHandoverType.COMMIT_ACK or m.old_parent_id is None:
        raise ValueError('dynamic COMMIT_ACK required')
    return DMLSTCommitAckEvidence(
        m.session_id, m.branch_id, m.root_id, m.child_id, m.transaction_id,
        m.old_parent_id, m.new_parent_id, commit_ack.old_connection_transaction_id,
        m.sender_id, m.message_type, m.sequence, m.timestamp,
    )


def serialize_dmlst_handover_v2_broadcast(message) -> bytes:
    _validate_dmlst_handover_v2(message)
    m = message.message
    evidence = message.commit_ack_evidence
    return struct.pack(
        _DMLST_HANDOVER_V2_FORMAT, m.sender_id, m.session_id, m.sequence, m.timestamp,
        _dmlst_branch_encode(m.branch_id), m.root_id, m.transaction_id,
        _DMLST_HANDOVER_TO_CODE[m.message_type], m.child_id,
        _DMLST_NONE if m.old_parent_id is None else m.old_parent_id, m.new_parent_id,
        _DMLST_NONE if message.old_connection_transaction_id is None else message.old_connection_transaction_id,
        0 if evidence is None else _DMLST_HANDOVER_TO_CODE[evidence.original_message_type],
        0 if evidence is None else evidence.original_sequence,
        0.0 if evidence is None else evidence.original_timestamp,
    )


def deserialize_dmlst_handover_v2_broadcast(payload):
    if len(payload) != DMLST_HANDOVER_V2_BROADCAST_SIZE:
        raise ValueError('invalid DMLST handover V2 payload size')
    (sender, session, sequence, timestamp, branch, root, transaction, kind,
     child, old_parent, new_parent, generation, evidence_kind, evidence_seq,
     evidence_time) = struct.unpack(_DMLST_HANDOVER_V2_FORMAT, payload)
    if kind not in _DMLST_CODE_TO_HANDOVER:
        raise ValueError('invalid handover type code')
    base = DMLSTHandoverMessage(
        sender, session, sequence, timestamp, _dmlst_branch_decode(branch), root,
        transaction, _DMLST_CODE_TO_HANDOVER[kind], child,
        None if old_parent == _DMLST_NONE else old_parent, new_parent,
    )
    generation = None if generation == _DMLST_NONE else generation
    if evidence_kind == 0:
        if evidence_seq != 0 or evidence_time != 0.0:
            raise ValueError('invalid absent COMMIT_ACK encoding')
        evidence = None
    elif evidence_kind == _DMLST_HANDOVER_TO_CODE[DMLSTHandoverType.COMMIT_ACK]:
        evidence = DMLSTCommitAckEvidence(
            session, base.branch_id, root, child, transaction, base.old_parent_id,
            new_parent, generation, new_parent, DMLSTHandoverType.COMMIT_ACK,
            evidence_seq, evidence_time,
        )
    else:
        raise ValueError('invalid COMMIT_ACK evidence type code')
    return build_dmlst_handover_v2_broadcast(base, generation, evidence)


def is_dmlst_handover_v2_message_valid(message, current_time, timeout, session_id=None, branch_id=None, root_id=None, *, evidence_timeout=None):
    """외부 메시지와 RELEASE 증거의 시각을 검사한다. 진위나 연결성은 검증하지 않는다."""
    try:
        _validate_dmlst_handover_v2(message)
        if not is_dmlst_handover_message_valid(message.message, current_time, timeout, session_id, branch_id, root_id):
            return False
        if message.commit_ack_evidence is not None:
            if evidence_timeout is None:
                evidence_timeout = timeout
            _dmlst_timestamp(evidence_timeout)
            if evidence_timeout < 0:
                return False
            return 0 <= current_time - message.commit_ack_evidence.original_timestamp <= evidence_timeout
        if evidence_timeout is not None:
            _dmlst_timestamp(evidence_timeout)
            if evidence_timeout < 0:
                return False
        return True
    except (ValueError, TypeError, OverflowError):
        return False


def get_dmlst_handover_v2_transaction_key(message):
    _validate_dmlst_handover_v2(message)
    return get_dmlst_handover_transaction_key(message.message)


def is_same_dmlst_handover_v2_transaction(first, second):
    try:
        return (get_dmlst_handover_v2_transaction_key(first) == get_dmlst_handover_v2_transaction_key(second)
                and first.message.old_parent_id == second.message.old_parent_id
                and first.message.new_parent_id == second.message.new_parent_id
                and first.old_connection_transaction_id == second.old_connection_transaction_id)
    except (ValueError, TypeError, OverflowError):
        return False


def is_new_dmlst_handover_v2_message(incoming, previous):
    try:
        _validate_dmlst_handover_v2(incoming)
        if previous is None:
            return True
        _validate_dmlst_handover_v2(previous)
        return is_new_dmlst_handover_message(incoming.message, previous.message)
    except (ValueError, TypeError, OverflowError):
        return False


def relay_dmlst_handover_v2_broadcast_round(
    robots, outgoing_messages, comm_range, current_time, timeout, session_id, branch_id, root_id, anchor_id,
    *, evidence_timeout=None,
):
    """V2의 실제 외부 sender를 검사하고 범위 내 모든 참가자에게 broadcast한다."""
    if isinstance(comm_range, bool) or not isinstance(comm_range, (int, float)) or not math.isfinite(comm_range) or comm_range < 0:
        raise ValueError('invalid communication range')
    participants = []
    for robot in robots:
        if robot.robot_id == anchor_id or not getattr(robot, 'dmlst_active', False):
            continue
        if (robot.dmlst_session_id, robot.dmlst_branch_id, robot.dmlst_root_id) != (session_id, branch_id, root_id):
            continue
        if robot.robot_id == root_id:
            if robot.role != 'MARKER':
                continue
        elif robot.role not in ('NORMAL', 'SHEPHERD') or getattr(robot, 'role_frozen', False):
            continue
        participants.append(robot)
    transmitters = []
    for robot in participants:
        outgoing = outgoing_messages.get(robot.robot_id, ())
        if isinstance(outgoing, DMLSTHandoverV2Message):
            outgoing = (outgoing,)
        elif outgoing is None:
            outgoing = ()
        transmitters.extend((robot, message) for message in tuple(outgoing))
    deliveries = {}
    for receiver in participants:
        received = []
        for sender, message in transmitters:
            if sender.robot_id == receiver.robot_id or not isinstance(message, DMLSTHandoverV2Message):
                continue
            if message.message.sender_id != sender.robot_id or not is_dmlst_handover_v2_message_valid(
                    message, current_time, timeout, session_id, branch_id, root_id, evidence_timeout=evidence_timeout):
                continue
            if (sender.position - receiver.position).length() <= comm_range:
                received.append(message)
        deliveries[receiver.robot_id] = tuple(received)
    return deliveries
