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

from dataclasses import dataclass, replace
from enum import Enum, IntEnum, IntFlag
import math
import struct

from .robot_fsm import (
    RobotMode,
    BacktrackingPhase,
    RecruitmentInformation,
    TreeState,
)
from .spatial_hash_grid import SpatialHashGrid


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

def _index_transmitters(transmitters, comm_range, positions_stable):
    """Index packet slots for a round whose receivers and callbacks cannot move robots."""
    if not positions_stable:
        return None
    from .config import ENABLE_SPATIAL_HASH_GRID

    if (not ENABLE_SPATIAL_HASH_GRID or not isinstance(comm_range, (int, float))
            or not math.isfinite(comm_range) or comm_range < 0 or len(transmitters) <= 9):
        return None
    return SpatialHashGrid(transmitters, max(1.0, comm_range), position_of=lambda item: item[0].position)


def relay_broadcast_round(
    anchor,
    robots,
    anchor_message,
    comm_range,
    current_time,
    timeout,
    *,
    link_allowed=None,
    positions_stable=False,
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

    grid = _index_transmitters(transmitters, comm_range, positions_stable)
    received_ids = set()
    for receiver in participants:
        newest_message = None
        candidates = transmitters if grid is None else grid.candidates(receiver.position, comm_range)
        for sender, message in candidates:
            if sender.robot_id == receiver.robot_id:
                continue
            if (sender.position - receiver.position).length() > comm_range:
                continue
            if link_allowed is not None and not link_allowed(sender, receiver):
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
    *,
    link_allowed=None,
    positions_stable=False,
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
    grid = _index_transmitters(transmitters, comm_range, positions_stable)
    deliveries = {}
    for receiver in robots:
        received = []
        candidates = transmitters if grid is None else grid.candidates(receiver.position, comm_range)
        for sender, message in candidates:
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
            if ((sender.position - receiver.position).length() <= comm_range
                    and (link_allowed is None or link_allowed(sender, receiver))):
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
    BacktrackingPhase.DMLST_RECRUITMENT: 7,
    BacktrackingPhase.DMLST_INITIALIZATION: 8,
    BacktrackingPhase.DMLST_RECOVERY: 9,
    # Keep existing phase codes stable for compatible fixed-size messages.
    BacktrackingPhase.RECOVERY_MARKING: 10,
    BacktrackingPhase.RECOVERY_START: 11,
    BacktrackingPhase.BOUNDARY_NAVIGATION: 12,
    BacktrackingPhase.RECOVERY_FINALIZATION: 13,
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
    session_id, branch_id, root_id, anchor_id, *, line_of_sight=None,
):
    # 인스턴스의 명시적 활성 세션과 역할을 확인한다. Branch 소속 판정은 별도다.
    if isinstance(comm_range, bool) or not isinstance(comm_range, (int, float)) or not math.isfinite(comm_range) or comm_range < 0:
        raise ValueError('invalid communication range')
    if line_of_sight is not None and not callable(line_of_sight):
        raise TypeError('line_of_sight must be callable when supplied')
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
            if ((sender.position - receiver.position).length() <= comm_range
                    and (line_of_sight is None or line_of_sight(sender, receiver))):
                received.append(message)
        deliveries[receiver.robot_id] = tuple(received)
    return deliveries


# =========================================================
# Multi-seed DMLST recruitment broadcast (not participant selection)
# =========================================================

class DMLSTRecruitmentSeedFlags(IntFlag):
    """A sender's own seed facts; received flags never create a local seed."""

    NONE = 0
    MARKER_ONE_HOP = 1
    FORMER_INITIAL_SHEPHERD = 2
    INITIAL_BACKTRACKING_SHEPHERD = 4


class DMLSTRecruitmentEvidence(IntEnum):
    NONE = 0
    DIRECT_LOCAL_MOTION = 1
    DIRECT_MARKER_OBSERVATION = 2
    RELAYED_SESSION = 3
    DIRECT_ANCHOR_OBSERVATION = 4


class DMLSTRecruitmentState(IntEnum):
    UNDECIDED = 0
    CANDIDATE = 1
    MEMBER = 2
    SESSION_ANNOUNCEMENT = 3
    RELAY = 4
    SEED_ADVERTISEMENT = 5


@dataclass(frozen=True)
class DMLSTRecruitmentMessage:
    """Fixed-size local recruitment signal, independent of DMLST tree state.

    ``motion_direction_local`` is meaningful only for a direct sender with
    ``motion_valid``.  Relays must clear it instead of composing it across
    frames or hops.
    """

    sender_id: int
    root_id: int
    branch_id: str
    exploration_session_id: int
    recovery_session_id: int
    sequence: int
    timestamp: float
    seed_flags: DMLSTRecruitmentSeedFlags
    marker_hop: int | None
    terminal_hop: int | None
    marker_origin_timestamp: float | None
    terminal_origin_timestamp: float | None
    exploration_evidence: DMLSTRecruitmentEvidence
    motion_direction_local: tuple[float, float]
    motion_valid: bool
    motion_confidence: float
    motion_age: float
    recruitment_state: DMLSTRecruitmentState
    evidence_is_direct: bool


# sender/root/exploration/recovery/sequence: 5 uint32, timestamp: float64,
# branch: 16 bytes, flags/evidence/state/direct: 4 uint8, two hops: uint32,
# two per-hop origin timestamps: float64, motion direction/confidence/age:
# 4 float32.  Total: 89 bytes, independent of Robot count.
# The extra confidence and age prevent a relay from treating
# an old direct motion claim as fresh local evidence.
_DMLST_RECRUITMENT_FORMAT = '!IIIIId16sB I I d d B f f B f f B B'.replace(' ', '')
DMLST_RECRUITMENT_BROADCAST_SIZE = struct.calcsize(_DMLST_RECRUITMENT_FORMAT)


def _recruitment_hop(value, name):
    if value is None:
        return _DMLST_NONE
    return _dmlst_uint(value, name)


def _decode_recruitment_hop(value, name):
    if value == _DMLST_NONE:
        return None
    return _dmlst_uint(value, name)


def _validate_dmlst_recruitment_message(message):
    if not isinstance(message, DMLSTRecruitmentMessage):
        raise ValueError('invalid DMLST recruitment message type')
    for name in ('sender_id', 'root_id', 'exploration_session_id', 'recovery_session_id'):
        _dmlst_uint(getattr(message, name), name.replace('_', ' '))
    _dmlst_uint(message.sequence, 'sequence', _DMLST_NONE)
    _dmlst_timestamp(message.timestamp)
    _dmlst_branch_encode(message.branch_id)
    if not isinstance(message.seed_flags, DMLSTRecruitmentSeedFlags):
        raise ValueError('invalid recruitment seed flags')
    if int(message.seed_flags) & ~int(
            DMLSTRecruitmentSeedFlags.MARKER_ONE_HOP
            | DMLSTRecruitmentSeedFlags.FORMER_INITIAL_SHEPHERD
            | DMLSTRecruitmentSeedFlags.INITIAL_BACKTRACKING_SHEPHERD):
        raise ValueError('unknown recruitment seed flag')
    _recruitment_hop(message.marker_hop, 'marker hop')
    _recruitment_hop(message.terminal_hop, 'terminal hop')
    for hop, origin, name in ((message.marker_hop, message.marker_origin_timestamp, 'marker'),
                              (message.terminal_hop, message.terminal_origin_timestamp, 'terminal')):
        if hop is None:
            if origin is not None:
                raise ValueError(f'{name} origin requires a hop')
        elif not _finite_number(origin) or origin > message.timestamp:
            raise ValueError(f'invalid {name} origin timestamp')
    if not isinstance(message.exploration_evidence, DMLSTRecruitmentEvidence):
        raise ValueError('invalid recruitment evidence')
    if not isinstance(message.recruitment_state, DMLSTRecruitmentState):
        raise ValueError('invalid recruitment state')
    if type(message.motion_valid) is not bool or type(message.evidence_is_direct) is not bool:
        raise ValueError('invalid recruitment boolean')
    direction = message.motion_direction_local
    if not (isinstance(direction, tuple) and len(direction) == 2
            and _finite_number(direction[0]) and _finite_number(direction[1])):
        raise ValueError('invalid local motion direction')
    if not _finite_number(message.motion_confidence) or not 0 <= message.motion_confidence <= 1:
        raise ValueError('invalid motion confidence')
    if not _finite_number(message.motion_age) or message.motion_age < 0:
        raise ValueError('invalid motion age')
    length = math.hypot(*direction)
    if message.motion_valid:
        if not message.evidence_is_direct or not 0.999 <= length <= 1.001:
            raise ValueError('valid motion must be a direct unit vector')
    elif direction != (0.0, 0.0):
        raise ValueError('invalid motion must use the zero vector')
    if message.exploration_evidence == DMLSTRecruitmentEvidence.RELAYED_SESSION:
        if message.evidence_is_direct or message.motion_valid:
            raise ValueError('relayed evidence cannot claim direct motion')


def _finite_number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def build_dmlst_recruitment_broadcast(**fields):
    timestamp = fields.get('timestamp')
    fields.setdefault('marker_origin_timestamp',
                      timestamp if fields.get('marker_hop') is not None else None)
    fields.setdefault('terminal_origin_timestamp',
                      timestamp if fields.get('terminal_hop') is not None else None)
    message = DMLSTRecruitmentMessage(**fields)
    _validate_dmlst_recruitment_message(message)
    return message


def build_dmlst_recruitment_session_announcement(*, sender_id, root_id, branch_id,
                                                 exploration_session_id, recovery_session_id,
                                                 sequence, timestamp):
    """Build the Anchor's common, robot-list-free recovery-session signal."""
    return build_dmlst_recruitment_broadcast(
        sender_id=sender_id, root_id=root_id, branch_id=branch_id,
        exploration_session_id=exploration_session_id,
        recovery_session_id=recovery_session_id, sequence=sequence, timestamp=timestamp,
        seed_flags=DMLSTRecruitmentSeedFlags.NONE, marker_hop=None, terminal_hop=None,
        exploration_evidence=DMLSTRecruitmentEvidence.NONE,
        motion_direction_local=(0.0, 0.0), motion_valid=False,
        motion_confidence=0.0, motion_age=0.0,
        recruitment_state=DMLSTRecruitmentState.SESSION_ANNOUNCEMENT,
        evidence_is_direct=False,
    )


def build_dmlst_recruitment_seed_broadcast(*, sender_id, root_id, branch_id,
                                            exploration_session_id, recovery_session_id,
                                            sequence, timestamp, seed_flags, marker_hop,
                                            terminal_hop, exploration_evidence,
                                            motion_direction_local=(0.0, 0.0),
                                            motion_valid=False, motion_confidence=0.0,
                                            motion_age=0.0):
    """Build one sender's own direct seed advertisement; no received flag is copied."""
    if seed_flags == DMLSTRecruitmentSeedFlags.NONE:
        raise ValueError('a seed advertisement requires an own seed flag')
    return build_dmlst_recruitment_broadcast(
        sender_id=sender_id, root_id=root_id, branch_id=branch_id,
        exploration_session_id=exploration_session_id,
        recovery_session_id=recovery_session_id, sequence=sequence, timestamp=timestamp,
        seed_flags=seed_flags, marker_hop=marker_hop, terminal_hop=terminal_hop,
        exploration_evidence=exploration_evidence,
        motion_direction_local=motion_direction_local, motion_valid=motion_valid,
        motion_confidence=motion_confidence, motion_age=motion_age,
        recruitment_state=DMLSTRecruitmentState.SEED_ADVERTISEMENT,
        evidence_is_direct=True,
    )


def serialize_dmlst_recruitment_broadcast(message):
    _validate_dmlst_recruitment_message(message)
    return struct.pack(
        _DMLST_RECRUITMENT_FORMAT,
        message.sender_id, message.root_id, message.exploration_session_id,
        message.recovery_session_id, message.sequence, message.timestamp,
        _dmlst_branch_encode(message.branch_id), int(message.seed_flags),
        _recruitment_hop(message.marker_hop, 'marker hop'),
        _recruitment_hop(message.terminal_hop, 'terminal hop'),
        (_DMLST_NONE if message.marker_origin_timestamp is None else message.marker_origin_timestamp),
        (_DMLST_NONE if message.terminal_origin_timestamp is None else message.terminal_origin_timestamp),
        int(message.exploration_evidence), message.motion_direction_local[0],
        message.motion_direction_local[1], int(message.motion_valid),
        message.motion_confidence, message.motion_age, int(message.recruitment_state),
        int(message.evidence_is_direct),
    )


def deserialize_dmlst_recruitment_broadcast(payload):
    if len(payload) != DMLST_RECRUITMENT_BROADCAST_SIZE:
        raise ValueError('invalid DMLST recruitment payload size')
    (sender, root, exploration, recovery, sequence, timestamp, branch, flags,
     marker_hop, terminal_hop, marker_origin, terminal_origin, evidence, direction_x, direction_y, motion_valid,
     confidence, motion_age, state, direct) = struct.unpack(_DMLST_RECRUITMENT_FORMAT, payload)
    if flags & ~int(DMLSTRecruitmentSeedFlags.MARKER_ONE_HOP
                    | DMLSTRecruitmentSeedFlags.FORMER_INITIAL_SHEPHERD
                    | DMLSTRecruitmentSeedFlags.INITIAL_BACKTRACKING_SHEPHERD):
        raise ValueError('unknown recruitment seed flag')
    if evidence not in set(item.value for item in DMLSTRecruitmentEvidence):
        raise ValueError('invalid recruitment evidence code')
    if state not in set(item.value for item in DMLSTRecruitmentState) or motion_valid not in (0, 1) or direct not in (0, 1):
        raise ValueError('invalid recruitment code')
    message = DMLSTRecruitmentMessage(
        sender, root, _dmlst_branch_decode(branch), exploration, recovery, sequence,
        timestamp, DMLSTRecruitmentSeedFlags(flags),
        _decode_recruitment_hop(marker_hop, 'marker hop'),
        _decode_recruitment_hop(terminal_hop, 'terminal hop'),
        (None if marker_origin == _DMLST_NONE else marker_origin),
        (None if terminal_origin == _DMLST_NONE else terminal_origin),
        DMLSTRecruitmentEvidence(evidence), (direction_x, direction_y), bool(motion_valid),
        confidence, motion_age, DMLSTRecruitmentState(state), bool(direct),
    )
    _validate_dmlst_recruitment_message(message)
    return message


def is_dmlst_recruitment_message_valid(message, current_time, timeout, *, root_id=None,
                                        branch_id=None, exploration_session_id=None,
                                        recovery_session_id=None):
    try:
        _validate_dmlst_recruitment_message(message)
        _dmlst_timestamp(current_time)
        _dmlst_timestamp(timeout)
        if timeout < 0:
            return False
        expected = ((root_id, message.root_id), (branch_id, message.branch_id),
                    (exploration_session_id, message.exploration_session_id),
                    (recovery_session_id, message.recovery_session_id))
        if any(wanted is not None and wanted != actual for wanted, actual in expected):
            return False
        return 0 <= current_time - message.timestamp <= timeout
    except (ValueError, TypeError, OverflowError):
        return False


def is_new_dmlst_recruitment_message(incoming_message, previous_message):
    try:
        _validate_dmlst_recruitment_message(incoming_message)
        if previous_message is None:
            return True
        _validate_dmlst_recruitment_message(previous_message)
        if incoming_message.sender_id != previous_message.sender_id:
            return False
        if (incoming_message.root_id, incoming_message.branch_id,
                incoming_message.exploration_session_id,
                incoming_message.recovery_session_id) != (
                previous_message.root_id, previous_message.branch_id,
                previous_message.exploration_session_id,
                previous_message.recovery_session_id):
            return False
        return incoming_message.sequence > previous_message.sequence
    except (ValueError, TypeError, OverflowError):
        return False


def build_dmlst_recruitment_relay(*, sender_id, sequence, timestamp, received_message,
                                  own_seed_flags=DMLSTRecruitmentSeedFlags.NONE,
                                  marker_source_message=None, terminal_source_message=None,
                                  recruitment_state=DMLSTRecruitmentState.UNDECIDED):
    """Create a relay with independently selected Marker/Terminal sources."""
    _validate_dmlst_recruitment_message(received_message)
    marker_source = received_message if marker_source_message is None else marker_source_message
    terminal_source = received_message if terminal_source_message is None else terminal_source_message
    _validate_dmlst_recruitment_message(marker_source)
    _validate_dmlst_recruitment_message(terminal_source)
    return build_dmlst_recruitment_broadcast(
        sender_id=sender_id, root_id=received_message.root_id,
        branch_id=received_message.branch_id,
        exploration_session_id=received_message.exploration_session_id,
        recovery_session_id=received_message.recovery_session_id,
        sequence=sequence, timestamp=timestamp, seed_flags=own_seed_flags,
        marker_hop=None if marker_source.marker_hop is None else marker_source.marker_hop + 1,
        terminal_hop=None if terminal_source.terminal_hop is None else terminal_source.terminal_hop + 1,
        marker_origin_timestamp=marker_source.marker_origin_timestamp,
        terminal_origin_timestamp=terminal_source.terminal_origin_timestamp,
        exploration_evidence=DMLSTRecruitmentEvidence.RELAYED_SESSION,
        motion_direction_local=(0.0, 0.0), motion_valid=False,
        motion_confidence=0.0, motion_age=0.0,
        recruitment_state=recruitment_state, evidence_is_direct=False,
    )


def relay_dmlst_recruitment_broadcast_round(
        robots, outgoing_messages, comm_range, current_time, timeout, *, line_of_sight,
        root_id=None, branch_id=None, exploration_session_id=None, recovery_session_id=None,
        received_messages_by_robot=None, positions_stable=False):
    """Deliver one-hop recruitment broadcasts under simulator range and LOS.

    No role or ``dmlst_active`` filter is applied: unjoined NORMAL robots may
    receive and relay the common recovery-session announcement.  The optional
    receive store is keyed by receiver then sender and rejects duplicates/stale
    sequences before returning a delivery.
    """
    if not callable(line_of_sight):
        raise TypeError('a simulator line_of_sight(sender, receiver) callback is required')
    if not _finite_number(comm_range) or comm_range < 0:
        raise ValueError('invalid communication range')
    transmitters = tuple((robot, outgoing_messages.get(robot.robot_id)) for robot in robots)
    grid = _index_transmitters(transmitters, comm_range, positions_stable)
    deliveries = {}
    for receiver in robots:
        received = []
        store = None if received_messages_by_robot is None else received_messages_by_robot.setdefault(receiver.robot_id, {})
        candidates = transmitters if grid is None else grid.candidates(receiver.position, comm_range)
        for sender, message in candidates:
            if sender.robot_id == receiver.robot_id or not isinstance(message, DMLSTRecruitmentMessage):
                continue
            if message.sender_id != sender.robot_id or not is_dmlst_recruitment_message_valid(
                    message, current_time, timeout, root_id=root_id, branch_id=branch_id,
                    exploration_session_id=exploration_session_id,
                    recovery_session_id=recovery_session_id):
                continue
            if (sender.position - receiver.position).length() > comm_range or not line_of_sight(sender, receiver):
                continue
            previous = None if store is None else store.get(message.sender_id)
            if store is not None and not is_new_dmlst_recruitment_message(message, previous):
                continue
            if store is not None:
                store[message.sender_id] = message
            received.append(message)
        deliveries[receiver.robot_id] = tuple(received)
    return deliveries


# =========================================================
# Recovery Filter/Marking fixed-size broadcast
# =========================================================

class RecoveryMessageType(IntEnum):
    """Robot-local Recovery lifecycle messages; never contain a robot list."""

    FILTER_FORMATION = 1
    RECOVERY_MARKING = 2
    RECOVERY_START = 3
    RECOVERY_RECRUITMENT = 4
    RECOVERY_STATE = 5
    # Recovery-filter extension packets.  Values 1--5 are kept stable for
    # previously recorded experiments.
    SEED_DESIGNATION = 6
    RECRUITMENT_START_CONTROL = 7
    RECRUITMENT_PHASE = 8
    TARGET_MEMBERSHIP = 9
    BOUNDARY_STATE = 10
    JAM = 11
    RECOVERY_STATUS = 12
    RECOVERY_START_ACK = 13
    FILTER_FORMATION_CONTROL = 14
    FILTER_CONTROL_RELAY = 15
    FILTER_STATUS_RELAY = 16
    JUNCTION_WITNESS = 17
    JUNCTION_GUIDANCE = 18
    BOUNDARY_ACTIVATED = 19
    PARENT_LINK_PROBE = 20


# RECOVERY_STATE uses the existing filter_hop slot. None is an unknown
# membership report, while 3 explicitly denotes outside a finalized 2-hop Filter.
RECOVERY_STATE_OUTSIDE_FILTER = 3


class RecoveryFormationPhase(IntEnum):
    """Fixed-size state for one Marker-rooted Filter Formation attempt."""

    NONE = 0
    FORMATION_START = 1
    FORMING = 2
    FORMATION_READY = 3
    HOLD_COMMAND = 4
    HOLD_READY = 5
    FORMATION_COMPLETE = 6
    FORMATION_ABORT = 7
    RELEASE_ACK = 8


class RecoveryRecruitmentPhaseCode(IntEnum):
    """Wire codes for a robot's local recruitment phase."""

    INACTIVE = 0
    SEED = 1
    BEFORE_FILTER = 2
    INSIDE_FILTER = 3
    OUTSIDE_FILTER = 4
    RECRUITED = 5


class RecoveryStatusCode(IntEnum):
    """Wire codes for local Recovery progress, not a global completion vote."""

    UNKNOWN = 0
    IN_PROGRESS = 1
    MARKER_REACHED = 2
    JUNCTION_ARRIVED = 3
    COMPLETE = 4


@dataclass(frozen=True)
class RecoveryBroadcastMessage:
    """Fixed-size Recovery signal.

    ``RECOVERY_MARKING`` (RMM) and ``RECOVERY_START`` are Anchor-originated
    control messages.  ``rmm_received`` in a ``RECOVERY_STATE`` message is
    merely a receiver's local receipt report; it is deliberately not an RMM
    relay.
    """

    sender_id: int
    anchor_id: int
    marker_id: int
    branch_id: str
    exploration_session_id: int
    recovery_session_id: int
    filter_epoch: int
    sequence: int
    timestamp: float
    message_type: RecoveryMessageType
    filter_hop: int | None
    recruitment_hop: int | None
    recovery_hop: int | None
    rmm_received: bool
    # ``origin_sender_id`` makes a relayed control/status packet distinct from
    # an RMM/RSM.  For Recovery Status it is the reporting target, while
    # ``sender_id`` is the current one-hop transmitter.  No robot list is
    # carried.
    origin_sender_id: int | None = None
    recruitment_phase: RecoveryRecruitmentPhaseCode = RecoveryRecruitmentPhaseCode.INACTIVE
    target_member: bool = False
    boundary_active: bool = False
    recovery_status: RecoveryStatusCode = RecoveryStatusCode.UNKNOWN
    junction_arrival_radius: float = 0.0
    formation_attempt_id: int = 0
    formation_phase: RecoveryFormationPhase = RecoveryFormationPhase.NONE
    formation_stable_rounds: int = 0
    outside_normal: bool = False
    boundary_ready: bool = False
    boundary_bearing_deg: float | None = None
    boundary_evidence_at: float = 0.0
    boundary_predecessor_id: int | None = None


# sender/anchor/marker/exploration/recovery/epoch/sequence: 7 uint32,
# branch: 16 bytes, timestamp: float64, type/rmm-received: 2 uint8, and three
# optional hops: 3 uint32, optional origin sender: uint32, and four uint8
# local-state codes. The extension carries direct Boundary evidence and its
# acknowledgement, at a fixed size independently of swarm size.
_RECOVERY_LEGACY_FORMAT = '!IIIIIIId16sBIIIBIBBBBfIBB'
_RECOVERY_BOUNDARY_EXTENSION = '!BBddI'
_RECOVERY_BROADCAST_FORMAT = _RECOVERY_LEGACY_FORMAT + _RECOVERY_BOUNDARY_EXTENSION[1:]
RECOVERY_BROADCAST_SIZE = struct.calcsize(_RECOVERY_BROADCAST_FORMAT)
_RECOVERY_MESSAGE_TYPE_CODES = {item.value for item in RecoveryMessageType}
_RECOVERY_RECRUITMENT_PHASE_CODES = {item.value for item in RecoveryRecruitmentPhaseCode}
_RECOVERY_STATUS_CODES = {item.value for item in RecoveryStatusCode}
_RECOVERY_FORMATION_PHASE_CODES = {item.value for item in RecoveryFormationPhase}


def _recovery_optional_hop(value, name):
    if value is None:
        return _DMLST_NONE
    return _dmlst_uint(value, name)


def _decode_recovery_optional_hop(value, name):
    if value == _DMLST_NONE:
        return None
    return _dmlst_uint(value, name)


def _validate_recovery_broadcast_message(message):
    if not isinstance(message, RecoveryBroadcastMessage):
        raise ValueError('invalid Recovery broadcast message type')
    for name in ('sender_id', 'anchor_id', 'marker_id', 'exploration_session_id',
                 'recovery_session_id', 'filter_epoch'):
        _dmlst_uint(getattr(message, name), name.replace('_', ' '))
    _dmlst_branch_encode(message.branch_id)
    _dmlst_uint(message.sequence, 'sequence', _DMLST_NONE)
    _dmlst_timestamp(message.timestamp)
    if not isinstance(message.message_type, RecoveryMessageType):
        raise ValueError('invalid Recovery message type')
    for value, name in ((message.filter_hop, 'filter hop'),
                        (message.recruitment_hop, 'recruitment hop'),
                        (message.recovery_hop, 'recovery hop')):
        _recovery_optional_hop(value, name)
    if type(message.rmm_received) is not bool:
        raise ValueError('invalid RMM received flag')
    if message.origin_sender_id is not None:
        _dmlst_uint(message.origin_sender_id, 'origin sender ID')
    if not isinstance(message.recruitment_phase, RecoveryRecruitmentPhaseCode):
        raise ValueError('invalid Recovery recruitment phase')
    if type(message.target_member) is not bool:
        raise ValueError('invalid Recovery target membership flag')
    if type(message.boundary_active) is not bool:
        raise ValueError('invalid Recovery boundary flag')
    if not isinstance(message.recovery_status, RecoveryStatusCode):
        raise ValueError('invalid Recovery status')
    if not _finite_number(message.junction_arrival_radius) or message.junction_arrival_radius < 0:
        raise ValueError('invalid Junction arrival radius')
    _dmlst_uint(message.formation_attempt_id, 'formation attempt ID')
    if not isinstance(message.formation_phase, RecoveryFormationPhase):
        raise ValueError('invalid Recovery Formation phase')
    if type(message.formation_stable_rounds) is not int or not 0 <= message.formation_stable_rounds <= 255:
        raise ValueError('invalid Recovery Formation stable rounds')
    if (message.rmm_received
            and message.message_type is not RecoveryMessageType.RECOVERY_STATE):
        raise ValueError('RMM receipt is shared only through Recovery State')
    if message.message_type in (
            RecoveryMessageType.SEED_DESIGNATION,
            RecoveryMessageType.RECOVERY_MARKING,
            RecoveryMessageType.RECOVERY_START,
    ) and message.sender_id != message.anchor_id:
        raise ValueError('only the Anchor may send Seed designation, RMM, or Recovery Start')
    if (message.message_type is RecoveryMessageType.RECOVERY_START_ACK
            and message.sender_id != message.marker_id):
        # RSM delivery is confirmed only by the selected Marker.  In
        # particular, a nearby relay must not be able to release the Anchor.
        raise ValueError('only the target Marker may acknowledge Recovery Start')
    if message.message_type is RecoveryMessageType.RECRUITMENT_START_CONTROL:
        # This is the only Recovery control packet that may be relayed.  The
        # Origin remains the Anchor even when a different robot sends it.
        if message.origin_sender_id != message.anchor_id:
            raise ValueError('Recruitment-start control must retain the Anchor origin')
    elif message.message_type is RecoveryMessageType.PARENT_LINK_PROBE:
        if message.origin_sender_id != message.marker_id or message.sender_id == message.anchor_id:
            raise ValueError('Parent Link probe requires the original Marker')
    elif message.message_type is RecoveryMessageType.RECOVERY_STATUS:
        # Older direct status packets omit origin; a relayed status must retain
        # it, but schema compatibility is preserved for recorded runs.
        pass
    elif message.message_type in (RecoveryMessageType.FILTER_CONTROL_RELAY,
                                  RecoveryMessageType.FILTER_STATUS_RELAY):
        if message.origin_sender_id is None:
            raise ValueError('Filter relay requires an origin sender')
        if (message.message_type is RecoveryMessageType.FILTER_CONTROL_RELAY
                and message.origin_sender_id != message.marker_id):
            raise ValueError('Filter control relay requires Marker origin')
    elif message.message_type is RecoveryMessageType.JUNCTION_WITNESS:
        if (message.origin_sender_id != message.anchor_id
                or message.sender_id in (message.anchor_id, message.marker_id)
                or message.junction_arrival_radius <= 0):
            raise ValueError('invalid stationary Junction witness')
    elif message.message_type is RecoveryMessageType.JUNCTION_GUIDANCE:
        if (message.origin_sender_id in (None, message.sender_id, message.anchor_id, message.marker_id)
                or message.sender_id in (message.anchor_id, message.marker_id)
                or not message.target_member or message.boundary_active or message.boundary_ready
                or message.boundary_predecessor_id is not None or message.boundary_bearing_deg is None
                or message.recovery_hop is None or message.recovery_hop < 1):
            raise ValueError('invalid Junction guidance relay')
    elif message.message_type is RecoveryMessageType.BOUNDARY_ACTIVATED:
        if (message.origin_sender_id in (None, message.anchor_id, message.marker_id)
                or message.sender_id == message.anchor_id
                or not message.target_member or not message.boundary_active or message.boundary_ready
                or message.boundary_predecessor_id is not None or message.boundary_bearing_deg is not None
                or message.boundary_evidence_at != 0.0):
            raise ValueError('invalid Static Boundary activation report')
    elif message.origin_sender_id is not None:
        raise ValueError('unexpected Recovery message origin sender')
    if message.message_type is RecoveryMessageType.RECOVERY_STATE:
        # The sender reports its RMM receipt and optional finalized Filter scope.
        if message.filter_hop not in (None, 0, 1, 2, RECOVERY_STATE_OUTSIDE_FILTER):
            raise ValueError('invalid Recovery State Filter code')
        if (message.recruitment_phase is not RecoveryRecruitmentPhaseCode.INACTIVE
                or message.target_member or message.boundary_active
                or message.recovery_status is not RecoveryStatusCode.UNKNOWN):
            raise ValueError('Recovery State only carries local RMM receipt')
    if type(message.outside_normal) is not bool or type(message.boundary_ready) is not bool:
        raise ValueError('invalid Boundary evidence flag')
    if message.outside_normal and (
            message.message_type is not RecoveryMessageType.RECOVERY_STATE
            or message.filter_hop != RECOVERY_STATE_OUTSIDE_FILTER or message.rmm_received
            or message.sender_id in (message.anchor_id, message.marker_id)):
        raise ValueError('invalid Outside NORMAL evidence')
    if message.boundary_ready or message.boundary_bearing_deg is not None or message.boundary_predecessor_id is not None:
        if (message.message_type not in (RecoveryMessageType.BOUNDARY_STATE, RecoveryMessageType.JUNCTION_GUIDANCE)
                or not message.target_member or message.sender_id in (message.anchor_id, message.marker_id)):
            raise ValueError('invalid Boundary State sender')
    if message.boundary_ready and message.boundary_active:
        raise ValueError('active Boundary cannot request a role')
    if message.boundary_bearing_deg is not None:
        if ((not message.boundary_active and message.message_type is not RecoveryMessageType.JUNCTION_GUIDANCE)
                or not _finite_number(message.boundary_bearing_deg)
                or not -180.0 <= message.boundary_bearing_deg <= 180.0
                or not _finite_number(message.boundary_evidence_at)
                or not 0.0 <= message.boundary_evidence_at <= message.timestamp):
            raise ValueError('invalid Boundary bearing or evidence time')
    elif message.boundary_evidence_at != 0.0:
        raise ValueError('Boundary evidence requires a bearing')
    if message.boundary_predecessor_id is not None:
        _dmlst_uint(message.boundary_predecessor_id, 'Boundary predecessor ID')
        if (not message.boundary_active
                or message.boundary_predecessor_id in (message.sender_id, message.anchor_id, message.marker_id)):
            raise ValueError('invalid Boundary predecessor')


def build_recovery_broadcast(**fields):
    """Build and validate one fixed-size Recovery packet."""
    message = RecoveryBroadcastMessage(**fields)
    _validate_recovery_broadcast_message(message)
    return message


def serialize_recovery_broadcast(message):
    _validate_recovery_broadcast_message(message)
    return struct.pack(
        _RECOVERY_BROADCAST_FORMAT,
        message.sender_id, message.anchor_id, message.marker_id,
        message.exploration_session_id, message.recovery_session_id, message.filter_epoch,
        message.sequence, message.timestamp, _dmlst_branch_encode(message.branch_id),
        int(message.message_type),
        _recovery_optional_hop(message.filter_hop, 'filter hop'),
        _recovery_optional_hop(message.recruitment_hop, 'recruitment hop'),
        _recovery_optional_hop(message.recovery_hop, 'recovery hop'),
        int(message.rmm_received),
        _DMLST_NONE if message.origin_sender_id is None else message.origin_sender_id,
        int(message.recruitment_phase), int(message.target_member),
        int(message.boundary_active), int(message.recovery_status),
        float(message.junction_arrival_radius), message.formation_attempt_id,
        int(message.formation_phase), message.formation_stable_rounds,
        int(message.outside_normal), int(message.boundary_ready),
        360.0 if message.boundary_bearing_deg is None else message.boundary_bearing_deg,
        message.boundary_evidence_at,
        _DMLST_NONE if message.boundary_predecessor_id is None else message.boundary_predecessor_id,
    )


def deserialize_recovery_broadcast(payload):
    if len(payload) == struct.calcsize(_RECOVERY_LEGACY_FORMAT):
        payload += struct.pack(_RECOVERY_BOUNDARY_EXTENSION, 0, 0, 360.0, 0.0, _DMLST_NONE)
    if len(payload) != RECOVERY_BROADCAST_SIZE:
        raise ValueError('invalid Recovery broadcast payload size')
    (sender, anchor, marker, exploration_session, recovery_session, filter_epoch,
     sequence, timestamp, branch, message_type, filter_hop, recruitment_hop, recovery_hop,
     rmm_received, origin_sender, recruitment_phase, target_member, boundary_active,
     recovery_status, junction_arrival_radius, formation_attempt_id, formation_phase,
     formation_stable_rounds, outside_normal, boundary_ready, boundary_bearing,
     boundary_evidence_at, boundary_predecessor) = struct.unpack(_RECOVERY_BROADCAST_FORMAT, payload)
    if (message_type not in _RECOVERY_MESSAGE_TYPE_CODES or rmm_received not in (0, 1)
            or recruitment_phase not in _RECOVERY_RECRUITMENT_PHASE_CODES
            or target_member not in (0, 1) or boundary_active not in (0, 1)
            or recovery_status not in _RECOVERY_STATUS_CODES
            or formation_phase not in _RECOVERY_FORMATION_PHASE_CODES
            or outside_normal not in (0, 1) or boundary_ready not in (0, 1)):
        raise ValueError('invalid Recovery broadcast code')
    message = RecoveryBroadcastMessage(
        sender, anchor, marker, _dmlst_branch_decode(branch), exploration_session,
        recovery_session, filter_epoch, sequence, timestamp, RecoveryMessageType(message_type),
        _decode_recovery_optional_hop(filter_hop, 'filter hop'),
        _decode_recovery_optional_hop(recruitment_hop, 'recruitment hop'),
        _decode_recovery_optional_hop(recovery_hop, 'recovery hop'),
        bool(rmm_received),
        None if origin_sender == _DMLST_NONE else origin_sender,
        RecoveryRecruitmentPhaseCode(recruitment_phase), bool(target_member),
        bool(boundary_active), RecoveryStatusCode(recovery_status),
        junction_arrival_radius, formation_attempt_id,
        RecoveryFormationPhase(formation_phase), formation_stable_rounds,
        bool(outside_normal), bool(boundary_ready),
        None if boundary_bearing == 360.0 else boundary_bearing, boundary_evidence_at,
        None if boundary_predecessor == _DMLST_NONE else boundary_predecessor,
    )
    _validate_recovery_broadcast_message(message)
    return message


def is_recovery_broadcast_message_valid(
        message, current_time, timeout, *, anchor_id=None, marker_id=None, branch_id=None,
        filter_epoch=None,
        exploration_session_id=None, recovery_session_id=None, formation_attempt_id=None):
    """Check schema, session context, and bounded (non-future) packet age."""
    try:
        _validate_recovery_broadcast_message(message)
        _dmlst_timestamp(current_time)
        _dmlst_timestamp(timeout)
        if timeout < 0:
            return False
        expected = (
            (anchor_id, message.anchor_id),
            (marker_id, message.marker_id),
            (branch_id, message.branch_id),
            (filter_epoch, message.filter_epoch),
            (exploration_session_id, message.exploration_session_id),
            (recovery_session_id, message.recovery_session_id),
            (formation_attempt_id, message.formation_attempt_id),
        )
        if any(wanted is not None and wanted != actual for wanted, actual in expected):
            return False
        return 0 <= current_time - message.timestamp <= timeout
    except (ValueError, TypeError, OverflowError):
        return False


def is_new_recovery_broadcast_message(incoming_message, previous_message):
    """Recovery sequence monotonicity is scoped to sender and message type."""
    try:
        _validate_recovery_broadcast_message(incoming_message)
        if previous_message is None:
            return True
        _validate_recovery_broadcast_message(previous_message)
        if (incoming_message.sender_id, incoming_message.message_type,
                incoming_message.anchor_id, incoming_message.marker_id,
                incoming_message.branch_id, incoming_message.filter_epoch,
                incoming_message.exploration_session_id,
                incoming_message.recovery_session_id,
                incoming_message.formation_attempt_id,
                (incoming_message.origin_sender_id
                 if incoming_message.message_type in (RecoveryMessageType.RECOVERY_STATUS,
                     RecoveryMessageType.FILTER_CONTROL_RELAY, RecoveryMessageType.FILTER_STATUS_RELAY,
                     RecoveryMessageType.JUNCTION_GUIDANCE) else None)) != (
                previous_message.sender_id, previous_message.message_type,
                previous_message.anchor_id, previous_message.marker_id,
                previous_message.branch_id, previous_message.filter_epoch,
                previous_message.exploration_session_id,
                previous_message.recovery_session_id,
                previous_message.formation_attempt_id,
                (previous_message.origin_sender_id
                 if previous_message.message_type in (RecoveryMessageType.RECOVERY_STATUS,
                     RecoveryMessageType.FILTER_CONTROL_RELAY, RecoveryMessageType.FILTER_STATUS_RELAY,
                     RecoveryMessageType.JUNCTION_GUIDANCE) else None)):
            return False
        return incoming_message.sequence > previous_message.sequence
    except (ValueError, TypeError, OverflowError):
        return False


def relay_recovery_broadcast_round(
        robots, outgoing_messages, comm_range, current_time, timeout, *,
        line_of_sight, anchor_id=None, marker_id=None, branch_id=None, filter_epoch=None,
        exploration_session_id=None,
        recovery_session_id=None, received_messages_by_robot=None, positions_stable=False):
    """Deliver direct one-hop Recovery packets after sender, range, and LOS checks.

    This function never constructs a relay.  A caller may supply a
    ``RECRUITMENT_START_CONTROL`` created by a one-hop relay, which is
    identified by its immutable Anchor ``origin_sender_id``.  In contrast, a
    non-Anchor ``RECOVERY_MARKING``/``RECOVERY_START`` packet is rejected by
    validation; robots can instead publish their local RMM receipt through
    ``RECOVERY_STATE``.
    """
    if not callable(line_of_sight):
        raise TypeError('a simulator line_of_sight(sender, receiver) callback is required')
    if not _finite_number(comm_range) or comm_range < 0:
        raise ValueError('invalid communication range')
    transmitters = []
    for robot in robots:
        outgoing = outgoing_messages.get(robot.robot_id, ())
        if isinstance(outgoing, RecoveryBroadcastMessage):
            outgoing = (outgoing,)
        elif outgoing is None:
            outgoing = ()
        transmitters.extend((robot, message) for message in tuple(outgoing))
    grid = _index_transmitters(transmitters, comm_range, positions_stable)
    deliveries = {}
    for receiver in robots:
        received = []
        store = None if received_messages_by_robot is None else received_messages_by_robot.setdefault(receiver.robot_id, {})
        candidates = transmitters if grid is None else grid.candidates(receiver.position, comm_range)
        for sender, message in candidates:
            if sender.robot_id == receiver.robot_id or not isinstance(message, RecoveryBroadcastMessage):
                continue
            if (message.sender_id != sender.robot_id
                    or not is_recovery_broadcast_message_valid(
                        message, current_time, timeout, anchor_id=anchor_id,
                        marker_id=marker_id, branch_id=branch_id, filter_epoch=filter_epoch,
                        exploration_session_id=exploration_session_id,
                        recovery_session_id=recovery_session_id)):
                continue
            if not _recovery_radio_link(sender, receiver, comm_range, line_of_sight):
                continue
            key = (message.sender_id, message.message_type,
                   message.origin_sender_id
                   if message.message_type in (RecoveryMessageType.RECOVERY_STATUS,
                       RecoveryMessageType.FILTER_CONTROL_RELAY, RecoveryMessageType.FILTER_STATUS_RELAY,
                       RecoveryMessageType.JUNCTION_GUIDANCE) else None)
            if message.message_type in (RecoveryMessageType.FILTER_FORMATION,
                    RecoveryMessageType.FILTER_FORMATION_CONTROL,
                    RecoveryMessageType.FILTER_CONTROL_RELAY, RecoveryMessageType.FILTER_STATUS_RELAY):
                key += (message.formation_attempt_id,)
            previous = None if store is None else store.get(key)
            if store is not None and not is_new_recovery_broadcast_message(message, previous):
                continue
            if store is not None:
                store[key] = message
            received.append(message)
        deliveries[receiver.robot_id] = tuple(received)
    return deliveries


def _recovery_radio_link(sender, receiver, comm_range, line_of_sight):
    return not ((sender.position - receiver.position).length() > comm_range
                or not line_of_sight(sender, receiver))


@dataclass(frozen=True)
class GlobalRecoveryMessage:
    """Anchor-originated GRM; relays change only the immediate sender."""

    session_id: int
    anchor_id: int
    sender_id: int
    sequence: int
    timestamp: float
    request_participation: bool
    base_bearing_deg: float
    anchor_progress: float


def is_global_recovery_message_valid(message, now, timeout, *, session_id, anchor_id):
    if not isinstance(message, GlobalRecoveryMessage):
        return False
    try:
        for value in (message.session_id, message.anchor_id, message.sender_id, message.sequence):
            _dmlst_uint(value, 'Global Recovery message ID or sequence')
    except (TypeError, ValueError, OverflowError):
        return False
    return (message.session_id == session_id and message.anchor_id == anchor_id
            and message.request_participation is True
            and all(_finite_number(value) for value in (
                now, timeout, message.timestamp, message.base_bearing_deg, message.anchor_progress))
            and message.timestamp >= 0
            and -180 <= message.base_bearing_deg <= 180
            and 0 <= now - message.timestamp <= timeout)


def broadcast_global_recovery_round(anchor, swarm, message, *, session_id, comm_range,
                                    now, timeout, line_of_sight, relay_peers, received):
    """Deliver one sequence directly, then across the authorized Branch radio links."""
    if (not callable(line_of_sight) or not _finite_number(comm_range) or comm_range < 0
            or not is_global_recovery_message_valid(message, now, timeout, session_id=session_id,
                                                    anchor_id=anchor.robot_id)
            or message.sender_id != anchor.robot_id):
        raise ValueError('invalid Anchor GRM')
    deliveries = {}
    frontier = []

    def deliver(sender, receiver, packet):
        rid = receiver.robot_id
        earlier = received.get(rid)
        if ((earlier is not None and packet.sequence <= earlier.sequence)
                or not _recovery_radio_link(sender, receiver, comm_range, line_of_sight)):
            return
        received[rid] = deliveries[rid] = packet
        if rid in relay_peers:
            frontier.append(rid)

    for receiver in swarm:
        if receiver.robot_id != anchor.robot_id:
            deliver(anchor, receiver, message)
    if not frontier:
        return deliveries
    by_id = {robot.robot_id: robot for robot in swarm}
    grid = _index_transmitters([(robot, message) for robot in swarm], comm_range, True)
    # A receiver can join this queue only once for the Anchor sequence. Relays
    # can send only to their Branch peers, even after the Global handoff.
    for rid in frontier:
        relay = replace(message, sender_id=rid)
        sender = by_id[rid]
        peers = relay_peers[rid]
        receivers = (by_id[peer] for peer in sorted(peers & by_id.keys())) if grid is None else (
            peer for peer, _ in grid.candidates(sender.position, comm_range) if peer.robot_id in peers)
        for receiver in receivers:
            deliver(sender, receiver, relay)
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
    session_id, branch_id, root_id, anchor_id, *, line_of_sight=None,
):
    """참가자별 단일 메시지 또는 iterable snapshot을 범위 내 모든 이웃에게 전달한다.

    메시지당 크기는 고정이나 round의 메시지 개수는 고정되지 않는다. 수신·순번
    저장과 대상 판단은 Robot의 향후 FSM이 담당하며 여기서는 상태를 변경하지 않는다.
    """
    if isinstance(comm_range, bool) or not isinstance(comm_range, (int, float)) or not math.isfinite(comm_range) or comm_range < 0:
        raise ValueError('invalid communication range')
    if line_of_sight is not None and not callable(line_of_sight):
        raise TypeError('line_of_sight must be callable when supplied')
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
            if ((sender.position - receiver.position).length() <= comm_range
                    and (line_of_sight is None or line_of_sight(sender, receiver))):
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
    *, evidence_timeout=None, line_of_sight=None,
):
    """V2의 실제 외부 sender를 검사하고 범위 내 모든 참가자에게 broadcast한다."""
    if isinstance(comm_range, bool) or not isinstance(comm_range, (int, float)) or not math.isfinite(comm_range) or comm_range < 0:
        raise ValueError('invalid communication range')
    if line_of_sight is not None and not callable(line_of_sight):
        raise TypeError('line_of_sight must be callable when supplied')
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
            if ((sender.position - receiver.position).length() <= comm_range
                    and (line_of_sight is None or line_of_sight(sender, receiver))):
                received.append(message)
        deliveries[receiver.robot_id] = tuple(received)
    return deliveries
