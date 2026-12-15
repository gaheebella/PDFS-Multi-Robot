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
import math
import struct

from .robot_fsm import (
    RobotMode,
    BacktrackingPhase,
    RecruitmentInformation,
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
