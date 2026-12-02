from dataclasses import dataclass

from .robot_fsm import (
    RobotMode,
    BacktrackingPhase,
    RecruitmentInformation,
)


# =========================================================
# Individual Robot Information
# =========================================================

@dataclass(frozen=True)
class RobotHopInformation:

    robot_id: int

    hop: float

    visible_from_anchor: bool

    is_behind_anchor: bool


# =========================================================
# Anchor Broadcast Message
# =========================================================

@dataclass(frozen=True)
class AnchorBroadcastMessage:

    session_id: int

    sequence: int

    timestamp: float

    mode: RobotMode

    phase: BacktrackingPhase

    max_hop: int

    robot_information: tuple[RobotHopInformation, ...]



# =========================================================
# Message Validation
# =========================================================

def is_message_valid(
    message,
    current_time,
    timeout,
):

    if message is None:

        return False

    # 메시지가 생성된 이후 경과 시간
    elapsed_time = (
        current_time - message.timestamp
    )

    return (
        0.0 <= elapsed_time <= timeout
    )

# =========================================================
# Individual Recruitment Information
# =========================================================

def get_own_recruitment_info(
    robot_id,
    message,
    current_time,
    timeout,
):

    # 1. 메시지 유효성 검사
    if not is_message_valid(
        message,
        current_time,
        timeout,
    ):

        return RecruitmentInformation()

    # 2. 자신의 ID에 해당하는 정보 추출
    for info in message.robot_information:

        if info.robot_id != robot_id:

            continue

        return RecruitmentInformation(
            hop=info.hop,
            visible_from_anchor=(
                info.visible_from_anchor
            ),
            is_behind_anchor=(
                info.is_behind_anchor
            ),
            is_valid=True,
        )

    # 3. 자신의 정보가 없는 경우
    return RecruitmentInformation()


# =========================================================
# Message Validation
# =========================================================

def is_message_valid(
    message,
    current_time,
    timeout,
):

    if message is None:

        return False

    # 메시지가 생성된 이후 경과 시간
    elapsed_time = (
        current_time - message.timestamp
    )

    return (
        0.0 <= elapsed_time <= timeout
    )


# =========================================================
# Message Sequence
# =========================================================

def is_new_message(
        
    incoming_message,
    previous_message,
):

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
# Anchor Broadcast Generation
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

    robot_information = []

    # Anchor가 관측한 로봇 정보
    for neighbor in observation.neighbors:

        robot_id = neighbor.robot_id

        # 현재 Anchor 기준 Hop
        hop = hops.get(
            robot_id,
            float("inf"),
        )

        # Anchor 후방 여부 판단
        is_behind_anchor = (
            neighbor.relative_position.x < 0
        )

        robot_information.append(
            RobotHopInformation(
                robot_id=robot_id,
                hop=hop,
                visible_from_anchor=True,
                is_behind_anchor=is_behind_anchor,
            )
        )

    # 모든 로봇에 전달할 동일한 메시지 생성
    return AnchorBroadcastMessage(
        session_id=session_id,
        sequence=sequence,
        timestamp=current_time,
        mode=mode,
        phase=phase,
        max_hop=max_hop,
        robot_information=tuple(
            robot_information
        ),
    )


# =========================================================
# Multi-hop Broadcast Relay
# =========================================================

def relay_broadcast_round(
    anchor,
    robots,
    anchor_message,
    comm_range,
    current_time,
    timeout,
):

    # 1. Anchor를 제외한 통신 참여 로봇
    participants = [
        robot for robot in robots
        if robot.robot_id != anchor.robot_id
    ]

    # 2. 이번 Round 시작 시점의 메시지 상태 저장
    transmitters = []

    # Anchor Broadcast
    if is_message_valid(
        anchor_message,
        current_time,
        timeout,
    ):

        transmitters.append(
            (anchor, anchor_message)
        )

    # 기존 메시지를 받은 로봇도 Relay 가능
    for robot in participants:

        message = robot.latest_anchor_message

        if is_message_valid(
            message,
            current_time,
            timeout,
        ):

            transmitters.append(
                (robot, message)
            )

    # 3. 수신에 성공한 로봇 ID
    received_ids = set()

    # 4. 각 로봇의 메시지 수신 처리
    for receiver in participants:

        newest_message = None

        for sender, message in transmitters:

            # 자기 자신 제외
            if sender.robot_id == receiver.robot_id:
                continue

            # 통신 거리 계산
            distance = (
                sender.position - receiver.position
            ).length()

            # 통신 범위 밖이면 전달 불가
            if distance > comm_range:
                continue

            # 수신 가능한 메시지 중 최신 메시지 선택
            if is_new_message(
                message,
                newest_message,
            ):

                newest_message = message

        # 5. 수신 가능한 메시지가 없으면 제외
        if newest_message is None:
            continue

        # 6. 각 로봇이 자신의 메시지 수신 함수 실행
        accepted = receiver.receive_anchor_broadcast(
            newest_message,
            current_time,
            timeout,
        )

        if accepted:

            received_ids.add(receiver.robot_id)

    return received_ids



# =========================================================
# Broadcast Hop Information
# =========================================================

def get_neighbor_hop_information(
    message,
    current_time,
    timeout,
):

    # 메시지 유효성 검사
    if not is_message_valid(
        message,
        current_time,
        timeout,
    ):
        return {}

    # ID별 Hop 정보 생성
    return {
        info.robot_id: info.hop
        for info in message.robot_information
        if info.visible_from_anchor
        and 1 <= info.hop < float("inf")
    }