"""Marker 기준 정적 통신 그래프의 동기식 분산 Recovery Hop 초기화.

Main Loop에는 연결되지 않았다. Hop 유효성은 로컬 이웃 메시지의 결과이며
동적 링크 단절, 순환 참조, count-to-infinity, Root 경로 소실, 비동기 통신,
손실 또는 Root epoch와 경로 무효화 문제를 해결하거나 연결성을 증명하지 않는다.
"""

import math

from .communication import (
    DMLSTNeighborMessage,
    build_dmlst_neighbor_broadcast,
    build_dmlst_session_broadcast,
    is_dmlst_message_valid,
    is_new_dmlst_message,
    relay_dmlst_neighbor_broadcast_round,
)
from .robot_fsm import BacktrackingPhase, TreeState


# 0xffffffff는 wire의 미확정 Hop sentinel이며 마지막 유효 Hop은 그 직전이다.
_MAX_WIRE_HOP = 0xfffffffe
_MAX_SEQUENCE = 0xffffffff


def _validate_session(session_id, branch_id, root_id):
    # 기존 빌더의 ID와 Branch wire 제약을 재사용한다. 메시지를 송신하지 않는다.
    build_dmlst_session_broadcast(
        session_id=session_id, sequence=0, timestamp=0.0, branch_id=branch_id,
        root_id=root_id, phase=BacktrackingPhase.DMLST_INITIALIZATION,
    )


def _is_participant(robot, session_id, branch_id, root_id, anchor_id):
    if robot.robot_id == anchor_id or not getattr(robot, "dmlst_active", False):
        return False
    if (robot.dmlst_session_id, robot.dmlst_branch_id, robot.dmlst_root_id) != (
        session_id, branch_id, root_id,
    ):
        return False
    if robot.robot_id == root_id:
        return robot.role == "MARKER"
    return robot.role in ("NORMAL", "SHEPHERD") and not getattr(robot, "role_frozen", False)


def get_valid_dmlst_neighbors(
    robot_id, neighbor_messages, current_time, timeout, session_id, branch_id, root_id,
):
    """현재 세션의 유효한 메시지를 sender별 최신 sequence로 반환한다.

    결과는 sender ID 순 tuple이다. 미확정 Hop도 유효한 통신 메시지일 수 있다.
    같은 sequence의 충돌 메시지는 첫 메시지를 유지하며 입력은 변경하지 않는다.
    """
    if neighbor_messages is None:
        return ()
    messages = neighbor_messages.values() if isinstance(neighbor_messages, dict) else neighbor_messages
    latest = {}
    for message in messages:
        if not isinstance(message, DMLSTNeighborMessage) or message.sender_id == robot_id:
            continue
        if not is_dmlst_message_valid(message, current_time, timeout, session_id, branch_id, root_id):
            continue
        previous = latest.get(message.sender_id)
        if is_new_dmlst_message(message, previous):
            latest[message.sender_id] = message
    return tuple(latest[sender] for sender in sorted(latest))


def compute_recovery_hop(robot_id, root_id, valid_neighbor_messages):
    """Root는 0, 다른 로봇은 유효 이웃 Hop의 최솟값 + 1을 반환한다.

    호출자가 Root의 Marker 역할과 세션을 확인해야 한다. Parent는 선택하지 않는다.
    메시지의 시간 및 세션 검사는 호출자의 책임이다.
    """
    if robot_id == root_id:
        return 0, True
    candidates = []
    for message in valid_neighbor_messages:
        if not isinstance(message, DMLSTNeighborMessage) or message.sender_id == robot_id:
            continue
        hop = message.recovery_hop
        if message.hop_valid is not True or isinstance(hop, bool) or not isinstance(hop, (int, float)):
            continue
        try:
            if not math.isfinite(hop) or hop != int(hop) or not 0 <= hop < _MAX_WIRE_HOP:
                continue
        except OverflowError:
            continue
        if hop == 0 and message.sender_id != root_id:
            continue
        if message.sender_id == root_id and hop != 0:
            continue
        candidates.append(int(hop))
    return (min(candidates) + 1, True) if candidates else (float("inf"), False)


def update_robot_recovery_hop(robot, neighbor_messages, current_time, timeout):
    """활성 Robot의 현재 수신 메시지로 Hop만 갱신한다. 비활성은 변경하지 않는다."""
    if not robot.dmlst_active:
        return robot.recovery_hop, robot.recovery_hop_valid
    _validate_session(robot.dmlst_session_id, robot.dmlst_branch_id, robot.dmlst_root_id)
    if robot.robot_id == robot.dmlst_root_id and robot.role != "MARKER":
        raise ValueError("DMLST root must be a MARKER")
    neighbors = get_valid_dmlst_neighbors(
        robot.robot_id, neighbor_messages, current_time, timeout,
        robot.dmlst_session_id, robot.dmlst_branch_id, robot.dmlst_root_id,
    )
    hop, valid = compute_recovery_hop(robot.robot_id, robot.dmlst_root_id, neighbors)
    robot.recovery_hop, robot.recovery_hop_valid = hop, valid
    return hop, valid


def build_robot_dmlst_snapshot(robot, current_time):
    """자신의 상태로 하나의 broadcast를 만든 후 다음 sequence를 준비한다.

    성공한 snapshot당 한 번 증가하며 여러 수신자에게 재사용된다. uint32의
    마지막 sequence를 보낸 후 다음 호출은 overflow를 명시적으로 거부한다.
    """
    if not robot.dmlst_active:
        raise ValueError("inactive DMLST robot")
    if type(robot.dmlst_sequence) is not int or not 0 <= robot.dmlst_sequence <= _MAX_SEQUENCE:
        raise ValueError("DMLST sequence outside uint32 range")
    message = build_dmlst_neighbor_broadcast(
        sender_id=robot.robot_id, session_id=robot.dmlst_session_id,
        sequence=robot.dmlst_sequence, timestamp=current_time,
        branch_id=robot.dmlst_branch_id, root_id=robot.dmlst_root_id,
        recovery_hop=robot.recovery_hop, hop_valid=robot.recovery_hop_valid,
        children_count=robot.dmlst_children_count, selected_parent_id=robot.dmlst_parent_id,
        pending_parent_id=robot.dmlst_pending_parent_id, parent_valid=robot.dmlst_parent_valid,
        stationary=robot.dmlst_stationary, tree_state=robot.tree_state,
        recovery_complete=robot.dmlst_recovery_complete,
    )
    robot.dmlst_sequence += 1
    return message


def run_dmlst_hop_round(
    robots, comm_range, current_time, timeout, session_id, branch_id, root_id, anchor_id,
):
    """현재 라운드 snapshot만 전달·계산·반영하고 진단용 개수를 반환한다.

    dmlst_neighbor_messages는 읽거나 저장하지 않는다. 실제 거리 검사는 기존
    simulator relay가 수행하며 Hop 계산에는 수신된 이웃 메시지만 사용한다.
    고정 그래프와 Root만 유효한 초기 Hop이 전제다. 이 함수는 정지를 강제하지 않는다.
    """
    _validate_session(session_id, branch_id, root_id)
    robots = tuple(robots)
    ids = [robot.robot_id for robot in robots]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate robot ID")
    participants = tuple(
        robot for robot in robots
        if _is_participant(robot, session_id, branch_id, root_id, anchor_id)
    )
    roots = [robot for robot in participants if robot.robot_id == root_id]
    if len(roots) != 1:
        raise ValueError("active root MARKER is required")

    outgoing = {robot.robot_id: build_robot_dmlst_snapshot(robot, current_time) for robot in participants}
    deliveries = relay_dmlst_neighbor_broadcast_round(
        participants, outgoing, comm_range, current_time, timeout,
        session_id, branch_id, root_id, anchor_id,
    )
    # 모든 계산을 완료한 다음 반영하여 목록 순서가 Hop에 영향을 주지 않는다.
    results = {}
    for robot in participants:
        neighbors = get_valid_dmlst_neighbors(
            robot.robot_id, deliveries[robot.robot_id], current_time, timeout,
            session_id, branch_id, root_id,
        )
        results[robot.robot_id] = compute_recovery_hop(robot.robot_id, root_id, neighbors)
    changed = 0
    for robot in participants:
        hop, valid = results[robot.robot_id]
        changed += (robot.recovery_hop, robot.recovery_hop_valid) != (hop, valid)
        robot.recovery_hop, robot.recovery_hop_valid = hop, valid
    return {
        "participants": len(participants),
        "valid_hops": sum(valid for hop, valid in results.values()),
        "changed": changed,
    }
