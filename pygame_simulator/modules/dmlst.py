"""Marker 기준 정적 통신 그래프의 동기식 분산 Recovery Hop 초기화.

Main Loop에는 연결되지 않았다. Hop 유효성은 로컬 이웃 메시지의 결과이며
동적 링크 단절, 순환 참조, count-to-infinity, Root 경로 소실, 비동기 통신,
손실 또는 Root epoch와 경로 무효화 문제를 해결하거나 연결성을 증명하지 않는다.
"""

import math
from dataclasses import dataclass

from .communication import (
    DMLSTNeighborMessage,
    build_dmlst_neighbor_broadcast,
    build_dmlst_session_broadcast,
    is_dmlst_message_valid,
    is_new_dmlst_message,
    relay_dmlst_neighbor_broadcast_round,
)
from .robot_fsm import (
    BacktrackingPhase,
    TreeState,
    TreeTransitionInformation,
    check_tree_state_transition,
)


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


def compute_children_count(robot_id, own_hop, own_hop_valid, valid_neighbor_messages):
    """높은 Hop 이웃 중 자신을 선택했거나 Parent가 없는 이웃의 수를 반환한다.

    시간·세션·Branch·Root 필터는 호출자가 수행한다. 중복 sender가 들어오면
    유효한 최신 sequence를 쓰고 동순번은 첫 메시지를 유지한다. 이 수는 확정된
    Child나 연결 승인 수가 아니다. pending Parent와 parent_valid는 점수에 쓰지 않는다.
    """
    if (own_hop_valid is not True or isinstance(own_hop, bool)
            or not isinstance(own_hop, (int, float))):
        return 0
    try:
        if not math.isfinite(own_hop) or own_hop != int(own_hop) or not 0 <= own_hop <= _MAX_WIRE_HOP:
            return 0
    except OverflowError:
        return 0

    latest = {}
    for message in valid_neighbor_messages:
        if not isinstance(message, DMLSTNeighborMessage) or message.sender_id == robot_id:
            continue
        previous = latest.get(message.sender_id)
        if is_new_dmlst_message(message, previous):
            latest[message.sender_id] = message

    count = sum(
        1 for message in latest.values()
        if message.hop_valid
        and message.recovery_hop > own_hop
        and message.selected_parent_id in (None, robot_id)
    )
    if count > _MAX_SEQUENCE:
        raise OverflowError("DMLST children count outside uint32 range")
    return count


def update_robot_children_count(robot, neighbor_messages, current_time, timeout):
    """활성 Robot의 유효 이웃 snapshot으로 점수만 갱신한다."""
    if not robot.dmlst_active:
        return robot.dmlst_children_count
    _validate_session(robot.dmlst_session_id, robot.dmlst_branch_id, robot.dmlst_root_id)
    neighbors = get_valid_dmlst_neighbors(
        robot.robot_id, neighbor_messages, current_time, timeout,
        robot.dmlst_session_id, robot.dmlst_branch_id, robot.dmlst_root_id,
    )
    count = compute_children_count(
        robot.robot_id, robot.recovery_hop, robot.recovery_hop_valid, neighbors,
    )
    robot.dmlst_children_count = count
    return count


def run_dmlst_children_count_round(
    robots, comm_range, current_time, timeout, session_id, branch_id, root_id, anchor_id,
):
    """현재 라운드 snapshot만으로 각 점수를 계산하고 함께 반영한다.

    이전 수신 메시지는 읽거나 저장하지 않는다. sequence는 snapshot당 한 번
    증가한다. 점수는 Parent 선택이나 확정 Child 집합·TreeState를 바꾸지 않는다.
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
    results = {}
    for robot in participants:
        neighbors = get_valid_dmlst_neighbors(
            robot.robot_id, deliveries[robot.robot_id], current_time, timeout,
            session_id, branch_id, root_id,
        )
        results[robot.robot_id] = compute_children_count(
            robot.robot_id, robot.recovery_hop, robot.recovery_hop_valid, neighbors,
        )
    changed = 0
    for robot in participants:
        count = results[robot.robot_id]
        changed += robot.dmlst_children_count != count
        robot.dmlst_children_count = count
    return {
        "participants": len(participants),
        "valid_hops": sum(robot.recovery_hop_valid for robot in participants),
        "changed": changed,
    }


def _valid_parent_hop(hop, valid):
    if valid is not True or isinstance(hop, bool) or not isinstance(hop, (int, float)):
        return False
    try:
        return math.isfinite(hop) and hop == int(hop) and 0 <= hop <= _MAX_WIRE_HOP
    except OverflowError:
        return False


def _validate_tie_probability(probability):
    if (isinstance(probability, bool) or not isinstance(probability, (int, float))
            or not math.isfinite(probability) or not 0 <= probability <= 1):
        raise ValueError("tie-break probability must be finite and between 0 and 1")


def get_dmlst_parent_candidates(robot_id, root_id, own_hop, own_hop_valid, valid_neighbor_messages):
    """현재 세션·시간 필터를 통과한 이웃 중 자신보다 낮은 Hop 후보를 반환한다.

    sender별 최신 유효 sequence를 사용하며 같은 sequence면 첫 메시지를 유지한다.
    결과는 sender ID 순이다. Parent 승인 여부나 정지 여부는 초기 후보 조건이 아니다.
    """
    if robot_id == root_id or not _valid_parent_hop(own_hop, own_hop_valid):
        return ()
    latest = {}
    for message in valid_neighbor_messages:
        if not isinstance(message, DMLSTNeighborMessage) or message.sender_id == robot_id:
            continue
        if is_new_dmlst_message(message, latest.get(message.sender_id)):
            latest[message.sender_id] = message
    return tuple(
        message for _, message in sorted(latest.items())
        if _valid_parent_hop(message.recovery_hop, message.hop_valid)
        and message.recovery_hop < own_hop
        and type(message.children_count) is int
        and 0 <= message.children_count <= _MAX_SEQUENCE
    )


def _choose_dmlst_candidate(candidates, probability, rng):
    """선택 ID와 실제 동률 보류 여부를 반환한다."""
    if not candidates:
        return None, False
    maximum = max(message.children_count for message in candidates)
    best = [message.sender_id for message in candidates if message.children_count == maximum]
    if len(best) == 1:
        return best[0], False
    if rng is None or not callable(getattr(rng, "random", None)):
        raise ValueError("an injected RNG is required for a tie")
    if rng.random() < probability:
        return min(best), False
    return None, True


def select_dmlst_parent(
    robot_id, root_id, own_hop, own_hop_valid, valid_neighbor_messages,
    tie_break_probability, rng,
):
    """최대 ChildrenCount 후보를 선택한다. 확률은 호출자가 config에서 전달한다."""
    _validate_tie_probability(tie_break_probability)
    candidates = get_dmlst_parent_candidates(
        robot_id, root_id, own_hop, own_hop_valid, valid_neighbor_messages,
    )
    return _choose_dmlst_candidate(candidates, tie_break_probability, rng)[0]


def _initial_parent_decision(robot, neighbors, tie_break_probability, rng):
    if robot.robot_id == robot.dmlst_root_id:
        if robot.role != "MARKER" or robot.dmlst_parent_id is not None:
            raise ValueError("DMLST root must be a MARKER without a parent")
        return None, False
    candidates = get_dmlst_parent_candidates(
        robot.robot_id, robot.dmlst_root_id, robot.recovery_hop,
        robot.recovery_hop_valid, neighbors,
    )
    if robot.dmlst_parent_id is not None:
        if not any(message.sender_id == robot.dmlst_parent_id for message in candidates):
            raise ValueError("existing DMLST parent is no longer a valid candidate")
        return robot.dmlst_parent_id, False
    return _choose_dmlst_candidate(candidates, tie_break_probability, rng)


def update_robot_dmlst_parent(robot, neighbor_messages, current_time, timeout, tie_break_probability, rng):
    """초기 논리 Parent만 갱신한다. Parent 연결 승인이나 Handover는 수행하지 않는다."""
    if not robot.dmlst_active:
        return robot.dmlst_parent_id
    _validate_tie_probability(tie_break_probability)
    _validate_session(robot.dmlst_session_id, robot.dmlst_branch_id, robot.dmlst_root_id)
    neighbors = get_valid_dmlst_neighbors(
        robot.robot_id, neighbor_messages, current_time, timeout,
        robot.dmlst_session_id, robot.dmlst_branch_id, robot.dmlst_root_id,
    )
    selected, _ = _initial_parent_decision(robot, neighbors, tie_break_probability, rng)
    robot.dmlst_parent_id = selected
    return selected


def run_dmlst_parent_selection_round(
    robots, comm_range, current_time, timeout, session_id, branch_id, root_id, anchor_id,
    tie_break_probability, rng,
):
    """BFS 수렴 후 snapshot 기반 초기 Parent를 선택하고 진단 통계를 반환한다.

    RNG는 호출자가 소유하며 Robot ID 오름차순으로 동률에서만 소비한다. 같은
    snapshot과 RNG 상태에서 Robot 목록 순서가 달라도 난수 할당 순서가 같다.
    동적 링크 유실 시 기존 Parent를 바꾸지 않고 오류를 보고한다.
    """
    _validate_tie_probability(tie_break_probability)
    _validate_session(session_id, branch_id, root_id)
    robots = tuple(robots)
    ids = [robot.robot_id for robot in robots]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate robot ID")
    participants = sorted(
        (robot for robot in robots if _is_participant(robot, session_id, branch_id, root_id, anchor_id)),
        key=lambda robot: robot.robot_id,
    )
    if sum(robot.robot_id == root_id for robot in participants) != 1:
        raise ValueError("active root MARKER is required")
    outgoing = {robot.robot_id: build_robot_dmlst_snapshot(robot, current_time) for robot in participants}
    deliveries = relay_dmlst_neighbor_broadcast_round(
        participants, outgoing, comm_range, current_time, timeout,
        session_id, branch_id, root_id, anchor_id,
    )
    results = {}
    deferred = 0
    for robot in participants:
        neighbors = get_valid_dmlst_neighbors(
            robot.robot_id, deliveries[robot.robot_id], current_time, timeout,
            session_id, branch_id, root_id,
        )
        selected, tie_deferred = _initial_parent_decision(robot, neighbors, tie_break_probability, rng)
        results[robot.robot_id] = selected
        deferred += tie_deferred
    changed = 0
    for robot in participants:
        selected = results[robot.robot_id]
        changed += robot.dmlst_parent_id != selected
        robot.dmlst_parent_id = selected
    nonroot = [robot for robot in participants if robot.robot_id != root_id]
    return {
        "participants": len(participants),
        "selected_parents": sum(robot.dmlst_parent_id is not None for robot in nonroot),
        "undecided": sum(robot.dmlst_parent_id is None for robot in nonroot),
        "changed": changed,
        "deferred_by_tie": deferred,
    }


def run_dmlst_initial_tree_round(
    robots, comm_range, current_time, timeout, session_id, branch_id, root_id, anchor_id,
    tie_break_probability, rng,
):
    """BFS 수렴 후 Count와 Parent를 별도 두 broadcast round로 한 번씩 갱신한다.

    무한 반복이나 전체 수렴 판정은 수행하지 않는다. 각 round가 snapshot마다
    sequence를 증가시킨다. config의 확률값과 RNG는 호출자가 제공한다.
    """
    robots = tuple(robots)
    _validate_tie_probability(tie_break_probability)
    counts = run_dmlst_children_count_round(
        robots, comm_range, current_time, timeout, session_id, branch_id, root_id, anchor_id,
    )
    parents = run_dmlst_parent_selection_round(
        robots, comm_range, current_time, timeout, session_id, branch_id, root_id, anchor_id,
        tie_break_probability, rng,
    )
    return {"children": counts, "parents": parents}


@dataclass(frozen=True)
class InitialTreeRelationships:
    """현재 수신 정보에 대한 로컬 관계 결과. Root의 Parent 검사는 None이다."""

    robot_id: int
    is_root: bool
    recovery_hop_valid: bool
    selected_parent_id: int | None
    selected_parent_locally_valid: bool | None
    selected_child_ids: frozenset[int]
    selected_child_count: int


def get_selected_child_ids(robot_id, own_hop, own_hop_valid, valid_neighbor_messages):
    """시간·세션 필터를 통과한 이웃 중 자신을 선택한 높은 Hop의 ID를 반환한다.

    중복 sender는 유효한 최신 sequence, 동순번 충돌은 첫 메시지를 사용한다.
    선택 관계는 연결 승인이 아니며 pending Parent와 미결정 Parent는 제외한다.
    """
    if not _valid_parent_hop(own_hop, own_hop_valid):
        return set()
    latest = {}
    for message in valid_neighbor_messages:
        if not isinstance(message, DMLSTNeighborMessage) or message.sender_id == robot_id:
            continue
        if is_new_dmlst_message(message, latest.get(message.sender_id)):
            latest[message.sender_id] = message
    return {
        message.sender_id for message in latest.values()
        if _valid_parent_hop(message.recovery_hop, message.hop_valid)
        and message.recovery_hop > own_hop
        and message.selected_parent_id == robot_id
    }


def is_selected_parent_locally_valid(
    robot_id, root_id, own_hop, own_hop_valid, selected_parent_id, valid_neighbor_messages,
):
    """현재 이웃 메시지에서 Parent 후보를 확인한다. 승인이나 Root 경로 증명은 아니다.

    Root에 Parent가 없으면 검사 비적용인 None, Root에 Parent가 있으면 False다.
    시간·세션·Branch·Root 메시지 필터는 호출자가 수행한다.
    """
    if robot_id == root_id:
        return None if selected_parent_id is None else False
    if selected_parent_id is None or selected_parent_id == robot_id:
        return False
    candidates = get_dmlst_parent_candidates(
        robot_id, root_id, own_hop, own_hop_valid, valid_neighbor_messages,
    )
    return any(message.sender_id == selected_parent_id for message in candidates)


def get_robot_initial_tree_relationships(robot, neighbor_messages, current_time, timeout):
    """활성 Robot의 로컬 관계를 읽기 전용으로 반환한다. 비활성 Robot은 거부한다."""
    if not robot.dmlst_active:
        raise ValueError("inactive DMLST robot")
    _validate_session(robot.dmlst_session_id, robot.dmlst_branch_id, robot.dmlst_root_id)
    is_root = robot.robot_id == robot.dmlst_root_id
    if is_root and robot.role != "MARKER":
        raise ValueError("DMLST root must be a MARKER")
    neighbors = get_valid_dmlst_neighbors(
        robot.robot_id, neighbor_messages, current_time, timeout,
        robot.dmlst_session_id, robot.dmlst_branch_id, robot.dmlst_root_id,
    )
    hop_valid = _valid_parent_hop(robot.recovery_hop, robot.recovery_hop_valid)
    children = frozenset(get_selected_child_ids(
        robot.robot_id, robot.recovery_hop, hop_valid, neighbors,
    ))
    return InitialTreeRelationships(
        robot_id=robot.robot_id,
        is_root=is_root,
        recovery_hop_valid=hop_valid,
        selected_parent_id=robot.dmlst_parent_id,
        selected_parent_locally_valid=is_selected_parent_locally_valid(
            robot.robot_id, robot.dmlst_root_id, robot.recovery_hop, hop_valid,
            robot.dmlst_parent_id, neighbors,
        ),
        selected_child_ids=children,
        selected_child_count=len(children),
    )


def run_dmlst_initial_relationship_round(
    robots, comm_range, current_time, timeout, session_id, branch_id, root_id, anchor_id,
):
    """현재 broadcast snapshot만으로 ID별 로컬 관계를 반환한다.

    각 snapshot의 sequence만 증가한다. 기존 수신 저장소나 Child 집합은 갱신하지
    않는다. 로컬 Parent 검사는 전체 Root 도달성이나 물리적 연결 안전을 보장하지 않는다.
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
    if sum(robot.robot_id == root_id for robot in participants) != 1:
        raise ValueError("active root MARKER is required")
    outgoing = {robot.robot_id: build_robot_dmlst_snapshot(robot, current_time) for robot in participants}
    deliveries = relay_dmlst_neighbor_broadcast_round(
        participants, outgoing, comm_range, current_time, timeout,
        session_id, branch_id, root_id, anchor_id,
    )
    return {
        robot.robot_id: get_robot_initial_tree_relationships(
            robot, deliveries[robot.robot_id], current_time, timeout,
        )
        for robot in participants
    }


def build_tree_transition_information(
    robot, relationships, *, parent_confirmation_verified=False,
    child_relationships_verified=False, unresolved_child_dependency=True,
):
    """동일한 현재 round의 로컬 관계와 명시적 승인 정보를 FSM 입력으로 변환한다.

    관계 객체에 세션·시각이 없으므로 오래된 결과의 재사용을 완전히 검출할 수 없다.
    의존 이력이 없다는 확인이 없으면 기본적으로 미해제 의존성이 있다고 취급한다.
    """
    if not isinstance(relationships, InitialTreeRelationships):
        raise TypeError("relationships must be InitialTreeRelationships")
    for name, value in (
        ("parent_confirmation_verified", parent_confirmation_verified),
        ("child_relationships_verified", child_relationships_verified),
        ("unresolved_child_dependency", unresolved_child_dependency),
        ("dmlst_active", robot.dmlst_active),
        ("dmlst_parent_valid", robot.dmlst_parent_valid),
    ):
        if type(value) is not bool:
            raise TypeError(f"{name} must be bool")
    if not robot.dmlst_active:
        raise ValueError("inactive DMLST robot")
    _validate_session(robot.dmlst_session_id, robot.dmlst_branch_id, robot.dmlst_root_id)
    is_root = robot.robot_id == robot.dmlst_root_id
    if type(relationships.is_root) is not bool or relationships.is_root != is_root:
        raise ValueError("relationship root does not match robot")
    if relationships.robot_id != robot.robot_id:
        raise ValueError("relationship robot ID mismatch")
    if relationships.selected_parent_id != robot.dmlst_parent_id:
        raise ValueError("relationship selected parent mismatch")
    if type(relationships.recovery_hop_valid) is not bool or relationships.recovery_hop_valid != _valid_parent_hop(robot.recovery_hop, robot.recovery_hop_valid):
        raise ValueError("relationship recovery hop validity mismatch")
    if (not isinstance(relationships.selected_child_ids, frozenset)
            or type(relationships.selected_child_count) is not int
            or relationships.selected_child_count != len(relationships.selected_child_ids)
            or any(type(child) is not int or not 0 <= child < _MAX_SEQUENCE or child == robot.robot_id
                   for child in relationships.selected_child_ids)):
        raise ValueError("invalid selected child IDs or count")
    parent_local = relationships.selected_parent_locally_valid
    if is_root:
        if robot.role != "MARKER" or robot.dmlst_parent_id is not None or robot.dmlst_parent_valid or parent_local is not None:
            raise ValueError("invalid root role or parent state")
    elif type(parent_local) is not bool or (parent_local and (robot.dmlst_parent_id is None or robot.dmlst_parent_id == robot.robot_id)):
        raise ValueError("invalid local parent relationship")
    return TreeTransitionInformation(
        dmlst_active=robot.dmlst_active,
        is_root=is_root,
        recovery_hop_valid=relationships.recovery_hop_valid,
        selected_parent_locally_valid=parent_local is True,
        parent_connection_confirmed=(robot.dmlst_parent_valid is True
                                     and parent_confirmation_verified is True
                                     and parent_local is True),
        child_relationships_verified=child_relationships_verified,
        selected_child_count=relationships.selected_child_count,
        confirmed_child_count=len(robot.dmlst_confirmed_child_ids),
        pending_child_count=len(robot.dmlst_pending_child_ids),
        unresolved_child_dependency=unresolved_child_dependency,
    )


def compute_robot_next_tree_state(
    robot, relationships, *, parent_confirmation_verified=False,
    child_relationships_verified=False, unresolved_child_dependency=True,
):
    """Robot을 변경하지 않고 FSM 결과를 반환한다. 검증 오류는 호출자에게 전파한다."""
    information = build_tree_transition_information(
        robot, relationships, parent_confirmation_verified=parent_confirmation_verified,
        child_relationships_verified=child_relationships_verified,
        unresolved_child_dependency=unresolved_child_dependency,
    )
    return check_tree_state_transition(robot.tree_state, information)


def update_robot_tree_state(
    robot, relationships, *, parent_confirmation_verified=False,
    child_relationships_verified=False, unresolved_child_dependency=True,
):
    """계산 성공 시 TreeState만 저장한다. 예외 발생 시 기존 상태를 유지한다."""
    next_state = compute_robot_next_tree_state(
        robot, relationships, parent_confirmation_verified=parent_confirmation_verified,
        child_relationships_verified=child_relationships_verified,
        unresolved_child_dependency=unresolved_child_dependency,
    )
    robot.tree_state = next_state
    return next_state


def run_dmlst_tree_state_round(
    robots, comm_range, current_time, timeout, session_id, branch_id, root_id, anchor_id,
    *, verification_by_robot=None,
):
    """로봇별 명시적 확인 정보와 현재 broadcast로 상태를 계산 후 일괄 반영한다.

    verification_by_robot는 ID별 keyword dict다. 누락된 값은 보수적 기본값을
    사용한다. 실제 통합 시 각 Robot의 로컬 확인 정보가 필요하며 승인 프로토콜은
    구현되지 않았다. 계산이 실패하면 TreeState는 바꾸지 않지만 snapshot 생성에
    따른 sequence는 이미 증가했을 수 있다. 물리적 정지나 이동은 수행하지 않는다.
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
    if sum(robot.robot_id == root_id for robot in participants) != 1:
        raise ValueError("active root MARKER is required")
    if verification_by_robot is None:
        verification_by_robot = {}
    if not isinstance(verification_by_robot, dict):
        raise TypeError("verification_by_robot must be a dict")
    relationships = run_dmlst_initial_relationship_round(
        participants, comm_range, current_time, timeout, session_id, branch_id, root_id, anchor_id,
    )
    results = {}
    for robot in participants:
        options = verification_by_robot.get(robot.robot_id, {})
        if not isinstance(options, dict):
            raise TypeError("robot verification must be a dict")
        results[robot.robot_id] = compute_robot_next_tree_state(
            robot, relationships[robot.robot_id], **options,
        )
    changed = 0
    for robot in participants:
        next_state = results[robot.robot_id]
        changed += robot.tree_state != next_state
        robot.tree_state = next_state
    return {
        "participants": len(participants),
        "root_count": sum(state == TreeState.ROOT for state in results.values()),
        "undecided_count": sum(state == TreeState.UNDECIDED for state in results.values()),
        "internal_count": sum(state == TreeState.INTERNAL for state in results.values()),
        "leaf_count": sum(state == TreeState.LEAF for state in results.values()),
        "changed": changed,
    }
