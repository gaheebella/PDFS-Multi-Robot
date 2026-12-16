"""정적 초기 Tree의 로컬 Parent 연결 승인. Main Loop에는 연결되지 않았다.

정지 확인은 신뢰 가능한 물리 계층이 제공해야 한다. 현재 테스트에서는 명시적
fixture를 사용한다. 동적 Root 경로, 패킷 손실 복구, Handover 및 이동 안전은
보장하지 않는다. 새 응답은 다음 동기 round에만 송신된다.
"""

from dataclasses import replace

from .communication import (
    DMLSTHandoverType as H,
    DMLST_HANDOVER_BROADCAST_SIZE,
    DMLST_NEIGHBOR_BROADCAST_SIZE,
    build_dmlst_handover_broadcast,
    get_dmlst_handover_transaction_key,
    is_dmlst_handover_message_valid,
    relay_dmlst_handover_broadcast_round,
    relay_dmlst_neighbor_broadcast_round,
)
from .dmlst import (
    _is_participant,
    _valid_parent_hop,
    _validate_session,
    build_robot_dmlst_snapshot,
    get_valid_dmlst_neighbors,
)
from .robot_fsm import TreeState


def _records():
    # 이미 Robot 인스턴스를 만든 환경에서만 지연 import하여 모듈 import 부작용을 피한다.
    from .single_junction_sph_dfs_environment import (
        DMLSTOutgoingHandoverPhase, DMLSTIncomingHandoverPhase,
        DMLSTOutgoingTransaction, DMLSTIncomingTransaction,
        DMLSTChildDependencyRecord, DMLSTParentConfirmation,
    )
    return (DMLSTOutgoingHandoverPhase, DMLSTIncomingHandoverPhase,
            DMLSTOutgoingTransaction, DMLSTIncomingTransaction,
            DMLSTChildDependencyRecord, DMLSTParentConfirmation)


def _active(robot):
    if robot.dmlst_active is not True:
        return False
    _validate_session(robot.dmlst_session_id, robot.dmlst_branch_id, robot.dmlst_root_id)
    if robot.robot_id == robot.dmlst_root_id:
        return robot.role == 'MARKER' and robot.tree_state == TreeState.ROOT
    return robot.role in ('NORMAL', 'SHEPHERD') and not getattr(robot, 'role_frozen', False)


def _neighbors(robot, messages, now, timeout):
    return {m.sender_id: m for m in get_valid_dmlst_neighbors(
        robot.robot_id, messages, now, timeout,
        robot.dmlst_session_id, robot.dmlst_branch_id, robot.dmlst_root_id,
    )}


def _lower_parent(robot, neighbors):
    """Parent의 현재 인접성·낮은 Hop·광고된 정지 및 승인 상태를 검사한다."""
    if not _valid_parent_hop(robot.recovery_hop, robot.recovery_hop_valid):
        return None
    parent = neighbors.get(robot.dmlst_parent_id)
    if (parent is None or not parent.hop_valid or parent.recovery_hop >= robot.recovery_hop
            or parent.stationary is not True):
        return None
    if parent.sender_id == robot.dmlst_root_id:
        return parent if parent.tree_state == TreeState.ROOT and parent.recovery_hop == 0 else None
    return parent if parent.parent_valid is True else None


def _own_path_ready(robot, neighbors):
    if robot.robot_id == robot.dmlst_root_id:
        return (robot.role == 'MARKER' and robot.tree_state == TreeState.ROOT
                and robot.recovery_hop_valid is True and robot.recovery_hop == 0
                and robot.dmlst_parent_id is None and robot.dmlst_parent_valid is False)
    confirmation = robot.dmlst_parent_confirmation
    if robot.dmlst_parent_valid is not True or confirmation is None or _lower_parent(robot, neighbors) is None:
        return False
    if (confirmation.session_id, confirmation.branch_id, confirmation.root_id,
            confirmation.child_id, confirmation.parent_id) != (
            robot.dmlst_session_id, robot.dmlst_branch_id, robot.dmlst_root_id,
            robot.robot_id, robot.dmlst_parent_id):
        return False
    evidence = confirmation.confirmation_message
    try:
        key = get_dmlst_handover_transaction_key(evidence)
    except (TypeError, ValueError, OverflowError):
        return False
    return (key == (robot.dmlst_session_id, robot.dmlst_branch_id, robot.dmlst_root_id,
                    robot.robot_id, confirmation.transaction_id)
            and evidence.message_type == H.COMMIT_ACK and evidence.old_parent_id is None
            and evidence.new_parent_id == robot.dmlst_parent_id)


def _matching(record, message):
    return (record.session_id, record.branch_id, record.root_id, record.child_id,
            record.transaction_id, record.old_parent_id, record.new_parent_id) == (
            message.session_id, message.branch_id, message.root_id, message.child_id,
            message.transaction_id, message.old_parent_id, message.new_parent_id)


def _emit(robot, kind, child, old_parent, new_parent, transaction, now):
    # 번호 할당은 송신 성공을 뜻하지 않으며 실패 시 번호 공백이 생길 수 있다.
    message = build_dmlst_handover_broadcast(
        sender_id=robot.robot_id, session_id=robot.dmlst_session_id,
        sequence=robot.allocate_dmlst_handover_sequence(), timestamp=now,
        branch_id=robot.dmlst_branch_id, root_id=robot.dmlst_root_id,
        transaction_id=transaction, message_type=kind, child_id=child,
        old_parent_id=old_parent, new_parent_id=new_parent,
    )
    return message


def _message_ok(robot, message, kind, now, timeout):
    return (_active(robot) and is_dmlst_handover_message_valid(
        message, now, timeout, robot.dmlst_session_id, robot.dmlst_branch_id,
        robot.dmlst_root_id) and message.message_type == kind and message.old_parent_id is None)


def start_initial_parent_confirmation(robot, neighbor_messages, current_time, timeout, *, stationary_verified=False):
    """미승인 비Root가 로컬 정지와 Parent 조건을 확인한 뒤 REQUEST를 생성한다."""
    if not _active(robot) or stationary_verified is not True or robot.dmlst_stationary is not True:
        return False
    if (robot.robot_id == robot.dmlst_root_id or robot.dmlst_parent_id is None
            or robot.dmlst_parent_valid is not False or robot.dmlst_parent_confirmation is not None
            or robot.dmlst_outgoing_transaction is not None):
        return False
    neighbors = _neighbors(robot, neighbor_messages, current_time, timeout)
    if _lower_parent(robot, neighbors) is None:
        return False
    OP, _, Outgoing, _, _, _ = _records()
    tx = robot.allocate_dmlst_transaction_id()
    request = _emit(robot, H.REQUEST, robot.robot_id, None, robot.dmlst_parent_id, tx, current_time)
    robot.dmlst_outgoing_transaction = Outgoing(
        robot.dmlst_session_id, robot.dmlst_branch_id, robot.dmlst_root_id,
        robot.robot_id, tx, None, robot.dmlst_parent_id, OP.REQUEST_PENDING,
        started_at=current_time, last_updated_at=current_time, last_message_type=H.REQUEST.value,
    )
    robot.dmlst_handover_motion_blocked = True
    robot.dmlst_handover_outbox.append(request)
    return True


def handle_initial_handover_request(robot, message, neighbor_messages, current_time, timeout, *, stationary_verified=False):
    """Parent는 자신의 Root 경로와 정지·Child 로컬 정보를 확인하고 ACK를 대기시킨다."""
    if not _message_ok(robot, message, H.REQUEST, current_time, timeout) or message.new_parent_id != robot.robot_id:
        return False
    if stationary_verified is not True or robot.dmlst_stationary is not True:
        return False
    neighbors = _neighbors(robot, neighbor_messages, current_time, timeout)
    child = neighbors.get(message.child_id)
    if (child is None or child.stationary is not True or not child.hop_valid
            or not _valid_parent_hop(robot.recovery_hop, robot.recovery_hop_valid)
            or child.recovery_hop <= robot.recovery_hop or child.selected_parent_id != robot.robot_id
            or not _own_path_ready(robot, neighbors)):
        return False
    key = get_dmlst_handover_transaction_key(message)
    existing = robot.dmlst_incoming_transactions.get(key)
    if existing is not None:
        # 다른 Parent 조합의 key 충돌은 거부하고 저장된 응답만 멱등 재송신한다.
        if not _matching(existing, message):
            return False
        cached = robot.dmlst_handover_response_cache.get((key, H.REQUEST))
        if cached is not None:
            robot.dmlst_handover_outbox.append(cached)
        return cached is not None
    if key in robot.dmlst_completed_transactions:
        return False
    # 동일 Child의 다른 활성 의존 관계를 덮어쓰지 않는다.
    if message.child_id in robot.dmlst_confirmed_child_ids or message.child_id in robot.dmlst_pending_child_ids:
        return False
    _, IP, _, Incoming, Dependency, _ = _records()
    ack = _emit(robot, H.ACK, message.child_id, None, robot.robot_id, message.transaction_id, current_time)
    record = Incoming(message.session_id, message.branch_id, message.root_id,
                      message.child_id, message.transaction_id, None, robot.robot_id,
                      IP.ACKNOWLEDGED, started_at=current_time, last_updated_at=current_time,
                      last_message_type=H.ACK.value, parent_role='NEW')
    dependency = Dependency(message.session_id, message.branch_id, message.root_id,
                            message.child_id, message.transaction_id, None, robot.robot_id)
    robot.dmlst_incoming_transactions[key] = record
    robot.dmlst_child_dependency_records[key] = dependency
    robot.dmlst_pending_child_ids.add(message.child_id)
    robot.dmlst_handover_motion_blocked = True
    robot.dmlst_handover_response_cache[(key, H.REQUEST)] = ack
    robot.dmlst_handover_outbox.append(ack)
    return True


def handle_initial_handover_ack(robot, message, neighbor_messages, current_time, timeout, *, stationary_verified=False):
    """Child는 ACK 이후 COMMIT을 송신하되 Parent 승인 상태는 변경하지 않는다."""
    if not _message_ok(robot, message, H.ACK, current_time, timeout) or message.child_id != robot.robot_id:
        return False
    record = robot.dmlst_outgoing_transaction
    if record is None or not _matching(record, message) or robot.dmlst_parent_id != message.new_parent_id:
        return False
    OP, _, _, _, _, _ = _records()
    if record.phase != OP.REQUEST_PENDING or stationary_verified is not True or robot.dmlst_stationary is not True:
        return False
    if _lower_parent(robot, _neighbors(robot, neighbor_messages, current_time, timeout)) is None:
        return False
    commit = _emit(robot, H.COMMIT, robot.robot_id, None, message.new_parent_id, message.transaction_id, current_time)
    robot.dmlst_outgoing_transaction = replace(record, phase=OP.COMMIT_PENDING,
                                                last_updated_at=current_time, last_message_type=H.COMMIT.value)
    robot.dmlst_handover_outbox.append(commit)
    return True


def handle_initial_handover_commit(robot, message, neighbor_messages, current_time, timeout, *, stationary_verified=False):
    """선행 ACK가 있는 Parent만 Child 의존성을 등록한 뒤 COMMIT_ACK를 준비한다."""
    if not _message_ok(robot, message, H.COMMIT, current_time, timeout) or message.new_parent_id != robot.robot_id:
        return False
    key = get_dmlst_handover_transaction_key(message)
    record = robot.dmlst_incoming_transactions.get(key)
    if record is None or not _matching(record, message):
        return False
    if stationary_verified is not True or robot.dmlst_stationary is not True:
        return False
    neighbors = _neighbors(robot, neighbor_messages, current_time, timeout)
    child = neighbors.get(message.child_id)
    if (child is None or child.stationary is not True or not child.hop_valid
            or not _valid_parent_hop(robot.recovery_hop, robot.recovery_hop_valid)
            or child.recovery_hop <= robot.recovery_hop or child.selected_parent_id != robot.robot_id
            or not _own_path_ready(robot, neighbors)):
        return False
    _, IP, _, _, _, _ = _records()
    if record.phase == IP.COMMITTED:
        cached = robot.dmlst_handover_response_cache.get((key, H.COMMIT))
        if cached is not None:
            robot.dmlst_handover_outbox.append(cached)
        return cached is not None
    if record.phase != IP.ACKNOWLEDGED:
        return False
    dependency = robot.dmlst_child_dependency_records.get(key)
    if dependency is None or not _matching(dependency, message) or message.child_id not in robot.dmlst_pending_child_ids:
        return False
    ack = _emit(robot, H.COMMIT_ACK, message.child_id, None, robot.robot_id, message.transaction_id, current_time)
    robot.dmlst_child_dependency_records[key] = replace(dependency, connection_confirmed=True,
                                                         new_parent_commit_confirmed=True, unresolved=True)
    robot.dmlst_pending_child_ids.remove(message.child_id)
    robot.dmlst_confirmed_child_ids.add(message.child_id)
    robot.dmlst_incoming_transactions[key] = replace(record, phase=IP.COMMITTED,
                                                      last_updated_at=current_time, last_message_type=H.COMMIT_ACK.value)
    robot.dmlst_completed_transactions[key] = robot.dmlst_incoming_transactions[key]
    robot.dmlst_handover_response_cache[(key, H.COMMIT)] = ack
    robot.dmlst_handover_outbox.append(ack)
    return True


def handle_initial_handover_commit_ack(robot, message, neighbor_messages, current_time, timeout, *, stationary_verified=False):
    """COMMIT_ACK와 현재 로컬 조건이 맞으면 Child의 Parent 승인 기록을 저장한다."""
    if not _message_ok(robot, message, H.COMMIT_ACK, current_time, timeout) or message.child_id != robot.robot_id:
        return False
    key = get_dmlst_handover_transaction_key(message)
    record = robot.dmlst_outgoing_transaction
    if record is None:
        # 완료된 중복 응답은 기록을 바꾸지 않는다.
        completed = robot.dmlst_completed_transactions.get(key)
        return completed is not None and _matching(completed, message) and robot.dmlst_parent_valid is True
    if not _matching(record, message) or robot.dmlst_parent_id != message.new_parent_id:
        return False
    OP, _, _, _, _, Confirmation = _records()
    if record.phase != OP.COMMIT_PENDING or stationary_verified is not True or robot.dmlst_stationary is not True:
        return False
    if _lower_parent(robot, _neighbors(robot, neighbor_messages, current_time, timeout)) is None:
        return False
    confirmation = Confirmation(message.session_id, message.branch_id, message.root_id,
                                message.child_id, message.transaction_id, message.new_parent_id, message)
    robot.dmlst_parent_confirmation = confirmation
    robot.dmlst_parent_valid = True
    robot.dmlst_completed_transactions[key] = replace(record, phase=OP.COMPLETED,
                                                       last_updated_at=current_time, new_parent_commit_confirmed=True)
    robot.dmlst_outgoing_transaction = None
    # 이동 제한 해제는 Child 의존성·물리 안전을 확인하는 후속 단계가 담당한다.
    return True


def process_initial_handover_message(robot, message, neighbor_messages, current_time, timeout, *, stationary_verified=False):
    """초기 4개 유형만 처리한다. RELEASE/REJECT/CANCEL 등은 무시하고 상태를 보존한다."""
    handlers = {H.REQUEST: handle_initial_handover_request, H.ACK: handle_initial_handover_ack,
                H.COMMIT: handle_initial_handover_commit, H.COMMIT_ACK: handle_initial_handover_commit_ack}
    handler = handlers.get(getattr(message, 'message_type', None))
    if handler is None:
        return False
    return handler(robot, message, neighbor_messages, current_time, timeout, stationary_verified=stationary_verified)


def run_initial_handover_round(
    robots, comm_range, current_time, timeout, session_id, branch_id, root_id, anchor_id,
    *, stationary_verified_by_robot=None,
):
    """고정 그래프의 snapshot 기반 초기 승인 한 round를 실행한다.

    명시적 정지 확인은 호출자 로컬 증거/테스트 fixture다. outbox는 이상적 송신
    시도 후 제거하며 새 응답은 다음 round에 남긴다. RF 송신·수신 성공이나 자동
    재전송을 보장하지 않는다. payload는 송신 횟수 기준이며 수신자 수로 곱하지 않는다.
    """
    _validate_session(session_id, branch_id, root_id)
    robots = tuple(robots)
    if len({r.robot_id for r in robots}) != len(robots):
        raise ValueError('duplicate robot ID')
    participants = tuple(r for r in robots if _is_participant(r, session_id, branch_id, root_id, anchor_id))
    if sum(r.robot_id == root_id for r in participants) != 1:
        raise ValueError('active root MARKER is required')
    if stationary_verified_by_robot is None:
        stationary_verified_by_robot = {}
    if not isinstance(stationary_verified_by_robot, dict):
        raise TypeError('stationary verification must be a dict')
    if any(type(v) is not bool for v in stationary_verified_by_robot.values()):
        raise TypeError('stationary verification values must be bool')
    outgoing_neighbors = {r.robot_id: build_robot_dmlst_snapshot(r, current_time) for r in participants}
    neighbors = relay_dmlst_neighbor_broadcast_round(
        participants, outgoing_neighbors, comm_range, current_time, timeout, session_id, branch_id, root_id, anchor_id,
    )
    initial_sequences = {r.robot_id: r.dmlst_handover_sequence for r in participants}
    for r in participants:
        start_initial_parent_confirmation(r, neighbors[r.robot_id], current_time, timeout,
                                          stationary_verified=stationary_verified_by_robot.get(r.robot_id, False))
    snapshots = {r.robot_id: tuple(r.dmlst_handover_outbox) for r in participants}
    deliveries = relay_dmlst_handover_broadcast_round(
        participants, snapshots, comm_range, current_time, timeout, session_id, branch_id, root_id, anchor_id,
    )
    for r in participants:
        del r.dmlst_handover_outbox[:len(snapshots[r.robot_id])]
    for r in participants:
        for message in deliveries[r.robot_id]:
            process_initial_handover_message(r, message, neighbors[r.robot_id], current_time, timeout,
                                             stationary_verified=stationary_verified_by_robot.get(r.robot_id, False))
    counts = {kind.value: sum(m.message_type == kind for messages in snapshots.values() for m in messages) for kind in H}
    transmitted = sum(counts.values())
    received = sum(len(messages) for messages in deliveries.values())
    return {
        'participants': len(participants),
        'approved_parents': sum(r.dmlst_parent_valid is True for r in participants),
        'active_outgoing': sum(r.dmlst_outgoing_transaction is not None for r in participants),
        'pending_children': sum(len(r.dmlst_pending_child_ids) for r in participants),
        'confirmed_children': sum(len(r.dmlst_confirmed_child_ids) for r in participants),
        'handover_sent': transmitted, 'handover_types': counts,
        'handover_payload_bytes': transmitted * DMLST_HANDOVER_BROADCAST_SIZE,
        'handover_received': received,
        'handover_received_payload_bytes': received * DMLST_HANDOVER_BROADCAST_SIZE,
        'neighbor_payload_bytes': len(participants) * DMLST_NEIGHBOR_BROADCAST_SIZE,
        'handover_generated': sum(r.dmlst_handover_sequence - initial_sequences[r.robot_id] for r in participants),
    }
