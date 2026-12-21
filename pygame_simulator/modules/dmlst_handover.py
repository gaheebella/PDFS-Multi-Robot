"""정적 초기 Tree의 로컬 Parent 연결 승인. Main Loop에는 연결되지 않았다.

정지 확인은 신뢰 가능한 물리 계층이 제공해야 한다. 현재 테스트에서는 명시적
fixture를 사용한다. 동적 Root 경로, 패킷 손실 복구, Handover 및 이동 안전은
보장하지 않는다. 새 응답은 다음 동기 round에만 송신된다.
"""

from dataclasses import replace
import math

from .communication import (
    DMLSTHandoverMessage,
    DMLSTHandoverV2Message,
    DMLSTHandoverType as H,
    DMLST_HANDOVER_BROADCAST_SIZE,
    DMLST_HANDOVER_V2_BROADCAST_SIZE,
    DMLST_NEIGHBOR_BROADCAST_SIZE,
    build_dmlst_handover_broadcast,
    get_dmlst_handover_transaction_key,
    is_dmlst_handover_message_valid,
    relay_dmlst_handover_broadcast_round,
    relay_dmlst_neighbor_broadcast_round,
    build_dmlst_handover_v2_broadcast,
    build_dmlst_commit_ack_evidence,
    is_dmlst_handover_v2_message_valid,
    get_dmlst_handover_v2_transaction_key,
    relay_dmlst_handover_v2_broadcast_round,
)
from .dmlst import (
    _is_participant,
    _valid_parent_hop,
    _validate_session,
    build_robot_dmlst_snapshot,
    get_valid_dmlst_neighbors,
)
from .robot_fsm import TreeState


def dmlst_motion_block_key(kind, record):
    """제한 원인과 transaction·연결 세대를 식별하는 불변 key를 만든다."""
    if kind not in ('outgoing', 'incoming', 'dependency'):
        raise ValueError('invalid motion block kind')
    return (kind, record.protocol_version, record.session_id, record.branch_id, record.root_id,
            record.child_id, record.transaction_id, record.old_parent_id, record.new_parent_id)


def _validate_motion_block_key(robot, key):
    if (not isinstance(key, tuple) or len(key) != 9 or key[0] not in ('outgoing', 'incoming', 'dependency')
            or key[2:5] != (robot.dmlst_session_id, robot.dmlst_branch_id, robot.dmlst_root_id)
            or robot.dmlst_active is not True):
        raise ValueError('motion block key does not match active session')


def refresh_dmlst_handover_motion_block(robot):
    """알 수 없는 외부 True는 보수적으로 보존한다. 이동 가능 판정이 아니다."""
    if robot.dmlst_handover_motion_blocked and not robot.dmlst_motion_block_reasons:
        robot.dmlst_motion_block_reasons.add(('unknown', robot.dmlst_session_id,
                                              robot.dmlst_branch_id, robot.dmlst_root_id))
    # 이력에서 복원된 미해제 관계도 누락된 제한 key로 보강한다. 확인되지 않은
    # 집합 불일치는 자동 해제하지 않고 출처 불명 제한으로 남긴다.
    if robot.dmlst_active:
        outgoing = robot.dmlst_outgoing_transaction
        if outgoing is not None:
            robot.dmlst_motion_block_reasons.add(dmlst_motion_block_key('outgoing', outgoing))
        for record in robot.dmlst_incoming_transactions.values():
            if record.phase.value in ('REQUEST_RECEIVED', 'ACKNOWLEDGED'):
                robot.dmlst_motion_block_reasons.add(dmlst_motion_block_key('incoming', record))
        for dependency in robot.dmlst_child_dependency_records.values():
            if dependency.unresolved:
                robot.dmlst_motion_block_reasons.add(dmlst_motion_block_key('dependency', dependency))
        known = {dependency.child_id for dependency in robot.dmlst_child_dependency_records.values()
                 if dependency.unresolved}
        if (robot.dmlst_confirmed_child_ids | robot.dmlst_pending_child_ids) - known:
            robot.dmlst_motion_block_reasons.add(('unknown', robot.dmlst_session_id,
                                                  robot.dmlst_branch_id, robot.dmlst_root_id))
    robot.dmlst_handover_motion_blocked = bool(robot.dmlst_motion_block_reasons)
    return robot.dmlst_handover_motion_blocked


def add_dmlst_motion_block(robot, key):
    _validate_motion_block_key(robot, key)
    refresh_dmlst_handover_motion_block(robot)
    robot.dmlst_motion_block_reasons.add(key)
    robot.dmlst_handover_motion_blocked = True


def remove_dmlst_motion_block(robot, key):
    _validate_motion_block_key(robot, key)
    if key not in robot.dmlst_motion_block_reasons:
        # 이전 직접 대입으로 설정된 출처 불명 True를 안전한 해제로 취급하지 않는다.
        refresh_dmlst_handover_motion_block(robot)
        return False
    robot.dmlst_motion_block_reasons.remove(key)
    # 마지막 key를 제거한 직후에는 이전 Boolean을 출처 불명으로 오인하지 않는다.
    robot.dmlst_handover_motion_blocked = False
    refresh_dmlst_handover_motion_block(robot)
    return True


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
    add_dmlst_motion_block(robot, dmlst_motion_block_key('outgoing', robot.dmlst_outgoing_transaction))
    robot.dmlst_handover_outbox.append(request)
    return True


def handle_initial_handover_request(robot, message, neighbor_messages, current_time, timeout, *, stationary_verified=False):
    """Parent는 자신의 Root 경로와 정지·Child 로컬 정보를 확인하고 ACK를 대기시킨다."""
    if not _message_ok(robot, message, H.REQUEST, current_time, timeout) or message.new_parent_id != robot.robot_id:
        return False
    if stationary_verified is not True or robot.dmlst_stationary is not True or robot.dmlst_outgoing_transaction is not None:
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
        if existing.protocol_version != 1 or not _matching(existing, message):
            return False
        cached = robot.dmlst_handover_response_cache.get((key, H.REQUEST))
        dep = robot.dmlst_child_dependency_records.get(key)
        if cached is None or dep is None or not dep.unresolved or not _matching(dep, message):
            return False
        ack = _emit(robot, H.ACK, message.child_id, None, robot.robot_id, message.transaction_id, current_time)
        robot.dmlst_handover_response_cache[(key, H.REQUEST)] = ack
        robot.dmlst_handover_outbox.append(ack)
        return True
    if key in robot.dmlst_completed_transactions:
        return False
    # 동일 Child의 다른 활성 의존 관계를 덮어쓰지 않는다.
    if (message.child_id in robot.dmlst_confirmed_child_ids or message.child_id in robot.dmlst_pending_child_ids
            or any(d.child_id == message.child_id and d.unresolved for d in robot.dmlst_child_dependency_records.values())):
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
    add_dmlst_motion_block(robot, dmlst_motion_block_key('incoming', record))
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
                                                last_updated_at=current_time, last_message_type=H.COMMIT.value,
                                                stage_retry_count=0)
    robot.dmlst_handover_outbox.append(commit)
    return True


def handle_initial_handover_commit(robot, message, neighbor_messages, current_time, timeout, *, stationary_verified=False):
    """선행 ACK가 있는 Parent만 Child 의존성을 등록한 뒤 COMMIT_ACK를 준비한다."""
    if not _message_ok(robot, message, H.COMMIT, current_time, timeout) or message.new_parent_id != robot.robot_id:
        return False
    key = get_dmlst_handover_transaction_key(message)
    record = robot.dmlst_incoming_transactions.get(key)
    if record is None or record.protocol_version != 1 or not _matching(record, message):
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
        dep = robot.dmlst_child_dependency_records.get(key)
        if dep is None or not _matching(dep, message) or not dep.unresolved or not dep.connection_confirmed:
            return False
        ack = _emit(robot, H.COMMIT_ACK, message.child_id, None, robot.robot_id, message.transaction_id, current_time)
        robot.dmlst_handover_response_cache[(key, H.COMMIT)] = ack
        robot.dmlst_handover_outbox.append(ack)
        return True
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
    add_dmlst_motion_block(robot, dmlst_motion_block_key('dependency', dependency))
    robot.dmlst_incoming_transactions[key] = replace(record, phase=IP.COMMITTED,
                                                      last_updated_at=current_time, last_message_type=H.COMMIT_ACK.value)
    remove_dmlst_motion_block(robot, dmlst_motion_block_key('incoming', record))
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
    # 최초 승인 완료분만 해제하며 다른 제한 및 실제 이동 조건은 별도다.
    remove_dmlst_motion_block(robot, dmlst_motion_block_key('outgoing', record))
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
    *, stationary_verified_by_robot=None, retry_interval=None, transaction_timeout=None,
    max_total_retries=None, max_stage_retries=None,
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
    _validate_handover_limits(current_time, retry_interval, transaction_timeout, max_total_retries, max_stage_retries)
    outgoing_neighbors = {r.robot_id: build_robot_dmlst_snapshot(r, current_time) for r in participants}
    neighbors = relay_dmlst_neighbor_broadcast_round(
        participants, outgoing_neighbors, comm_range, current_time, timeout, session_id, branch_id, root_id, anchor_id,
    )
    initial_sequences = {r.robot_id: r.dmlst_handover_sequence for r in participants}
    for r in participants:
        start_initial_parent_confirmation(r, neighbors[r.robot_id], current_time, timeout,
                                          stationary_verified=stationary_verified_by_robot.get(r.robot_id, False))
    retries = 0
    if retry_interval is not None:
        for r in participants:
            retries += prepare_dmlst_handover_retransmission(
                r, neighbors[r.robot_id], current_time, timeout, retry_interval,
                stationary_verified=stationary_verified_by_robot.get(r.robot_id, False),
                transaction_timeout=transaction_timeout, max_total_retries=max_total_retries,
                max_stage_retries=max_stage_retries,
            ) is not None
    snapshots = {r.robot_id: tuple(r.dmlst_handover_outbox) for r in participants}
    deliveries = relay_dmlst_handover_broadcast_round(
        participants, snapshots, comm_range, current_time, timeout, session_id, branch_id, root_id, anchor_id,
    )
    for r in participants:
        _mark_handover_send_attempt(r, snapshots[r.robot_id], current_time)
        del r.dmlst_handover_outbox[:len(snapshots[r.robot_id])]
    for r in participants:
        for message in deliveries[r.robot_id]:
            process_initial_handover_message(r, message, neighbors[r.robot_id], current_time, timeout,
                                             stationary_verified=stationary_verified_by_robot.get(r.robot_id, False))
    for r in participants:
        _fail_expired_handover(r, current_time, retry_interval, transaction_timeout, max_total_retries, max_stage_retries, timeout)
    counts = {kind.value: sum(m.message_type == kind for messages in snapshots.values() for m in messages) for kind in H}
    transmitted = sum(counts.values())
    received = sum(len(messages) for messages in deliveries.values())
    return {
        'participants': len(participants),
        'failed_outgoing': sum(r.dmlst_outgoing_transaction is not None and r.dmlst_outgoing_transaction.phase.value == 'FAILED' for r in participants),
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
        'handover_retries': retries,
    }


# 동적 변경은 새 연결을 확인하더라도 기존 연결 세대를 식별할 수 없으면
# 기존 Parent를 계속 유지한다. RELEASE에는 기존 연결 transaction ID가 없고
# Child의 현재 Parent broadcast도 연결 세대나 새 Parent의 COMMIT을 증명하지 않는다.
# 따라서 이 모듈은 RELEASE를 송신하거나 처리해 의존성을 삭제하지 않는다.


def _dynamic_message_ok(robot, message, kind, now, timeout):
    return (_active(robot) and is_dmlst_handover_message_valid(
        message, now, timeout, robot.dmlst_session_id, robot.dmlst_branch_id,
        robot.dmlst_root_id) and message.message_type == kind and message.old_parent_id is not None)


def _candidate_parent(robot, parent_id, neighbors):
    parent = neighbors.get(parent_id)
    if (parent is None or parent.stationary is not True or not parent.hop_valid
            or not _valid_parent_hop(robot.recovery_hop, robot.recovery_hop_valid)
            or parent.recovery_hop >= robot.recovery_hop):
        return False
    if parent.sender_id == robot.dmlst_root_id:
        return parent.tree_state == TreeState.ROOT and parent.recovery_hop == 0
    return parent.parent_valid is True


def can_start_dynamic_handover(robot, new_parent_id, neighbor_messages, current_time, timeout, *, stationary_verified=False):
    """확인된 정적 로컬 snapshot에서 의존 Child가 없는 LEAF만 시작할 수 있다."""
    if not _active(robot) or robot.robot_id == robot.dmlst_root_id:
        return False
    if stationary_verified is not True or robot.dmlst_stationary is not True or robot.tree_state != TreeState.LEAF:
        return False
    if (type(new_parent_id) is not int or not 0 <= new_parent_id < 0xffffffff
            or new_parent_id in (robot.robot_id, robot.dmlst_parent_id)
            or robot.dmlst_outgoing_transaction is not None or robot.dmlst_pending_parent_id is not None
            or robot.dmlst_child_relationships_verified is not True
            or robot.dmlst_unresolved_child_dependency is not False
            or robot.dmlst_confirmed_child_ids or robot.dmlst_pending_child_ids
            or any(dependency.unresolved for dependency in robot.dmlst_child_dependency_records.values())):
        return False
    neighbors = _neighbors(robot, neighbor_messages, current_time, timeout)
    if any(m.hop_valid and m.recovery_hop > robot.recovery_hop
           and m.selected_parent_id == robot.robot_id for m in neighbors.values()):
        return False
    return _own_path_ready(robot, neighbors) and _candidate_parent(robot, new_parent_id, neighbors)


def start_dynamic_parent_handover(robot, new_parent_id, neighbor_messages, current_time, timeout, *, stationary_verified=False):
    """기존 승인을 유지한 채 새 Parent에 대한 REQUEST만 시작한다."""
    if not can_start_dynamic_handover(robot, new_parent_id, neighbor_messages, current_time, timeout,
                                      stationary_verified=stationary_verified):
        return False
    OP, _, Outgoing, _, _, _ = _records()
    tx = robot.allocate_dmlst_transaction_id()
    request = _emit(robot, H.REQUEST, robot.robot_id, robot.dmlst_parent_id, new_parent_id, tx, current_time)
    robot.dmlst_outgoing_transaction = Outgoing(
        robot.dmlst_session_id, robot.dmlst_branch_id, robot.dmlst_root_id, robot.robot_id,
        tx, robot.dmlst_parent_id, new_parent_id, OP.REQUEST_PENDING,
        started_at=current_time, last_updated_at=current_time, last_message_type=H.REQUEST.value,
    )
    robot.dmlst_pending_parent_id = new_parent_id
    add_dmlst_motion_block(robot, dmlst_motion_block_key('outgoing', robot.dmlst_outgoing_transaction))
    robot.dmlst_handover_outbox.append(request)
    return True


def _dynamic_child_ready(robot, message, neighbors):
    child = neighbors.get(message.child_id)
    return (child is not None and child.stationary is True and child.hop_valid
            and _valid_parent_hop(robot.recovery_hop, robot.recovery_hop_valid)
            and child.recovery_hop > robot.recovery_hop and child.tree_state == TreeState.LEAF
            and child.selected_parent_id == message.old_parent_id
            and child.pending_parent_id == robot.robot_id and child.parent_valid is True
            and robot.dmlst_outgoing_transaction is None and _own_path_ready(robot, neighbors))


def handle_dynamic_handover_request(robot, message, neighbor_messages, current_time, timeout, *, stationary_verified=False):
    """새 Parent가 Child의 기존 선택·대기 Parent와 자신의 로컬 경로를 확인한다."""
    if (not _dynamic_message_ok(robot, message, H.REQUEST, current_time, timeout)
            or message.new_parent_id != robot.robot_id or stationary_verified is not True
            or robot.dmlst_stationary is not True):
        return False
    neighbors = _neighbors(robot, neighbor_messages, current_time, timeout)
    if not _dynamic_child_ready(robot, message, neighbors):
        return False
    key = get_dmlst_handover_transaction_key(message)
    record = robot.dmlst_incoming_transactions.get(key)
    if record is not None:
        if record.protocol_version != 1 or not _matching(record, message):
            return False
        cached = robot.dmlst_handover_response_cache.get((key, H.REQUEST))
        dep = robot.dmlst_child_dependency_records.get(key)
        if cached is None or dep is None or not dep.unresolved or not _matching(dep, message):
            return False
        ack = _emit(robot, H.ACK, message.child_id, message.old_parent_id, robot.robot_id, message.transaction_id, current_time)
        robot.dmlst_handover_response_cache[(key, H.REQUEST)] = ack
        robot.dmlst_handover_outbox.append(ack)
        return True
    if (key in robot.dmlst_completed_transactions or message.child_id in robot.dmlst_pending_child_ids
            or message.child_id in robot.dmlst_confirmed_child_ids
            or any(d.child_id == message.child_id and d.unresolved for d in robot.dmlst_child_dependency_records.values())):
        return False
    _, IP, _, Incoming, Dependency, _ = _records()
    ack = _emit(robot, H.ACK, message.child_id, message.old_parent_id, robot.robot_id, message.transaction_id, current_time)
    robot.dmlst_incoming_transactions[key] = Incoming(
        message.session_id, message.branch_id, message.root_id, message.child_id, message.transaction_id,
        message.old_parent_id, robot.robot_id, IP.ACKNOWLEDGED, started_at=current_time,
        last_updated_at=current_time, last_message_type=H.ACK.value, parent_role='NEW',
    )
    robot.dmlst_child_dependency_records[key] = Dependency(
        message.session_id, message.branch_id, message.root_id, message.child_id,
        message.transaction_id, message.old_parent_id, robot.robot_id,
    )
    robot.dmlst_pending_child_ids.add(message.child_id)
    add_dmlst_motion_block(robot, dmlst_motion_block_key('incoming', robot.dmlst_incoming_transactions[key]))
    robot.dmlst_handover_response_cache[(key, H.REQUEST)] = ack
    robot.dmlst_handover_outbox.append(ack)
    return True


def handle_dynamic_handover_ack(robot, message, neighbor_messages, current_time, timeout, *, stationary_verified=False):
    if not _dynamic_message_ok(robot, message, H.ACK, current_time, timeout) or message.child_id != robot.robot_id:
        return False
    record = robot.dmlst_outgoing_transaction
    OP, _, _, _, _, _ = _records()
    if (record is None or not _matching(record, message) or record.phase != OP.REQUEST_PENDING
            or robot.dmlst_parent_id != message.old_parent_id or robot.dmlst_pending_parent_id != message.new_parent_id
            or stationary_verified is not True or robot.dmlst_stationary is not True):
        return False
    neighbors = _neighbors(robot, neighbor_messages, current_time, timeout)
    if not _own_path_ready(robot, neighbors) or not _candidate_parent(robot, message.new_parent_id, neighbors):
        return False
    commit = _emit(robot, H.COMMIT, robot.robot_id, message.old_parent_id, message.new_parent_id, message.transaction_id, current_time)
    robot.dmlst_outgoing_transaction = replace(record, phase=OP.COMMIT_PENDING,
                                                last_updated_at=current_time, last_message_type=H.COMMIT.value)
    robot.dmlst_handover_outbox.append(commit)
    return True


def handle_dynamic_handover_commit(robot, message, neighbor_messages, current_time, timeout, *, stationary_verified=False):
    if (not _dynamic_message_ok(robot, message, H.COMMIT, current_time, timeout)
            or message.new_parent_id != robot.robot_id or stationary_verified is not True
            or robot.dmlst_stationary is not True):
        return False
    key = get_dmlst_handover_transaction_key(message)
    record = robot.dmlst_incoming_transactions.get(key)
    if record is None or record.protocol_version != 1 or not _matching(record, message):
        return False
    neighbors = _neighbors(robot, neighbor_messages, current_time, timeout)
    if not _dynamic_child_ready(robot, message, neighbors):
        return False
    _, IP, _, _, _, _ = _records()
    if record.phase == IP.COMMITTED:
        dep = robot.dmlst_child_dependency_records.get(key)
        if dep is None or not _matching(dep, message) or not dep.unresolved or not dep.connection_confirmed:
            return False
        ack = _emit(robot, H.COMMIT_ACK, message.child_id, message.old_parent_id, robot.robot_id, message.transaction_id, current_time)
        robot.dmlst_handover_response_cache[(key, H.COMMIT)] = ack
        robot.dmlst_handover_outbox.append(ack)
        return True
    dependency = robot.dmlst_child_dependency_records.get(key)
    if (record.phase != IP.ACKNOWLEDGED or dependency is None or not _matching(dependency, message)
            or message.child_id not in robot.dmlst_pending_child_ids):
        return False
    ack = _emit(robot, H.COMMIT_ACK, message.child_id, message.old_parent_id, robot.robot_id, message.transaction_id, current_time)
    robot.dmlst_child_dependency_records[key] = replace(dependency, connection_confirmed=True,
                                                         new_parent_commit_confirmed=True, unresolved=True)
    robot.dmlst_pending_child_ids.remove(message.child_id)
    robot.dmlst_confirmed_child_ids.add(message.child_id)
    add_dmlst_motion_block(robot, dmlst_motion_block_key('dependency', dependency))
    robot.dmlst_incoming_transactions[key] = replace(record, phase=IP.COMMITTED,
                                                      last_updated_at=current_time, last_message_type=H.COMMIT_ACK.value)
    remove_dmlst_motion_block(robot, dmlst_motion_block_key('incoming', record))
    robot.dmlst_completed_transactions[key] = robot.dmlst_incoming_transactions[key]
    robot.dmlst_handover_response_cache[(key, H.COMMIT)] = ack
    robot.dmlst_handover_outbox.append(ack)
    return True


def handle_dynamic_handover_commit_ack(robot, message, neighbor_messages, current_time, timeout, *, stationary_verified=False):
    """새 Parent commit 확인만 기록한다. 이전 연결 세대를 증명할 수 없어 전환을 보류한다."""
    if not _dynamic_message_ok(robot, message, H.COMMIT_ACK, current_time, timeout) or message.child_id != robot.robot_id:
        return False
    record = robot.dmlst_outgoing_transaction
    OP, _, _, _, _, _ = _records()
    if (record is None or not _matching(record, message) or record.phase != OP.COMMIT_PENDING
            or robot.dmlst_parent_id != message.old_parent_id or robot.dmlst_pending_parent_id != message.new_parent_id
            or stationary_verified is not True or robot.dmlst_stationary is not True):
        return False
    neighbors = _neighbors(robot, neighbor_messages, current_time, timeout)
    if not _own_path_ready(robot, neighbors) or not _candidate_parent(robot, message.new_parent_id, neighbors):
        return False
    if not record.new_parent_commit_confirmed:
        robot.dmlst_outgoing_transaction = replace(record, new_parent_commit_confirmed=True,
                                                    last_updated_at=current_time)
    return True


def handle_dynamic_handover_release(robot, message, neighbor_messages, current_time, timeout, *, stationary_verified=False):
    """기존 연결 세대와 새 연결의 독립 증거가 wire에 없어 항상 보류한다."""
    return False


def handle_dynamic_handover_release_ack(robot, message, neighbor_messages, current_time, timeout, *, stationary_verified=False):
    """안전한 RELEASE가 아직 없으므로 완료나 이동 제한 해제를 수행하지 않는다."""
    return False


def process_dmlst_handover_message(robot, message, neighbor_messages, current_time, timeout, *, stationary_verified=False):
    """old Parent가 없는 최초 승인과 동적 요청 경로를 분리한다."""
    if getattr(message, 'old_parent_id', None) is None:
        return process_initial_handover_message(robot, message, neighbor_messages, current_time, timeout,
                                                stationary_verified=stationary_verified)
    handlers = {H.REQUEST: handle_dynamic_handover_request, H.ACK: handle_dynamic_handover_ack,
                H.COMMIT: handle_dynamic_handover_commit, H.COMMIT_ACK: handle_dynamic_handover_commit_ack,
                H.RELEASE: handle_dynamic_handover_release, H.RELEASE_ACK: handle_dynamic_handover_release_ack}
    handler = handlers.get(getattr(message, 'message_type', None))
    return False if handler is None else handler(robot, message, neighbor_messages, current_time, timeout,
                                                  stationary_verified=stationary_verified)


def run_dynamic_handover_round(
    robots, comm_range, current_time, timeout, session_id, branch_id, root_id, anchor_id,
    *, stationary_verified_by_robot=None,
):
    """명시적으로 시작된 요청의 이웃 및 Handover snapshot을 동기식으로 전달한다."""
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
    sequences = {r.robot_id: r.dmlst_handover_sequence for r in participants}
    outgoing_neighbors = {r.robot_id: build_robot_dmlst_snapshot(r, current_time) for r in participants}
    neighbors = relay_dmlst_neighbor_broadcast_round(
        participants, outgoing_neighbors, comm_range, current_time, timeout, session_id, branch_id, root_id, anchor_id,
    )
    snapshots = {r.robot_id: tuple(r.dmlst_handover_outbox) for r in participants}
    deliveries = relay_dmlst_handover_broadcast_round(
        participants, snapshots, comm_range, current_time, timeout, session_id, branch_id, root_id, anchor_id,
    )
    for r in participants:
        del r.dmlst_handover_outbox[:len(snapshots[r.robot_id])]
    for r in participants:
        for message in deliveries[r.robot_id]:
            process_dmlst_handover_message(r, message, neighbors[r.robot_id], current_time, timeout,
                                           stationary_verified=stationary_verified_by_robot.get(r.robot_id, False))
    counts = {kind.value: sum(m.message_type == kind for messages in snapshots.values() for m in messages) for kind in H}
    sent = sum(counts.values())
    received = sum(len(messages) for messages in deliveries.values())
    return {
        'participants': len(participants), 'active_outgoing': sum(r.dmlst_outgoing_transaction is not None for r in participants),
        'pending_children': sum(len(r.dmlst_pending_child_ids) for r in participants),
        'confirmed_children': sum(len(r.dmlst_confirmed_child_ids) for r in participants),
        'handover_sent': sent, 'handover_types': counts, 'handover_payload_bytes': sent * DMLST_HANDOVER_BROADCAST_SIZE,
        'handover_received': received, 'handover_received_payload_bytes': received * DMLST_HANDOVER_BROADCAST_SIZE,
        'neighbor_payload_bytes': len(participants) * DMLST_NEIGHBOR_BROADCAST_SIZE,
        'handover_generated': sum(r.dmlst_handover_sequence - sequences[r.robot_id] for r in participants),
    }


# V2는 정상 Robot과 고정 링크의 시험 전제에 한정한다. 전달된 ACK 식별자는
# 인증되지 않으며 실제 Root 경로나 동적 물리 링크를 독립적으로 증명하지 않는다.
def _v2_path_ready(robot, neighbors):
    if robot.robot_id == robot.dmlst_root_id:
        return _own_path_ready(robot, neighbors)
    confirmation = robot.dmlst_parent_confirmation
    if confirmation is None:
        return False
    if confirmation.protocol_version == 1:
        return _own_path_ready(robot, neighbors)
    if (confirmation.protocol_version != 2 or robot.dmlst_parent_valid is not True
            or _lower_parent(robot, neighbors) is None
            or (confirmation.session_id, confirmation.branch_id, confirmation.root_id,
                confirmation.child_id, confirmation.parent_id) != (
                robot.dmlst_session_id, robot.dmlst_branch_id, robot.dmlst_root_id,
                robot.robot_id, robot.dmlst_parent_id)):
        return False
    ack = confirmation.received_commit_ack_v2
    if not isinstance(ack, DMLSTHandoverV2Message):
        return False
    # 과거 연결 생성 ACK는 현재 freshness가 아닌 구조와 저장된 연결 식별을 검사한다.
    m = ack.message
    return (is_dmlst_handover_v2_message_valid(ack, m.timestamp, 0)
            and m.message_type == H.COMMIT_ACK and m.sender_id == confirmation.parent_id
            and m.child_id == confirmation.child_id and m.transaction_id == confirmation.transaction_id
            and (m.session_id, m.branch_id, m.root_id) == (
                confirmation.session_id, confirmation.branch_id, confirmation.root_id))


def _v2_emit(robot, kind, child, old_parent, new_parent, tx, generation, now, evidence=None):
    base = _emit(robot, kind, child, old_parent, new_parent, tx, now)
    return build_dmlst_handover_v2_broadcast(base, generation, evidence)


def _v2_ok(robot, message, kind, now, timeout):
    return (_active(robot) and isinstance(message, DMLSTHandoverV2Message)
            and is_dmlst_handover_v2_message_valid(message, now, timeout,
                robot.dmlst_session_id, robot.dmlst_branch_id, robot.dmlst_root_id)
            and message.message.message_type == kind and message.message.old_parent_id is not None)


def _v2_record_matches(record, message):
    return (record is not None and record.protocol_version == 2
            and record.old_connection_transaction_id == message.old_connection_transaction_id
            and _matching(record, message.message))


def start_dynamic_parent_handover_v2(robot, new_parent_id, neighbor_messages, current_time, timeout, *, stationary_verified=False):
    """승인된 이전 연결을 보존하고 명시적인 V2 transaction을 시작한다."""
    if not _active(robot) or robot.robot_id == robot.dmlst_root_id:
        return False
    if (stationary_verified is not True or robot.dmlst_stationary is not True
            or robot.tree_state != TreeState.LEAF or type(new_parent_id) is not int
            or not 0 <= new_parent_id < 0xffffffff or new_parent_id in (robot.robot_id, robot.dmlst_parent_id)
            or robot.dmlst_outgoing_transaction is not None or robot.dmlst_pending_parent_id is not None
            or robot.dmlst_child_relationships_verified is not True
            or robot.dmlst_unresolved_child_dependency is not False
            or robot.dmlst_confirmed_child_ids or robot.dmlst_pending_child_ids
            or any(d.unresolved for d in robot.dmlst_child_dependency_records.values())):
        return False
    neighbors = _neighbors(robot, neighbor_messages, current_time, timeout)
    if (not _v2_path_ready(robot, neighbors) or not _candidate_parent(robot, new_parent_id, neighbors)
            or any(m.hop_valid and m.recovery_hop > robot.recovery_hop
                   and m.selected_parent_id == robot.robot_id for m in neighbors.values())):
        return False
    confirmation = robot.dmlst_parent_confirmation
    generation = confirmation.transaction_id
    if type(generation) is not int or not 0 <= generation < 0xffffffff:
        return False
    # 번호 실패 전에 유효 범위와 세대 단조성을 확인한다.
    if type(robot.dmlst_next_transaction_id) is not int or not generation < robot.dmlst_next_transaction_id < 0xffffffff:
        return False
    OP, _, Outgoing, _, _, _ = _records()
    tx = robot.allocate_dmlst_transaction_id()
    request = _v2_emit(robot, H.REQUEST, robot.robot_id, robot.dmlst_parent_id, new_parent_id, tx, generation, current_time)
    robot.dmlst_outgoing_transaction = Outgoing(
        robot.dmlst_session_id, robot.dmlst_branch_id, robot.dmlst_root_id, robot.robot_id,
        tx, robot.dmlst_parent_id, new_parent_id, OP.REQUEST_PENDING,
        started_at=current_time, last_updated_at=current_time, last_message_type=H.REQUEST.value,
        protocol_version=2, old_connection_transaction_id=generation, old_parent_confirmation=confirmation,
    )
    robot.dmlst_pending_parent_id = new_parent_id
    add_dmlst_motion_block(robot, dmlst_motion_block_key('outgoing', robot.dmlst_outgoing_transaction))
    robot.dmlst_handover_outbox.append(request)
    return True


def _v2_child_ready(robot, base, neighbors):
    child = neighbors.get(base.child_id)
    return (child is not None and child.stationary is True and child.hop_valid
            and _valid_parent_hop(robot.recovery_hop, robot.recovery_hop_valid)
            and child.recovery_hop > robot.recovery_hop and child.tree_state == TreeState.LEAF
            and child.selected_parent_id == base.old_parent_id and child.pending_parent_id == robot.robot_id
            and child.parent_valid is True and robot.dmlst_outgoing_transaction is None
            and _v2_path_ready(robot, neighbors))


def handle_dynamic_handover_request_v2(robot, message, neighbor_messages, current_time, timeout, *, stationary_verified=False):
    if not _v2_ok(robot, message, H.REQUEST, current_time, timeout):
        return False
    m = message.message
    if (m.new_parent_id != robot.robot_id or stationary_verified is not True or robot.dmlst_stationary is not True
            or not _v2_child_ready(robot, m, _neighbors(robot, neighbor_messages, current_time, timeout))):
        return False
    key = get_dmlst_handover_v2_transaction_key(message)
    record = robot.dmlst_incoming_transactions.get(key)
    if record is not None:
        if not _v2_record_matches(record, message):
            return False
        cached = robot.dmlst_handover_response_cache.get((2, key, H.REQUEST))
        dep = robot.dmlst_child_dependency_records.get(key)
        if cached is None or dep is None or not dep.unresolved or not _matching(dep, m):
            return False
        ack = _v2_emit(robot, H.ACK, m.child_id, m.old_parent_id, m.new_parent_id, m.transaction_id, message.old_connection_transaction_id, current_time)
        robot.dmlst_handover_response_cache[(2, key, H.REQUEST)] = ack
        robot.dmlst_handover_outbox.append(ack)
        return True
    if (key in robot.dmlst_completed_transactions or m.child_id in robot.dmlst_confirmed_child_ids
            or m.child_id in robot.dmlst_pending_child_ids
            or any(d.child_id == m.child_id and d.unresolved for d in robot.dmlst_child_dependency_records.values())):
        return False
    _, IP, _, Incoming, Dependency, _ = _records()
    ack = _v2_emit(robot, H.ACK, m.child_id, m.old_parent_id, m.new_parent_id, m.transaction_id, message.old_connection_transaction_id, current_time)
    record = Incoming(m.session_id, m.branch_id, m.root_id, m.child_id, m.transaction_id,
                      m.old_parent_id, m.new_parent_id, IP.ACKNOWLEDGED, started_at=current_time,
                      last_updated_at=current_time, last_message_type=H.ACK.value, parent_role='NEW',
                      protocol_version=2, old_connection_transaction_id=message.old_connection_transaction_id,
                      received_request_v2=message)
    dependency = Dependency(m.session_id, m.branch_id, m.root_id, m.child_id, m.transaction_id,
                            m.old_parent_id, m.new_parent_id, protocol_version=2)
    robot.dmlst_incoming_transactions[key] = record
    robot.dmlst_child_dependency_records[key] = dependency
    robot.dmlst_pending_child_ids.add(m.child_id)
    add_dmlst_motion_block(robot, dmlst_motion_block_key('incoming', record))
    robot.dmlst_handover_response_cache[(2, key, H.REQUEST)] = ack
    robot.dmlst_handover_outbox.append(ack)
    return True


def handle_dynamic_handover_ack_v2(robot, message, neighbor_messages, current_time, timeout, *, stationary_verified=False):
    if not _v2_ok(robot, message, H.ACK, current_time, timeout):
        return False
    m = message.message
    record = robot.dmlst_outgoing_transaction
    OP, _, _, _, _, _ = _records()
    if (not _v2_record_matches(record, message) or record.phase != OP.REQUEST_PENDING
            or m.child_id != robot.robot_id or robot.dmlst_parent_id != m.old_parent_id
            or robot.dmlst_pending_parent_id != m.new_parent_id or stationary_verified is not True
            or robot.dmlst_stationary is not True):
        return False
    neighbors = _neighbors(robot, neighbor_messages, current_time, timeout)
    if not _v2_path_ready(robot, neighbors) or not _candidate_parent(robot, m.new_parent_id, neighbors):
        return False
    commit = _v2_emit(robot, H.COMMIT, m.child_id, m.old_parent_id, m.new_parent_id, m.transaction_id, message.old_connection_transaction_id, current_time)
    robot.dmlst_outgoing_transaction = replace(record, phase=OP.COMMIT_PENDING, last_updated_at=current_time, last_message_type=H.COMMIT.value, stage_retry_count=0)
    robot.dmlst_handover_outbox.append(commit)
    return True


def handle_dynamic_handover_commit_v2(robot, message, neighbor_messages, current_time, timeout, *, stationary_verified=False):
    if not _v2_ok(robot, message, H.COMMIT, current_time, timeout):
        return False
    m = message.message
    if m.new_parent_id != robot.robot_id or stationary_verified is not True or robot.dmlst_stationary is not True:
        return False
    key = get_dmlst_handover_v2_transaction_key(message)
    record = robot.dmlst_incoming_transactions.get(key)
    if not _v2_record_matches(record, message):
        return False
    neighbors = _neighbors(robot, neighbor_messages, current_time, timeout)
    _, IP, _, _, _, _ = _records()
    if record.phase == IP.COMMITTED:
        dep = robot.dmlst_child_dependency_records.get(key)
        child = neighbors.get(m.child_id)
        if (dep is None or not _matching(dep, m) or dep.protocol_version != 2
                or not dep.unresolved or not dep.connection_confirmed or dep.release_confirmed
                or m.child_id not in robot.dmlst_confirmed_child_ids
                or child is None or child.stationary is not True or not child.hop_valid
                or child.recovery_hop <= robot.recovery_hop or not _v2_path_ready(robot, neighbors)
                or not ((child.selected_parent_id == m.old_parent_id and child.pending_parent_id == robot.robot_id)
                        or (child.selected_parent_id == robot.robot_id and child.parent_valid is True))):
            return False
        ack = _v2_emit(robot, H.COMMIT_ACK, m.child_id, m.old_parent_id, m.new_parent_id, m.transaction_id, message.old_connection_transaction_id, current_time)
        updated = replace(record, sent_commit_ack_v2=ack, last_updated_at=current_time)
        robot.dmlst_incoming_transactions[key] = updated
        robot.dmlst_completed_transactions[key] = updated
        robot.dmlst_handover_response_cache[(2, key, H.COMMIT)] = ack
        robot.dmlst_handover_outbox.append(ack)
        return True
    if not _v2_child_ready(robot, m, neighbors):
        return False
    dependency = robot.dmlst_child_dependency_records.get(key)
    if (record.phase != IP.ACKNOWLEDGED or dependency is None or dependency.protocol_version != 2
            or not _matching(dependency, m) or m.child_id not in robot.dmlst_pending_child_ids):
        return False
    ack = _v2_emit(robot, H.COMMIT_ACK, m.child_id, m.old_parent_id, m.new_parent_id, m.transaction_id, message.old_connection_transaction_id, current_time)
    robot.dmlst_child_dependency_records[key] = replace(dependency, connection_confirmed=True, new_parent_commit_confirmed=True, unresolved=True)
    robot.dmlst_pending_child_ids.remove(m.child_id)
    robot.dmlst_confirmed_child_ids.add(m.child_id)
    add_dmlst_motion_block(robot, dmlst_motion_block_key('dependency', dependency))
    updated = replace(record, phase=IP.COMMITTED, last_updated_at=current_time, last_message_type=H.COMMIT_ACK.value, sent_commit_ack_v2=ack)
    robot.dmlst_incoming_transactions[key] = updated
    remove_dmlst_motion_block(robot, dmlst_motion_block_key('incoming', record))
    robot.dmlst_completed_transactions[key] = updated
    robot.dmlst_handover_response_cache[(2, key, H.COMMIT)] = ack
    robot.dmlst_handover_outbox.append(ack)
    return True


def handle_dynamic_handover_commit_ack_v2(robot, message, neighbor_messages, current_time, timeout, *, stationary_verified=False):
    if not _v2_ok(robot, message, H.COMMIT_ACK, current_time, timeout):
        return False
    m = message.message
    record = robot.dmlst_outgoing_transaction
    OP, _, _, _, _, Confirmation = _records()
    if _v2_record_matches(record, message) and record.phase == OP.RELEASE_PENDING:
        if (m.child_id != robot.robot_id or robot.dmlst_parent_id != m.new_parent_id
                or robot.dmlst_parent_confirmation != record.new_parent_confirmation
                or stationary_verified is not True or robot.dmlst_stationary is not True
                or robot.dmlst_handover_motion_blocked is not True
                or not _v2_path_ready(robot, _neighbors(robot, neighbor_messages, current_time, timeout))):
            return False
        previous = record.received_commit_ack_v2
        if previous is None or message.message.sequence <= previous.message.sequence:
            return False
        evidence = build_dmlst_commit_ack_evidence(message)
        release = _v2_emit(robot, H.RELEASE, m.child_id, m.old_parent_id, m.new_parent_id,
                           m.transaction_id, message.old_connection_transaction_id, current_time, evidence)
        confirmation = replace(record.new_parent_confirmation, received_commit_ack_v2=message)
        robot.dmlst_parent_confirmation = confirmation
        robot.dmlst_outgoing_transaction = replace(
            record, new_parent_confirmation=confirmation, received_commit_ack_v2=message,
            commit_ack_evidence=evidence, evidence_renewal_count=record.evidence_renewal_count + 1,
            last_updated_at=current_time, last_message_type=H.RELEASE.value, stage_retry_count=0,
        )
        # 이전 증거의 미송신 RELEASE만 교체한다. 다른 transaction의 outbox는 유지한다.
        robot.dmlst_handover_outbox[:] = [x for x in robot.dmlst_handover_outbox if not (
            isinstance(x, DMLSTHandoverV2Message) and x.message.message_type == H.RELEASE
            and _v2_record_matches(record, x))]
        robot.dmlst_handover_outbox.append(release)
        return True
    if (not _v2_record_matches(record, message) or record.phase != OP.COMMIT_PENDING
            or m.child_id != robot.robot_id or robot.dmlst_parent_id != m.old_parent_id
            or robot.dmlst_pending_parent_id != m.new_parent_id or stationary_verified is not True
            or robot.dmlst_stationary is not True or robot.dmlst_parent_confirmation != record.old_parent_confirmation):
        return False
    neighbors = _neighbors(robot, neighbor_messages, current_time, timeout)
    if not _v2_path_ready(robot, neighbors) or not _candidate_parent(robot, m.new_parent_id, neighbors):
        return False
    evidence = build_dmlst_commit_ack_evidence(message)
    confirmation = Confirmation(m.session_id, m.branch_id, m.root_id, m.child_id, m.transaction_id,
                                m.new_parent_id, protocol_version=2, received_commit_ack_v2=message)
    # RELEASE 생성도 완료한 후에만 선택 Parent를 변경한다. 실패하면 기존 연결 유지.
    release = _v2_emit(robot, H.RELEASE, m.child_id, m.old_parent_id, m.new_parent_id,
                       m.transaction_id, message.old_connection_transaction_id, current_time, evidence)
    if not is_dmlst_handover_v2_message_valid(release, current_time, timeout):
        return False
    updated = replace(record, phase=OP.RELEASE_PENDING, last_updated_at=current_time,
                      last_message_type=H.RELEASE.value, new_parent_commit_confirmed=True,
                      new_parent_confirmation=confirmation, received_commit_ack_v2=message,
                      commit_ack_evidence=evidence, stage_retry_count=0)
    robot.dmlst_parent_id = m.new_parent_id
    robot.dmlst_parent_valid = True
    robot.dmlst_parent_confirmation = confirmation
    robot.dmlst_pending_parent_id = None
    robot.dmlst_outgoing_transaction = updated
    robot.dmlst_handover_outbox.append(release)
    return True


def handle_dynamic_handover_release_v2(robot, message, neighbor_messages, current_time, timeout, *, stationary_verified=False, static_links_verified=False):
    """정상 Robot·고정 링크 전제에서 명시된 이전 연결 세대만 해제한다."""
    if not _v2_ok(robot, message, H.RELEASE, current_time, timeout):
        return False
    m = message.message
    if (m.old_parent_id != robot.robot_id or stationary_verified is not True
            or static_links_verified is not True or robot.dmlst_stationary is not True):
        return False
    release_key = (m.session_id, m.branch_id, m.root_id, m.child_id, m.old_parent_id,
                   message.old_connection_transaction_id, m.transaction_id)
    done = robot.dmlst_completed_release_records.get(release_key)
    if done is not None:
        if done.new_parent_id != m.new_parent_id or done.protocol_version != 2 or not done.release_completed:
            return False
        if done.release_ack_message is None:
            return False
        # 완료 이력을 바탕으로 새 응답을 생성한다. 의존성 해제는 반복하지 않는다.
        ack = _v2_emit(robot, H.RELEASE_ACK, m.child_id, m.old_parent_id, m.new_parent_id,
                       m.transaction_id, message.old_connection_transaction_id, current_time)
        robot.dmlst_completed_release_records[release_key] = replace(done, release_ack_message=ack)
        robot.dmlst_handover_outbox.append(ack)
        return True
    neighbors = _neighbors(robot, neighbor_messages, current_time, timeout)
    child = neighbors.get(m.child_id)
    if (child is None or child.stationary is not True or not child.hop_valid
            or child.selected_parent_id != m.new_parent_id or child.parent_valid is not True):
        return False
    # 새 Parent를 직접 볼 수 있으면 정지·Root 방향 광고도 확인한다.
    new_parent = neighbors.get(m.new_parent_id)
    if new_parent is not None:
        if (new_parent.stationary is not True or not new_parent.hop_valid
                or new_parent.recovery_hop >= child.recovery_hop
                or (new_parent.sender_id != m.root_id and new_parent.parent_valid is not True)
                or (new_parent.sender_id == m.root_id and new_parent.tree_state != TreeState.ROOT)):
            return False
    dep_key = (m.session_id, m.branch_id, m.root_id, m.child_id, message.old_connection_transaction_id)
    dep = robot.dmlst_child_dependency_records.get(dep_key)
    if (dep is None or (dep.session_id, dep.branch_id, dep.root_id, dep.child_id, dep.new_parent_id, dep.transaction_id) !=
            (m.session_id, m.branch_id, m.root_id, m.child_id, robot.robot_id, message.old_connection_transaction_id)
            or dep.connection_confirmed is not True or dep.unresolved is not True or dep.release_confirmed is True
            or m.child_id not in robot.dmlst_confirmed_child_ids):
        return False
    from .single_junction_sph_dfs_environment import DMLSTCompletedReleaseRecord
    ack = _v2_emit(robot, H.RELEASE_ACK, m.child_id, m.old_parent_id, m.new_parent_id, m.transaction_id, message.old_connection_transaction_id, current_time)
    completed = DMLSTCompletedReleaseRecord(m.session_id, m.branch_id, m.root_id, m.child_id, m.old_parent_id,
                                            message.old_connection_transaction_id, m.transaction_id, m.new_parent_id,
                                            release_completed=True, release_ack_message=ack)
    updated = replace(dep, unresolved=False, release_confirmed=True, release_transaction_id=m.transaction_id,
                      release_confirmation_message=message)
    incoming = robot.dmlst_incoming_transactions.get(dep_key)
    if incoming is not None:
        if (incoming.child_id != dep.child_id or incoming.transaction_id != dep.transaction_id
                or incoming.new_parent_id != robot.robot_id):
            return False
        _, IP, _, _, _, _ = _records()
        incoming = replace(incoming, phase=IP.RELEASED, last_updated_at=current_time)
    robot.dmlst_child_dependency_records[dep_key] = updated
    if incoming is not None:
        robot.dmlst_incoming_transactions[dep_key] = incoming
        robot.dmlst_completed_transactions[dep_key] = incoming
    if not any(d.child_id == m.child_id and d.unresolved and d.connection_confirmed
               for d in robot.dmlst_child_dependency_records.values()):
        robot.dmlst_confirmed_child_ids.discard(m.child_id)
    robot.dmlst_completed_release_records[release_key] = completed
    remove_dmlst_motion_block(robot, dmlst_motion_block_key('dependency', dep))
    robot.dmlst_handover_outbox.append(ack)
    return True


def handle_dynamic_handover_release_ack_v2(robot, message, neighbor_messages, current_time, timeout, *, stationary_verified=False):
    if not _v2_ok(robot, message, H.RELEASE_ACK, current_time, timeout):
        return False
    m = message.message
    record = robot.dmlst_outgoing_transaction
    OP, _, _, _, _, _ = _records()
    if (not _v2_record_matches(record, message) or record.phase != OP.RELEASE_PENDING
            or m.child_id != robot.robot_id or robot.dmlst_parent_id != m.new_parent_id
            or robot.dmlst_parent_confirmation != record.new_parent_confirmation
            or stationary_verified is not True or robot.dmlst_stationary is not True):
        return False
    if not _v2_path_ready(robot, _neighbors(robot, neighbor_messages, current_time, timeout)):
        return False
    key = get_dmlst_handover_v2_transaction_key(message)
    robot.dmlst_completed_transactions[key] = replace(record, phase=OP.COMPLETED,
                                                       old_parent_release_confirmed=True, last_updated_at=current_time)
    robot.dmlst_outgoing_transaction = None
    robot.dmlst_pending_parent_id = None
    # 해당 outgoing 제한만 제거한다. 다른 transaction·Child의 제한은 유지한다.
    remove_dmlst_motion_block(robot, dmlst_motion_block_key('outgoing', record))
    return True


def process_dmlst_handover_message_v2(robot, message, neighbor_messages, current_time, timeout, *, stationary_verified=False, static_links_verified=False):
    if not isinstance(message, DMLSTHandoverV2Message):
        return False
    handlers = {H.REQUEST: handle_dynamic_handover_request_v2, H.ACK: handle_dynamic_handover_ack_v2,
                H.COMMIT: handle_dynamic_handover_commit_v2, H.COMMIT_ACK: handle_dynamic_handover_commit_ack_v2,
                H.RELEASE: handle_dynamic_handover_release_v2, H.RELEASE_ACK: handle_dynamic_handover_release_ack_v2}
    handler = handlers.get(message.message.message_type)
    if handler is None:
        return False
    if message.message.message_type == H.RELEASE:
        return handler(robot, message, neighbor_messages, current_time, timeout,
                       stationary_verified=stationary_verified, static_links_verified=static_links_verified)
    return handler(robot, message, neighbor_messages, current_time, timeout, stationary_verified=stationary_verified)


def run_dynamic_handover_round_v2(
    robots, comm_range, current_time, timeout, session_id, branch_id, root_id, anchor_id,
    *, stationary_verified_by_robot=None, static_links_verified_by_robot=None, retry_interval=None,
    transaction_timeout=None, max_total_retries=None, max_stage_retries=None, line_of_sight=None,
):
    """동기 snapshot과 별도 V1/V2 broadcast. 새 응답은 다음 round에 송신된다."""
    _validate_session(session_id, branch_id, root_id)
    robots = tuple(robots)
    if len({r.robot_id for r in robots}) != len(robots):
        raise ValueError('duplicate robot ID')
    participants = tuple(r for r in robots if _is_participant(r, session_id, branch_id, root_id, anchor_id))
    if sum(r.robot_id == root_id for r in participants) != 1:
        raise ValueError('active root MARKER is required')
    stationary_verified_by_robot = {} if stationary_verified_by_robot is None else stationary_verified_by_robot
    static_links_verified_by_robot = {} if static_links_verified_by_robot is None else static_links_verified_by_robot
    for mapping in (stationary_verified_by_robot, static_links_verified_by_robot):
        if not isinstance(mapping, dict) or any(type(v) is not bool for v in mapping.values()):
            raise TypeError('verification must be a dict of bool')
    _validate_handover_limits(current_time, retry_interval, transaction_timeout, max_total_retries, max_stage_retries)
    outgoing_neighbors = {r.robot_id: build_robot_dmlst_snapshot(r, current_time) for r in participants}
    neighbors = relay_dmlst_neighbor_broadcast_round(
        participants, outgoing_neighbors, comm_range, current_time, timeout,
        session_id, branch_id, root_id, anchor_id, line_of_sight=line_of_sight)
    retries = 0
    if retry_interval is not None:
        for r in participants:
            retries += prepare_dmlst_handover_retransmission(
                r, neighbors[r.robot_id], current_time, timeout, retry_interval,
                stationary_verified=stationary_verified_by_robot.get(r.robot_id, False),
                transaction_timeout=transaction_timeout, max_total_retries=max_total_retries,
                max_stage_retries=max_stage_retries,
            ) is not None
    # RELEASE가 대기 중이면 현재 새 Parent와 원래 증거의 freshness를 재확인한다.
    snapshots = {}
    for r in participants:
        sent = []
        for msg in r.dmlst_handover_outbox:
            if isinstance(msg, DMLSTHandoverV2Message) and msg.message.message_type == H.RELEASE:
                record = r.dmlst_outgoing_transaction
                OP, _, _, _, _, _ = _records()
                if (not is_dmlst_handover_v2_message_valid(msg, current_time, timeout, session_id, branch_id, root_id)
                        or not _v2_record_matches(record, msg) or record.phase != OP.RELEASE_PENDING
                        or r.dmlst_parent_id != msg.message.new_parent_id
                        or r.dmlst_parent_confirmation != record.new_parent_confirmation
                        or record.received_commit_ack_v2 is None
                        or record.commit_ack_evidence != msg.commit_ack_evidence
                        or build_dmlst_commit_ack_evidence(record.received_commit_ack_v2) != record.commit_ack_evidence
                        or stationary_verified_by_robot.get(r.robot_id, False) is not True
                        or r.dmlst_stationary is not True or r.dmlst_handover_motion_blocked is not True
                        or not _v2_path_ready(r, _neighbors(r, neighbors[r.robot_id], current_time, timeout))):
                    continue
            if isinstance(msg, (DMLSTHandoverMessage, DMLSTHandoverV2Message)):
                sent.append(msg)
        snapshots[r.robot_id] = tuple(sent)
    v1 = {rid: tuple(m for m in messages if isinstance(m, DMLSTHandoverMessage)) for rid, messages in snapshots.items()}
    v2 = {rid: tuple(m for m in messages if isinstance(m, DMLSTHandoverV2Message)) for rid, messages in snapshots.items()}
    deliveries1 = relay_dmlst_handover_broadcast_round(
        participants, v1, comm_range, current_time, timeout, session_id, branch_id,
        root_id, anchor_id, line_of_sight=line_of_sight)
    deliveries2 = relay_dmlst_handover_v2_broadcast_round(
        participants, v2, comm_range, current_time, timeout, session_id, branch_id,
        root_id, anchor_id, line_of_sight=line_of_sight)
    for r in participants:
        # 전송 보류 메시지는 남기고 송신 시도한 객체만 제거한다.
        _mark_handover_send_attempt(r, snapshots[r.robot_id], current_time)
        for msg in snapshots[r.robot_id]:
            r.dmlst_handover_outbox.remove(msg)
    for r in participants:
        for msg in deliveries1[r.robot_id]:
            # V1이 V2 진행 중인 같은 transaction에 영향을 주지 못하게 한다.
            record = r.dmlst_outgoing_transaction
            if record is not None and record.protocol_version == 2 and _matching(record, msg):
                continue
            incoming = r.dmlst_incoming_transactions.get(get_dmlst_handover_transaction_key(msg))
            if incoming is not None and incoming.protocol_version == 2:
                continue
            process_dmlst_handover_message(r, msg, neighbors[r.robot_id], current_time, timeout,
                                           stationary_verified=stationary_verified_by_robot.get(r.robot_id, False))
        for msg in deliveries2[r.robot_id]:
            process_dmlst_handover_message_v2(r, msg, neighbors[r.robot_id], current_time, timeout,
                                              stationary_verified=stationary_verified_by_robot.get(r.robot_id, False),
                                              static_links_verified=static_links_verified_by_robot.get(r.robot_id, False))
    # 같은 round에서 도착한 정상 응답을 먼저 처리한 뒤 경계를 적용한다.
    for r in participants:
        _fail_expired_handover(r, current_time, retry_interval, transaction_timeout, max_total_retries, max_stage_retries, timeout)
    count1 = sum(map(len, v1.values()))
    count2 = sum(map(len, v2.values()))
    received1 = sum(map(len, deliveries1.values()))
    received2 = sum(map(len, deliveries2.values()))
    return {
        'participants': len(participants), 'v1_sent': count1, 'v2_sent': count2,
        'failed_outgoing': sum(r.dmlst_outgoing_transaction is not None and r.dmlst_outgoing_transaction.phase.value == 'FAILED' for r in participants),
        'v1_payload_bytes': count1 * DMLST_HANDOVER_BROADCAST_SIZE,
        'v2_payload_bytes': count2 * DMLST_HANDOVER_V2_BROADCAST_SIZE,
        'received_payload_bytes': received1 * DMLST_HANDOVER_BROADCAST_SIZE + received2 * DMLST_HANDOVER_V2_BROADCAST_SIZE,
        'neighbor_payload_bytes': len(participants) * DMLST_NEIGHBOR_BROADCAST_SIZE,
        'v1_types': {kind.value: sum(m.message_type == kind for messages in v1.values() for m in messages) for kind in H},
        'v2_types': {kind.value: sum(m.message.message_type == kind for messages in v2.values() for m in messages) for kind in H},
        'active_outgoing': sum(r.dmlst_outgoing_transaction is not None for r in participants),
        'handover_retries': retries,
        'v2_completed_transactions': sum(
            1 for r in participants for record in r.dmlst_completed_transactions.values()
            if record.protocol_version == 2 and record.child_id == r.robot_id
            and record.phase.value == 'COMPLETED'
        ),
        'pending_children': sum(len(r.dmlst_pending_child_ids) for r in participants),
        'confirmed_children': sum(len(r.dmlst_confirmed_child_ids) for r in participants),
    }


def _retry_time_valid(current_time, retry_interval):
    for value in (current_time, retry_interval):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError('retry time and interval must be finite numbers')
        try:
            if not math.isfinite(value):
                raise ValueError('retry time and interval must be finite numbers')
        except OverflowError as exc:
            raise ValueError('retry time and interval must be finite numbers') from exc
    if retry_interval <= 0:
        raise ValueError('retry interval must be positive')


def _validate_handover_limits(current_time, retry_interval, transaction_timeout, max_total_retries, max_stage_retries):
    # 제한 기본값 None은 기존 무제한 동작과의 호환을 뜻한다.
    _retry_time_valid(current_time, retry_interval if retry_interval is not None else 1)
    if transaction_timeout is not None:
        _retry_time_valid(current_time, transaction_timeout)
    for limit in (max_total_retries, max_stage_retries):
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError('retry limits must be nonnegative integers')
    if retry_interval is None and (max_total_retries is not None or max_stage_retries is not None):
        raise ValueError('retry limits require a retry interval')


def _outgoing_item_matches(robot, record, item):
    base = item.message if isinstance(item, DMLSTHandoverV2Message) else item
    if not isinstance(base, DMLSTHandoverMessage) or base.sender_id != robot.robot_id:
        return False
    if isinstance(item, DMLSTHandoverV2Message):
        return _v2_record_matches(record, item)
    return record.protocol_version == 1 and _matching(record, base)


def _fail_expired_handover(robot, current_time, retry_interval, transaction_timeout, max_total_retries, max_stage_retries, message_timeout=None):
    """응답 처리 후에만 호출한다. 한도는 마지막 송신의 응답 대기 간격 이후 적용한다."""
    record = robot.dmlst_outgoing_transaction
    OP, _, _, _, _, _ = _records()
    if record is None or record.phase not in (OP.REQUEST_PENDING, OP.COMMIT_PENDING, OP.RELEASE_PENDING):
        return None
    if (record.started_at is None or current_time < record.started_at
            or (record.last_sent_at is not None and current_time < record.last_sent_at)
            or (record.last_updated_at is not None and current_time < record.last_updated_at)):
        return None
    reason = None
    if transaction_timeout is not None and current_time - record.started_at >= transaction_timeout:
        reason = 'TRANSACTION_TIMEOUT'
    elif retry_interval is not None and record.last_sent_at is not None and current_time - record.last_sent_at >= retry_interval:
        # 아직 송신하지 않은 현재 단계 메시지에는 응답 기회를 부여한다.
        if any(_outgoing_item_matches(robot, record, item) and
               (message_timeout is None or 0 <= current_time - (item.message if isinstance(item, DMLSTHandoverV2Message) else item).timestamp <= message_timeout)
               for item in robot.dmlst_handover_outbox):
            return None
        if max_total_retries is not None and record.retry_count >= max_total_retries:
            reason = 'TOTAL_RETRY_LIMIT'
        elif max_stage_retries is not None and record.stage_retry_count >= max_stage_retries:
            reason = 'STAGE_RETRY_LIMIT'
    if reason is None:
        return None
    robot.dmlst_outgoing_transaction = replace(record, phase=OP.FAILED, failure_reason=reason,
        failed_at=current_time, commit_outcome_uncertain=record.phase != OP.REQUEST_PENDING)
    robot.dmlst_handover_outbox[:] = [item for item in robot.dmlst_handover_outbox
                                       if not _outgoing_item_matches(robot, record, item)]
    refresh_dmlst_handover_motion_block(robot)
    return reason


def prepare_dmlst_handover_retransmission(robot, neighbor_messages, current_time, timeout, retry_interval, *, stationary_verified=False, transaction_timeout=None, max_total_retries=None, max_stage_retries=None):
    """동일 transaction을 재송신 대기시킨다. 연결 승인이나 의존성 해제를 수행하지 않는다.

    last_sent_at은 실제 round 송신 시도 시 기록하고 retry_count는 총 재생성 횟수,
    stage_retry_count는 현재 단계 횟수다. 자동 재시도 한도·timeout 복구는 없다.
    """
    _validate_handover_limits(current_time, retry_interval, transaction_timeout, max_total_retries, max_stage_retries)
    if not _active(robot) or stationary_verified is not True or robot.dmlst_stationary is not True:
        return None
    record = robot.dmlst_outgoing_transaction
    if record is None:
        return None
    OP, _, _, _, _, _ = _records()
    if record.phase not in (OP.REQUEST_PENDING, OP.COMMIT_PENDING, OP.RELEASE_PENDING):
        return None
    if record.last_updated_at is not None and current_time < record.last_updated_at:
        return None
    if record.started_at is not None and (current_time < record.started_at or
            (transaction_timeout is not None and current_time - record.started_at >= transaction_timeout)):
        return None
    last = record.last_sent_at if record.last_sent_at is not None else record.started_at
    if last is None or current_time < last or current_time - last < retry_interval:
        return None
    if ((max_total_retries is not None and record.retry_count >= max_total_retries)
            or (max_stage_retries is not None and record.stage_retry_count >= max_stage_retries)):
        return None
    neighbors = _neighbors(robot, neighbor_messages, current_time, timeout)
    if record.protocol_version == 1:
        # 최초 승인에 한해 지원한다. V1 동적 RELEASE는 계속 보류한다.
        if record.old_parent_id is not None or record.phase == OP.RELEASE_PENDING or _lower_parent(robot, neighbors) is None:
            return None
        kind = H.REQUEST if record.phase == OP.REQUEST_PENDING else H.COMMIT
    elif record.protocol_version == 2:
        if not _v2_path_ready(robot, neighbors):
            return None
        if record.phase == OP.RELEASE_PENDING:
            if record.new_parent_confirmation != robot.dmlst_parent_confirmation or record.received_commit_ack_v2 is None:
                return None
            evidence = record.commit_ack_evidence
            if evidence is None or evidence != build_dmlst_commit_ack_evidence(record.received_commit_ack_v2):
                return None
            # 실제 ACK가 만료되면 새 Parent에 동일 COMMIT의 재확인을 요청한다.
            kind = H.RELEASE if 0 <= current_time - evidence.original_timestamp <= timeout else H.COMMIT
        else:
            if not _candidate_parent(robot, record.new_parent_id, neighbors):
                return None
            kind = H.REQUEST if record.phase == OP.REQUEST_PENDING else H.COMMIT
    else:
        return None
    # 이미 대기 중인 같은 작업의 유효 메시지는 중복 생성하지 않는다.
    stale = []
    for item in robot.dmlst_handover_outbox:
        base = item.message if isinstance(item, DMLSTHandoverV2Message) else item
        if not _outgoing_item_matches(robot, record, item):
            continue
        if base.message_type == kind:
            if 0 <= current_time - base.timestamp <= timeout:
                return None
            if current_time >= base.timestamp:
                stale.append(item)
            else:
                return None
    for item in stale:
        robot.dmlst_handover_outbox.remove(item)
    if record.protocol_version == 2:
        evidence = record.commit_ack_evidence if kind == H.RELEASE else None
        message = _v2_emit(robot, kind, record.child_id, record.old_parent_id, record.new_parent_id,
                           record.transaction_id, record.old_connection_transaction_id, current_time, evidence)
        if record.phase == OP.RELEASE_PENDING and kind == H.COMMIT:
            # 만료된 동일 transaction의 RELEASE만 제거한다. 타 작업은 보존한다.
            robot.dmlst_handover_outbox[:] = [x for x in robot.dmlst_handover_outbox if not (
                isinstance(x, DMLSTHandoverV2Message) and x.message.message_type == H.RELEASE
                and _v2_record_matches(record, x))]
    else:
        message = _emit(robot, kind, record.child_id, None, record.new_parent_id, record.transaction_id, current_time)
    robot.dmlst_outgoing_transaction = replace(record, retry_count=record.retry_count + 1,
                                                stage_retry_count=record.stage_retry_count + 1,
                                                last_message_type=kind.value)
    robot.dmlst_handover_outbox.append(message)
    return kind


def _mark_handover_send_attempt(robot, messages, current_time):
    """자신의 transaction에 해당하는 snapshot의 송신 시도 시간만 기록한다."""
    record = robot.dmlst_outgoing_transaction
    if record is None:
        return
    for item in messages:
        base = item.message if isinstance(item, DMLSTHandoverV2Message) else item
        version = 2 if isinstance(item, DMLSTHandoverV2Message) else 1
        if (isinstance(base, DMLSTHandoverMessage) and version == record.protocol_version
                and base.sender_id == robot.robot_id and _matching(record, base)
                and base.message_type in (H.REQUEST, H.COMMIT, H.RELEASE)):
            robot.dmlst_outgoing_transaction = replace(record, last_sent_at=current_time, last_message_type=base.message_type.value)
            return
