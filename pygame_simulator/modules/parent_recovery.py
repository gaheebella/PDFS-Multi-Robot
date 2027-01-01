"""Transfer a completed DFS subtree to its incoming Branch's existing Recovery."""
from dataclasses import replace

from .backtracking_shepherd import release_robot_to_normal
from .communication import RecoveryMessageType, build_recovery_broadcast, relay_recovery_broadcast_round
from .recovery_boundary import stop_static_boundary_motion
from .recovery_junction import recovery_motion_owners
from .utils import simulation_event


def parent_event(session, event, **details):
    scope = session.recovery_filter_context
    fields = ' '.join(f'{key}={value}' for key, value in details.items())
    simulation_event(f'[{event}] child={session.parent_link_child} parent={session.junction_id} '
                     f'branch={scope.branch_id} root={scope.root_marker_id} session={session.session_id} {fields}')


def parent_blocked(session, reason):
    if session.parent_link_blocked != reason:
        session.parent_link_blocked = reason
        parent_event(session, 'ParentRecoveryBlocked', reason=reason)


def probe_paths(scope, nodes, required, *, now, comm_range, timeout, line_of_sight,
                child_sources=frozenset()):
    """Root-origin radio rounds, with no Anchor relay or position-based membership.

    Only keep intermediate relays on the return paths of scoped participants.
    Probe packets never enter the RMM or recruitment inboxes.
    """
    root = scope.root_marker_id
    fields = dict(anchor_id=scope.anchor_id, marker_id=root, branch_id=scope.branch_id,
                  filter_epoch=scope.filter_epoch, exploration_session_id=scope.exploration_session_id,
                  recovery_session_id=scope.recovery_session_id)
    outgoing = {root: build_recovery_broadcast(
        **fields, sender_id=root, origin_sender_id=root, sequence=0, timestamp=now,
        message_type=RecoveryMessageType.PARENT_LINK_PROBE, filter_hop=None,
        recruitment_hop=None, recovery_hop=None, rmm_received=False)}
    predecessor = {root: None}
    # One additional local broadcast from the child Markers and Branch
    # participants can reach NORMALs missed by the Anchor's marking pass.
    # A newly heard NORMAL cannot recursively enlarge the child domain.
    while outgoing and (not required <= predecessor.keys() or child_sources & outgoing.keys()):
        deliveries = relay_recovery_broadcast_round(
            nodes, outgoing, comm_range, now, timeout, positions_stable=True,
            line_of_sight=lambda a, b: line_of_sight(a, b) and line_of_sight(b, a), **fields)
        outgoing = {}
        for rid, packets in deliveries.items():
            if rid != root and any(packet.sender_id in child_sources for packet in packets):
                required.add(rid)
            if not packets or rid in predecessor:
                continue
            predecessor[rid] = packets[0].sender_id
            outgoing[rid] = replace(packets[0], sender_id=rid)
    if not required <= predecessor.keys():
        raise ValueError('PARENT_RADIO_PATH_PENDING')
    accepted = set()
    for rid in required:
        while rid != root and rid not in accepted:
            accepted.add(rid)
            rid = predecessor[rid]
    return frozenset(accepted)


def confirm_parent_paths(session, by_id, **radio):
    """Recheck the held path with the bound session before Anchor motion."""
    root = session.recovery_filter_context.root_marker_id
    marker = by_id[root]
    if (marker.role != 'MARKER' or not marker.role_frozen
            or marker.role_branch != session.recovery_filter_context.branch_id):
        raise ValueError('PARENT_MARKER_UNAVAILABLE')
    ids = session.parent_link_ids
    probe_paths(session.recovery_filter_context, [by_id[rid] for rid in sorted(ids | {root})],
                set(ids), **radio)
    for rid in session.parent_link_relay_ids:
        robot = by_id[rid]
        if robot.role == 'RELAY':
            robot.relay_anchor = None
            robot.relay_index = -1
        release_robot_to_normal(robot)
        stop_static_boundary_motion(robot)


def prepare_parent_transfer(child, parent, states, active, completed, swarm, by_id, **radio):
    """Read-only preflight. Preserve every old controller until the entire transfer can commit."""
    root = parent.recovery_filter_context.root_marker_id
    owners = recovery_motion_owners(active, swarm)
    if root in owners or not by_id[root].role_frozen:
        raise ValueError('PARENT_MARKER_UNAVAILABLE')
    sources = [s for s in active.values() if s.junction_id == child and not s.retired]
    source_ids = {s.session_id for s in sources}
    foreign = {rid for rid, owner in owners.items() if owner not in source_ids}
    markers = {state['marker_id'] for state in states.values()}
    if len(markers) != len(states) or root in markers:
        raise ValueError('INVALID_CHILD_MARKER_ROSTER')
    required = markers | (owners.keys() - foreign)
    child_sources = set(markers)
    observed = set(parent.observed_branch_ids)
    for bid, state in states.items():
        marker = by_id.get(state['marker_id'])
        if marker is None or marker.role != 'MARKER' or marker.role_branch != bid:
            raise ValueError('CHILD_MARKER_UNAVAILABLE')
        for field in ('initial_shepherd_ids', 'progressive_shepherd_ids', 'backtrack_shepherd_ids'):
            for rid in state.get(field, ()):
                robot = by_id.get(rid)
                if robot is not None and robot.role == 'SHEPHERD' and robot.role_branch == bid:
                    required.add(rid)
                elif robot is not None and robot.role == 'NORMAL':
                    observed.add(rid)
    for session in (*sources, *completed.values()):
        if session.junction_id != child or session.transferred_to_parent_session_id is not None:
            continue
        observed.update(session.observed_branch_ids)
        observed.update(session.initial_backtracking_shepherd_ids)
        if session.junction_handoff.robot_id is not None:
            observed.add(session.junction_handoff.robot_id)
        observed.update(session.target_membership)
        observed.update(session.parent_link_ids)
        ledger = session.recovery_completion_ledger
        if ledger is not None:
            observed.update(ledger.target_ids)
            if not session.retired:
                required.update(ledger.target_ids - ledger.arrived_ids)
        if not session.retired and session.bfs_runtime is not None:
            required.update(session.bfs_runtime.active_ids | session.bfs_runtime.junction_approach_ids)
            child_sources.update(session.bfs_runtime.active_ids)
    for rid in observed - foreign - {root}:
        robot = by_id.get(rid)
        if robot is not None and (robot.role in ('NORMAL', 'RELAY', 'PEBBLE', 'BREADCRUMB')
                                  or (robot.role == 'SHEPHERD' and not robot.role_frozen)):
            required.add(rid)
    if required & foreign or root in required or not required <= by_id.keys():
        raise ValueError('CHILD_OWNERSHIP_CONFLICT')
    for rid in required:
        robot = by_id[rid]
        if (robot.role not in ('NORMAL', 'SHEPHERD', 'MARKER', 'RELAY', 'PEBBLE', 'BREADCRUMB')
                or (robot.role == 'MARKER' and rid not in markers)
                or (robot.recovery_boundary_static_hold and robot.recovery_boundary_session_id not in source_ids)):
            raise ValueError('FOREIGN_ROLE_HOLD')
    nodes = [r for r in swarm if r.robot_id in required or r.robot_id == root
             or (r.robot_id not in foreign and r.role == 'NORMAL' and not r.role_frozen)]
    accepted = probe_paths(parent.recovery_filter_context, nodes, required,
                           child_sources=child_sources, **radio)
    return sources, accepted


def commit_parent_transfer(parent, states, sources, accepted, active, completed, by_id):
    """One simulation substep, with no scheduler or integration between owners."""
    parent.parent_link_ids = accepted
    parent.parent_link_relay_ids = frozenset(
        rid for rid in accepted if by_id[rid].role in ('RELAY', 'BREADCRUMB', 'PEBBLE'))
    parent_event(parent, 'ParentRecoveryHandoffStart', count=len(accepted))
    parent_event(parent, 'ParentRecoveryRootSelected')
    for old in sources:
        old.transferred_to_parent_session_id = parent.session_id
        old.dmlst_recovery_runtime_active = False
        old.retired = True
        old.bfs_commands.clear()
        old.dmlst_recovery_motion_decisions.clear()
        old.reclosure_corrections.clear()
        old.branch_state.update(static_boundary_hold_active=False, static_boundary_ids=frozenset(),
                                transferred_to_parent_session_id=parent.session_id)
        completed[old.key] = active.pop(old.key)
        parent_event(parent, 'ParentRecoverySessionTransferred', previous=old.session_id,
                     count=len(accepted & (set(old.target_membership) | {old.recovery_marking_context.root_id})))
    active[parent.key] = parent
    for state in states.values():
        state['marker_released'] = True
    markers = shepherds = 0
    for rid in accepted:
        robot = by_id[rid]
        markers += robot.role == 'MARKER'
        shepherds += robot.role == 'SHEPHERD'
        robot.recovery_boundary_static_hold = False
        if rid not in parent.parent_link_relay_ids and (robot.role != 'NORMAL' or robot.role_frozen):
            release_robot_to_normal(robot)
        robot.recovery_target_basis = frozenset()
        robot.dmlst_recruitment_hold_stationary = False
        robot.parent_link_session_id = parent.session_id
        stop_static_boundary_motion(robot)
    parent_event(parent, 'ParentRecoveryMarkerReleased', count=markers)
    parent_event(parent, 'ParentRecoveryShepherdReleased', count=shepherds)
