"""Continuous, local-only DMLST recovery control rounds.

This module is intentionally separate from initial-tree construction.  It does
not call ``run_dmlst_initial_tree_round`` or mutate a Parent selection directly:
an improved Parent is only requested through the V2 make-before-break handover.
All decisions use the receiver's current direct DMLST broadcasts; a complete
swarm graph is never used as a Robot input.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from .communication import relay_dmlst_neighbor_broadcast_round
from .dmlst import (
    _is_participant, _valid_parent_hop, _validate_session,
    build_robot_dmlst_snapshot, compute_children_count, get_valid_dmlst_neighbors,
)
from .robot_fsm import TreeState, TreeTransitionInformation, check_tree_state_transition


@dataclass(frozen=True)
class DynamicMotionDecision:
    """Locally gated command; callers may later copy it into Robot's command field."""

    allowed: bool
    dmlst_command_velocity_local: tuple[float, float]
    reason: str


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _participants(robots, session_id, branch_id, root_id, anchor_id):
    participants = tuple(
        robot for robot in robots
        if (_is_participant(robot, session_id, branch_id, root_id, anchor_id)
            # Legacy DMLST has no conditional-recruitment session.  In the
            # Seed Filter route, only the immutable target set may enter the
            # Tree; a Filter-only Robot cannot become a connection relay.
            and (getattr(robot, 'conditional_recruitment_session_id', None) != session_id
                 or robot.robot_id == root_id
                 or (getattr(robot, 'recovery_target_member', False)
                     and getattr(robot, 'recovery_target_session_id', None) == session_id)))
    )
    if sum(robot.robot_id == root_id for robot in participants) != 1:
        raise ValueError('active root MARKER is required')
    return participants


def _root_path_neighbor(message, root_id):
    """Accept only a fresh lower-Hop advertisement with a claimed Root path.

    Strictly decreasing Hop prevents local cycles.  Recomputing from current
    broadcasts (rather than retaining a former value) propagates Root loss and
    avoids count-to-infinity growth after a link break.
    """
    if not message.hop_valid:
        return False
    if message.sender_id == root_id:
        return (message.recovery_hop == 0 and message.tree_state == TreeState.ROOT)
    return message.parent_valid is True and message.tree_state != TreeState.UNDECIDED


def _dynamic_hop(robot, messages, root_id):
    if robot.robot_id == root_id:
        return 0, True
    candidates = [message.recovery_hop for message in messages
                  if _root_path_neighbor(message, root_id)
                  and _valid_parent_hop(message.recovery_hop, True)
                  # A fresh advertisement must strictly improve this Robot's
                  # last valid distance.  Equal/higher mutual claims cannot
                  # resurrect a disconnected cycle or count to infinity.
                  and (not robot.recovery_hop_valid or message.recovery_hop < robot.recovery_hop)]
    return (min(candidates) + 1, True) if candidates else (float('inf'), False)


def _parent_candidates(robot, messages):
    if not _valid_parent_hop(robot.recovery_hop, robot.recovery_hop_valid):
        return ()
    return tuple(message for message in messages
                 if _root_path_neighbor(message, robot.dmlst_root_id)
                 and message.recovery_hop < robot.recovery_hop)


def _candidate_signature(candidates):
    # Algorithm-2 defers when the *neighbor set* changes.  A score update in
    # the same stable set is not a topology change and remains eligible for the
    # probabilistic ChildrenCount comparison in this round.
    return tuple(sorted((message.sender_id, int(message.recovery_hop))
                        for message in candidates))


def _choose_parent(candidates, probability, rng):
    if not candidates:
        return None
    highest = max(message.children_count for message in candidates)
    best = sorted(message.sender_id for message in candidates if message.children_count == highest)
    if len(best) == 1:
        return best[0]
    if rng is None or not callable(getattr(rng, 'random', None)):
        raise ValueError('an injected RNG is required for a dynamic tie')
    return best[0] if rng.random() < probability else None


def _own_parent_path_valid(robot, messages):
    if robot.robot_id == robot.dmlst_root_id:
        return robot.role == 'MARKER' and robot.recovery_hop_valid and robot.recovery_hop == 0
    if robot.dmlst_parent_id is None or robot.dmlst_parent_valid is not True:
        return False
    return any(message.sender_id == robot.dmlst_parent_id for message in _parent_candidates(robot, messages))


def _has_unresolved_child(robot):
    return (bool(robot.dmlst_confirmed_child_ids) or bool(robot.dmlst_pending_child_ids)
            or any(record.unresolved for record in robot.dmlst_child_dependency_records.values()))


def _update_tree_state(robot, messages):
    unresolved = _has_unresolved_child(robot)
    parent_path = _own_parent_path_valid(robot, messages)
    information = TreeTransitionInformation(
        dmlst_active=True,
        is_root=robot.robot_id == robot.dmlst_root_id,
        recovery_hop_valid=robot.recovery_hop_valid is True,
        selected_parent_locally_valid=parent_path,
        parent_connection_confirmed=(robot.robot_id == robot.dmlst_root_id or
                                     (parent_path and robot.dmlst_parent_valid is True
                                      and robot.dmlst_parent_confirmation is not None)),
        child_relationships_verified=not unresolved,
        # Algorithm 1 potential children make this Robot stationary too.
        selected_child_count=robot.dmlst_children_count,
        confirmed_child_count=len(robot.dmlst_confirmed_child_ids),
        pending_child_count=len(robot.dmlst_pending_child_ids),
        unresolved_child_dependency=unresolved,
    )
    robot.tree_state = check_tree_state_transition(robot.tree_state, information)
    robot.dmlst_child_relationships_verified = not unresolved
    robot.dmlst_unresolved_child_dependency = unresolved
    robot.dmlst_dynamic_path_valid = parent_path
    return parent_path, unresolved


def _motion_decision(robot, path_valid, unresolved, navigation_command):
    blocked = bool(getattr(robot, 'dmlst_handover_motion_blocked', False))
    # Filter Recovery sessions add constraints without relaxing any existing
    # Tree/Hop/Child/Parent/Handover gate below.  A Filter-recruited mobile
    # member must be an immutable Recovery target and retain its direct RMM receipt
    # for this exact DMLST Recovery session; legacy DMLST sessions have no
    # conditional-recruitment session and preserve their existing behaviour.
    if getattr(robot, 'recovery_boundary_hold', False):
        return DynamicMotionDecision(False, (0.0, 0.0), 'RECOVERY_BOUNDARY_HOLD')
    filter_recovery_session = getattr(robot, 'conditional_recruitment_session_id', None)
    if filter_recovery_session == getattr(robot, 'dmlst_session_id', None):
        if not (getattr(robot, 'recovery_target_member', False)
                and getattr(robot, 'recovery_target_session_id', None) == filter_recovery_session):
            return DynamicMotionDecision(False, (0.0, 0.0), 'NOT_RECOVERY_TARGET')
        if not (getattr(robot, 'recovery_marked', False)
                and getattr(robot, 'recovery_marking_session_id', None)
                == filter_recovery_session):
            return DynamicMotionDecision(False, (0.0, 0.0), 'RMM_SESSION_NOT_RECEIVED')
    leaf = (not getattr(robot, 'dmlst_recovery_complete', False)
            and robot.tree_state == TreeState.LEAF and robot.recovery_hop_valid is True
            and robot.dmlst_children_count == 0 and not unresolved
            and robot.dmlst_outgoing_transaction is None and not blocked and path_valid)
    if not leaf:
        return DynamicMotionDecision(False, (0.0, 0.0), 'TREE_OR_HANDOVER_NOT_READY')
    if navigation_command is None:
        return DynamicMotionDecision(False, (0.0, 0.0), 'NO_LOCAL_NAVIGATION_COMMAND')
    velocity = getattr(navigation_command, 'dmlst_command_velocity_local', navigation_command)
    if (not isinstance(velocity, tuple) or len(velocity) != 2
            or not _finite(velocity[0]) or not _finite(velocity[1])):
        return DynamicMotionDecision(False, (0.0, 0.0), 'INVALID_LOCAL_NAVIGATION_COMMAND')
    return DynamicMotionDecision(True, (float(velocity[0]), float(velocity[1])), 'LEAF_READY')


def run_dynamic_dmlst_round(
        robots, comm_range, current_time, timeout, session_id, branch_id, root_id, anchor_id,
        *, stationary_verified_by_robot=None, static_links_verified_by_robot=None,
        local_navigation_commands_by_robot=None, tie_break_probability=0.5, rng=None,
        retry_interval=None, transaction_timeout=None, max_total_retries=None,
        max_stage_retries=None, line_of_sight=None, navigation_command_factory=None,
        start_handover_v2=None, run_handover_v2=None):
    """Run one Algorithm-1/2/3 control cycle without physical actuation.

    Handover callables are injectable only for deterministic tests.  Production
    defaults are the existing V2 make-before-break functions.
    """
    _validate_session(session_id, branch_id, root_id)
    if not (0 <= tie_break_probability <= 1) or not _finite(tie_break_probability):
        raise ValueError('tie-break probability must be between zero and one')
    robots = tuple(robots)
    if len({robot.robot_id for robot in robots}) != len(robots):
        raise ValueError('duplicate robot ID')
    participants = _participants(robots, session_id, branch_id, root_id, anchor_id)
    stationary = {} if stationary_verified_by_robot is None else stationary_verified_by_robot
    static_links = {} if static_links_verified_by_robot is None else static_links_verified_by_robot
    commands = {} if local_navigation_commands_by_robot is None else local_navigation_commands_by_robot
    for mapping in (stationary, static_links):
        if not isinstance(mapping, dict) or any(type(value) is not bool for value in mapping.values()):
            raise TypeError('verification must be a dict of bool')
    if not isinstance(commands, dict):
        raise TypeError('local navigation commands must be a dict')
    if navigation_command_factory is not None and not callable(navigation_command_factory):
        raise TypeError('navigation command factory must be callable when supplied')
    if line_of_sight is not None and not callable(line_of_sight):
        raise TypeError('line_of_sight must be callable when supplied')
    if start_handover_v2 is None or run_handover_v2 is None:
        from .dmlst_handover import start_dynamic_parent_handover_v2, run_dynamic_handover_round_v2
        start_handover_v2 = start_dynamic_parent_handover_v2 if start_handover_v2 is None else start_handover_v2
        run_handover_v2 = run_dynamic_handover_round_v2 if run_handover_v2 is None else run_handover_v2

    # 1. One synchronous, direct-neighbor snapshot.  No stored topology is used.
    outgoing = {robot.robot_id: build_robot_dmlst_snapshot(robot, current_time) for robot in participants}
    deliveries = relay_dmlst_neighbor_broadcast_round(
        participants, outgoing, comm_range, current_time, timeout,
        session_id, branch_id, root_id, anchor_id, line_of_sight=line_of_sight)
    neighbors = {robot.robot_id: get_valid_dmlst_neighbors(
        robot.robot_id, deliveries[robot.robot_id], current_time, timeout,
        session_id, branch_id, root_id) for robot in participants}
    if navigation_command_factory is not None:
        # The factory receives only this Robot and its fresh direct messages.
        # It may obtain direct bearings from the caller's local-sensing layer.
        for robot in participants:
            commands[robot.robot_id] = navigation_command_factory(
                robot, neighbors[robot.robot_id])

    # 2. Fresh BFS: no valid fresh lower path means invalid now, not an old Hop.
    # Retain a diagnostic reason only; it is never used to relax the safety
    # gate or to synthesize a parent.
    invalid_hop_reasons = {}
    for robot in participants:
        robot.recovery_hop, robot.recovery_hop_valid = _dynamic_hop(robot, neighbors[robot.robot_id], root_id)
        if robot.robot_id != root_id and not robot.recovery_hop_valid:
            robot.dmlst_parent_valid = False
            fresh_lower = any(
                _root_path_neighbor(message, root_id)
                and _valid_parent_hop(message.recovery_hop, True)
                for message in neighbors[robot.robot_id]
            )
            invalid_hop_reasons[robot.robot_id] = (
                'NO_FRESH_LOWER_HOP_NEIGHBOR' if not fresh_lower
                else 'LOWER_HOP_REJECTED_BY_DYNAMIC_RULE'
            )

    # 3. Algorithm-1 count includes selected and UNDECIDED higher-Hop neighbors.
    for robot in participants:
        robot.dmlst_children_count = compute_children_count(
            robot.robot_id, robot.recovery_hop, robot.recovery_hop_valid,
            neighbors[robot.robot_id])

    # 4-6. Hold selection one round after any candidate-set change; then use
    # Algorithm-2 tie choice and request, never directly swap, a new Parent.
    started = 0
    handover_started_ids = []
    for robot in participants:
        if robot.robot_id == root_id or not robot.recovery_hop_valid:
            continue
        candidates = _parent_candidates(robot, neighbors[robot.robot_id])
        signature = _candidate_signature(candidates)
        previous = getattr(robot, 'dmlst_dynamic_candidate_signature', None)
        robot.dmlst_dynamic_candidate_signature = signature
        if previous != signature:
            robot.dmlst_dynamic_candidate_parent_id = None
            continue
        desired = _choose_parent(candidates, tie_break_probability, rng)
        robot.dmlst_dynamic_candidate_parent_id = desired
        if desired is not None and desired != robot.dmlst_parent_id:
            handover_started = bool(start_handover_v2(
                robot, desired, neighbors[robot.robot_id], current_time, timeout,
                stationary_verified=stationary.get(robot.robot_id, False)))
            started += handover_started
            if handover_started:
                handover_started_ids.append(robot.robot_id)

    handover_options = dict(
        stationary_verified_by_robot=stationary, static_links_verified_by_robot=static_links,
        retry_interval=retry_interval, transaction_timeout=transaction_timeout,
        max_total_retries=max_total_retries, max_stage_retries=max_stage_retries)
    if line_of_sight is not None:
        handover_options['line_of_sight'] = line_of_sight
    handover_status = run_handover_v2(
        participants, comm_range, current_time, timeout, session_id, branch_id, root_id, anchor_id,
        **handover_options)

    # 7-9. Re-evaluate motion only from local path/child/transaction state.
    decisions = {}
    tree_state_transitions = []
    for robot in participants:
        prior_tree_state = robot.tree_state
        path_valid, unresolved = _update_tree_state(robot, neighbors[robot.robot_id])
        if robot.tree_state != prior_tree_state:
            tree_state_transitions.append((robot.robot_id, prior_tree_state, robot.tree_state))
        decisions[robot.robot_id] = _motion_decision(
            robot, path_valid, unresolved, commands.get(robot.robot_id))
    return {
        'participants': len(participants),
        'handover_started': started,
        'handover_started_ids': tuple(handover_started_ids),
        'handover': handover_status,
        'tree_state_transitions': tuple(tree_state_transitions),
        'motion_decisions': decisions,
        'leaf_count': sum(decision.allowed for decision in decisions.values()),
        'invalid_hop_count': sum(not robot.recovery_hop_valid for robot in participants),
        'invalid_hop_ids': tuple(sorted(invalid_hop_reasons)),
        'invalid_hop_reasons': invalid_hop_reasons,
        # This is the Root's own one-hop inbox, not a global participant list.
        'root_direct_messages': neighbors[root_id],
    }
