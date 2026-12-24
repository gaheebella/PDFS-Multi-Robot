"""Marker-centered, robot-local Recovery Filter Formation.

This module intentionally contains no world-position, branch-geometry, or
swarm-membership decision.  Communication/range simulation happens outside the
module; each robot updates only from the valid one-hop messages it received.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .communication import (
    RecoveryBroadcastMessage,
    RecoveryFormationPhase,
    RecoveryMessageType,
    build_recovery_broadcast,
    is_recovery_broadcast_message_valid,
)


# The wire field is uint8.  This is a local stability *state*, not an
# unbounded elapsed-round counter: after saturation it remains stable.
_FORMATION_STABLE_ROUNDS_WIRE_MAX = 255


def _bounded_stable_rounds(value):
    """Return a schema-safe local stability count.

    Formation advertisements carry an unsigned byte.  A malformed or stale
    local attribute must therefore never leak a float (in particular ``inf``
    or ``nan``) into packet validation.
    """
    if type(value) is not int:
        return 0
    return min(_FORMATION_STABLE_ROUNDS_WIRE_MAX, max(0, value))


@dataclass(frozen=True)
class RecoveryFilterContext:
    """Identity of one marker-rooted Filter Formation epoch."""

    branch_id: str
    exploration_session_id: int
    recovery_session_id: int
    filter_epoch: int
    root_marker_id: int
    anchor_id: int


def _validate_context(context):
    if not isinstance(context, RecoveryFilterContext):
        raise TypeError('RecoveryFilterContext is required')
    if not isinstance(context.branch_id, str) or not context.branch_id:
        raise ValueError('invalid recovery filter branch ID')
    for name in ('exploration_session_id', 'recovery_session_id', 'filter_epoch',
                 'root_marker_id', 'anchor_id'):
        value = getattr(context, name)
        if type(value) is not int or not 0 <= value < 0xffffffff:
            raise ValueError(f'invalid recovery filter {name}')


def _validate_max_hops(max_hops):
    if type(max_hops) is not int or max_hops < 0:
        raise ValueError('recovery filter max hops must be a nonnegative integer')


def _assign_context(robot, context):
    robot.recovery_filter_branch_id = context.branch_id
    robot.recovery_filter_session_id = context.recovery_session_id
    robot.recovery_filter_epoch = context.filter_epoch
    robot.recovery_filter_root_marker_id = context.root_marker_id


def _is_member_of_context(robot, context):
    return (getattr(robot, 'recovery_filter_active', False)
            and getattr(robot, 'recovery_filter_branch_id', None) == context.branch_id
            and getattr(robot, 'recovery_filter_session_id', None) == context.recovery_session_id
            and getattr(robot, 'recovery_filter_epoch', None) == context.filter_epoch
            and getattr(robot, 'recovery_filter_root_marker_id', None)
            == context.root_marker_id)


def clear_recovery_filter_membership(robot):
    """Clear Filter-only membership; never changes TreeState, role, or motion."""
    robot.recovery_filter_active = False
    robot.recovery_filter_hop = float('inf')
    robot.recovery_filter_hop_valid = False
    robot.recovery_filter_branch_id = None
    robot.recovery_filter_session_id = None
    robot.recovery_filter_epoch = None
    robot.recovery_filter_root_marker_id = None
    robot.recovery_filter_reason = 'NOT_IN_FILTER'
    robot.recovery_filter_membership_finalized = False
    robot.recovery_filter_finalized_session_id = None
    robot.recovery_filter_formation_stable_rounds = 0
    robot.recovery_filter_formation_ready = False


def _set_attempt_state(robot, context, attempt_id, phase):
    """Set the local, fixed-size formation state for a validated attempt."""
    robot.recovery_filter_formation_session_id = context.recovery_session_id
    robot.recovery_filter_formation_attempt_id = attempt_id
    robot.recovery_filter_formation_phase = int(phase)


def start_filter_formation_attempt(marker_robot, context, attempt_id):
    """Start one Marker-rooted attempt; only the Marker may create Hop 0."""
    if type(attempt_id) is not int or attempt_id < 1:
        raise ValueError('formation attempt ID must be a positive integer')
    start_recovery_filter_formation(marker_robot, context)
    _set_attempt_state(marker_robot, context, attempt_id,
                       RecoveryFormationPhase.FORMING)
    marker_robot.recovery_filter_formation_ready = True
    marker_robot.recovery_filter_formation_stable_rounds = 0
    marker_robot.recovery_filter_hold_ready = False
    marker_robot.recovery_filter_release_ack = False
    marker_robot.recovery_filter_formation_complete = False
    marker_robot.recovery_filter_formation_closed = False


def build_filter_formation_control(robot, context, *, attempt_id, phase,
                                   sequence, timestamp):
    """Build a constant-size Marker/Anchor formation control packet."""
    _validate_context(context)
    if not isinstance(phase, RecoveryFormationPhase):
        phase = RecoveryFormationPhase(phase)
    return build_recovery_broadcast(
        sender_id=robot.robot_id, anchor_id=context.anchor_id,
        marker_id=context.root_marker_id, branch_id=context.branch_id,
        exploration_session_id=context.exploration_session_id,
        recovery_session_id=context.recovery_session_id,
        filter_epoch=context.filter_epoch, sequence=sequence, timestamp=timestamp,
        message_type=RecoveryMessageType.FILTER_FORMATION_CONTROL,
        filter_hop=None, recruitment_hop=None, recovery_hop=None,
        rmm_received=False, formation_attempt_id=attempt_id,
        formation_phase=phase,
        formation_stable_rounds=_bounded_stable_rounds(
            getattr(robot, 'recovery_filter_formation_stable_rounds', 0)),
    )


def apply_filter_formation_control(robot, neighbor_messages, context, *,
                                   attempt_id, current_time, timeout):
    """Apply valid Marker controls to one robot, never inspecting other robots.

    Returns the newest accepted phase or ``None``.  ABORT clears only this
    attempt's Filter/hold facts; RMM and recruitment evidence deliberately
    remain untouched for a same-session retry.
    """
    accepted = None
    for message in tuple(neighbor_messages or ()):
        if not isinstance(message, RecoveryBroadcastMessage):
            continue
        if message.message_type is not RecoveryMessageType.FILTER_FORMATION_CONTROL:
            continue
        if message.sender_id not in (context.anchor_id, context.root_marker_id):
            continue
        if not is_recovery_broadcast_message_valid(
                message, current_time, timeout, anchor_id=context.anchor_id,
                marker_id=context.root_marker_id, branch_id=context.branch_id,
                filter_epoch=context.filter_epoch,
                exploration_session_id=context.exploration_session_id,
                recovery_session_id=context.recovery_session_id,
                formation_attempt_id=attempt_id):
            continue
        phase = message.formation_phase
        # The Anchor may originate only START.  All state-changing lifecycle
        # controls after that are authoritative only from the selected root.
        if (phase is RecoveryFormationPhase.FORMATION_START
                and message.sender_id != context.anchor_id):
            continue
        if (phase is not RecoveryFormationPhase.FORMATION_START
                and message.sender_id != context.root_marker_id):
            continue
        if phase is RecoveryFormationPhase.FORMATION_START:
            if robot.robot_id == context.root_marker_id:
                start_filter_formation_attempt(robot, context, attempt_id)
            else:
                robot.recovery_filter_formation_closed = False
                robot.recovery_filter_release_ack = False
                _set_attempt_state(robot, context, attempt_id,
                                   RecoveryFormationPhase.FORMING)
        elif phase is RecoveryFormationPhase.HOLD_COMMAND:
            # At one hop, every possible member can directly receive this
            # Marker packet.  Closing the local admission gate prevents a
            # delayed advertisement from adding a new member after the
            # Marker has frozen its stable snapshot.
            if robot.robot_id != context.anchor_id:
                robot.recovery_filter_formation_closed = True
            if (_is_member_of_context(robot, context)
                    and getattr(robot, 'recovery_filter_formation_attempt_id', 0) == attempt_id):
                # Repeated Marker broadcasts are expected.  They must not
                # erase a physical observation or READY state for the same
                # Session/attempt.
                if not getattr(robot, 'recovery_filter_formation_hold', False):
                    robot.recovery_filter_formation_hold = True
                    robot.recovery_filter_hold_position = robot.position.copy()
                    robot.recovery_filter_hold_physics_observed = False
                    robot.recovery_filter_hold_ready = False
                # Once physics has confirmed the hold, a repeated command
                # must not regress the advertised READY phase.
                if not getattr(robot, 'recovery_filter_hold_ready', False):
                    _set_attempt_state(robot, context, attempt_id, phase)
        elif phase is RecoveryFormationPhase.FORMATION_COMPLETE:
            if (robot.robot_id == context.anchor_id
                    or (_is_member_of_context(robot, context)
                    and getattr(robot, 'recovery_filter_formation_attempt_id', 0) == attempt_id)):
                if robot.robot_id != context.anchor_id:
                    robot.recovery_filter_membership_finalized = True
                    robot.recovery_filter_finalized_session_id = context.recovery_session_id
                robot.recovery_filter_formation_complete = True
                _set_attempt_state(robot, context, attempt_id, phase)
        elif phase is RecoveryFormationPhase.FORMATION_ABORT:
            if (getattr(robot, 'recovery_filter_formation_session_id', None)
                    == context.recovery_session_id
                    and getattr(robot, 'recovery_filter_formation_attempt_id', 0) == attempt_id):
                robot.recovery_filter_formation_hold = False
                robot.recovery_filter_hold_ready = False
                robot.recovery_filter_hold_position = None
                robot.recovery_filter_hold_physics_observed = False
                robot.recovery_filter_formation_complete = False
                clear_recovery_filter_membership(robot)
                robot.recovery_filter_formation_closed = False
                _set_attempt_state(robot, context, attempt_id,
                                   RecoveryFormationPhase.RELEASE_ACK)
                robot.recovery_filter_release_ack = True
        accepted = phase
    return accepted


def start_recovery_filter_formation(marker_robot, context):
    """Make only the selected Branch Marker the Hop-0 Filter root."""
    _validate_context(context)
    if getattr(marker_robot, 'robot_id', None) != context.root_marker_id:
        raise ValueError('selected Filter root must be the context Marker')
    _assign_context(marker_robot, context)
    marker_robot.recovery_filter_active = True
    marker_robot.recovery_filter_hop = 0
    marker_robot.recovery_filter_hop_valid = True
    marker_robot.recovery_filter_reason = 'MARKER_ROOT'
    marker_robot.recovery_filter_membership_finalized = False
    marker_robot.recovery_filter_finalized_session_id = None


def bind_recovery_filter_recovery_session(robots, context, *,
                                           exploration_session_id,
                                           recovery_session_id):
    """Bind an already-formed Filter to the Recovery session that uses it.

    Formation starts while a Branch is explored, before its DMLST Recovery
    session exists.  At a Dead-end trigger, this function carries the local
    Filter Hop evidence into that newly allocated session without deriving new
    membership from world geometry or a global participant list.  Old packets
    cannot match the returned context because its session identity changes.
    """
    _validate_context(context)
    if type(exploration_session_id) is not int or exploration_session_id < 0:
        raise ValueError('invalid recovery filter exploration session ID')
    if type(recovery_session_id) is not int or not 0 <= recovery_session_id < 0xffffffff:
        raise ValueError('invalid recovery filter recovery session ID')
    rebound = replace(
        context,
        exploration_session_id=exploration_session_id,
        recovery_session_id=recovery_session_id,
    )
    for robot in tuple(robots):
        if _is_member_of_context(robot, context):
            _assign_context(robot, rebound)
            # A membership may be updated throughout marking, then frozen only
            # at Recovery Start.  This flag is intentionally not a motion lock.
            robot.recovery_filter_membership_finalized = False
            robot.recovery_filter_finalized_session_id = None
    return rebound


def finalize_recovery_filter_membership(robots, context):
    """Freeze the current local membership evidence for Recovery Start.

    This records context-scoped membership only.  It never writes
    ``recovery_filter_locked``, velocity, role, TreeState, or DMLST state.
    """
    _validate_context(context)
    finalized = set()
    for robot in tuple(robots):
        if _is_member_of_context(robot, context) and getattr(robot, 'recovery_filter_hop_valid', False):
            robot.recovery_filter_membership_finalized = True
            robot.recovery_filter_finalized_session_id = context.recovery_session_id
            finalized.add(robot.robot_id)
    return frozenset(finalized)


def build_recovery_filter_broadcast(robot, context, *, sequence, timestamp,
                                    attempt_id=0):
    """Build one robot's Filter advertisement, without deriving any membership."""
    _validate_context(context)
    release_ack = (getattr(robot, 'recovery_filter_release_ack', False)
                   and getattr(robot, 'recovery_filter_formation_session_id', None)
                   == context.recovery_session_id
                   and getattr(robot, 'recovery_filter_formation_attempt_id', 0) == attempt_id)
    if not release_ack and not (getattr(robot, 'recovery_filter_active', False)
                                and getattr(robot, 'recovery_filter_hop_valid', False)):
        return None
    if not release_ack and (getattr(robot, 'recovery_filter_branch_id', None),
            getattr(robot, 'recovery_filter_session_id', None),
            getattr(robot, 'recovery_filter_epoch', None),
            getattr(robot, 'recovery_filter_root_marker_id', None)) != (
                context.branch_id, context.recovery_session_id, context.filter_epoch,
                context.root_marker_id):
        return None
    hop = getattr(robot, 'recovery_filter_hop', None)
    if release_ack:
        hop = None
    if hop is not None and (type(hop) is not int or hop < 0):
        return None
    return build_recovery_broadcast(
        sender_id=robot.robot_id, anchor_id=context.anchor_id,
        marker_id=context.root_marker_id, branch_id=context.branch_id,
        exploration_session_id=context.exploration_session_id,
        recovery_session_id=context.recovery_session_id,
        filter_epoch=context.filter_epoch, sequence=sequence, timestamp=timestamp,
        message_type=RecoveryMessageType.FILTER_FORMATION, filter_hop=hop,
        recruitment_hop=None, recovery_hop=None, rmm_received=False,
        formation_attempt_id=attempt_id,
        formation_phase=(RecoveryFormationPhase.RELEASE_ACK if release_ack else
                         RecoveryFormationPhase.HOLD_READY
                         if getattr(robot, 'recovery_filter_hold_ready', False) else
                         RecoveryFormationPhase.FORMATION_READY
                         if getattr(robot, 'recovery_filter_formation_ready', False)
                         else RecoveryFormationPhase.FORMING),
        formation_stable_rounds=_bounded_stable_rounds(
            getattr(robot, 'recovery_filter_formation_stable_rounds', 0)),
    )


def update_recovery_filter_hop(robot, neighbor_messages, context, *, current_time,
                               timeout, max_hops, attempt_id=0):
    """Compute a robot's Filter Hop from the minimum valid one-hop advertisement.

    The Marker remains Hop 0.  For all other robots, membership is solely the
    minimum received FILTER_FORMATION Hop plus one, bounded by ``max_hops``.
    No position, geometry, or global Robot-ID inventory is consulted.
    """
    _validate_context(context)
    _validate_max_hops(max_hops)
    if getattr(robot, 'robot_id', None) == context.root_marker_id:
        start_recovery_filter_formation(robot, context)
        return 0

    # Membership is immutable after this robot has observed its root's
    # HOLD_COMMAND.  This is deliberately a local gate; it neither reads a
    # global participant list nor changes the Marker-computed snapshot.
    if getattr(robot, 'recovery_filter_formation_closed', False):
        if (_is_member_of_context(robot, context)
                and getattr(robot, 'recovery_filter_formation_attempt_id', 0) == attempt_id):
            return robot.recovery_filter_hop
        return None

    valid_hops = []
    for message in tuple(neighbor_messages or ()):
        if not isinstance(message, RecoveryBroadcastMessage):
            continue
        if message.message_type is not RecoveryMessageType.FILTER_FORMATION:
            continue
        if not is_recovery_broadcast_message_valid(
                message, current_time, timeout, anchor_id=context.anchor_id,
                marker_id=context.root_marker_id, branch_id=context.branch_id,
                filter_epoch=context.filter_epoch,
                exploration_session_id=context.exploration_session_id,
                recovery_session_id=context.recovery_session_id,
                formation_attempt_id=attempt_id):
            continue
        if type(message.filter_hop) is int and 0 <= message.filter_hop < max_hops:
            valid_hops.append(message.filter_hop)

    if not valid_hops:
        clear_recovery_filter_membership(robot)
        return None
    candidate_hop = min(valid_hops) + 1
    if candidate_hop > max_hops:
        clear_recovery_filter_membership(robot)
        return None
    previous_hop = getattr(robot, 'recovery_filter_hop', None)
    previous_attempt = getattr(robot, 'recovery_filter_formation_attempt_id', 0)
    previous_session = getattr(robot, 'recovery_filter_formation_session_id', None)
    _assign_context(robot, context)
    robot.recovery_filter_active = True
    robot.recovery_filter_hop = candidate_hop
    robot.recovery_filter_hop_valid = True
    robot.recovery_filter_reason = 'MINIMUM_NEIGHBOR_HOP'
    robot.recovery_filter_membership_finalized = False
    robot.recovery_filter_finalized_session_id = None
    _set_attempt_state(robot, context, attempt_id, RecoveryFormationPhase.FORMING)
    robot.recovery_filter_formation_stable_rounds = min(
        _FORMATION_STABLE_ROUNDS_WIRE_MAX,
        _bounded_stable_rounds(
            getattr(robot, 'recovery_filter_formation_stable_rounds', 0)) + 1
        if (previous_hop == candidate_hop
            and previous_attempt == attempt_id
            and previous_session == context.recovery_session_id) else 1)
    robot.recovery_filter_formation_ready = robot.recovery_filter_formation_stable_rounds >= 1
    return candidate_hop


def update_recovery_filter_round(robots, received_messages_by_robot, context, *,
                                current_time, timeout, max_hops, attempt_id=0):
    """Apply independently delivered one-hop messages to each local robot state."""
    _validate_context(context)
    result = {}
    for robot in tuple(robots):
        messages = (received_messages_by_robot or {}).get(robot.robot_id, ())
        result[robot.robot_id] = update_recovery_filter_hop(
            robot, messages, context, current_time=current_time, timeout=timeout,
            max_hops=max_hops, attempt_id=attempt_id,
        )
    return result
