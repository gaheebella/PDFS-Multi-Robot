"""Robot-local Recovery Boundary evidence, roles, and navigation guidance."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from types import SimpleNamespace

from .utils import simulation_event
from .communication import (
    RecoveryBroadcastMessage,
    RecoveryMessageType,
    RECOVERY_STATE_OUTSIDE_FILTER,
    build_recovery_broadcast,
    is_recovery_broadcast_message_valid,
    relay_recovery_broadcast_round,
)
from .robot_fsm import RecruitmentPhase, TreeState, RecoveryNavigationPhase
from .recovery_target_evidence import classify_recovery_target


@dataclass(frozen=True)
class RecoveryBoundaryContext:
    anchor_id: int
    root_marker_id: int
    branch_id: str
    exploration_session_id: int
    recovery_session_id: int
    filter_epoch: int


@dataclass(frozen=True)
class DirectRecoveryBoundaryNeighbor:
    """A directly observed neighbor in the receiver's current local frame."""

    message: RecoveryBroadcastMessage
    relative_x: float
    relative_y: float
    local_bearing_deg: float
    direct_observation_valid: bool
    relative_heading_deg: float = 0.0


@dataclass(frozen=True)
class BoundaryDirectionResult:
    valid: bool
    direction_local: tuple[float, float] | None
    reason: str
    neighbor_count: int
    evidence_at: float | None = None


@dataclass(frozen=True)
class DirectBoundaryNavigationNeighbor:
    """A Boundary Robot observed directly in the receiving Robot's local frame."""

    robot_id: int
    relative_x: float
    relative_y: float
    local_bearing_deg: float
    directly_observed: bool


@dataclass(frozen=True)
class BoundaryNavigationCommand:
    dmlst_command_velocity_local: tuple[float, float]
    target_bearing_deg: float | None
    boundary_ids: tuple[int, ...]
    reason: str


def _finite(*values):
    return all(isinstance(value, (int, float)) and not isinstance(value, bool)
               and math.isfinite(value) for value in values)


def _context_valid(context):
    if not isinstance(context, RecoveryBoundaryContext):
        raise TypeError('RecoveryBoundaryContext is required')
    if not isinstance(context.branch_id, str) or not context.branch_id:
        raise ValueError('invalid boundary branch ID')
    for name in ('anchor_id', 'root_marker_id', 'exploration_session_id',
                 'recovery_session_id', 'filter_epoch'):
        value = getattr(context, name)
        if type(value) is not int or not 0 <= value < 0xffffffff:
            raise ValueError(f'invalid boundary {name}')


def _filter_member_for_context(robot, context):
    return (getattr(robot, 'recovery_filter_active', False)
            and getattr(robot, 'recovery_filter_hop_valid', False)
            and getattr(robot, 'recovery_filter_branch_id', None) == context.branch_id
            and getattr(robot, 'recovery_filter_root_marker_id', None) == context.root_marker_id
            and getattr(robot, 'recovery_filter_session_id', None) == context.recovery_session_id)


def _self_rmm_received(robot, context):
    return (getattr(robot, 'recovery_marked', False)
            and getattr(robot, 'recovery_marking_session_id', None)
            == context.recovery_session_id)


def _direct_recovery_report_valid(neighbor, context, *, current_time, timeout):
    """Accept a fresh, directly observed report independently of its geometry."""
    if not isinstance(neighbor, DirectRecoveryBoundaryNeighbor) or not neighbor.direct_observation_valid:
        return False
    message = neighbor.message
    return (
        isinstance(message, RecoveryBroadcastMessage)
        and message.message_type is RecoveryMessageType.RECOVERY_STATE
        and is_recovery_broadcast_message_valid(
            message, current_time, timeout, anchor_id=context.anchor_id,
            marker_id=context.root_marker_id, branch_id=context.branch_id,
            filter_epoch=context.filter_epoch,
            exploration_session_id=context.exploration_session_id,
            recovery_session_id=context.recovery_session_id,
        )
    )


def _direct_recovery_state_valid(neighbor, context, *, current_time, timeout):
    """Require a usable local bearing in addition to direct report validity."""
    return (_direct_recovery_report_valid(neighbor, context, current_time=current_time, timeout=timeout)
            and _finite(neighbor.relative_x, neighbor.relative_y, neighbor.local_bearing_deg)
            and math.hypot(neighbor.relative_x, neighbor.relative_y) > 0.0)


def _explicit_direct_rmm_missing(neighbor, context, *, current_time, timeout):
    return (_direct_recovery_state_valid(neighbor, context, current_time=current_time, timeout=timeout)
            and neighbor.message.rmm_received is False)


def is_recovery_boundary_robot(robot, neighbors, context, *, current_time, timeout):
    """Classify the distributed backend's conservative Boundary hold."""
    _context_valid(context)
    if not _filter_member_for_context(robot, context):
        return False
    if not _self_rmm_received(robot, context):
        return False
    if not (getattr(robot, 'recovery_target_member', False)
            and getattr(robot, 'recovery_target_session_id', None) == context.recovery_session_id):
        return False
    return any(_explicit_direct_rmm_missing(
        neighbor, context, current_time=current_time, timeout=timeout)
        for neighbor in tuple(neighbors or ()))


def compute_recovery_boundary_direction(neighbors, context, *, current_time, timeout, min_coherence=0.0):
    """Return a normalized local bearing toward explicit direct RMM gaps.

    An absent/unknown/expired packet is not a gap.  A direction therefore
    exists only when at least one valid direct neighbor explicitly shared
    ``rmm_received=False`` for this same Recovery context.
    """
    _context_valid(context)
    vectors = []
    for neighbor in tuple(neighbors or ()):
        if not _explicit_direct_rmm_missing(
                neighbor, context, current_time=current_time, timeout=timeout):
            continue
        # Position proves this is a non-coincident direct neighbor; bearing is
        # the local directional observation used for visualization.
        radians = math.radians(neighbor.local_bearing_deg)
        vectors.append((math.cos(radians), math.sin(radians)))
    if not vectors:
        return BoundaryDirectionResult(False, None, 'NO_DIRECT_EXPLICIT_RMM_GAP', 0)
    x = sum(vector[0] for vector in vectors)
    y = sum(vector[1] for vector in vectors)
    length = math.hypot(x, y)
    if length <= max(1.0e-9, min_coherence * len(vectors)):
        return BoundaryDirectionResult(False, None, 'AMBIGUOUS_LOCAL_BEARING', len(vectors))
    return BoundaryDirectionResult(True, (x / length, y / length),
                                   'DIRECT_RMM_GAP_BEARING', len(vectors))


def finalized_filter_state_code(robot, context, *, completed_attempt):
    """Describe local Filter membership without treating unfinished Formation as outside."""
    if type(completed_attempt) is not int or completed_attempt <= 0:
        return None
    if robot.robot_id == context.root_marker_id:
        return 0
    current_attempt = getattr(robot, 'recovery_filter_formation_attempt_id', None) == completed_attempt
    if (current_attempt
            and getattr(robot, 'recovery_filter_membership_finalized', False)
            and getattr(robot, 'recovery_filter_formation_complete', False)
            and getattr(robot, 'recovery_filter_finalized_session_id', None) == context.recovery_session_id
            and getattr(robot, 'recovery_filter_formation_session_id', None) == context.recovery_session_id
            and getattr(robot, 'recovery_filter_epoch', None) == context.filter_epoch
            and _filter_member_for_context(robot, context)
            and getattr(robot, 'recovery_filter_hop', None) in (1, 2)):
        return robot.recovery_filter_hop
    if _filter_member_for_context(robot, context):
        return None  # Active local membership without a matching commit is uncertain.
    return RECOVERY_STATE_OUTSIDE_FILTER


def compute_region_navigation_direction(neighbors, context, *, current_time, timeout,
                                        prefer_outside=False):
    """Use direct local bearings of RMM-negative peers only, grouped by Filter state."""
    inside, outside = [], []
    for item in neighbors:
        if not _explicit_direct_rmm_missing(item, context, current_time=current_time, timeout=timeout):
            continue
        if item.message.filter_hop in (1, 2):
            inside.append(item)
        elif item.message.filter_hop == RECOVERY_STATE_OUTSIDE_FILTER:
            outside.append(item)
    preferred, other = (outside, inside) if prefer_outside else (inside, outside)
    return compute_recovery_boundary_direction(preferred or other, context,
                                                current_time=current_time, timeout=timeout)


def compute_filter_only_junction_direction(neighbors, context, *, normal_neighbor_ids,
                                           current_time, timeout):
    """Infer the outward direction from direct Filter/RMM neighbor reports."""
    _context_valid(context)
    branch_x = branch_y = 0.0
    overlap_count = 0
    outside_neighbors = []
    for item in neighbors:
        if not _direct_recovery_state_valid(item, context, current_time=current_time, timeout=timeout):
            continue
        message = item.message
        if message.filter_hop in (1, 2) and message.rmm_received is True:
            length = math.hypot(item.relative_x, item.relative_y)
            branch_x += item.relative_x / length
            branch_y += item.relative_y / length
            overlap_count += 1
        elif (message.filter_hop == RECOVERY_STATE_OUTSIDE_FILTER
              and message.rmm_received is False and message.sender_id in normal_neighbor_ids):
            outside_neighbors.append(item)
    if not outside_neighbors:
        return BoundaryDirectionResult(False, None, 'NO_DIRECT_OUTSIDE_NORMAL', 0)

    outside = compute_recovery_boundary_direction(outside_neighbors, context,
                                                   current_time=current_time, timeout=timeout,
                                                   min_coherence=0.5)
    evidence_count = overlap_count + len(outside_neighbors)
    if not outside.valid:
        return BoundaryDirectionResult(False, None, 'AMBIGUOUS_OUTSIDE_FILTER_BEARING', evidence_count)
    # A strong outward inference must agree with the independent outside signal.
    branch_length = math.hypot(branch_x, branch_y)
    if branch_length > 0.5 * overlap_count:
        outward = (-branch_x / branch_length, -branch_y / branch_length)
        if sum(a * b for a, b in zip(outward, outside.direction_local)) < math.sqrt(0.5):
            return BoundaryDirectionResult(False, None, 'CONFLICTING_FILTER_JUNCTION_BEARINGS', evidence_count)
        return BoundaryDirectionResult(True, outside.direction_local,
                                       'FILTER_OUTSIDE_AGREEMENT', evidence_count)
    return BoundaryDirectionResult(True, outside.direction_local, 'DIRECT_OUTSIDE_NORMAL', evidence_count)


def direct_outside_normal_reports(neighbors, context, *, current_time, timeout):
    """Read eligibility evidence independently of bearing coherence."""
    return tuple(item.message for item in neighbors
                 if _direct_recovery_report_valid(item, context, current_time=current_time, timeout=timeout)
                 and item.message.outside_normal)


def direct_outside_junction_direction(neighbors, context, *, current_time, timeout, outside_reports=None):
    """Use fresh Outside NORMAL packets and the existing local bearing inference."""
    reports = (direct_outside_normal_reports(neighbors, context, current_time=current_time, timeout=timeout)
               if outside_reports is None else outside_reports)
    outside_ids = {packet.sender_id for packet in reports}
    usable = [item.message for item in neighbors
              if _direct_recovery_state_valid(item, context, current_time=current_time, timeout=timeout)
              and item.message.outside_normal and item.message.sender_id in outside_ids]
    direction = compute_filter_only_junction_direction(
        neighbors, context, normal_neighbor_ids={packet.sender_id for packet in usable},
        current_time=current_time, timeout=timeout)
    if not direction.valid:
        return direction
    return BoundaryDirectionResult(
        True, direction.direction_local, direction.reason, direction.neighbor_count,
        max(packet.timestamp for packet in usable))


def initial_static_boundary_candidate(robot, context, *, completed_attempt, outside_reports,
                                      allow_completed_filter_hold=False):
    """Evaluate one target without changing its role or any neighbor state."""
    filter_hold = getattr(robot, 'recovery_filter_formation_hold', False)
    return (
        bool(outside_reports)
        and getattr(robot, 'role', None) in ('NORMAL', 'SHEPHERD')
        and getattr(robot, 'recovery_target_member', False)
        and getattr(robot, 'recovery_target_session_id', None) == context.recovery_session_id
        and finalized_filter_state_code(robot, context, completed_attempt=completed_attempt) in (1, 2)
        and not _self_rmm_received(robot, context)
        and (not filter_hold or (allow_completed_filter_hold
                                 and getattr(robot, 'recovery_filter_hold_ready', False)))
        and (not getattr(robot, 'recovery_initial_shepherd_hold', False)
             or stationary_initial_shepherd(robot, context.recovery_session_id))
        and not any(getattr(robot, name, False) for name in (
            'recovery_boundary_hold', 'recovery_boundary_static_hold', 'role_frozen',
            'dmlst_recovery_complete', 'recovery_junction_return_complete'))
    )


def stationary_initial_shepherd(robot, session_id):
    return (getattr(robot, 'recovery_initial_shepherd_session_id', None) == session_id
            and robot.position.distance_to(robot.previous_position) <= 1.0e-6
            and robot.velocity.length_squared() <= 1.0e-12
            and robot.acceleration.length_squared() <= 1.0e-12
            and robot.filtered_acceleration.length_squared() <= 1.0e-12
            and robot.commanded_velocity.length_squared() <= 1.0e-12
            and robot.observed_velocity.length_squared() <= 1.0e-12)


@dataclass
class StaticBoundaryGuidance:
    context: RecoveryBoundaryContext
    guidance: BoundaryDirectionResult | None
    heading_deg: float
    evidence_at: float | None
    outward_reference: tuple[float, float] | None
    reference_heading_deg: float


def stop_static_boundary_motion(robot):
    """Cancel actuation at the current position, including pending heading control."""
    robot.previous_position.update(robot.position)
    for name in ('velocity', 'acceleration', 'filtered_acceleration', 'commanded_velocity',
                 'observed_velocity', 'following_velocity_local', 'dmlst_command_velocity_local',
                 'shepherd_command_velocity_local', 'shepherd_spacing_velocity',
                 'shepherd_pressure_acceleration'):
        vector = getattr(robot, name, None)
        if vector is not None:
            vector.update(0.0, 0.0)
    if hasattr(robot, 'angular_velocity'):
        robot.angular_velocity = 0.0
    robot.heading_turn_target_deg = None
    robot.following_type = 'STOP'


def activate_static_boundary(robot, context, direction):
    robot.recovery_static_boundary_guidance = StaticBoundaryGuidance(
        context, direction if direction.valid else None, robot.heading_deg, direction.evidence_at,
        direction.direction_local if direction.valid else None, robot.heading_deg)
    robot.recovery_boundary_active = robot.recovery_boundary_detected = True
    robot.recovery_boundary_static_hold = True
    robot.recovery_boundary_session_id = context.recovery_session_id
    robot.recovery_boundary_branch_id = context.branch_id
    robot.recovery_boundary_navigation_active = False
    robot.recovery_navigation_phase = RecoveryNavigationPhase.BOUNDARY_HOLD
    robot.recovery_boundary_direction_valid = direction.valid
    robot.recovery_boundary_direction_local = direction.direction_local if direction.valid else None
    robot.recovery_boundary_reason = direction.reason
    stop_static_boundary_motion(robot)


def refresh_static_boundary_guidance(robot, direction, *, outside_observed):
    """Update the bearing independently of the permanent session hold."""
    state = robot.recovery_static_boundary_guidance
    reference = (None if state.outward_reference is None else _rotate_direction(
        state.outward_reference, state.reference_heading_deg - robot.heading_deg))
    consistent = direction.valid and (reference is None or _aligned(reference, direction.direction_local))
    if consistent:
        state.guidance = direction
        state.evidence_at = direction.evidence_at
        state.heading_deg = robot.heading_deg
        if reference is None:
            state.outward_reference = direction.direction_local
            state.reference_heading_deg = robot.heading_deg
    elif outside_observed:
        state.guidance = None
    retained = _static_guidance_in_robot_frame(robot, state)
    robot.recovery_boundary_direction_valid = retained is not None
    robot.recovery_boundary_direction_local = retained.direction_local if retained is not None else None
    robot.recovery_boundary_reason = (
        retained.reason if retained is not None else
        'CONFLICTING_STATIC_BOUNDARY_BEARING' if direction.valid and not consistent else
        direction.reason)


def _static_guidance_in_robot_frame(robot, state):
    if state.guidance is None:
        return None
    local = _rotate_direction(state.guidance.direction_local, state.heading_deg - robot.heading_deg)
    return BoundaryDirectionResult(True, local, state.guidance.reason, state.guidance.neighbor_count,
                                   state.evidence_at)


def static_boundary_navigation_direction(neighbors, context, *, robot_id, direct, current_time, timeout,
                                        rejections=None):
    """Select one currently audible same-session static reference or relay."""
    best = None
    scope = dict(anchor_id=context.anchor_id, marker_id=context.root_marker_id,
                 branch_id=context.branch_id, filter_epoch=context.filter_epoch,
                 exploration_session_id=context.exploration_session_id,
                 recovery_session_id=context.recovery_session_id)
    audible = [item for item in neighbors
               if item.direct_observation_valid and _finite(item.relative_heading_deg)
               and is_recovery_broadcast_message_valid(item.message, current_time, timeout, **scope)]
    if rejections is not None:
        guide_types = (RecoveryMessageType.BOUNDARY_STATE, RecoveryMessageType.JUNCTION_GUIDANCE)
        if not any(item.message.message_type in guide_types for item in neighbors):
            rejections.add('NO_OBSERVED_STATIC_GUIDANCE_PACKET')
        elif not any(item.message.message_type in guide_types for item in audible):
            rejections.add('STATIC_GUIDANCE_LOS_HEADING_OR_SCOPE_INVALID')
    observed_origins = {item.message.sender_id for item in audible
                        if item.message.message_type is RecoveryMessageType.BOUNDARY_STATE
                        and item.message.boundary_active}
    for item in audible:
        packet = item.message
        relayed = packet.message_type is RecoveryMessageType.JUNCTION_GUIDANCE
        if ((not relayed and (packet.message_type is not RecoveryMessageType.BOUNDARY_STATE
                              or not packet.boundary_active))
                or not packet.target_member
                or packet.boundary_ready or packet.boundary_predecessor_id is not None
                or packet.boundary_bearing_deg is None or packet.origin_sender_id == robot_id):
            if rejections is not None and packet.message_type in guide_types:
                rejections.add('STATIC_GUIDANCE_STATE_OR_BEARING_INVALID')
            continue
        if relayed and packet.origin_sender_id in observed_origins:
            # A direct origin advertisement wins over a cached relay, including
            # a direct announcement that its direction is now unavailable.
            if rejections is not None:
                rejections.add('RELAY_SUPERSEDED_BY_DIRECT_ORIGIN')
            continue
        bearing = math.radians(packet.boundary_bearing_deg + item.relative_heading_deg)
        direction = (math.cos(bearing), math.sin(bearing))
        if direct.valid and not _aligned(direct.direction_local, direction):
            if rejections is not None:
                rejections.add('STATIC_GUIDANCE_CONFLICTS_WITH_OUTSIDE_BEARING')
            continue
        rank = (packet.timestamp, -(packet.recovery_hop or 0), -packet.sender_id)
        if best is None or rank > best[0]:
            best = (rank, BoundaryDirectionResult(
                True, direction, 'RELAYED_JUNCTION_GUIDANCE' if relayed else 'DIRECT_STATIC_BOUNDARY_GUIDANCE',
                1, packet.boundary_evidence_at), packet)
    return None if best is None else best[1:]


def relay_static_boundary_guidance(robot, guidance, *, sequence, current_time, timeout):
    """Forward the source advertisement time and original observation time verbatim."""
    direction, source = guidance
    hop = (source.recovery_hop or 0) + 1
    if not 0 <= current_time - source.timestamp <= timeout or hop >= 0xffffffff:
        return None
    return build_recovery_broadcast(
        sender_id=robot.robot_id, anchor_id=source.anchor_id, marker_id=source.marker_id,
        branch_id=source.branch_id, exploration_session_id=source.exploration_session_id,
        recovery_session_id=source.recovery_session_id, filter_epoch=source.filter_epoch,
        sequence=sequence, timestamp=source.timestamp, message_type=RecoveryMessageType.JUNCTION_GUIDANCE,
        filter_hop=None, recruitment_hop=None, recovery_hop=hop,
        rmm_received=False, target_member=True,
        origin_sender_id=source.sender_id if source.origin_sender_id is None else source.origin_sender_id,
        boundary_bearing_deg=math.degrees(math.atan2(direction.direction_local[1], direction.direction_local[0])),
        boundary_evidence_at=source.boundary_evidence_at)


@dataclass
class RecoveryBoundaryHandover:
    context: RecoveryBoundaryContext
    active: bool = False
    seeded: bool = False
    retired: bool = False
    ready: bool = False
    predecessor_id: int | None = None
    guidance: BoundaryDirectionResult | None = None
    heading_deg: float = 0.0
    evidence_at: float = 0.0
    outward_reference: tuple[float, float] | None = None
    reference_heading_deg: float = 0.0
    request_at: float | None = None
    request_expired: bool = False
    requests: int = 0
    successes: int = 0
    failures: dict[str, int] = field(default_factory=dict)

    @property
    def pending(self):
        return self.active and self.request_at is not None and not self.request_expired


def boundary_tree_exit_allowed(robot, recovery_context, *, junction_arrived=False):
    """Keep the predecessor in the Tree while it still owns the Boundary."""
    if getattr(robot, 'recovery_boundary_static_hold', False):
        return False
    state = getattr(robot, 'recovery_boundary_handover', None)
    if state is None or (
            state.context.recovery_session_id, state.context.branch_id, state.context.root_marker_id,
            state.context.anchor_id) != (
            recovery_context.session_id, recovery_context.branch_id, recovery_context.root_id,
            recovery_context.anchor_id):
        return True
    # Arrival can retire a role that has no outstanding handover, as in the
    # Boundary FSM. Before arrival, only its own validated ACK can retire it.
    return not state.pending and (junction_arrived or not state.active)


def boundary_state_broadcast(robot, context, *, sequence, current_time, timeout):
    if (getattr(robot, 'recovery_target_session_id', None) != context.recovery_session_id
            or not getattr(robot, 'recovery_target_member', False)):
        return None
    if getattr(robot, 'recovery_boundary_static_hold', False):
        state = getattr(robot, 'recovery_static_boundary_guidance', None)
        if state is None or state.context != context:
            return None
        active, ready, predecessor_id = True, False, None
    else:
        state = getattr(robot, 'recovery_boundary_handover', None)
        if (state is None or state.context != context
                or (getattr(robot, 'recovery_junction_return_complete', False) and not state.pending)
                or not (state.ready or state.active)):
            return None
        active, ready = state.active, state.ready
        predecessor_id = state.predecessor_id if active else None
    guidance = (_static_guidance_in_robot_frame(robot, state)
                if getattr(robot, 'recovery_boundary_static_hold', False)
                else _retained_guidance(robot, state, current_time, timeout) if active else None)
    return build_recovery_broadcast(
        sender_id=robot.robot_id, anchor_id=context.anchor_id, marker_id=context.root_marker_id,
        branch_id=context.branch_id, exploration_session_id=context.exploration_session_id,
        recovery_session_id=context.recovery_session_id, filter_epoch=context.filter_epoch,
        sequence=sequence, timestamp=current_time, message_type=RecoveryMessageType.BOUNDARY_STATE,
        filter_hop=None, recruitment_hop=None, recovery_hop=None, rmm_received=False,
        target_member=True, boundary_active=active, boundary_ready=ready,
        boundary_bearing_deg=(None if guidance is None else
                              math.degrees(math.atan2(guidance.direction_local[1],
                                                      guidance.direction_local[0]))),
        boundary_evidence_at=state.evidence_at if guidance is not None else 0.0,
        boundary_predecessor_id=predecessor_id,
    )


def relay_initial_boundary_activation(anchor, swarm, context, *, sequence, current_time, timeout,
                                      comm_range, line_of_sight, positions_stable=False):
    """Deliver proof of actual activation over successive one-hop radio rounds."""
    scope = dict(anchor_id=context.anchor_id, marker_id=context.root_marker_id,
                 branch_id=context.branch_id, exploration_session_id=context.exploration_session_id,
                 recovery_session_id=context.recovery_session_id, filter_epoch=context.filter_epoch)
    outgoing = {}
    for robot in swarm:
        state = getattr(robot, 'recovery_static_boundary_guidance', None)
        if (state is None or state.context != context or not robot.recovery_boundary_static_hold
                or not robot.recovery_boundary_active or not robot.recovery_target_member
                or robot.recovery_target_session_id != context.recovery_session_id):
            continue
        outgoing[robot.robot_id] = build_recovery_broadcast(
            **scope, sender_id=robot.robot_id, origin_sender_id=robot.robot_id,
            sequence=sequence, timestamp=current_time,
            message_type=RecoveryMessageType.BOUNDARY_ACTIVATED, filter_hop=None,
            recruitment_hop=None, recovery_hop=None, rmm_received=False,
            target_member=True, boundary_active=True)

    nodes = (anchor, *swarm)
    seen = set(outgoing)
    while outgoing:
        delivered = relay_recovery_broadcast_round(
            nodes, outgoing, comm_range, current_time, timeout,
            line_of_sight=line_of_sight, positions_stable=positions_stable, **scope)
        if delivered.get(anchor.robot_id):
            return delivered[anchor.robot_id]
        outgoing = {rid: replace(packets[0], sender_id=rid)
                    for rid, packets in delivered.items() if packets and rid not in seen}
        seen.update(outgoing)
    return ()


def _rotate_direction(direction, heading_delta):
    angle = math.atan2(direction[1], direction[0]) + math.radians(heading_delta)
    return math.cos(angle), math.sin(angle)


def _retained_guidance(robot, state, now, timeout):
    if state.guidance is None or not 0 <= now - state.evidence_at <= timeout:
        return None
    local = _rotate_direction(state.guidance.direction_local, state.heading_deg - robot.heading_deg)
    return BoundaryDirectionResult(True, local, state.guidance.reason, state.guidance.neighbor_count)


def _aligned(first, second):
    return sum(a * b for a, b in zip(first, second)) > 0.0


def update_dynamic_boundary(robot, neighbors, context, *, completed_attempt,
                            current_time, timeout, can_navigate, jam_direction):
    """Advance one receiver's role using only its own state and direct packets.

    An active advertisement is an offer. A successor acknowledges after
    activating locally, by publishing its predecessor ID. Retired robots
    continue navigating and cannot reacquire a role in the same session.
    """
    if (getattr(robot, 'recovery_boundary_static_hold', False)
            or not getattr(robot, 'recovery_target_member', False)
            or getattr(robot, 'recovery_target_session_id', None) != context.recovery_session_id):
        return None, False
    arrived = getattr(robot, 'recovery_junction_return_complete', False)
    state = getattr(robot, 'recovery_boundary_handover', None)
    if state is None or state.context != context:
        state = robot.recovery_boundary_handover = RecoveryBoundaryHandover(context)
    was_active = state.active
    successor_id = None
    if arrived and not state.pending:
        state.active = state.ready = False
        state.retired = True
        state.guidance = None
        robot.recovery_boundary_active = robot.recovery_boundary_detected = False
        robot.recovery_boundary_direction_valid = False
        robot.recovery_boundary_direction_local = None
        return None, False

    outside_reports = [
        item.message for item in neighbors
        if _direct_recovery_state_valid(item, context, current_time=current_time, timeout=timeout)
        and item.message.outside_normal
    ]
    outside_ids = {packet.sender_id for packet in outside_reports}
    direct = compute_filter_only_junction_direction(
        neighbors, context, normal_neighbor_ids=outside_ids,
        current_time=current_time, timeout=timeout)
    retained = _retained_guidance(robot, state, current_time, timeout)
    # Remember the bearing for consistency even after it expires as guidance.
    reference = (None if state.outward_reference is None else _rotate_direction(
        state.outward_reference, state.reference_heading_deg - robot.heading_deg))
    direct_valid = direct.valid and (reference is None or _aligned(reference, direct.direction_local))
    if direct_valid:
        direct_at = max(packet.timestamp for packet in outside_reports)
    peers = []
    offers = []
    rejected_ack = None
    for item in neighbors:
        packet = item.message
        if (not item.direct_observation_valid or not _finite(item.relative_heading_deg)
                or packet.message_type is not RecoveryMessageType.BOUNDARY_STATE
                or not packet.target_member
                or not is_recovery_broadcast_message_valid(
                    packet, current_time, timeout, anchor_id=context.anchor_id,
                    marker_id=context.root_marker_id, branch_id=context.branch_id,
                    filter_epoch=context.filter_epoch, exploration_session_id=context.exploration_session_id,
                    recovery_session_id=context.recovery_session_id)):
            continue
        if packet.boundary_ready:
            peers.append(packet.sender_id)
        if (not packet.boundary_active or packet.boundary_bearing_deg is None
                or not 0 <= current_time - packet.boundary_evidence_at <= timeout):
            if packet.boundary_predecessor_id == robot.robot_id:
                rejected_ack = 'EXPIRED_SUCCESSOR_DIRECTION'
            continue
        bearing = math.radians(packet.boundary_bearing_deg + item.relative_heading_deg)
        direction = (math.cos(bearing), math.sin(bearing))
        known = jam_direction.direction_local if jam_direction.valid else (
            direct.direction_local if direct_valid else reference)
        if known is not None and not _aligned(known, direction):
            if packet.boundary_predecessor_id == robot.robot_id:
                rejected_ack = 'CONFLICTING_SUCCESSOR_DIRECTION'
            continue
        offers.append((item, direction))

    if state.active:
        successor_id = min((item.message.sender_id for item, _ in offers
                            if item.message.boundary_predecessor_id == robot.robot_id), default=None)
    if successor_id is not None:
        if state.request_at is None:
            state.requests += 1
        state.active = False
        state.retired = True
        state.successes += 1
    if not arrived and not state.active and not state.retired:
        filter_only = (finalized_filter_state_code(robot, context, completed_attempt=completed_attempt) in (1, 2)
                       and not _self_rmm_received(robot, context))
        held = any(getattr(robot, name, False) for name in (
            'recovery_filter_formation_hold', 'recovery_initial_shepherd_hold',
            'recovery_boundary_hold', 'role_frozen', 'dmlst_recovery_complete'))
        if filter_only and direct_valid and not held:
            state.active = state.seeded = True
        elif offers and can_navigate:
            item, _ = min(offers, key=lambda offer: (math.hypot(offer[0].relative_x, offer[0].relative_y),
                                                    offer[0].message.sender_id))
            state.active = True
            state.predecessor_id = item.message.sender_id
    state.ready = can_navigate and not (state.active or state.retired or arrived)

    direction, evidence_at = retained, state.evidence_at
    if jam_direction.valid:
        direction, evidence_at = jam_direction, jam_direction.evidence_at
    elif direct_valid:
        direction, evidence_at = direct, direct_at
    elif offers:
        # Prefer a current direct predecessor, then the freshest original evidence.
        item, local = max(offers, key=lambda offer: (
            offer[0].message.sender_id == state.predecessor_id, offer[0].message.boundary_evidence_at,
            -offer[0].message.sender_id))
        if direction is None or item.message.boundary_evidence_at >= evidence_at:
            direction = BoundaryDirectionResult(True, local, 'DIRECT_BOUNDARY_GUIDANCE', 1)
            evidence_at = item.message.boundary_evidence_at
    if direction is not None and (can_navigate or state.active):
        state.guidance, state.evidence_at = direction, evidence_at
        state.heading_deg = robot.heading_deg
        if state.outward_reference is None:
            state.outward_reference = direction.direction_local
            state.reference_heading_deg = robot.heading_deg

    if not state.active or not peers:
        if state.pending:
            reason = rejected_ack or 'SUCCESSOR_UNAVAILABLE'
            state.failures[reason] = state.failures.get(reason, 0) + 1
        state.request_at, state.request_expired = None, False
    elif not arrived and peers and direction is not None and state.request_at is None:
        state.request_at = current_time
        state.requests += 1
    elif (state.request_at is not None and not state.request_expired
          and current_time - state.request_at > timeout):
        state.request_expired = True
        reason = rejected_ack or 'NO_FRESH_SUCCESSOR_ACK'
        state.failures[reason] = state.failures.get(reason, 0) + 1
    if arrived and not state.pending:
        state.active = False
    robot.recovery_boundary_active = robot.recovery_boundary_detected = state.active
    robot.recovery_boundary_session_id = context.recovery_session_id
    robot.recovery_boundary_direction_local = direction.direction_local if direction is not None else None
    robot.recovery_boundary_direction_valid = direction is not None
    robot.recovery_boundary_reason = direction.reason if direction is not None else direct.reason
    session = context.recovery_session_id
    if state.active and not was_active:
        simulation_event(f'[DynamicBoundaryActivated] id={robot.robot_id} session={session} '
              f'predecessor={state.predecessor_id}')
    if successor_id is not None:
        simulation_event(f'[DynamicBoundaryHandover] session={session} predecessor={robot.robot_id} successor={successor_id}')
    if was_active and not state.active:
        reason = 'HANDOVER_CONFIRMED' if successor_id is not None else 'JUNCTION_ARRIVED'
        simulation_event(f'[DynamicBoundaryReleased] id={robot.robot_id} session={session} reason={reason}')
        if successor_id is not None and can_navigate and not arrived:
            simulation_event(f'[JunctionNavigationContinued] id={robot.robot_id} session={session} '
                  f'direction_valid={direction is not None}')
    return direction, state.pending


def compute_filter_target_jam_direction(robot, context, jam_messages, *,
                                        anchor_relative_position, current_time, timeout,
                                        expected_attempt, witness_id=None):
    """Use a fresh direct JAM and locally observed Anchor as direction evidence.

    JAM is emitted only after the Anchor's existing Junction-centering gate.
    An RMM-negative neighbor by itself does not identify a Junction direction,
    especially for a Filter-only robot. This helper neither releases a hold nor
    changes a Tree, Target, RMM, or completion state.
    """
    _context_valid(context)
    recovery_context = SimpleNamespace(
        anchor_id=context.anchor_id, root_id=context.root_marker_id,
        branch_id=context.branch_id, session_id=context.recovery_session_id)
    decision = classify_recovery_target(robot, recovery_context, context)
    frozen_basis = getattr(robot, 'recovery_target_basis', frozenset())
    direct_rmm_target = (frozen_basis == {'BRANCH_RMM'} and 'BRANCH_RMM' in decision.basis)
    confirmed_filter = ('FILTER' in decision.basis and type(expected_attempt) is int
                        and expected_attempt > 0 and expected_attempt ==
                        getattr(robot, 'recovery_filter_formation_attempt_id', None))
    inherited_target = frozen_basis == {'PARENT_LINK'} and 'PARENT_LINK' in decision.basis
    if (not (confirmed_filter or direct_rmm_target or inherited_target)
            or not getattr(robot, 'recovery_target_member', False)
            or getattr(robot, 'recovery_target_session_id', None) != context.recovery_session_id):
        return BoundaryDirectionResult(False, None, 'NOT_CONFIRMED_FILTER_TARGET', 0)
    if anchor_relative_position is None:
        return BoundaryDirectionResult(False, None, 'ANCHOR_NOT_DIRECTLY_OBSERVED', 0)
    x, y = anchor_relative_position
    if not _finite(x, y) or math.hypot(x, y) <= 1e-9:
        return BoundaryDirectionResult(False, None, 'INVALID_LOCAL_ANCHOR_DIRECTION', 0)
    for message in tuple(jam_messages or ()):
        message_type = RecoveryMessageType.JAM if witness_id is None else RecoveryMessageType.JUNCTION_WITNESS
        sender_id = context.anchor_id if witness_id is None else witness_id
        if (getattr(message, 'message_type', None) is message_type
                and getattr(message, 'sender_id', None) == sender_id
                and (witness_id is None or message.origin_sender_id == context.anchor_id)
                and is_recovery_broadcast_message_valid(
                    message, current_time, timeout, anchor_id=context.anchor_id,
                    marker_id=context.root_marker_id, branch_id=context.branch_id,
                    filter_epoch=context.filter_epoch,
                    exploration_session_id=context.exploration_session_id,
                    recovery_session_id=context.recovery_session_id)):
            length = math.hypot(x, y)
            return BoundaryDirectionResult(True, (x / length, y / length),
                                           ('DIRECT_CENTERED_ANCHOR_JAM' if witness_id is None
                                            else 'DIRECT_JUNCTION_WITNESS'), 1, message.timestamp)
    return BoundaryDirectionResult(False, None, 'NO_VALID_DIRECT_JAM', 0)


def check_filter_target_boundary_exit(robot, context, snapshot, graph_input,
                                      jam_messages, *, anchor_relative_position,
                                      current_time, timeout, expected_attempt):
    """Check a Filter target's local direction and centralized leaf exit.

    The caller must supply an already validated current connectivity snapshot;
    this function does not publish, actuate, or change membership. A leaf
    removal preserves the paths of all other currently connected tree nodes.
    """
    from .centralized_bfs_recovery import BFSNodeState, validate_bfs_snapshot

    direction = compute_filter_target_jam_direction(
        robot, context, jam_messages, anchor_relative_position=anchor_relative_position,
        current_time=current_time, timeout=timeout, expected_attempt=expected_attempt)
    if not direction.valid:
        return direction
    if (getattr(robot, 'recovery_filter_formation_hold', False)
            or getattr(robot, 'recovery_initial_shepherd_hold', False)
            or getattr(robot, 'role_frozen', False)
            or getattr(robot, 'dmlst_recovery_complete', False)
            or getattr(robot, 'recovery_junction_return_complete', False)):
        return BoundaryDirectionResult(False, None, 'RECOVERY_HOLD_OR_COMPLETE', 0)
    try:
        validate_bfs_snapshot(graph_input, snapshot)
    except (TypeError, ValueError, KeyError, AttributeError):
        return BoundaryDirectionResult(False, None, 'INVALID_TREE', 0)
    if ((snapshot.recovery_session_id, snapshot.branch_id, snapshot.root_id)
            != (context.recovery_session_id, context.branch_id, context.root_marker_id)):
        return BoundaryDirectionResult(False, None, 'TREE_CONTEXT_MISMATCH', 0)
    rid = robot.robot_id
    if (snapshot.node_state_by_id.get(rid) is not BFSNodeState.LEAF
            or rid not in snapshot.connected_ids or snapshot.children_by_id.get(rid)
            or snapshot.parent_by_id.get(rid) not in snapshot.connected_ids
            or snapshot.parent_by_id[rid] not in graph_input.connectivity_graph[rid]):
        return BoundaryDirectionResult(False, None, 'NOT_CONNECTED_TREE_LEAF', 0)
    return direction


def evaluate_recovery_boundary(robot, neighbors, context, *, current_time, timeout):
    """Store visualization-only Boundary status without changing navigation."""
    previous_session = getattr(robot, 'recovery_boundary_session_id', None)
    was_boundary = getattr(robot, 'recovery_boundary_active', False)
    boundary = is_recovery_boundary_robot(
        robot, neighbors, context, current_time=current_time, timeout=timeout)
    robot.recovery_boundary_active = boundary
    robot.recovery_boundary_detected = boundary
    robot.recovery_boundary_session_id = context.recovery_session_id if boundary else None
    if not boundary:
        # A previously established hold is never released merely because a
        # state packet disappeared.  Explicit release must verify dependencies.
        if (getattr(robot, 'recovery_boundary_hold', False)
                and previous_session == context.recovery_session_id):
            robot.recovery_boundary_active = True
            robot.recovery_boundary_detected = True
            robot.recovery_boundary_session_id = context.recovery_session_id
            robot.recovery_boundary_reason = 'BOUNDARY_HOLD_RETAINED_AWAITING_RELEASE'
            return BoundaryDirectionResult(
                bool(getattr(robot, 'recovery_boundary_direction_valid', False)),
                getattr(robot, 'recovery_boundary_direction_local', None),
                robot.recovery_boundary_reason, 0)
        robot.recovery_boundary_reason = 'NOT_DIRECT_RMM_GAP_BOUNDARY'
        robot.recovery_boundary_direction_local = None
        robot.recovery_boundary_direction_valid = False
        return BoundaryDirectionResult(False, None, robot.recovery_boundary_reason, 0)
    direction = compute_recovery_boundary_direction(
        neighbors, context, current_time=current_time, timeout=timeout)
    if not was_boundary or previous_session != context.recovery_session_id:
        robot.recovery_boundary_release_requested = False
    robot.recovery_boundary_direction_local = direction.direction_local
    robot.recovery_boundary_direction_valid = direction.valid
    robot.recovery_boundary_reason = direction.reason
    return direction


def compute_recovery_gap_navigation(direction, *, max_speed):
    """Create a Junction-side command from this Robot's own RMM-gap bearing.

    Unlike ``compute_recovery_boundary_navigation``, this never approaches a
    Boundary Robot.  The caller's direction was calculated from direct,
    explicit RMM-missing neighbor reports in the caller's local frame.
    """
    if not _finite(max_speed) or max_speed < 0:
        raise ValueError('invalid boundary navigation max speed')
    if (not isinstance(direction, BoundaryDirectionResult) or not direction.valid
            or direction.direction_local is None):
        return BoundaryNavigationCommand((0.0, 0.0), None, (), 'NO_LOCAL_RMM_GAP_DIRECTION')
    x, y = direction.direction_local
    if not _finite(x, y) or math.hypot(x, y) <= 1.0e-9:
        return BoundaryNavigationCommand((0.0, 0.0), None, (), 'AMBIGUOUS_LOCAL_RMM_GAP')
    bearing = math.degrees(math.atan2(y, x))
    length = math.hypot(x, y)
    return BoundaryNavigationCommand(
        (max_speed * x / length, max_speed * y / length), bearing, (),
        'RMM_GAP_JUNCTION_DIRECTION',
    )


def release_recovery_boundary_hold(robot, context, *, dependencies_resolved,
                                   handover_safe):
    """Explicit release interface; no timeout or missing state releases a Boundary.

    Higher-level completion logic must request release only after it has
    established the needed local dependency condition.  This helper merely
    checks that condition and retains the hold otherwise.
    """
    _context_valid(context)
    if not getattr(robot, 'recovery_boundary_active', False):
        return False
    if getattr(robot, 'recovery_boundary_session_id', None) != context.recovery_session_id:
        return False
    if not dependencies_resolved or not handover_safe:
        robot.recovery_boundary_hold = True
        robot.recovery_boundary_reason = 'BOUNDARY_RELEASE_DEPENDENCY_UNRESOLVED'
        return False
    robot.recovery_boundary_hold = False
    robot.recovery_boundary_release_requested = True
    robot.recovery_boundary_reason = 'BOUNDARY_RELEASED_SAFE'
    return True


def can_enter_recovery_boundary_navigation(robot, direction, *, marker_reached,
                                            boundary_reached):
    """Gate phase transition without relaxing DMLST parent/child safety."""
    ready = (
        getattr(robot, 'recovery_target_member', False)
        and getattr(robot, 'tree_state', None) is TreeState.LEAF
        and not getattr(robot, 'recovery_boundary_hold', False)
        and not getattr(robot, 'dmlst_confirmed_child_ids', set())
        and not getattr(robot, 'dmlst_pending_child_ids', set())
        and getattr(robot, 'dmlst_outgoing_transaction', None) is None
        and getattr(robot, 'dmlst_parent_valid', False)
        and getattr(robot, 'dmlst_parent_confirmation', None) is not None
        and (marker_reached or boundary_reached)
        and isinstance(direction, BoundaryDirectionResult) and direction.valid
    )
    if ready:
        robot.recovery_navigation_phase = RecoveryNavigationPhase.BOUNDARY_NAVIGATION
    return ready


def compute_recovery_boundary_navigation(direct_boundaries, *, max_speed):
    """Build a receiver-local command toward directly observed Boundary Robots.

    Boundary Robot coordinates/directions are never reused.  Each caller must
    provide bearings measured in *its own* local frame.  This is only a command
    calculation; it neither actuates a Robot nor changes DMLST connectivity.
    """
    if not _finite(max_speed) or max_speed < 0:
        raise ValueError('invalid boundary navigation max speed')
    vectors = []
    ids = []
    for neighbor in tuple(direct_boundaries or ()):
        if not isinstance(neighbor, DirectBoundaryNavigationNeighbor):
            continue
        if (not neighbor.directly_observed
                or not _finite(neighbor.relative_x, neighbor.relative_y,
                               neighbor.local_bearing_deg)
                or math.hypot(neighbor.relative_x, neighbor.relative_y) <= 0.0):
            continue
        radians = math.radians(neighbor.local_bearing_deg)
        vectors.append((math.cos(radians), math.sin(radians)))
        ids.append(neighbor.robot_id)
    if not vectors:
        return BoundaryNavigationCommand((0.0, 0.0), None, (), 'NO_DIRECT_BOUNDARY')
    x = sum(vector[0] for vector in vectors)
    y = sum(vector[1] for vector in vectors)
    magnitude = math.hypot(x, y)
    if magnitude <= 1.0e-9:
        return BoundaryNavigationCommand((0.0, 0.0), None, tuple(sorted(ids)),
                                         'AMBIGUOUS_BOUNDARY_BEARING')
    bearing = math.degrees(math.atan2(y, x))
    return BoundaryNavigationCommand(
        (max_speed * x / magnitude, max_speed * y / magnitude), bearing,
        tuple(sorted(ids)), 'BOUNDARY_LOCAL_BEARING',
    )
