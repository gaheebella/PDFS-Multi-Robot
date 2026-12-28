"""Robot-local Recovery Boundary classification and direction visualization.

No navigation command, TreeState, RobotState, or physical position is changed
here.  The caller supplies only direct-neighbor observations from its local
sensor/communication round.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from types import SimpleNamespace

from .communication import (
    RecoveryBroadcastMessage,
    RecoveryMessageType,
    RECOVERY_STATE_OUTSIDE_FILTER,
    is_recovery_broadcast_message_valid,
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


@dataclass(frozen=True)
class BoundaryDirectionResult:
    valid: bool
    direction_local: tuple[float, float] | None
    reason: str
    neighbor_count: int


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


def _direct_recovery_state_valid(neighbor, context, *, current_time, timeout):
    """Accept only a directly observed, fresh state from the same session."""
    if not isinstance(neighbor, DirectRecoveryBoundaryNeighbor):
        return False
    if not neighbor.direct_observation_valid:
        return False
    if not _finite(neighbor.relative_x, neighbor.relative_y, neighbor.local_bearing_deg):
        return False
    if math.hypot(neighbor.relative_x, neighbor.relative_y) <= 0.0:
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


def _explicit_direct_rmm_missing(neighbor, context, *, current_time, timeout):
    return (_direct_recovery_state_valid(neighbor, context, current_time=current_time, timeout=timeout)
            and neighbor.message.rmm_received is False)


def is_recovery_boundary_robot(robot, neighbors, context, *, current_time, timeout):
    """Classify only from local Filter/RMM facts and direct explicit reports."""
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
    if current_attempt and _filter_member_for_context(robot, context):
        return None  # Active local membership without a matching commit is uncertain.
    return RECOVERY_STATE_OUTSIDE_FILTER


def update_dynamic_boundary(robot, neighbors, context, *, completed_attempt, current_time, timeout):
    """Refresh the interface classification independently of Target selection."""
    boundary = (finalized_filter_state_code(robot, context, completed_attempt=completed_attempt) in (1, 2)
                and _self_rmm_received(robot, context)
                and any(_explicit_direct_rmm_missing(item, context, current_time=current_time,
                                                     timeout=timeout) for item in neighbors))
    robot.recovery_boundary_active = robot.recovery_boundary_detected = boundary
    robot.recovery_boundary_session_id = context.recovery_session_id if boundary else None
    robot.recovery_boundary_hold = False
    return boundary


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
    if not overlap_count:
        return BoundaryDirectionResult(False, None, 'NO_DIRECT_FILTER_AND_RMM_NEIGHBOR', 0)

    branch_length = math.hypot(branch_x, branch_y)
    if branch_length <= 0.5 * overlap_count:
        return BoundaryDirectionResult(False, None, 'AMBIGUOUS_FILTER_AND_RMM_BEARING', overlap_count)
    outward = (-branch_x / branch_length, -branch_y / branch_length)
    if not outside_neighbors:
        return BoundaryDirectionResult(True, outward, 'OPPOSITE_FILTER_AND_RMM', overlap_count)

    outside = compute_recovery_boundary_direction(outside_neighbors, context,
                                                   current_time=current_time, timeout=timeout,
                                                   min_coherence=0.5)
    evidence_count = overlap_count + len(outside_neighbors)
    if not outside.valid:
        return BoundaryDirectionResult(False, None, 'AMBIGUOUS_OUTSIDE_FILTER_BEARING', evidence_count)
    # A strong outward inference must agree with the independent outside signal.
    alignment = sum(a * b for a, b in zip(outward, outside.direction_local))
    if alignment < math.sqrt(0.5):
        return BoundaryDirectionResult(False, None, 'CONFLICTING_FILTER_JUNCTION_BEARINGS', evidence_count)
    return BoundaryDirectionResult(True, outside.direction_local,
                                   'FILTER_OUTSIDE_AGREEMENT', evidence_count)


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
    if (not (confirmed_filter or direct_rmm_target)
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
                                            else 'DIRECT_JUNCTION_WITNESS'), 1)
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
