"""Robot-local evidence helpers for a future multi-seed DMLST recruitment.

This module deliberately has no access to Robot positions, maps, other robots,
or branch-wide inventories.  The caller supplies only a local odometry sample
and the Robot's local session context.  Evidence created here is advisory; it
does not select a recovery participant.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

from .communication import (
    DMLSTRecruitmentMessage,
    DMLSTRecruitmentSeedFlags,
    DMLSTRecruitmentState,
    is_dmlst_recruitment_message_valid,
)


@dataclass(frozen=True)
class LocalDisplacementObservation:
    """A displacement already expressed in the Robot's current local frame."""

    x: float
    y: float
    heading_delta_deg: float
    timestamp: float


class RecruitmentState(str, Enum):
    """Robot-local outcome; UNKNOWN evidence is deliberately not promoted."""

    UNDECIDED = "UNDECIDED"
    CANDIDATE = "CANDIDATE"
    MEMBER = "MEMBER"


@dataclass(frozen=True)
class RecruitmentPolicy:
    """Explicit heuristic limits supplied by config at scheduler integration."""

    motion_max_age: float
    min_motion_confidence: float
    former_direction_dot: float


@dataclass(frozen=True)
class DirectRecruitmentNeighbor:
    """One directly observed neighbor and its recruitment broadcast.

    Relative position and heading are expressed in the receiving Robot's local
    frame.  Relayed messages without a direct observation must set
    ``direct_observation_valid=False`` and cannot support directional evidence.
    """

    message: DMLSTRecruitmentMessage
    relative_x: float
    relative_y: float
    relative_heading_deg: float | None
    direct_observation_valid: bool


@dataclass(frozen=True)
class LocalRecruitmentContext:
    root_id: int
    branch_id: str
    exploration_session_id: int
    recovery_session_id: int
    current_time: float
    message_timeout: float
    direct_root_marker_link: bool
    self_is_anchor: bool
    self_is_root_marker: bool
    self_is_other_marker: bool
    self_is_frozen_guard: bool
    is_initial_backtracking_shepherd: bool
    stationary_verified: bool
    terminal_seed_constraints_verified: bool
    neighbors: tuple[DirectRecruitmentNeighbor, ...] = ()
    initial_backtracking_candidate: bool = False


@dataclass(frozen=True)
class RecruitmentEvaluation:
    """Ground-truth-only metrics; never consumed by Robot recruitment logic."""

    true_positive: int
    false_positive: int
    false_negative: int
    true_negative: int


@dataclass(frozen=True)
class TerminalSeedEvaluation:
    """One Robot's directly verifiable Terminal-Seed result."""

    valid: bool
    reason: str
    rear_dot: float | None


@dataclass(frozen=True)
class RecruitmentHopUpdate:
    """Independent Marker/Terminal hop results from one direct-neighbor snapshot."""

    marker_hop: int | None
    terminal_hop: int | None
    marker_source_id: int | None
    terminal_source_id: int | None
    marker_origin_timestamp: float | None
    terminal_origin_timestamp: float | None
    changed: bool


def measure_recruitment_outcomes(decisions_by_robot_id, ground_truth_member_ids):
    """Measure false positives/negatives outside the distributed controller."""
    truth = set(ground_truth_member_ids)
    decided_member = {robot_id for robot_id, state in decisions_by_robot_id.items()
                      if state == RecruitmentState.MEMBER}
    inventory = set(decisions_by_robot_id)
    return RecruitmentEvaluation(
        true_positive=len(decided_member & truth),
        false_positive=len(decided_member - truth),
        false_negative=len(truth - decided_member),
        true_negative=len((inventory - decided_member) - truth),
    )


def _clear_terminal_seed(robot, reason):
    robot.dmlst_terminal_seed_branch_id = None
    robot.dmlst_terminal_seed_exploration_session_id = None
    robot.dmlst_terminal_seed_recovery_session_id = None
    robot.dmlst_terminal_seed_valid = False
    robot.dmlst_terminal_hop = None
    robot.dmlst_terminal_seed_reject_reason = reason


def terminal_seed_matches_context(robot, context):
    """Return whether this Robot's own direct Terminal proof is current."""
    return (getattr(robot, 'dmlst_terminal_seed_valid', False)
            and getattr(robot, 'dmlst_terminal_seed_branch_id', None) == context.branch_id
            and getattr(robot, 'dmlst_terminal_seed_exploration_session_id', None)
            == context.exploration_session_id
            and getattr(robot, 'dmlst_terminal_seed_recovery_session_id', None)
            == context.recovery_session_id
            and getattr(robot, 'dmlst_terminal_hop', None) == 0)


def evaluate_terminal_seed_local(
        robot, *, branch_id, exploration_session_id, recovery_session_id,
        initial_backtracking_candidate, stationary_verified,
        anchor_directly_observed, anchor_direct_communication,
        anchor_line_of_sight, anchor_relative_x=None, anchor_relative_y=None,
        anchor_relative_heading_deg=None):
    """Approve only a directly observed, stationary rear-side Terminal Seed.

    ``anchor_relative_*`` are the candidate Robot's own local observation of
    the Anchor.  The existing Anchor-relative multi-hop pose is deliberately
    neither accepted nor inspected here.
    """
    if (not isinstance(branch_id, str) or not branch_id
            or type(exploration_session_id) is not int or exploration_session_id < 0
            or type(recovery_session_id) is not int or recovery_session_id < 0):
        raise ValueError('invalid terminal seed session')
    if not initial_backtracking_candidate:
        _clear_terminal_seed(robot, 'NOT_INITIAL_BACKTRACKING_CANDIDATE')
        return TerminalSeedEvaluation(False, robot.dmlst_terminal_seed_reject_reason, None)
    if getattr(robot, 'role', None) != 'SHEPHERD' or getattr(robot, 'role_frozen', False):
        _clear_terminal_seed(robot, 'ROLE_NOT_MOBILE_SHEPHERD')
        return TerminalSeedEvaluation(False, robot.dmlst_terminal_seed_reject_reason, None)
    if not stationary_verified:
        _clear_terminal_seed(robot, 'NOT_STATIONARY')
        return TerminalSeedEvaluation(False, robot.dmlst_terminal_seed_reject_reason, None)
    if not anchor_directly_observed:
        _clear_terminal_seed(robot, 'ANCHOR_NOT_DIRECTLY_OBSERVED')
        return TerminalSeedEvaluation(False, robot.dmlst_terminal_seed_reject_reason, None)
    if not anchor_direct_communication:
        _clear_terminal_seed(robot, 'ANCHOR_NOT_DIRECT_COMMUNICATION')
        return TerminalSeedEvaluation(False, robot.dmlst_terminal_seed_reject_reason, None)
    if not anchor_line_of_sight:
        _clear_terminal_seed(robot, 'ANCHOR_LOS_BLOCKED')
        return TerminalSeedEvaluation(False, robot.dmlst_terminal_seed_reject_reason, None)
    if not _finite(anchor_relative_x, anchor_relative_y, anchor_relative_heading_deg):
        _clear_terminal_seed(robot, 'ANCHOR_RELATIVE_POSE_UNAVAILABLE')
        return TerminalSeedEvaluation(False, robot.dmlst_terminal_seed_reject_reason, None)
    radians = math.radians(anchor_relative_heading_deg)
    anchor_forward = (math.cos(radians), math.sin(radians))
    # Positive Anchor-forward projection means the Anchor lies ahead of this
    # Robot; equivalently, the Robot is behind Anchor progress.
    rear_dot = (anchor_relative_x * anchor_forward[0]
                + anchor_relative_y * anchor_forward[1])
    if rear_dot <= 0.0:
        _clear_terminal_seed(robot, 'NOT_BEHIND_ANCHOR_PROGRESS')
        return TerminalSeedEvaluation(False, robot.dmlst_terminal_seed_reject_reason, rear_dot)
    robot.dmlst_terminal_seed_branch_id = branch_id
    robot.dmlst_terminal_seed_exploration_session_id = exploration_session_id
    robot.dmlst_terminal_seed_recovery_session_id = recovery_session_id
    robot.dmlst_terminal_seed_valid = True
    robot.dmlst_terminal_hop = 0
    robot.dmlst_terminal_seed_reject_reason = 'ACTIVE_DIRECT_REAR_STATIONARY'
    return TerminalSeedEvaluation(True, robot.dmlst_terminal_seed_reject_reason, rear_dot)


def update_local_recruitment_hops(robot, context, *, is_root_marker, is_terminal_seed):
    """Compute two independent hop gradients from fresh direct broadcasts.

    This is relay state only.  It neither reads RecruitmentState nor promotes a
    Robot to MEMBER.  Origin timestamps are checked separately so re-broadcast
    cannot make old Marker/Terminal information fresh.
    """
    if not isinstance(context, LocalRecruitmentContext):
        raise TypeError('a LocalRecruitmentContext is required')
    marker_candidates = []
    terminal_candidates = []
    for neighbor in context.neighbors:
        if not _direct_neighbor_message_valid(neighbor, context):
            continue
        message = neighbor.message
        if (message.marker_hop is not None
                and _finite(message.marker_origin_timestamp)
                and 0 <= context.current_time - message.marker_origin_timestamp <= context.message_timeout):
            marker_candidates.append((message.marker_hop + 1, message.sender_id,
                                      message.marker_origin_timestamp))
        if (message.terminal_hop is not None
                and _finite(message.terminal_origin_timestamp)
                and 0 <= context.current_time - message.terminal_origin_timestamp <= context.message_timeout):
            terminal_candidates.append((message.terminal_hop + 1, message.sender_id,
                                        message.terminal_origin_timestamp))
    marker = (0, robot.robot_id, context.current_time) if is_root_marker else (
        min(marker_candidates, default=(None, None, None), key=lambda item: (item[0], item[1])))
    terminal = (0, robot.robot_id, context.current_time) if is_terminal_seed else (
        min(terminal_candidates, default=(None, None, None), key=lambda item: (item[0], item[1])))
    previous = (getattr(robot, 'dmlst_recruitment_marker_hop', None),
                getattr(robot, 'dmlst_recruitment_terminal_hop', None),
                getattr(robot, 'dmlst_recruitment_marker_hop_source_id', None),
                getattr(robot, 'dmlst_recruitment_terminal_hop_source_id', None),
                getattr(robot, 'dmlst_recruitment_marker_hop_origin_timestamp', None),
                getattr(robot, 'dmlst_recruitment_terminal_hop_origin_timestamp', None))
    current = (marker[0], terminal[0], marker[1], terminal[1], marker[2], terminal[2])
    (robot.dmlst_recruitment_marker_hop,
     robot.dmlst_recruitment_terminal_hop,
     robot.dmlst_recruitment_marker_hop_source_id,
     robot.dmlst_recruitment_terminal_hop_source_id,
     robot.dmlst_recruitment_marker_hop_origin_timestamp,
     robot.dmlst_recruitment_terminal_hop_origin_timestamp) = current
    robot.dmlst_recruitment_hops_valid = marker[0] is not None or terminal[0] is not None
    robot.dmlst_recruitment_session_id = context.recovery_session_id
    return RecruitmentHopUpdate(*current, previous != current)


def _finite(*values):
    return all(isinstance(value, (int, float)) and not isinstance(value, bool)
               and math.isfinite(value) for value in values)


def reset_seed_motion_evidence(robot, *, evidence="FORMER_INITIAL_SHEPHERD_RELEASED"):
    """Start a new session's transient motion and retained-history evidence."""
    robot.seed_motion_direction_local = None
    robot.seed_motion_valid = False
    robot.seed_motion_timestamp = None
    robot.seed_motion_confidence = 0.0
    robot.seed_exploration_evidence = evidence
    robot._seed_motion_samples = []
    robot._seed_motion_sensor_heading_deg = None
    robot.seed_exploration_history_direction_local = None
    robot.seed_exploration_history_timestamp = None
    robot.seed_exploration_history_confidence = 0.0
    robot.seed_exploration_history_valid = False


def invalidate_seed_motion(robot, reason):
    """Invalidate only fresh motion; preserve prior session-scoped history."""
    robot.seed_motion_valid = False
    robot.seed_motion_confidence = 0.0
    robot.seed_exploration_evidence = f"INVALID:{reason}"


def former_initial_shepherd_history_valid(robot, *, branch_id, exploration_session_id):
    """Check retained exploration history without treating it as current motion.

    History is session-scoped and is cleared by session rollover, rather than
    by an Anchor hold or the short current-motion freshness window.  It remains
    advisory evidence and never proves Branch membership.
    """
    return (getattr(robot, 'was_initial_shepherd', False)
            and getattr(robot, 'initial_shepherd_seed_valid', False)
            and getattr(robot, 'initial_shepherd_branch_id', None) == branch_id
            and getattr(robot, 'initial_shepherd_session_id', None) == exploration_session_id
            and getattr(robot, 'seed_exploration_history_valid', False)
            and getattr(robot, 'seed_exploration_history_direction_local', None) is not None
            and _finite(getattr(robot, 'seed_exploration_history_timestamp', None),
                        getattr(robot, 'seed_exploration_history_confidence', None)))


def _rotate_to_current_frame(vector, heading_delta_deg):
    """Express an old local vector in the Robot's current local frame."""
    radians = math.radians(heading_delta_deg)
    cosine, sine = math.cos(radians), math.sin(radians)
    x, y = vector
    # Equivalent to a -heading_delta rotation: a fixed world direction appears
    # rotated opposite to the Robot's own turn in its new local frame.
    return cosine * x + sine * y, -sine * x + cosine * y


def expire_seed_motion(robot, current_time, *, max_age_seconds=1.0):
    """Invalidate stale evidence; returns whether it remains fresh and valid."""
    if not _finite(current_time, max_age_seconds) or max_age_seconds <= 0:
        raise ValueError("motion expiry values must be finite and positive")
    timestamp = robot.seed_motion_timestamp
    if timestamp is None or not _finite(timestamp) or current_time < timestamp:
        invalidate_seed_motion(robot, "TIMESTAMP")
        return False
    if current_time - timestamp > max_age_seconds:
        invalidate_seed_motion(robot, "STALE")
        return False
    return bool(robot.seed_motion_valid)


def update_seed_motion_from_local_odometry(
    robot,
    observation: LocalDisplacementObservation,
    *,
    branch_id: str,
    exploration_session_id: int,
    window_seconds=1.0,
    min_sample_distance=0.02,
    min_net_distance=0.10,
    min_coherence=0.55,
):
    """Update Former-Initial-Shepherd movement evidence from local odometry.

    The direction is a unit tuple in the Robot's *current* local frame.  Old
    samples are frame-rotated by the locally observed heading delta before the
    window is combined.  No participant decision is made here.
    """
    if not isinstance(observation, LocalDisplacementObservation):
        raise TypeError("a LocalDisplacementObservation is required")
    if (not isinstance(branch_id, str) or not branch_id
            or type(exploration_session_id) is not int or exploration_session_id < 0):
        raise ValueError("valid branch and exploration session are required")
    if (not _finite(observation.x, observation.y, observation.heading_delta_deg, observation.timestamp,
                    window_seconds, min_sample_distance, min_net_distance, min_coherence)
            or window_seconds <= 0 or min_sample_distance <= 0 or min_net_distance <= 0
            or not 0 < min_coherence <= 1):
        raise ValueError("invalid local motion observation or thresholds")
    if not (robot.was_initial_shepherd and robot.initial_shepherd_seed_valid
            and robot.initial_shepherd_branch_id == branch_id
            and robot.initial_shepherd_session_id == exploration_session_id):
        invalidate_seed_motion(robot, "SEED_SCOPE")
        return False

    samples = list(getattr(robot, "_seed_motion_samples", ()))
    rotated = []
    for sample_time, x, y in samples:
        if not _finite(sample_time, x, y) or sample_time > observation.timestamp:
            continue
        if observation.timestamp - sample_time <= window_seconds:
            x, y = _rotate_to_current_frame((x, y), observation.heading_delta_deg)
            rotated.append((sample_time, x, y))
    displacement = math.hypot(observation.x, observation.y)
    if displacement < min_sample_distance:
        robot._seed_motion_samples = rotated
        if robot.seed_motion_direction_local is not None:
            robot.seed_motion_direction_local = _rotate_to_current_frame(
                robot.seed_motion_direction_local, observation.heading_delta_deg,
            )
        if getattr(robot, 'seed_exploration_history_direction_local', None) is not None:
            robot.seed_exploration_history_direction_local = _rotate_to_current_frame(
                robot.seed_exploration_history_direction_local, observation.heading_delta_deg,
            )
        if robot.seed_motion_timestamp is None:
            invalidate_seed_motion(robot, "INSUFFICIENT_MOTION")
            return False
        robot.seed_motion_confidence *= 0.5
        robot.seed_exploration_evidence = "LOCAL_ODOMETRY_LOW_MOTION"
        return expire_seed_motion(robot, observation.timestamp, max_age_seconds=window_seconds)

    rotated.append((observation.timestamp, observation.x, observation.y))
    robot._seed_motion_samples = rotated
    total_distance = sum(math.hypot(x, y) for _, x, y in rotated)
    net_x = sum(x for _, x, _ in rotated)
    net_y = sum(y for _, _, y in rotated)
    net_distance = math.hypot(net_x, net_y)
    coherence = net_distance / total_distance if total_distance else 0.0
    if net_distance < min_net_distance:
        invalidate_seed_motion(robot, "INSUFFICIENT_MOTION")
        return False
    if coherence < min_coherence:
        invalidate_seed_motion(robot, "IRREGULAR_OR_CANCELLING")
        return False

    robot.seed_motion_direction_local = (net_x / net_distance, net_y / net_distance)
    robot.seed_motion_timestamp = observation.timestamp
    robot.seed_motion_confidence = min(1.0, coherence * min(1.0, total_distance / min_net_distance))
    robot.seed_motion_valid = True
    robot.seed_exploration_evidence = "LOCAL_ODOMETRY_DIRECTION"
    # Retain a coherent exploration-direction history in the Robot's current
    # local frame.  Future self-rotation is handled in the low-motion path.
    robot.seed_exploration_history_direction_local = robot.seed_motion_direction_local
    robot.seed_exploration_history_timestamp = observation.timestamp
    robot.seed_exploration_history_confidence = robot.seed_motion_confidence
    robot.seed_exploration_history_valid = True
    return True


def _validate_policy(policy):
    if not isinstance(policy, RecruitmentPolicy):
        raise TypeError('a RecruitmentPolicy is required')
    if (not _finite(policy.motion_max_age, policy.min_motion_confidence,
                    policy.former_direction_dot)
            or policy.motion_max_age <= 0
            or not 0 <= policy.min_motion_confidence <= 1
            or not -1 <= policy.former_direction_dot <= 1):
        raise ValueError('invalid recruitment policy')


def _seed_scope_matches(robot, context):
    return (robot.was_initial_shepherd and robot.initial_shepherd_seed_valid
            and robot.initial_shepherd_branch_id == context.branch_id
            and robot.initial_shepherd_session_id == context.exploration_session_id)


def _own_former_seed_qualified(robot, context, policy):
    return (former_initial_shepherd_history_valid(
                robot, branch_id=context.branch_id,
                exploration_session_id=context.exploration_session_id)
            and robot.seed_exploration_history_confidence >= policy.min_motion_confidence)


def _rotate_sender_direction_to_receiver(direction, relative_heading_deg):
    if relative_heading_deg is None or not _finite(relative_heading_deg, *direction):
        return None
    radians = math.radians(relative_heading_deg)
    cosine, sine = math.cos(radians), math.sin(radians)
    x, y = direction
    return cosine * x - sine * y, sine * x + cosine * y


def _direct_neighbor_message_valid(neighbor, context):
    message = neighbor.message
    return (neighbor.direct_observation_valid
            and _finite(neighbor.relative_x, neighbor.relative_y)
            and is_dmlst_recruitment_message_valid(
                message, context.current_time, context.message_timeout,
                root_id=context.root_id, branch_id=context.branch_id,
                exploration_session_id=context.exploration_session_id,
                recovery_session_id=context.recovery_session_id))


def _direct_former_support(neighbor, context, policy):
    """Return sender ID only for a direct, forward-side Former-Guard clue.

    A negative dot product is intentionally not exclusion evidence: a Robot
    behind a Former Initial Shepherd can still be inside a curved Branch.
    """
    if not _direct_neighbor_message_valid(neighbor, context):
        return None
    message = neighbor.message
    if not (message.evidence_is_direct and message.motion_valid
            and message.motion_confidence >= policy.min_motion_confidence
            and message.seed_flags & DMLSTRecruitmentSeedFlags.FORMER_INITIAL_SHEPHERD):
        return None
    direction = _rotate_sender_direction_to_receiver(
        message.motion_direction_local, neighbor.relative_heading_deg)
    if direction is None:
        return None
    # Receiver relative to sender is the inverse of its direct observation.
    direction_dot = direction[0] * -neighbor.relative_x + direction[1] * -neighbor.relative_y
    return message.sender_id if direction_dot >= policy.former_direction_dot else None


def _direct_terminal_support(neighbor, context):
    if not _direct_neighbor_message_valid(neighbor, context):
        return None
    message = neighbor.message
    if (message.evidence_is_direct
            and message.seed_flags & DMLSTRecruitmentSeedFlags.INITIAL_BACKTRACKING_SHEPHERD):
        return message.sender_id
    return None


def _direct_member_route(neighbor, context):
    if not _direct_neighbor_message_valid(neighbor, context):
        return None
    message = neighbor.message
    if (message.recruitment_state == DMLSTRecruitmentState.MEMBER
            and message.marker_hop is not None):
        return message
    return None


def _set_local_recruitment_state(robot, state, *, marker_hop=None, terminal_hop=None, reason=''):
    robot.dmlst_recruitment_state = state
    # RecruitmentState is not relay state.  A state change must not erase a
    # Marker/Terminal gradient computed from the previous direct snapshot.
    if marker_hop is not None:
        robot.dmlst_recruitment_marker_hop = marker_hop
    if terminal_hop is not None:
        robot.dmlst_recruitment_terminal_hop = terminal_hop
    robot.dmlst_recruitment_reason = reason
    return state


def evaluate_local_multi_seed_recruitment(robot, context, policy):
    """Estimate one Robot's state from direct observations and its own history.

    This is deliberately a conservative heuristic, not a proof of Branch
    membership.  It never enumerates robots or mutates any other Robot.  A
    candidate becomes MEMBER only through a direct Root Marker link or through
    a directly observed, already-MEMBER neighbor with a marker-hop route.
    """
    if not isinstance(context, LocalRecruitmentContext):
        raise TypeError('a LocalRecruitmentContext is required')
    _validate_policy(policy)
    if (not isinstance(context.branch_id, str) or not context.branch_id
            or type(context.root_id) is not int
            or type(context.exploration_session_id) is not int
            or type(context.recovery_session_id) is not int
            or not _finite(context.current_time, context.message_timeout)
            or context.message_timeout < 0):
        raise ValueError('invalid local recruitment context')
    if context.self_is_anchor or context.self_is_other_marker or context.self_is_frozen_guard:
        return _set_local_recruitment_state(robot, RecruitmentState.UNDECIDED, reason='INELIGIBLE_ROLE')
    if context.self_is_root_marker:
        return _set_local_recruitment_state(robot, RecruitmentState.MEMBER, marker_hop=0,
                                            reason='ROOT_MARKER')
    if context.direct_root_marker_link:
        # Marker 1-hop is both a candidate clue and an immediately verified
        # local Root path, so it may become a MEMBER in this same evaluation.
        return _set_local_recruitment_state(robot, RecruitmentState.MEMBER, marker_hop=1,
                                            reason='DIRECT_ROOT_MARKER')

    own_former = _own_former_seed_qualified(robot, context, policy)
    own_terminal = (context.is_initial_backtracking_shepherd and context.stationary_verified
                    and context.terminal_seed_constraints_verified)
    terminal_candidate = context.initial_backtracking_candidate
    own_branch_history = (getattr(robot, 'exploration_branch_id', None) == context.branch_id
                          and getattr(robot, 'exploration_session_id', None)
                          == context.exploration_session_id)
    dual_hop = (getattr(robot, 'dmlst_recruitment_marker_hop', None) is not None
                and getattr(robot, 'dmlst_recruitment_terminal_hop', None) is not None)
    support_sources = set()
    if own_former:
        support_sources.add(('self', 'former'))
    if own_terminal:
        support_sources.add(('self', 'terminal'))

    routes = []
    relay_corridor_neighbor = False
    for neighbor in context.neighbors:
        message = neighbor.message
        former_sender = _direct_former_support(neighbor, context, policy)
        if former_sender is not None:
            support_sources.add((former_sender, 'former'))
        terminal_sender = _direct_terminal_support(neighbor, context)
        if terminal_sender is not None:
            support_sources.add((terminal_sender, 'terminal'))
        route = _direct_member_route(neighbor, context)
        if route is not None:
            routes.append(route)
        if (message.recruitment_state in (DMLSTRecruitmentState.CANDIDATE,
                                          DMLSTRecruitmentState.MEMBER)
                and (message.marker_hop is not None or message.terminal_hop is not None)):
            relay_corridor_neighbor = True

    # Relay hops alone never establish Branch membership.  They can extend an
    # already local Branch/Terminal/Former clue across a directly observed
    # Candidate/MEMBER corridor, including a corner where the Former is absent.
    branch_support = terminal_candidate or (own_branch_history and dual_hop)
    relay_support = dual_hop and relay_corridor_neighbor
    if not support_sources and not branch_support and not relay_support:
        return _set_local_recruitment_state(robot, RecruitmentState.UNDECIDED,
                                            reason='NO_LOCAL_BRANCH_OR_SEED_EVIDENCE')

    # A member route originating from the same neighbor that supplied the only
    # external seed is not independent evidence.  Own Former/Terminal history
    # is independent of a neighbor's route because it is locally retained.
    # Directly observed route and seed may originate from one Robot.  They are
    # not counted as two independent proofs, but a local candidate still needs
    # only one verified Marker-rooted MEMBER route to transition to MEMBER.
    if not routes:
        terminal_hop = 0 if own_terminal else getattr(robot, 'dmlst_recruitment_terminal_hop', None)
        return _set_local_recruitment_state(robot, RecruitmentState.CANDIDATE,
                                            terminal_hop=terminal_hop,
                                            reason='LOCAL_EVIDENCE_WITHOUT_ROOTED_MEMBER_ROUTE')

    route = min(routes, key=lambda item: item.marker_hop)
    terminal_hop = 0 if own_terminal else (None if route.terminal_hop is None else route.terminal_hop + 1)
    return _set_local_recruitment_state(robot, RecruitmentState.MEMBER,
                                        marker_hop=route.marker_hop + 1,
                                        terminal_hop=terminal_hop,
                                        reason='INDEPENDENT_SEED_AND_MEMBER_ROUTE')


def initialize_root_connected_local_member(robot, context):
    """Initialize only this locally approved member's existing DMLST state.

    The caller must run this only after ``evaluate_local_multi_seed_recruitment``
    returned MEMBER.  No participant inventory is accepted or inspected.
    """
    if getattr(robot, 'dmlst_recruitment_state', RecruitmentState.UNDECIDED) != RecruitmentState.MEMBER:
        return False
    if getattr(robot, 'dmlst_recruitment_marker_hop', None) is None:
        return False
    initializer = getattr(robot, 'initialize_dmlst_recovery', None)
    if not callable(initializer):
        raise TypeError('Robot lacks local DMLST initializer')
    initializer(context.recovery_session_id, context.branch_id, context.root_id)
    return True
