"""Local DMLST recovery-completion evidence, distinct from Branch completion.

Reaching the Root Marker is a local goal-region fact.  It is not evidence that
the Robot crossed a Branch entrance into the Junction, nor that every Robot in
the Branch was recruited.  Completed Robots deliberately retain their DMLST
session and broadcast state as stationary relays; this module never resets a
tree connection or marks a DFS Branch VISITED.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

from .communication import RecoveryMessageType, is_recovery_broadcast_message_valid
from .robot_fsm import RecoveryNavigationPhase
from .map_geometry import BASE_OUTLET_RECT


@dataclass
class BaseReturnLedger:
    """Simulator evidence only. Mobility and radio membership are separate."""

    target_ids: frozenset[int]
    gate_passed_ids: set[int] = field(default_factory=set)
    arrived_ids: set[int] = field(default_factory=set)
    initial_base_ids: set[int] = field(default_factory=set)

    @property
    def complete(self):
        return self.target_ids <= self.arrived_ids

    def add_targets(self, target_ids):
        """Extend the ledger without discarding any physical arrival evidence."""
        self.target_ids |= frozenset(target_ids)

    def merge_evidence(self, other, ids):
        scope = self.target_ids & ids
        self.gate_passed_ids.update(other.gate_passed_ids & scope)
        self.arrived_ids.update(other.arrived_ids & scope)
        self.initial_base_ids.update(other.initial_base_ids & scope)

    def observe(self, robot, *, initial=False):
        rid = robot.robot_id
        if rid not in self.target_ids:
            return False
        position, previous = robot.position, robot.previous_position
        threshold_y = BASE_OUTLET_RECT.top
        in_base = (BASE_OUTLET_RECT.left + robot.radius <= position.x
                   <= BASE_OUTLET_RECT.right - robot.radius
                   and threshold_y + robot.radius <= position.y
                   <= BASE_OUTLET_RECT.bottom - 1 - robot.radius)
        if initial and in_base:
            # A deployed robot still on the Base side already has verified
            # occupancy. Keep this evidence separate from a witnessed crossing.
            self.initial_base_ids.add(rid)
        if previous.y <= threshold_y < position.y:
            fraction = (threshold_y - previous.y) / (position.y - previous.y)
            crossing_x = previous.x + (position.x - previous.x) * fraction
            if BASE_OUTLET_RECT.left <= crossing_x < BASE_OUTLET_RECT.right:
                self.gate_passed_ids.add(rid)
        arrived = in_base and (rid in self.gate_passed_ids or rid in self.initial_base_ids)
        just_arrived = arrived and rid not in self.arrived_ids
        if arrived:
            self.arrived_ids.add(rid)
        else:
            self.arrived_ids.discard(rid)
        return just_arrived


@dataclass(frozen=True)
class LocalRecoveryCompletion:
    complete: bool
    relay_required: bool
    reason: str
    marker_goal_reached: bool = False
    junction_return_complete: bool = False


@dataclass(frozen=True)
class JunctionReturnProgress:
    """Explicitly incomplete distributed-return status.

    These inputs intentionally remain external requirements: this module does
    not invent a Junction crossing detector, a global termination protocol, a
    Filter release rule, or a safe Tree departure policy.
    """

    complete: bool
    state: str
    missing_requirements: tuple[str, ...]


@dataclass(frozen=True)
class LocalJunctionArrival:
    arrived: bool
    reason: str
    jam_sender_id: int | None = None


@dataclass
class RecoveryCompletionLedger:
    """Session-scoped, monotonic target-arrival aggregate.

    The target set is frozen at recruitment finalization.  Reports are keyed
    by sender ID, so retransmission and a Parent handover cannot increment a
    count twice.  This is transport-neutral: a tree implementation may copy
    or merge the ledger while changing Parent without consulting world state.
    """

    session_id: int
    target_ids: frozenset[int]
    arrived_ids: set[int]

    def __init__(self, session_id, target_ids, arrived_ids=()):
        if type(session_id) is not int or session_id < 0:
            raise ValueError('invalid recovery session')
        frozen = frozenset(target_ids)
        if any(type(robot_id) is not int or robot_id < 0 for robot_id in frozen):
            raise ValueError('invalid target ID')
        arrived = set(arrived_ids)
        if not arrived <= frozen:
            raise ValueError('arrival report outside frozen target set')
        self.session_id = session_id
        self.target_ids = frozen
        self.arrived_ids = arrived

    def record(self, robot_id, *, session_id, junction_arrived):
        if session_id != self.session_id or type(junction_arrived) is not bool:
            return False
        if robot_id not in self.target_ids or not junction_arrived or robot_id in self.arrived_ids:
            return False
        self.arrived_ids.add(robot_id)
        return True

    def merge_after_handover(self, other):
        if not isinstance(other, RecoveryCompletionLedger):
            raise TypeError('completion ledger required')
        if other.session_id != self.session_id or other.target_ids != self.target_ids:
            raise ValueError('incompatible completion ledger')
        before = len(self.arrived_ids)
        self.arrived_ids.update(other.arrived_ids)
        return len(self.arrived_ids) != before

    @property
    def complete(self):
        return bool(self.target_ids) and self.arrived_ids == set(self.target_ids)

    def completion_verified(self, *, participant_scope_verified):
        """Gate terminal use of the aggregate; never grants DFS transition."""
        if type(participant_scope_verified) is not bool:
            raise TypeError('participant scope verification must be bool')
        return participant_scope_verified and self.complete


def evaluate_local_junction_arrival(
        robot, jam_messages, *, current_time, timeout, anchor_id, marker_id,
        branch_id, filter_epoch, exploration_session_id, recovery_session_id,
        anchor_relative_distance, defer_completion=False):
    """Confirm local Junction arrival from a direct, matching JAM plus range.

    A Marker/boundary fact is intentionally ignored.  A non-target may hear
    JAM but is never admitted to the completion aggregate.
    """
    # Losing direct Anchor sensing is a normal in-progress condition, not an
    # exception (callers represent it as ``inf``).
    if anchor_relative_distance == float('inf'):
        return LocalJunctionArrival(False, 'ANCHOR_NOT_DIRECTLY_OBSERVED')
    if (not _finite(anchor_relative_distance) or anchor_relative_distance < 0):
        raise ValueError('invalid Anchor-relative distance')
    if not (getattr(robot, 'recovery_target_member', False)
            and getattr(robot, 'recovery_target_session_id', None) == recovery_session_id):
        return LocalJunctionArrival(False, 'NOT_FROZEN_RECOVERY_TARGET')
    for jam in tuple(jam_messages):
        if (getattr(jam, 'message_type', None) is not RecoveryMessageType.JAM
                or getattr(jam, 'sender_id', None) != anchor_id
                or not is_recovery_broadcast_message_valid(
                    jam, current_time, timeout, anchor_id=anchor_id, marker_id=marker_id,
                    branch_id=branch_id, filter_epoch=filter_epoch,
                    exploration_session_id=exploration_session_id,
                    recovery_session_id=recovery_session_id)):
            continue
        if anchor_relative_distance > jam.junction_arrival_radius:
            return LocalJunctionArrival(False, 'OUTSIDE_JAM_ARRIVAL_RADIUS', jam.sender_id)
        record_junction_arrival(robot, defer_completion=defer_completion)
        return LocalJunctionArrival(True, 'JAM_AND_ANCHOR_RADIUS_CONFIRMED', jam.sender_id)
    return LocalJunctionArrival(False, 'NO_VALID_DIRECT_JAM')


def record_junction_arrival(robot, *, defer_completion=False):
    """Commit an arrival already verified by the local Recovery gate."""
    robot.dmlst_junction_return_complete = True
    robot.recovery_junction_return_complete = True
    if defer_completion:
        robot.recovery_navigation_phase = RecoveryNavigationPhase.ARRIVED_WAITING_TREE_EXIT
        return
    robot.dmlst_recovery_complete = True
    robot.dmlst_completion_reason = 'JUNCTION_ARRIVED'
    robot.recovery_navigation_phase = RecoveryNavigationPhase.JUNCTION_APPROACH


def _finite(*values):
    return all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
               for value in values)


def evaluate_local_marker_completion(
        robot, *, direct_root_marker_visible, direct_root_marker_distance,
        goal_radius, root_path_valid, mark_recovery_complete=False):
    """Approve only a dependency-free LEAF inside a directly observed goal area.

    Inputs are local sensing/connection facts.  The caller must not derive the
    marker distance from a world map.  A successful result retains relay duty;
    it neither releases the Parent nor claims Junction/Branch completion.
    """
    if getattr(robot, 'dmlst_recovery_complete', False):
        return LocalRecoveryCompletion(True, True, 'COMPLETE_RELAY', True,
                                       getattr(robot, 'dmlst_junction_return_complete', False))
    if (type(direct_root_marker_visible) is not bool or type(root_path_valid) is not bool
            or type(mark_recovery_complete) is not bool or not _finite(goal_radius) or goal_radius <= 0):
        raise ValueError('invalid local recovery-completion inputs')
    if not direct_root_marker_visible:
        return LocalRecoveryCompletion(False, False, 'MARKER_NOT_DIRECTLY_OBSERVED')
    if not _finite(direct_root_marker_distance):
        raise ValueError('invalid visible Marker distance')
    if direct_root_marker_distance > goal_radius:
        return LocalRecoveryCompletion(False, False, 'OUTSIDE_MARKER_GOAL_AREA')
    if not root_path_valid:
        return LocalRecoveryCompletion(False, False, 'ROOT_PATH_INVALID')
    if not getattr(robot, 'recovery_hop_valid', False):
        return LocalRecoveryCompletion(False, False, 'HOP_INVALID')
    if getattr(robot, 'dmlst_children_count', 0) != 0:
        return LocalRecoveryCompletion(False, False, 'POTENTIAL_CHILD_PRESENT')
    if getattr(robot, 'dmlst_confirmed_child_ids', set()) or getattr(robot, 'dmlst_pending_child_ids', set()):
        return LocalRecoveryCompletion(False, False, 'CHILD_RELATION_PRESENT')
    if any(record.unresolved for record in getattr(robot, 'dmlst_child_dependency_records', {}).values()):
        return LocalRecoveryCompletion(False, False, 'CHILD_DEPENDENCY_UNRESOLVED')
    if (getattr(robot, 'dmlst_outgoing_transaction', None) is not None
            or getattr(robot, 'dmlst_pending_parent_id', None) is not None
            or getattr(robot, 'dmlst_handover_motion_blocked', False)):
        return LocalRecoveryCompletion(False, False, 'HANDOVER_ACTIVE')
    if not getattr(robot, 'dmlst_parent_valid', False):
        return LocalRecoveryCompletion(False, False, 'PARENT_CONNECTION_INVALID')
    robot.dmlst_marker_goal_reached = True
    if not mark_recovery_complete:
        robot.dmlst_completion_reason = 'MARKER_GOAL_REACHED_JUNCTION_RETURN_UNVERIFIED'
        return LocalRecoveryCompletion(False, True, robot.dmlst_completion_reason, True,
                                       getattr(robot, 'dmlst_junction_return_complete', False))
    # Legacy callers may explicitly request the old relay completion semantics,
    # but the Recovery default reserves completion for Junction JAM arrival.
    robot.dmlst_recovery_complete = True
    robot.dmlst_completion_reason = 'MARKER_GOAL_REACHED_RELAY_RETAINED'
    return LocalRecoveryCompletion(True, True, robot.dmlst_completion_reason, True,
                                   getattr(robot, 'dmlst_junction_return_complete', False))


def junction_return_progress(*, junction_passage_verified=False,
                             distributed_completion_verified=False,
                             filter_release_verified=False,
                             safe_tree_exit_verified=False):
    """Report, but never infer, the requirements for DFS completion handoff."""
    values = {
        'JUNCTION_PASSAGE': junction_passage_verified,
        'DISTRIBUTED_COMPLETION': distributed_completion_verified,
        'FILTER_RELEASE': filter_release_verified,
        'SAFE_TREE_EXIT': safe_tree_exit_verified,
    }
    if any(type(value) is not bool for value in values.values()):
        raise TypeError('Junction return requirements must be bool')
    missing = tuple(name for name, verified in values.items() if not verified)
    return JunctionReturnProgress(not missing,
                                  'VERIFIED' if not missing else 'UNVERIFIED_REQUIREMENTS',
                                  missing)


def marker_completion_progress(*, participant_scope_verified, direct_messages):
    """Marker-local report summary; never asserts unknown remote scope complete."""
    if type(participant_scope_verified) is not bool:
        raise TypeError('participant_scope_verified must be bool')
    messages = tuple(direct_messages)
    completed = sum(getattr(message, 'recovery_complete', False) is True for message in messages)
    incomplete = sum(getattr(message, 'recovery_complete', False) is not True for message in messages)
    if not participant_scope_verified:
        state = 'UNVERIFIED_SCOPE'
    elif incomplete:
        state = 'DIRECT_REPORTS_IN_PROGRESS'
    else:
        # This means only currently directly reported participants.  A separate
        # distributed termination protocol is required before Branch success.
        state = 'DIRECT_REPORTS_COMPLETE_NOT_BRANCH_PROOF'
    return {'state': state, 'direct_completed': completed, 'direct_incomplete': incomplete}
