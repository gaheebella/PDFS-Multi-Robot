"""Local DMLST recovery-completion evidence, distinct from Branch completion.

Reaching the Root Marker is a local goal-region fact.  It is not evidence that
the Robot crossed a Branch entrance into the Junction, nor that every Robot in
the Branch was recruited.  Completed Robots deliberately retain their DMLST
session and broadcast state as stationary relays; this module never resets a
tree connection or marks a DFS Branch VISITED.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class LocalRecoveryCompletion:
    complete: bool
    relay_required: bool
    reason: str


def _finite(*values):
    return all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
               for value in values)


def evaluate_local_marker_completion(
        robot, *, direct_root_marker_visible, direct_root_marker_distance,
        goal_radius, root_path_valid):
    """Approve only a dependency-free LEAF inside a directly observed goal area.

    Inputs are local sensing/connection facts.  The caller must not derive the
    marker distance from a world map.  A successful result retains relay duty;
    it neither releases the Parent nor claims Junction/Branch completion.
    """
    if getattr(robot, 'dmlst_recovery_complete', False):
        return LocalRecoveryCompletion(True, True, 'COMPLETE_RELAY')
    if (type(direct_root_marker_visible) is not bool or type(root_path_valid) is not bool
            or not _finite(direct_root_marker_distance, goal_radius) or goal_radius <= 0):
        raise ValueError('invalid local recovery-completion inputs')
    if not direct_root_marker_visible:
        return LocalRecoveryCompletion(False, False, 'MARKER_NOT_DIRECTLY_OBSERVED')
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
    robot.dmlst_recovery_complete = True
    robot.dmlst_completion_reason = 'MARKER_GOAL_REACHED_RELAY_RETAINED'
    return LocalRecoveryCompletion(True, True, robot.dmlst_completion_reason)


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
