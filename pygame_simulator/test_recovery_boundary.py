"""Local Recovery Boundary classification and direction tests."""

from types import SimpleNamespace
import unittest

from pygame_simulator.modules.communication import (
    RecoveryMessageType,
    build_recovery_broadcast,
)
from pygame_simulator.modules.recovery_boundary import (
    DirectBoundaryNavigationNeighbor,
    DirectRecoveryBoundaryNeighbor,
    RecoveryBoundaryContext,
    compute_recovery_boundary_direction,
    compute_recovery_boundary_navigation,
    compute_recovery_gap_navigation,
    release_recovery_boundary_hold,
    can_enter_recovery_boundary_navigation,
    evaluate_recovery_boundary,
    is_recovery_boundary_robot,
)
from pygame_simulator.modules.robot_fsm import TreeState


def context():
    return RecoveryBoundaryContext(0, 9, 'B0', 3, 4, 5)


def robot(**changes):
    values = dict(recovery_filter_active=True, recovery_filter_hop_valid=True,
                  recovery_filter_branch_id='B0', recovery_filter_root_marker_id=9,
                  recovery_filter_session_id=4,
                  recovery_marked=True, recovery_marking_session_id=4,
                  recovery_target_member=True, recovery_target_session_id=4,
                  recovery_boundary_active=False, recovery_boundary_detected=False,
                  recovery_boundary_session_id=None, recovery_boundary_reason='NOT_EVALUATED',
                  recovery_boundary_direction_local=None,
                  recovery_boundary_direction_valid=False,
                  recovery_boundary_hold=False, tree_state=TreeState.LEAF,
                  dmlst_confirmed_child_ids=set(), dmlst_pending_child_ids=set(),
                  dmlst_outgoing_transaction=None, dmlst_parent_valid=True,
                  dmlst_parent_confirmation=object())
    values.update(changes)
    return SimpleNamespace(**values)


def neighbor(*, rmm_received=False, timestamp=10.0, branch_id='B0', session=4,
             direct=True, bearing=0.0):
    message = build_recovery_broadcast(
        sender_id=1, anchor_id=0, marker_id=9, branch_id=branch_id,
        exploration_session_id=3, recovery_session_id=session, filter_epoch=5,
        sequence=1, timestamp=timestamp, message_type=RecoveryMessageType.RECOVERY_STATE,
        filter_hop=None, recruitment_hop=None, recovery_hop=None,
        rmm_received=rmm_received,
    )
    return DirectRecoveryBoundaryNeighbor(message, 1.0, 0.0, bearing, direct)


class RecoveryBoundaryTests(unittest.TestCase):
    def test_only_direct_explicit_same_session_rmm_false_forms_boundary(self):
        item = robot()
        self.assertTrue(is_recovery_boundary_robot(
            item, (neighbor(),), context(), current_time=10.1, timeout=1.0))
        direction = evaluate_recovery_boundary(
            item, (neighbor(bearing=90.0),), context(), current_time=10.1, timeout=1.0)
        self.assertTrue(item.recovery_boundary_active)
        self.assertTrue(direction.valid)
        self.assertAlmostEqual(direction.direction_local[0], 0.0, places=6)
        self.assertGreater(direction.direction_local[1], 0.99)

    def test_unknown_missing_expired_or_previous_session_is_not_rmm_false(self):
        item = robot()
        self.assertFalse(is_recovery_boundary_robot(
            item, (), context(), current_time=10.1, timeout=1.0))
        self.assertFalse(is_recovery_boundary_robot(
            item, (neighbor(rmm_received=True),), context(), current_time=10.1, timeout=1.0))
        self.assertFalse(is_recovery_boundary_robot(
            item, (neighbor(timestamp=0.0),), context(), current_time=10.1, timeout=1.0))
        self.assertFalse(is_recovery_boundary_robot(
            item, (neighbor(session=3),), context(), current_time=10.1, timeout=1.0))
        self.assertFalse(is_recovery_boundary_robot(
            item, (neighbor(direct=False),), context(), current_time=10.1, timeout=1.0))

    def test_filter_and_self_rmm_are_required_and_ambiguous_bearings_fail(self):
        self.assertFalse(is_recovery_boundary_robot(
            robot(recovery_filter_active=False), (neighbor(),), context(), current_time=10.1, timeout=1.0))
        self.assertFalse(is_recovery_boundary_robot(
            robot(recovery_marked=False), (neighbor(),), context(), current_time=10.1, timeout=1.0))
        result = compute_recovery_boundary_direction(
            (neighbor(bearing=0.0), neighbor(bearing=180.0)), context(),
            current_time=10.1, timeout=1.0)
        self.assertFalse(result.valid)
        self.assertEqual(result.reason, 'AMBIGUOUS_LOCAL_BEARING')

    def test_boundary_navigation_uses_receivers_own_direct_bearing_only(self):
        command = compute_recovery_boundary_navigation((
            DirectBoundaryNavigationNeighbor(7, 0.0, 2.0, 90.0, True),
        ), max_speed=3.0)
        self.assertEqual(command.reason, 'BOUNDARY_LOCAL_BEARING')
        self.assertAlmostEqual(command.dmlst_command_velocity_local[0], 0.0, places=6)
        self.assertAlmostEqual(command.dmlst_command_velocity_local[1], 3.0, places=6)
        self.assertEqual(compute_recovery_boundary_navigation((), max_speed=3.0).reason,
                         'NO_DIRECT_BOUNDARY')

    def test_gap_navigation_moves_toward_explicit_rmm_missing_bearing(self):
        direction = compute_recovery_boundary_direction(
            (neighbor(bearing=90.0),), context(), current_time=10.1, timeout=1.0)
        command = compute_recovery_gap_navigation(direction, max_speed=3.0)
        self.assertEqual(command.reason, 'RMM_GAP_JUNCTION_DIRECTION')
        self.assertAlmostEqual(command.dmlst_command_velocity_local[0], 0.0, places=6)
        self.assertAlmostEqual(command.dmlst_command_velocity_local[1], 3.0, places=6)

    def test_boundary_hold_survives_loss_until_explicit_safe_release(self):
        item = robot(recovery_boundary_active=True, recovery_boundary_session_id=4,
                     recovery_boundary_hold=True)
        self.assertFalse(release_recovery_boundary_hold(
            item, context(), dependencies_resolved=False, handover_safe=True))
        self.assertTrue(item.recovery_boundary_hold)
        self.assertTrue(release_recovery_boundary_hold(
            item, context(), dependencies_resolved=True, handover_safe=True))
        self.assertFalse(item.recovery_boundary_hold)

    def test_navigation_transition_requires_arrival_leaf_hold_release_and_safe_parent(self):
        item = robot()
        direction = compute_recovery_boundary_direction(
            (neighbor(bearing=0.0),), context(), current_time=10.1, timeout=1.0)
        item.recovery_boundary_hold = True
        self.assertFalse(can_enter_recovery_boundary_navigation(
            item, direction, marker_reached=True, boundary_reached=False))
        item.recovery_boundary_hold = False
        item.tree_state = TreeState.INTERNAL
        self.assertFalse(can_enter_recovery_boundary_navigation(
            item, direction, marker_reached=True, boundary_reached=False))
        item.tree_state = TreeState.LEAF
        self.assertTrue(can_enter_recovery_boundary_navigation(
            item, direction, marker_reached=True, boundary_reached=False))


if __name__ == '__main__':
    unittest.main()
