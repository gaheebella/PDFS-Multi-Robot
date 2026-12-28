"""Local evidence and Tree-exit checks; no simulator ground truth is an input."""
from types import SimpleNamespace
import unittest

from pygame_simulator.modules.centralized_bfs_recovery import BFSRecoveryInput, build_bfs_tree
from pygame_simulator.modules.communication import RecoveryMessageType, build_recovery_broadcast
from pygame_simulator.modules.recovery_boundary import (
    RecoveryBoundaryContext, check_filter_target_boundary_exit,
    compute_filter_target_jam_direction,
)
from pygame_simulator.modules.recovery_target_evidence import classify_recovery_target


class FilterJamEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.ctx = RecoveryBoundaryContext(0, 9, 'B', 3, 4, 5)
        self.robot = SimpleNamespace(
            robot_id=1, role='NORMAL', role_frozen=False,
            recovery_marked=False, recovery_marking_session_id=None,
            recovery_target_member=True, recovery_target_session_id=4,
            recovery_filter_active=True, recovery_filter_hop_valid=True,
            recovery_filter_hop=1, recovery_filter_membership_finalized=True,
            recovery_filter_finalized_session_id=4, recovery_filter_formation_complete=True,
            recovery_filter_formation_session_id=4, recovery_filter_formation_attempt_id=2,
            recovery_filter_branch_id='B', recovery_filter_session_id=4,
            recovery_filter_root_marker_id=9, recovery_filter_epoch=5)

    def jam(self, **override):
        fields = dict(sender_id=0, anchor_id=0, marker_id=9, branch_id='B',
                      exploration_session_id=3, recovery_session_id=4, filter_epoch=5,
                      sequence=1, timestamp=1, message_type=RecoveryMessageType.JAM,
                      filter_hop=None, recruitment_hop=None, recovery_hop=None,
                      rmm_received=False, junction_arrival_radius=2)
        fields.update(override)
        return build_recovery_broadcast(**fields)

    def direction(self, messages, position=(-3, 4), now=1):
        return compute_filter_target_jam_direction(
            self.robot, self.ctx, messages, anchor_relative_position=position,
            current_time=now, timeout=.5, expected_attempt=2)

    def test_local_jam_gives_direction_without_forging_rmm(self):
        result = self.direction([self.jam()])
        self.assertTrue(result.valid)
        self.assertEqual(result.direction_local, (-.6, .8))
        self.assertFalse(self.robot.recovery_marked)
        self.assertIsNone(self.robot.recovery_marking_session_id)
        self.assertTrue(self.robot.recovery_target_member)

    def test_unknown_stale_or_wrong_session_is_not_direction(self):
        for messages, pos, now in [([], (-3, 4), 1), ([self.jam()], None, 1),
                                  ([self.jam()], (-3, 4), 2),
                                  ([self.jam(recovery_session_id=6)], (-3, 4), 1),
                                  ([self.jam(branch_id='C')], (-3, 4), 1)]:
            self.assertFalse(self.direction(messages, pos, now).valid)
        self.robot.recovery_filter_formation_attempt_id = 1
        self.assertFalse(self.direction([self.jam()]).valid)

    def test_departure_uses_witness_direction_instead_of_a_cached_anchor_jam(self):
        witness = self.jam(message_type=RecoveryMessageType.JUNCTION_WITNESS,
                           sender_id=12, origin_sender_id=0)
        def direction(messages, now=1):
            return compute_filter_target_jam_direction(
                self.robot, self.ctx, messages, anchor_relative_position=(-3, 4),
                current_time=now, timeout=.5, expected_attempt=2, witness_id=12)

        self.assertFalse(direction([self.jam()]).valid)
        self.assertFalse(direction([witness], now=2).valid)
        result = direction([self.jam(), witness])
        self.assertEqual(result.reason, 'DIRECT_JUNCTION_WITNESS')
        self.assertEqual(result.direction_local, (-.6, .8))

    def test_only_connected_leaf_can_exit_and_holds_block(self):
        def check(graph):
            data = BFSRecoveryInput(4, 'B', 9, {1, 2}, graph)
            tree = build_bfs_tree(data)
            return check_filter_target_boundary_exit(
                self.robot, self.ctx, tree, data, [self.jam()],
                anchor_relative_position=(-3, 4), current_time=1, timeout=.5,
                expected_attempt=2)
        self.assertFalse(check({9: {1}, 1: {9, 2}, 2: {1}}).valid)
        self.assertFalse(check({9: {2}, 1: set(), 2: {9}}).valid)
        graph = {9: {1, 2}, 1: {9}, 2: {9}}
        self.robot.recovery_filter_formation_hold = True
        self.assertFalse(check(graph).valid)
        self.robot.recovery_filter_formation_hold = False
        self.assertTrue(check(graph).valid)
        self.assertTrue(self.robot.recovery_target_member)
        self.assertFalse(self.robot.recovery_marked)

    def test_identical_local_facts_do_not_establish_side(self):
        context = SimpleNamespace(anchor_id=0, root_id=9, branch_id='B', session_id=4)
        # The same RMM and scope can occur on either side when a message went
        # around a Filter gap. Neither topology nor geometric side is observed.
        robot = SimpleNamespace(robot_id=3, role='NORMAL', role_frozen=False,
                                recovery_marked=True, recovery_marking_session_id=4)
        self.assertEqual(classify_recovery_target(robot, context, self.ctx).basis, {'BRANCH_RMM'})


if __name__ == '__main__':
    unittest.main()
