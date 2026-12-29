"""Independent session and motion checks for the BFS backend."""
from types import SimpleNamespace
import unittest

from pygame_simulator.modules.centralized_bfs_recovery import BFSRecoveryInput, BFSTreeSnapshot, build_bfs_tree
from pygame_simulator.modules.centralized_bfs_runtime import (
    CentralizedBFSRuntime, check_bfs_motion_eligibility,
)


class BFSMotionEligibilityTests(unittest.TestCase):
    def setUp(self):
        self.ctx = SimpleNamespace(session_id=7, branch_id='B', root_id=0, anchor_id=9)
        self.root = SimpleNamespace(robot_id=0, role='MARKER', role_branch='B')
        self.robot = SimpleNamespace(robot_id=2, role='NORMAL', recovery_target_member=True,
                                     recovery_target_session_id=7, recovery_marked=True,
                                     recovery_marking_session_id=7)
        self.data = BFSRecoveryInput(7, 'B', 0, {1, 2}, {0: {1}, 1: {0, 2}, 2: {1}})
        self.snapshot = build_bfs_tree(self.data, generation=1)

    def check(self, *, link=True):
        return check_bfs_motion_eligibility(self.robot, self.root, self.ctx, {1, 2},
                                            self.data, self.snapshot, link_valid=link)

    def test_leaf_does_not_require_dmlst_confirmation(self):
        self.assertTrue(self.check().allowed)
        self.assertFalse(self.check(link=False).allowed)

    def test_confirmed_filter_target_can_move_without_forged_rmm(self):
        item = self.robot
        item.recovery_marked = False
        item.recovery_marking_session_id = None
        item.recovery_filter_active = True
        item.recovery_filter_hop_valid = True
        item.recovery_filter_hop = 2
        item.recovery_filter_membership_finalized = True
        item.recovery_filter_finalized_session_id = 7
        item.recovery_filter_formation_complete = True
        item.recovery_filter_formation_session_id = 7
        item.recovery_filter_formation_attempt_id = 1
        item.recovery_filter_branch_id = 'B'
        item.recovery_filter_session_id = 7
        item.recovery_filter_root_marker_id = 0
        item.recovery_filter_epoch = 5
        fctx = SimpleNamespace(branch_id='B', recovery_session_id=7, root_marker_id=0,
                               anchor_id=9, filter_epoch=5)
        result = check_bfs_motion_eligibility(item, self.root, self.ctx, {1, 2},
                                               self.data, self.snapshot, link_valid=True,
                                               filter_context=fctx)
        self.assertTrue(result.allowed)
        self.assertFalse(item.recovery_marked)
        item.recovery_filter_formation_hold = True
        result = check_bfs_motion_eligibility(item, self.root, self.ctx, {1, 2},
                                               self.data, self.snapshot, link_valid=True,
                                               filter_context=fctx)
        self.assertFalse(result.allowed)

    def test_common_holds_and_session(self):
        for field, value in [('recovery_boundary_hold', True),
                             ('recovery_filter_formation_hold', True),
                             ('dmlst_recovery_complete', True),
                             ('recovery_target_session_id', 8),
                             ('recovery_marked', False)]:
            with self.subTest(field=field):
                sentinel = object()
                original = getattr(self.robot, field, sentinel)
                setattr(self.robot, field, value)
                self.assertFalse(self.check().allowed)
                if original is sentinel:
                    delattr(self.robot, field)
                else:
                    setattr(self.robot, field, original)

    def test_root_internal_disconnected_and_wrong_root(self):
        self.robot.robot_id = 1
        self.assertTrue(self.check().allowed)
        self.assertFalse(check_bfs_motion_eligibility(
            self.robot, self.root, self.ctx, {1, 2}, self.data, self.snapshot,
            link_valid=True, leaf_only=True).allowed)
        self.robot.robot_id = 0
        self.assertEqual(self.check().reason, 'ROOT')
        self.robot.robot_id = 2
        self.root.role_branch = 'OTHER'
        self.assertEqual(self.check().reason, 'INVALID_CONTEXT_OR_ROOT')
        self.root.role_branch = 'B'
        self.data = BFSRecoveryInput(7, 'B', 0, {1, 2}, {0: {1}, 1: {0}, 2: set()})
        self.snapshot = build_bfs_tree(self.data, generation=2)
        self.assertFalse(self.check().allowed)

    def test_inconsistent_snapshot_is_rejected(self):
        current = self.snapshot
        self.snapshot = BFSTreeSnapshot(
            current.root_id, current.recovery_session_id, current.branch_id,
            current.participant_ids, {0: None, 1: 0, 2: 0}, current.children_by_id,
            current.hop_by_id, current.node_state_by_id, current.connected_ids,
            current.disconnected_ids, current.generation)
        self.assertEqual(self.check().reason, 'INVALID_TREE')

    def test_runtime_ack_scope_refresh_and_leaf_exit(self):
        class Position:
            def __init__(self, x):
                self.x, self.y = x, 0
            def copy(self):
                return Position(self.x)
        self.root.position = Position(0)
        middle = SimpleNamespace(robot_id=1, position=Position(1),
                                 recovery_target_member=True, recovery_target_session_id=7)
        self.robot.position = Position(2)
        robots = [self.root, middle, self.robot]
        with self.assertRaises(ValueError):
            CentralizedBFSRuntime(self.ctx, {1, 2}, start_acknowledged=False)
        runtime = CentralizedBFSRuntime(self.ctx, {1, 2}, start_acknowledged=True)
        def refresh():
            return runtime.refresh(robots, root=self.root, anchor_id=9, comm_range=1,
                                   line_of_sight=lambda a, b: True)
        first = refresh()
        self.assertTrue(runtime.enter_boundary(1))
        self.assertTrue(runtime.enter_boundary(2))
        self.assertEqual(runtime.target_ids, {1, 2})
        self.assertEqual(runtime.boundary_ids, {1, 2})
        self.assertFalse(runtime.exit_arrived(self.robot))
        middle.recovery_junction_return_complete = True
        self.assertFalse(runtime.exit_arrived(middle))
        self.robot.recovery_junction_return_complete = True
        self.assertTrue(runtime.exit_arrived(self.robot))
        self.assertEqual(runtime.exited_ids, {2})
        second = refresh()
        self.assertEqual(second.participant_ids, {0, 1})
        self.assertEqual(first.participant_ids, {0, 1, 2})
        self.assertEqual(runtime.update_count, 2)

    def test_boundary_release_preserves_children_and_pending_arrival(self):
        from pygame import Vector2

        self.root.position = Vector2(0, 0)
        middle = SimpleNamespace(robot_id=1, position=Vector2(1, 0),
                                 recovery_target_member=True, recovery_target_session_id=7)
        self.robot.position = Vector2(2, 0)
        robots = [self.root, middle, self.robot]
        runtime = CentralizedBFSRuntime(self.ctx, {1, 2}, start_acknowledged=True)

        def refresh():
            runtime.refresh(robots, root=self.root, anchor_id=9, comm_range=1,
                            line_of_sight=lambda a, b: True)

        refresh()
        self.assertTrue(runtime.enter_boundary(1))
        self.assertFalse(runtime.release_boundary(middle))
        self.assertEqual(runtime.tree.snapshot.parent_by_id[2], 1)

        self.robot.position.x = 1
        refresh()
        self.assertTrue(runtime.release_boundary(middle))
        self.assertEqual(runtime.tree.snapshot.parent_by_id[2], 0)
        self.assertEqual(runtime.target_ids, {1, 2})
        self.assertEqual(runtime.junction_approach_ids, {1})
        self.assertFalse(runtime.exit_arrived(middle))

        middle.recovery_junction_return_complete = True
        self.assertTrue(runtime.exit_arrived(middle))
        self.assertFalse(runtime.junction_approach_ids)
        self.assertEqual(runtime.exited_ids, {1})

        self.robot.position.x = 3
        refresh()
        self.robot.recovery_junction_return_complete = True
        self.assertIn(2, runtime.tree.snapshot.disconnected_ids)
        self.assertFalse(runtime.exit_arrived(self.robot))
        self.assertIn(2, runtime.active_ids)
        self.assertFalse(runtime.tree_exit_complete)
