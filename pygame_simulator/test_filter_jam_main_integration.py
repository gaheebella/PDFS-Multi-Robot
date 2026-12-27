"""Actual Robot and BFS round fixture; this is not a full main-loop run."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest

from pygame_simulator.modules import final_pdfs as main
from pygame_simulator.modules.centralized_bfs_runtime import CentralizedBFSRuntime
from pygame_simulator.modules.communication import RecoveryMessageType, build_recovery_broadcast
from pygame_simulator.modules.recovery_boundary import RecoveryBoundaryContext


class FilterOnlyMainFixtureTests(unittest.TestCase):
    def test_sequential_physics_reduces_step_before_losing_child_link(self):
        env = main.environment
        x, y = env.junction_rect.center
        root, parent, child, anchor = (env.Robot(x + offset, y, rid) for offset, rid in
                                       ((0, 10), (2.6, 11), (5.5, 12), (-10, 99)))
        root.role, root.role_branch = 'MARKER', 'B'
        parent.heading_deg = 0
        for node in (parent, child):
            node.recovery_target_member, node.recovery_target_session_id = True, 7
        context = SimpleNamespace(session_id=7, branch_id='B', root_id=10, anchor_id=99)
        runtime = CentralizedBFSRuntime(context, {11, 12}, start_acknowledged=True)
        robots, swarm = [anchor, root, parent, child], [root, parent, child]
        with patch.object(env, 'COMM_RANGE', 3), patch.object(main, '_marker_sensor_line_of_sight', return_value=True):
            runtime.refresh(robots, root=root, anchor_id=99, comm_range=3,
                            line_of_sight=lambda a, b: True)
            result, lost = main.apply_centralized_bfs_physics(
                parent, runtime, {11: (-6, 0)}, {r.robot_id: r for r in robots},
                anchor, swarm, .05)
        self.assertTrue(result['moved'], str((result, parent.radius, getattr(parent, 'role_frozen', None),
                                               runtime.tree.snapshot.parent_by_id)))
        self.assertFalse(lost)
        self.assertTrue(result['link_step_reduced'])
        self.assertLessEqual(parent.position.distance_to(child.position), 3)

    def test_tentative_radio_failure_leaves_pose_and_velocity_unchanged(self):
        env = main.environment
        x, y = env.junction_rect.center
        root, leaf, anchor = (env.Robot(x + dx, y, rid) for dx, rid in
                              ((0, 10), (2.6, 11), (-10, 99)))
        root.role, root.role_branch = 'MARKER', 'B'
        leaf.heading_deg = 0
        leaf.recovery_target_member, leaf.recovery_target_session_id = True, 7
        context = SimpleNamespace(session_id=7, branch_id='B', root_id=10, anchor_id=99)
        runtime = CentralizedBFSRuntime(context, {11}, start_acknowledged=True)
        robots = [anchor, root, leaf]
        position = leaf.position.copy()

        def radio_los(first, second):
            return leaf.position == position

        with patch.object(env, 'COMM_RANGE', 3), patch.object(main, '_marker_sensor_line_of_sight', radio_los):
            runtime.refresh(robots, root=root, anchor_id=99, comm_range=3, line_of_sight=radio_los)
            result, lost = main.apply_centralized_bfs_physics(
                leaf, runtime, {11: (-6, 0)}, {r.robot_id: r for r in robots}, anchor, [root, leaf], .05)
        self.assertFalse(result['moved'])
        self.assertFalse(lost)
        self.assertIn('RADIO_LINK_ROLLBACK', result['reasons'])
        self.assertEqual(leaf.position, position)
        self.assertEqual(leaf.velocity.length_squared(), 0)

    def test_filter_only_enters_boundary_and_arrival_remains_separate(self):
        env = main.environment
        x, y = env.junction_rect.center
        root = env.Robot(x, y, 10)
        root.role, root.role_branch = 'MARKER', 'B'
        leaf = env.Robot(x + 2.35, y, 11)
        anchor = env.Robot(x + 2.5, y - 3, 99)
        leaf.role = 'NORMAL'
        leaf.recovery_target_member, leaf.recovery_target_session_id = True, 7
        leaf.recovery_marked, leaf.recovery_marking_session_id = False, None
        leaf.recovery_filter_active = leaf.recovery_filter_hop_valid = True
        leaf.recovery_filter_hop = 1
        leaf.recovery_filter_membership_finalized = True
        leaf.recovery_filter_finalized_session_id = 7
        leaf.recovery_filter_formation_complete = True
        leaf.recovery_filter_formation_session_id = 7
        leaf.recovery_filter_formation_attempt_id = 2
        leaf.recovery_filter_branch_id, leaf.recovery_filter_session_id = 'B', 7
        leaf.recovery_filter_root_marker_id, leaf.recovery_filter_epoch = 10, 5
        leaf.recovery_filter_formation_hold = False
        leaf.recovery_initial_shepherd_hold = False
        context = SimpleNamespace(session_id=7, exploration_session_id=3,
                                  branch_id='B', root_id=10, anchor_id=99)
        boundary = RecoveryBoundaryContext(99, 10, 'B', 3, 7, 5)
        jam = build_recovery_broadcast(sender_id=99, anchor_id=99, marker_id=10,
            branch_id='B', exploration_session_id=3, recovery_session_id=7,
            filter_epoch=5, sequence=1, timestamp=1, message_type=RecoveryMessageType.JAM,
            filter_hop=None, recruitment_hop=None, recovery_hop=None,
            rmm_received=False, junction_arrival_radius=2)
        runtime = CentralizedBFSRuntime(context, {11}, start_acknowledged=True)
        robots, swarm = [anchor, root, leaf], [root, leaf]
        kwargs = dict(boundary_context=boundary, state_deliveries={}, current_time=1,
                      dt=.05, filter_attempt=2)
        with patch.object(env, 'COMM_RANGE', 8), patch.object(main, '_marker_sensor_line_of_sight', return_value=True):
            main.run_centralized_bfs_recovery_round(runtime, robots, anchor, swarm,
                                                     jam_deliveries={}, **kwargs)
            self.assertIn(11, runtime.active_ids)
            leaf.recovery_filter_formation_hold = True
            main.run_centralized_bfs_recovery_round(runtime, robots, anchor, swarm,
                                                     jam_deliveries={11: (jam,)}, **kwargs)
            self.assertIn(11, runtime.active_ids)
            leaf.recovery_filter_formation_hold = False
            wrong_attempt = dict(kwargs, filter_attempt=3)
            main.run_centralized_bfs_recovery_round(runtime, robots, anchor, swarm,
                                                     jam_deliveries={11: (jam,)}, **wrong_attempt)
            self.assertIn(11, runtime.active_ids)
            tree, commands = main.run_centralized_bfs_recovery_round(
                runtime, robots, anchor, swarm, jam_deliveries={11: (jam,)}, **kwargs)
            self.assertEqual(runtime.boundary_ids, {11})
            self.assertEqual(runtime.target_ids, {11})
            self.assertIn(11, tree.participant_ids)
            self.assertFalse(leaf.recovery_marked)
            self.assertFalse(leaf.dmlst_recovery_complete)
            self.assertIn(11, commands)
            result, lost = main.apply_centralized_bfs_physics(
                leaf, runtime, commands, {r.robot_id: r for r in robots}, anchor, swarm, .05)
            self.assertTrue(result['moved'])
            self.assertFalse(lost)
            arrival = dict(current_time=1, timeout=.5, anchor_id=99, marker_id=10,
                           branch_id='B', filter_epoch=5, exploration_session_id=3,
                           recovery_session_id=7)
            self.assertFalse(main.evaluate_local_junction_arrival(
                leaf, (jam,), anchor_relative_distance=3, **arrival).arrived)
            self.assertTrue(main.evaluate_local_junction_arrival(
                leaf, (jam,), anchor_relative_distance=1, **arrival).arrived)
            self.assertTrue(leaf.recovery_target_member)
            self.assertFalse(leaf.recovery_marked)


if __name__ == '__main__':
    unittest.main()
