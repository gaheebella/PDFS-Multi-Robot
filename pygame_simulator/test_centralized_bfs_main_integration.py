"""Real simulator Robot, BFS scheduler, sensing and physics fixture."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pygame

from pygame_simulator.modules import final_pdfs as main
from pygame_simulator.modules.centralized_bfs_runtime import CentralizedBFSRuntime
from pygame_simulator.modules.communication import RecoveryMessageType, build_recovery_broadcast
from pygame_simulator.modules.recovery_boundary import RecoveryBoundaryContext


class BFSRuntimeIntegrationTests(unittest.TestCase):
    def test_boundary_transition_keeps_target_and_tree_connected(self):
        env = main.environment
        x, y = env.junction_rect.center
        root = env.Robot(float(x), float(y), 10)
        root.role, root.role_branch = 'MARKER', 'B'
        leaf = env.Robot(float(x + 2.35), float(y), 11)
        other = env.Robot(float(x + 5), float(y), 12)
        anchor = env.Robot(float(x - 10), float(y), 99)
        leaf.role = 'NORMAL'
        leaf.heading_deg = 0
        leaf.recovery_target_member = True
        leaf.recovery_target_session_id = 7
        leaf.recovery_marked = True
        leaf.recovery_marking_session_id = 7
        leaf.recovery_filter_formation_hold = False
        leaf.recovery_initial_shepherd_hold = False
        ctx = SimpleNamespace(session_id=7, exploration_session_id=3,
                              branch_id='B', root_id=10, anchor_id=99)
        boundary = RecoveryBoundaryContext(99, 10, 'B', 3, 7, 5)
        msg = build_recovery_broadcast(
            sender_id=12, anchor_id=99, marker_id=10, branch_id='B',
            exploration_session_id=3, recovery_session_id=7, filter_epoch=5,
            sequence=1, timestamp=1, message_type=RecoveryMessageType.RECOVERY_STATE,
            filter_hop=3, recruitment_hop=None, recovery_hop=None, rmm_received=False,
            outside_normal=True)
        runtime = CentralizedBFSRuntime(ctx, {11}, start_acknowledged=True)
        robots, swarm = [anchor, root, leaf, other], [root, leaf, other]
        with patch.object(env, 'COMM_RANGE', 3.0):
            _, commands = main.run_centralized_bfs_recovery_round(
                runtime, robots, anchor, swarm, boundary_context=boundary,
                state_deliveries={}, current_time=1, dt=.05)
            self.assertIn(11, commands)
            self.assertFalse(runtime.boundary_ids)
            leaf.recovery_target_basis = frozenset({'BRANCH_RMM'})
            tree, commands = main.run_centralized_bfs_recovery_round(
                runtime, robots, anchor, swarm, boundary_context=boundary,
                state_deliveries={11: (msg,)}, current_time=1, dt=.05)
            self.assertEqual(runtime.boundary_ids, {11})
            self.assertEqual(runtime.target_ids, {11})
            self.assertEqual(tree.connected_ids, {10, 11})
            self.assertIn(11, tree.participant_ids)
            self.assertFalse(leaf.recovery_boundary_hold)
            self.assertFalse(leaf.recovery_boundary_active)
            self.assertEqual(leaf.recovery_navigation_phase, main.RecoveryNavigationPhase.BOUNDARY_NAVIGATION)
            self.assertIn(11, commands)
            next_tree, _ = main.run_centralized_bfs_recovery_round(
                runtime, robots, anchor, swarm, boundary_context=boundary,
                state_deliveries={11: (msg,)}, current_time=1.1, dt=.05)
            self.assertIn(11, next_tree.participant_ids)
            jam = build_recovery_broadcast(
                sender_id=99, anchor_id=99, marker_id=10, branch_id='B',
                exploration_session_id=3, recovery_session_id=7, filter_epoch=5,
                sequence=2, timestamp=1.1, message_type=RecoveryMessageType.JAM,
                filter_hop=None, recruitment_hop=None, recovery_hop=None,
                rmm_received=False, junction_arrival_radius=2)
            arrival_args = dict(current_time=1.1, timeout=.5, anchor_id=99,
                                marker_id=10, branch_id='B', filter_epoch=5,
                                exploration_session_id=3, recovery_session_id=7)
            self.assertFalse(main.evaluate_local_junction_arrival(
                leaf, (jam,), anchor_relative_distance=3, **arrival_args).arrived)
            self.assertFalse(leaf.dmlst_recovery_complete)
            self.assertTrue(main.evaluate_local_junction_arrival(
                leaf, (jam,), anchor_relative_distance=1, defer_completion=True, **arrival_args).arrived)
            ledger = main.RecoveryCompletionLedger(7, runtime.target_ids)
            self.assertFalse(leaf.dmlst_recovery_complete)
            self.assertFalse(ledger.arrived_ids)
            main.run_centralized_bfs_recovery_round(
                runtime, robots, anchor, swarm, boundary_context=boundary,
                state_deliveries={}, current_time=1.2, dt=.05, completion_ledger=ledger)
            self.assertEqual(ledger.arrived_ids, {11})
            self.assertEqual(leaf.recovery_navigation_phase, main.RecoveryNavigationPhase.RETURNED_TO_NORMAL)
            self.assertFalse(ledger.completion_verified(participant_scope_verified=False))

    def test_actual_recovery_round_and_physics(self):
        env = main.environment
        x, y = env.junction_rect.center
        root = env.Robot(float(x), float(y), 10)
        root.role = 'MARKER'
        root.role_branch = 'B'
        middle = env.Robot(float(x + 2.5), float(y), 11)
        leaf = env.Robot(float(x + 5), float(y), 12)
        anchor = env.Robot(float(x - 10), float(y), 99)
        for robot in (middle, leaf):
            robot.role = 'NORMAL'
            robot.heading_deg = 0
            robot.recovery_target_member = True
            robot.recovery_target_session_id = 7
            robot.recovery_marked = True
            robot.recovery_marking_session_id = 7
            robot.recovery_filter_formation_hold = False
            robot.recovery_initial_shepherd_hold = False
            robot.recovery_boundary_hold = False
            robot.dmlst_recovery_complete = False
            robot.dmlst_parent_confirmation = None
        ctx = SimpleNamespace(session_id=7, branch_id='B', root_id=10, anchor_id=99)
        runtime = CentralizedBFSRuntime(ctx, {11, 12}, start_acknowledged=True)
        robots = [anchor, root, middle, leaf]
        swarm = [root, middle, leaf]
        by_id = {r.robot_id: r for r in robots}
        with patch.object(env, 'COMM_RANGE', 3.0):
            init = main.DMLSTInitializationRuntime(ctx, 0, allow_unverified_scope_recovery=True)
            stopped = {10: True, 11: True, 12: True}
            with self.assertRaises(ValueError):
                main.advance_centralized_bfs_initialization(
                    init, runtime, robots, by_id, anchor, stopped, start_acknowledged=False)
            waiting = main.advance_centralized_bfs_initialization(
                init, runtime, robots, by_id, anchor, {10: True, 11: False, 12: True},
                start_acknowledged=True)
            self.assertEqual(waiting['waiting'], 'physical_stop')
            ready = main.advance_centralized_bfs_initialization(
                init, runtime, robots, by_id, anchor, stopped, start_acknowledged=True)
            self.assertTrue(ready['ready'])
            tree, commands = main.run_centralized_bfs_recovery_round(
                runtime, robots, anchor, swarm, boundary_context=None,
                state_deliveries={}, current_time=1, dt=.05)
            self.assertEqual(tree.parent_by_id[12], 11)
            self.assertIn(12, commands)
            with patch.object(main, 'CENTRALIZED_BFS_LEAF_ONLY', True):
                _, leaf_only_commands = main.run_centralized_bfs_recovery_round(
                    runtime, robots, anchor, swarm, boundary_context=None,
                    state_deliveries={}, current_time=1, dt=.05)
                self.assertNotIn(11, leaf_only_commands)
                self.assertIn(12, leaf_only_commands)
            tree, commands = main.run_centralized_bfs_recovery_round(
                runtime, robots, anchor, swarm, boundary_context=None,
                state_deliveries={}, current_time=1, dt=.05)
            old_middle = middle.position.copy()
            old_root = root.position.copy()
            old_leaf = leaf.position.copy()
            self.assertIn(11, commands)
            for robot in swarm:
                result, lost = main.apply_centralized_bfs_physics(
                    robot, runtime, commands, by_id, anchor, swarm, .05)
                self.assertFalse(lost)
            self.assertLess(middle.position.x, old_middle.x)
            self.assertEqual(root.position, old_root)
            self.assertLess(leaf.position.distance_to(middle.position), old_leaf.distance_to(middle.position))
            self.assertLessEqual(leaf.position.distance_to(middle.position), env.COMM_RANGE)
            self.assertLessEqual(middle.position.distance_to(root.position), env.COMM_RANGE)
            self.assertGreaterEqual(leaf.position.distance_to(middle.position), leaf.radius + middle.radius)
            self.assertGreaterEqual(middle.position.distance_to(root.position), middle.radius + root.radius)
            self.assertIsNone(leaf.dmlst_parent_confirmation)
            # Removing the old parent link and creating a direct root link
            # changes the actual next command to point in the opposite direction.
            leaf.position.update(x - 2.5, y)
            tree, commands = main.run_centralized_bfs_recovery_round(
                runtime, robots, anchor, swarm, boundary_context=None,
                state_deliveries={}, current_time=2, dt=.05)
            self.assertEqual(tree.parent_by_id[12], 10)
            self.assertEqual(runtime.parent_switches, 1)
            self.assertGreater(runtime.update_count, 1)
            self.assertGreater(commands[12][0], 0)
            before = leaf.position.copy()
            result, lost = main.apply_centralized_bfs_physics(
                leaf, runtime, commands, by_id, anchor, swarm, .05)
            self.assertTrue(result['moved'])
            self.assertFalse(lost)
            self.assertGreater(leaf.position.x, before.x)
            leaf.position.update(x - 8, y)
            tree, commands = main.run_centralized_bfs_recovery_round(
                runtime, robots, anchor, swarm, boundary_context=None,
                state_deliveries={}, current_time=3, dt=.05)
            self.assertIn(12, tree.disconnected_ids)
            self.assertNotIn(12, commands)
            before = leaf.position.copy()
            result, lost = main.apply_centralized_bfs_physics(
                leaf, runtime, commands, by_id, anchor, swarm, .05)
            self.assertFalse(result['moved'])
            self.assertEqual(leaf.position, before)
