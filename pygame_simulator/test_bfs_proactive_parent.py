"""Exercise the production BFS round with a diamond radio graph."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import pygame
from pygame_simulator.modules import final_pdfs as sim
from pygame_simulator.modules.centralized_bfs_runtime import CentralizedBFSRuntime


class ProactiveParentTests(TestCase):
    def run_diamond(self, wall):
        env = sim.environment
        x, y = env.junction_rect.center
        nodes = [env.Robot(x + dx, y + dy, rid) for rid, dx, dy in
                 [(0, 0, 0), (1, 2, 2), (2, 2, -2), (3, 4, 0), (99, -10, 0)]]
        root, first, second, child, anchor = nodes
        root.role, root.role_branch = 'MARKER', 'B'
        for node in nodes[1:4]:
            node.heading_deg = 0
            node.recovery_marked = node.recovery_target_member = True
            node.recovery_target_session_id = node.recovery_marking_session_id = 7
        second.recovery_initial_shepherd_hold = True
        ctx = SimpleNamespace(session_id=7, branch_id='B', root_id=0, anchor_id=99)
        runtime = CentralizedBFSRuntime(ctx, {1, 2, 3}, start_acknowledged=True)
        sensor = sim.build_local_obstacle_observation

        def sense(robot, *args, **kwargs):
            obs = sensor(robot, *args, **kwargs)
            if wall and robot is child:
                a = pygame.Vector2(-1, .85)
                surface = SimpleNamespace(segment_start_local=a, segment_end_local=a + (0, .2))
                return replace(obs, static_obstacles=(surface,))
            return obs

        with patch.object(env, 'COMM_RANGE', 2.835 if not wall else 3.7), patch.object(
                sim, 'build_local_obstacle_observation', side_effect=sense):
            tree, commands = sim.run_centralized_bfs_recovery_round(
                runtime, nodes, anchor, nodes[:-1], boundary_context=None,
                state_deliveries={}, current_time=1, dt=.05)
        self.assertEqual(tree.parent_by_id[3], 2)
        self.assertIn(3, tree.children_by_id[2])
        self.assertNotIn(3, tree.children_by_id[1])
        self.assertLess(commands[3][1], 0)

    def test_wall_switch(self):
        self.run_diamond(True)

    def test_link_switch(self):
        self.run_diamond(False)

    def test_early_open_preserves_dfs_order_and_other_gates(self):
        states = {name: dict(visit_state=state, opened=False, initial_shepherd_ids=set(),
                             marker_id=i) for i, (name, state) in enumerate(
                                 [('A', 'ACTIVE'), ('B', 'UNVISITED'), ('C', 'UNVISITED')])}
        order = ['A', 'C', 'B']
        guard = sim.environment.Robot(0, 0, 8)
        guard.role, guard.role_branch, guard.role_frozen = 'SHEPHERD', 'C', True
        states['C']['initial_shepherd_ids'].add(8)
        self.assertEqual(sim.open_next_recovery_branch(order, states, 'A', {8: guard}, 8), 'C')
        self.assertEqual(guard.role, 'NORMAL')
        self.assertFalse(guard.role_frozen)
        self.assertTrue(states['C']['opened'])
        self.assertFalse(states['B']['opened'])
        self.assertEqual(states['C']['visit_state'], 'UNVISITED')
        self.assertIsNone(sim.open_next_recovery_branch(order, states, 'A', {}, 8))

    def test_overlapping_normal_and_bfs_integrate_in_one_step(self):
        env = sim.environment
        x, y = env.junction_rect.center
        root, child, peer, anchor = [env.Robot(x + dx, y, rid) for dx, rid in
                                    [(0, 0), (3, 1), (3.1, 2), (-9, 99)]]
        root.role, root.role_branch = 'MARKER', 'B'
        child.recovery_target_member = child.recovery_marked = True
        child.recovery_target_session_id = child.recovery_marking_session_id = 7
        ctx = SimpleNamespace(session_id=7, branch_id='B', root_id=0, anchor_id=99)
        runtime = CentralizedBFSRuntime(ctx, {1}, start_acknowledged=True)
        nodes = [root, child, peer, anchor]
        swarm = nodes[:-1]
        with patch.object(env, 'COMM_RANGE', 4):
            _, commands = sim.run_centralized_bfs_recovery_round(
                runtime, nodes, anchor, swarm, boundary_context=None,
                state_deliveries={}, current_time=1, dt=.02)
            result, lost = sim.apply_centralized_bfs_physics(
                child, runtime, commands, {r.robot_id: r for r in nodes}, anchor, swarm, .02)
            peer.velocity.update(1, 0)
            before = peer.position.copy()
            sim.integrate_sph_only_robot(peer, .02)
        self.assertTrue(result['moved'])
        self.assertFalse(lost)
        self.assertNotEqual(peer.position, before)

    def test_joint_replan_changes_hops_and_recomputes_child_velocity(self):
        env = sim.environment
        x, y = env.junction_rect.center
        nodes = [env.Robot(x + dx, y + dy, rid) for rid, dx, dy in
                 [(0, 0, 0), (1, 2.6, 0), (2, 1.5, 2), (3, 5.58, 0),
                  (4, 4.1, 1.8), (99, -10, 0)]]
        root, *targets, anchor = nodes
        root.role, root.role_branch = 'MARKER', 'B'
        for node in targets:
            node.heading_deg = 0
            node.recovery_marked = node.recovery_target_member = True
            node.recovery_target_session_id = node.recovery_marking_session_id = 7
        ctx = SimpleNamespace(session_id=7, branch_id='B', root_id=0, anchor_id=99)
        runtime = CentralizedBFSRuntime(ctx, {1, 2, 3, 4}, start_acknowledged=True)
        corridors = {(0, 1), (0, 2), (1, 3), (2, 4), (3, 4)}

        def radio_los(a, b):
            return tuple(sorted((a.robot_id, b.robot_id))) in corridors

        with patch.object(env, 'COMM_RANGE', 3), patch.object(sim, '_marker_sensor_line_of_sight', radio_los):
            tree, commands = sim.run_centralized_bfs_recovery_round(
                runtime, nodes, anchor, nodes[:-1], boundary_context=None,
                state_deliveries={}, current_time=1, dt=.05)
        self.assertEqual(tree.connected_ids, {0, 1, 2, 3, 4})
        self.assertEqual(tree.parent_by_id[3], 4)
        self.assertEqual(tree.hop_by_id[3], 3)
        self.assertLess(commands[1][0], 0)
        self.assertGreater(commands[3][1], 0)
