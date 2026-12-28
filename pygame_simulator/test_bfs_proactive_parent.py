"""Exercise the production BFS round with a diamond radio graph."""
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import pygame
from pygame_simulator.modules import final_pdfs as sim
from pygame_simulator.modules.centralized_bfs_runtime import CentralizedBFSRuntime
from pygame_simulator.modules.swarm_control import (
    integrate_dmlst_local_command, preview_recovery_step_wall_risk, recovery_step_displacement,
)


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

    def test_pixel_wall_rejects_candidate_and_selects_safe_parent(self):
        env = sim.environment
        x, y = env.junction_rect.center
        nodes = [env.Robot(x + dx, y + dy, rid) for rid, dx, dy in
                 [(0, 0, 0), (1, 4, 0), (2, 4, 3), (3, 6, -5), (4, 7, 0), (99, -10, 0)]]
        root, first, second, third, target, anchor = nodes
        root.role, root.role_branch = 'MARKER', 'B'
        for robot in (first, second, third, target):
            robot.heading_deg = 0
            robot.recovery_marked = robot.recovery_target_member = True
            robot.recovery_target_session_id = robot.recovery_marking_session_id = 7
        for robot in (first, second, third):
            robot.recovery_initial_shepherd_hold = True
        context = SimpleNamespace(session_id=7, branch_id='B', root_id=0, anchor_id=99)
        runtime = CentralizedBFSRuntime(context, {1, 2, 3, 4}, start_acknowledged=True)
        edges = {(0, 1), (0, 2), (0, 3), (1, 4), (2, 4), (3, 4)}

        def radio_los(a, b):
            return tuple(sorted((a.robot_id, b.robot_id))) in edges

        mask = env.walkable_mask.copy()
        mask.set_at((x + 3, y), 0)
        output = StringIO()
        dt = .15
        start = target.position.copy()
        with (patch.object(env, 'walkable_mask', mask), patch.object(env, 'COMM_RANGE', 10),
              patch.object(sim, '_marker_sensor_line_of_sight', radio_los), redirect_stdout(output)):
            tree, commands = sim.run_centralized_bfs_recovery_round(
                runtime, nodes, anchor, nodes[:-1], boundary_context=None,
                state_deliveries={}, current_time=1, dt=dt)
            self.assertEqual(target.position, start)
            self.assertEqual(tree.connected_ids, {0, 1, 2, 3, 4})
            self.assertEqual(tree.parent_by_id[4], 3)
            self.assertEqual(tree.children_by_id[3], {4})
            result, lost = sim.apply_centralized_bfs_physics(
                target, runtime, commands, {r.robot_id: r for r in nodes}, anchor, nodes[:-1], dt)
            self.assertTrue(result['moved'])
            self.assertFalse(lost)
            self.assertLess(target.position.y, start.y)
        log = output.getvalue()
        self.assertRegex(log, r'candidate=2 .*pixel_wall=PIXEL_WALL_AXIS .*selected=False')
        self.assertRegex(log, r'candidate=3 .*pixel_wall=None .*selected=True')
        self.assertIn("risks=['WallRisk'] reasons=['PIXEL_WALL_ENDPOINT']", log)

    def test_pixel_preview_matches_integrator_with_rotated_and_capped_commands(self):
        env = sim.environment
        x, y = env.junction_rect.center
        mask = env.walkable_mask.copy()
        mask.set_at((x + 3, y), 0)
        cases = (((0, 100), 'PIXEL_WALL_ENDPOINT'), ((100, 100), 'PIXEL_WALL_AXIS'),
                 ((-100, 0), None))
        with patch.object(env, 'walkable_mask', mask), redirect_stdout(StringIO()):
            for velocity, risk in cases:
                with self.subTest(velocity=velocity):
                    robot = env.Robot(x + 7, y, 1)
                    robot.heading_deg = 90
                    robot.velocity.update(1, 2)
                    start = robot.position.copy()
                    self.assertEqual(preview_recovery_step_wall_risk(robot, velocity, .25, 4, .95), risk)
                    self.assertEqual(robot.position, start)
                    self.assertEqual(robot.velocity, (1, 2))
                    result = integrate_dmlst_local_command(robot, velocity, .25, (), 4,
                                                           max_step_distance=.95)
                    if risk:
                        self.assertEqual(robot.position, start)
                        self.assertEqual(result['reasons'], {'WALL'})
                    else:
                        self.assertTrue(result['moved'])
                        self.assertAlmostEqual(robot.position.distance_to(start), .95)

    def test_wall_blocked_leaf_rechecks_reduced_speed(self):
        env = sim.environment
        x, y = env.junction_rect.center
        root, target, anchor = [env.Robot(x + dx, y, rid) for rid, dx in [(0, 0), (1, 7), (99, -10)]]
        root.role, root.role_branch = 'MARKER', 'B'
        target.heading_deg = 0
        target.recovery_marked = target.recovery_target_member = True
        target.recovery_target_session_id = target.recovery_marking_session_id = 7
        context = SimpleNamespace(session_id=7, branch_id='B', root_id=0, anchor_id=99)
        runtime = CentralizedBFSRuntime(context, {1}, start_acknowledged=True)
        mask = env.walkable_mask.copy()
        mask.set_at((x + 6, y + 3), 0)
        nodes = [root, target, anchor]
        output = StringIO()
        dt = .15
        with (patch.object(env, 'walkable_mask', mask), patch.object(env, 'COMM_RANGE', 10),
              redirect_stdout(output)):
            _, commands = sim.run_centralized_bfs_recovery_round(
                runtime, nodes, anchor, nodes[:-1], boundary_context=None,
                state_deliveries={}, current_time=1, dt=dt)
            self.assertAlmostEqual(commands[1][0], -sim.DMLST_MAX_SPEED * .5)
            result, lost = sim.apply_centralized_bfs_physics(
                target, runtime, commands, {robot.robot_id: robot for robot in nodes}, anchor, nodes[:-1], dt)
            self.assertTrue(result['moved'])
            self.assertFalse(lost)
        self.assertIn("ratio=0.5 resumed=[1] reasons=['PIXEL_WALL_ENDPOINT']", output.getvalue())

    def test_next_branch_open_preserves_dfs_order_and_other_gates(self):
        states = {name: dict(visit_state=state, opened=False, initial_shepherd_ids=set(),
                             marker_id=i) for i, (name, state) in enumerate(
                                 [('A', 'VISITED'), ('B', 'UNVISITED'), ('C', 'UNVISITED')])}
        order = ['A', 'C', 'B']
        guard = sim.environment.Robot(0, 0, 8)
        guard.role, guard.role_branch, guard.role_frozen = 'SHEPHERD', 'C', True
        states['C']['initial_shepherd_ids'].add(8)
        selected = sim.find_next_recovery_exploration_branch(order, states)
        self.assertEqual(selected, 'C')
        sim.select_runtime_branch(selected, states)
        sim.open_selected_branch(selected, states, {8: guard}, exploration_session_id=8)
        self.assertEqual(guard.role, 'NORMAL')
        self.assertFalse(guard.role_frozen)
        self.assertTrue(states['C']['opened'])
        self.assertFalse(states['B']['opened'])
        self.assertEqual(states['C']['visit_state'], 'ACTIVE')
        self.assertEqual(sim.find_next_recovery_exploration_branch(order, states), 'B')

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

    def test_graph_replan_rejects_pixel_blocked_command(self):
        env = sim.environment
        x, y = env.junction_rect.center
        nodes = [env.Robot(x + dx, y + dy, rid) for rid, dx, dy in
                 [(0, 0, 0), (1, 2.6, 0), (2, 1.5, 2), (3, 5.53, .4999),
                  (4, 4.1, 2.35), (99, -10, 0)]]
        root, *targets, anchor = nodes
        root.role, root.role_branch = 'MARKER', 'B'
        for node in targets:
            node.heading_deg = 0
            node.recovery_marked = node.recovery_target_member = True
            node.recovery_target_session_id = node.recovery_marking_session_id = 7
        context = SimpleNamespace(session_id=7, branch_id='B', root_id=0, anchor_id=99)
        edges = {(0, 1), (0, 2), (1, 3), (2, 4), (3, 4)}
        dt = .05

        def radio_los(a, b):
            return tuple(sorted((a.robot_id, b.robot_id))) in edges

        def plan():
            runtime = CentralizedBFSRuntime(context, {1, 2, 3, 4}, start_acknowledged=True)
            return sim.run_centralized_bfs_recovery_round(
                runtime, nodes, anchor, nodes[:-1], boundary_context=None,
                state_deliveries={}, current_time=1, dt=dt)

        output = StringIO()
        target = nodes[3]
        with (patch.object(env, 'COMM_RANGE', 3),
              patch.object(sim, '_marker_sensor_line_of_sight', radio_los), redirect_stdout(output)):
            tree, commands = plan()
            self.assertEqual(tree.parent_by_id[3], 4)
            endpoint = target.position + recovery_step_displacement(
                commands[3], target.heading_deg, dt, sim.DMLST_MAX_SPEED, sim.bfs_max_step_distance())
            self.assertGreater(round(endpoint.y), round(target.position.y), output.getvalue())
            mask = env.walkable_mask.copy()
            mask.set_at((round(endpoint.x), round(endpoint.y) + sim.WALL_CONTACT_RADIUS), 0)
            with patch.object(env, 'walkable_mask', mask):
                blocked_tree, blocked_commands = plan()
        self.assertEqual(blocked_tree.connected_ids, tree.connected_ids)
        self.assertEqual(blocked_tree.parent_by_id[3], 1)
        self.assertNotEqual(blocked_commands[3], commands[3])
        self.assertRegex(output.getvalue(),
                         r'source=graph robot=3 .*pixel_wall=PIXEL_WALL_ENDPOINT .*selected=False')
