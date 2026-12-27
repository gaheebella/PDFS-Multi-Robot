"""Checks for shared SPH sampling and the velocity sent to BFS safety."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pygame import Vector2

from pygame_simulator.modules import final_pdfs as sim
from pygame_simulator.modules.centralized_bfs_navigation import ParentObservation, combine_bfs_sph_velocity
from pygame_simulator.modules.centralized_bfs_runtime import CentralizedBFSRuntime


class BFSSPHCouplingTests(unittest.TestCase):
    def test_existing_limits_and_parent_contact_allow_outward_pressure(self):
        parent = ParentObservation(0, (2, 0), 1, 3, True)
        velocity, _ = combine_bfs_sph_velocity(
            (1, 0), (0, 0), (10, 5), dt=.1, max_speed=2, max_acceleration=10,
            parent=parent, robot_radius=1)
        self.assertEqual(velocity[0], 0)
        self.assertGreater(velocity[1], 0)
        velocity, _ = combine_bfs_sph_velocity(
            (0, 0), (0, 0), (-300, 0), dt=.1, max_speed=2, max_acceleration=10,
            parent=parent, robot_radius=1)
        self.assertEqual(velocity, (-1, 0))

    def test_shared_sph_snapshot_changes_bfs_command_before_safety(self):
        env = sim.environment
        x, y = env.junction_rect.center
        root, target, peer, anchor = [env.Robot(x + dx, y + dy, rid) for dx, dy, rid in
                                      [(0, 0, 0), (4, 0, 1), (4, 1.9, 2), (-10, 0, 99)]]
        root.role, root.role_branch = 'MARKER', 'B'
        target.recovery_target_member = target.recovery_marked = True
        target.recovery_target_session_id = target.recovery_marking_session_id = 7
        target.heading_deg = 90
        target.velocity.update(0, .5)  # approaches the ordinary SPH neighbor
        context = SimpleNamespace(session_id=7, branch_id='B', root_id=0, anchor_id=99)
        runtime = CentralizedBFSRuntime(context, {1}, start_acknowledged=True)
        robots, swarm = [root, target, peer, anchor], [root, target, peer]
        sim.prepare_swarm_sph(swarm, .025)
        self.assertGreater(target.last_sph_pressure_force, 0)
        self.assertGreater(target.last_sph_viscosity_force, 0)
        self.assertGreater(peer.last_sph_pressure_force, 0)
        actual = {r.robot_id: r.acceleration.copy() for r in swarm}
        zero = {rid: Vector2() for rid in actual}
        checked = []
        real_check = sim.validate_local_joint_commands

        def observe(snapshot, observations, commands, **kwargs):
            checked.append(commands.copy())
            return real_check(snapshot, observations, commands, **kwargs)

        with patch.object(env, 'COMM_RANGE', 6), patch.object(sim, 'validate_local_joint_commands', observe):
            def plan(forces):
                return sim.run_centralized_bfs_recovery_round(
                    runtime, robots, anchor, swarm, boundary_context=None, state_deliveries={},
                    current_time=1, dt=.02, sph_accelerations=forces)
            _, without = plan(zero)
            tree, with_force = plan(actual)
            self.assertNotEqual(without[1], with_force[1])
            self.assertTrue(any(trial.get(1) == with_force[1] for trial in checked))
            self.assertNotIn(root.robot_id, with_force)
            self.assertNotIn(peer.robot_id, with_force)
            self.assertEqual(tree.connected_ids, {0, 1})
            _, lost = sim.apply_centralized_bfs_physics(
                target, runtime, with_force, {r.robot_id: r for r in robots}, anchor, swarm, .02)
            self.assertFalse(lost)

    def test_connected_targets_follow_jam_to_junction_with_shared_sph(self):
        env = sim.environment
        x, y = env.junction_rect.center
        root, left, right, anchor = [env.Robot(x + dx, y + dy, rid) for dx, dy, rid in
                                    [(0, 0, 0), (-2.35, 0, 1), (2.35, 0, 2), (0, -4, 99)]]
        root.role, root.role_branch = 'MARKER', 'B'
        root_start = root.position.copy()
        for target in (left, right):
            target.recovery_target_member = target.recovery_marked = True
            target.recovery_target_session_id = target.recovery_marking_session_id = 7
            target.recovery_target_basis = frozenset({'BRANCH_RMM'})
        context = SimpleNamespace(session_id=7, branch_id='B', root_id=0, anchor_id=99)
        boundary = sim.RecoveryBoundaryContext(99, 0, 'B', 3, 7, 5)
        ledger = sim.RecoveryCompletionLedger(7, {1, 2})
        runtime = CentralizedBFSRuntime(context, {1, 2}, start_acknowledged=True)
        swarm, robots = [root, left, right], [root, left, right, anchor]
        index = {r.robot_id: r for r in robots}
        dt = .025
        with patch.object(env, 'COMM_RANGE', 8):
            for step in range(240):
                now = step * dt
                jam = sim.build_recovery_broadcast(
                    sender_id=99, anchor_id=99, marker_id=0, branch_id='B',
                    exploration_session_id=3, recovery_session_id=7, filter_epoch=5,
                    sequence=step, timestamp=now, message_type=sim.RecoveryMessageType.JAM,
                    filter_hop=None, recruitment_hop=None, recovery_hop=None,
                    rmm_received=False, junction_arrival_radius=1.8)
                inbox = sim.relay_recovery_broadcast_round(
                    robots, {99: jam}, env.COMM_RANGE, now, .5,
                    line_of_sight=sim._marker_sensor_line_of_sight)
                sim.prepare_swarm_sph(swarm, .025)
                _, commands = sim.run_centralized_bfs_recovery_round(
                    runtime, robots, anchor, swarm, boundary_context=boundary,
                    state_deliveries={}, jam_deliveries=inbox, current_time=now, dt=dt,
                    sph_accelerations={r.robot_id: r.acceleration.copy() for r in swarm})
                for target in (left, right):
                    _, lost = sim.apply_centralized_bfs_physics(
                        target, runtime, commands, index, anchor, swarm, dt)
                    self.assertFalse(lost)
                    obs = sim.build_individual_observation(target, robots, anchor, env.COMM_RANGE)
                    if not obs.anchor_visible:
                        continue
                    arrival = sim.evaluate_local_junction_arrival(
                        target, inbox[target.robot_id], current_time=now, timeout=.5,
                        anchor_id=99, marker_id=0, branch_id='B', filter_epoch=5,
                        exploration_session_id=3, recovery_session_id=7,
                        anchor_relative_distance=obs.anchor_relative_position.length())
                    if arrival.arrived:
                        ledger.record(target.robot_id, session_id=7, junction_arrived=True)
                if ledger.complete:
                    break
        # The first arrival may have already exited on a later round.
        self.assertEqual(runtime.boundary_ids | runtime.exited_ids, {1, 2})
        self.assertEqual(ledger.arrived_ids, {1, 2})
        self.assertEqual(root.position, root_start)
        self.assertFalse(ledger.completion_verified(participant_scope_verified=False))

    def test_sph_displacement_is_subject_to_final_wall_check(self):
        from dataclasses import replace

        env = sim.environment
        x, y = env.junction_rect.center
        root, target, anchor = [env.Robot(x + dx, y, rid) for dx, rid in [(0, 0), (4, 1), (-10, 99)]]
        root.role, root.role_branch = 'MARKER', 'B'
        target.recovery_target_member = target.recovery_marked = True
        target.recovery_target_session_id = target.recovery_marking_session_id = 7
        target.heading_deg = 0
        ctx = SimpleNamespace(session_id=7, branch_id='B', root_id=0, anchor_id=99)
        runtime = CentralizedBFSRuntime(ctx, {1}, start_acknowledged=True)
        base_sensor = sim.build_local_obstacle_observation

        def sense(robot, *args, **kwargs):
            obs = base_sensor(robot, *args, **kwargs)
            if robot is not target:
                return obs
            wall_y = target.radius + .001
            wall = SimpleNamespace(segment_start_local=Vector2(-3, wall_y),
                                   segment_end_local=Vector2(3, wall_y))
            return replace(obs, static_obstacles=(wall,))

        def plan(force):
            return sim.run_centralized_bfs_recovery_round(
                runtime, [root, target, anchor], anchor, [root, target],
                boundary_context=None, state_deliveries={}, current_time=1, dt=.05,
                sph_accelerations={0: Vector2(), 1: force})

        with patch.object(env, 'COMM_RANGE', 6), patch.object(sim, 'build_local_obstacle_observation', sense):
            _, normal = plan(Vector2())
            _, pushed = plan(Vector2(0, 100))
        self.assertLess(normal[1][0], 0)
        self.assertEqual(pushed[1], (0, 0))
        self.assertIn('WALL_COLLISION', runtime.last_motion_diagnostics[1])
