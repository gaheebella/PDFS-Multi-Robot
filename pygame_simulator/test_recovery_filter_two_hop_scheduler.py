"""Real radio scheduler tests; physical hold checks are simulated explicitly."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from pygame_simulator.modules.recovery_filter_two_hop_scheduler import TwoHopFormationScheduler
from pygame_simulator.test_recovery_filter import context, robot


class TwoHopSchedulerTests(unittest.TestCase):
    def test_real_robot_and_physical_hold_substeps(self):
        import pygame_simulator.modules.single_junction_sph_dfs_environment as env
        from pygame_simulator.modules import final_pdfs as main
        from pygame_simulator.modules.centralized_bfs_runtime import CentralizedBFSRuntime
        from pygame_simulator.modules.dmlst_recruitment import initialize_filter_recovery_member
        from pygame_simulator.modules.swarm_control import integrate_dmlst_local_command
        ctx = context()
        x, y = env.junction_rect.center
        anchor = env.Robot(x - 2.5, y, 0)
        root = env.Robot(x, y, 9)
        one = env.Robot(x + 2.5, y, 1)
        two = env.Robot(x + 5, y, 2)
        outsider = env.Robot(x + 8, y, 3)
        outsider.recovery_marked = True
        outsider.recovery_marking_session_id = 4
        root.role, root.role_branch = 'MARKER', 'B0'
        scheduler = TwoHopFormationScheduler(ctx, started_at=0, timeout=5, message_timeout=.5,
                                               stable_rounds=3, max_retries=3)
        stage = None
        for i in range(60):
            stage = scheduler.step(anchor, (root, one, two, outsider), now=i*.02,
                                   comm_range=3, line_of_sight=lambda a, b: True)
            for node in (one, two):
                if not node.recovery_filter_formation_hold:
                    continue
                result = integrate_dmlst_local_command(node, (0, 0), .02,
                                                         (anchor, root, one, two), 1)
                self.assertFalse(result['moved'])
                if not node.recovery_filter_hold_physics_observed:
                    node.recovery_filter_hold_physics_observed = True
                elif (node.position.distance_to(node.recovery_filter_hold_position) <= 1e-6
                      and node.velocity.length_squared() <= 1e-12
                      and node.acceleration.length_squared() <= 1e-12):
                    node.recovery_filter_hold_ready = True
            if stage == 'COMPLETE':
                break
        self.assertEqual(stage, 'COMPLETE')
        self.assertTrue(one.recovery_filter_hold_ready)
        self.assertTrue(two.recovery_filter_hold_ready)
        self.assertTrue(two.recovery_filter_membership_finalized)
        recovery = SimpleNamespace(anchor_id=0, root_id=9, branch_id='B0', session_id=4,
                                   exploration_session_id=3)
        with self.assertRaisesRegex(ValueError, 'DMLST does not support'):
            main.finalize_two_hop_filter_targets((root, one, two, outsider), recovery, ctx, scheduler,
                                                 bfs_enabled=False)
        targets = main.finalize_two_hop_filter_targets((root, one, two, outsider), recovery, ctx, scheduler,
                                                       bfs_enabled=True)
        self.assertEqual({r.robot_id for r in targets}, {1, 2, 3})
        self.assertFalse(one.recovery_marked)
        self.assertFalse(two.recovery_marked)
        self.assertEqual(outsider.recovery_target_basis, {'BRANCH_RMM'})
        self.assertTrue(outsider.recovery_target_member)
        self.assertTrue(all(initialize_filter_recovery_member(r, recovery) for r in targets))
        root.initialize_dmlst_recovery(4, 'B0', 9)
        runtime = CentralizedBFSRuntime(recovery, {1, 2, 3}, start_acknowledged=True)
        robots = [anchor, root, one, two, outsider]
        by_id = {r.robot_id: r for r in robots}
        init = main.DMLSTInitializationRuntime(recovery, 0, allow_unverified_scope_recovery=True)
        with patch.object(env, 'COMM_RANGE', 3), patch.object(main, '_marker_sensor_line_of_sight', return_value=True):
            status = main.advance_centralized_bfs_initialization(
                init, runtime, robots, by_id, anchor, {9: True, 1: True, 2: True, 3: True},
                start_acknowledged=True)
            self.assertTrue(status['ready'])
            # Mirrors the main loop's existing release after Tree readiness.
            for node in targets:
                node.recovery_filter_formation_hold = False
            tree, commands = main.run_centralized_bfs_recovery_round(
                runtime, robots, anchor, [root, one, two, outsider], boundary_context=main.RecoveryBoundaryContext(0, 9, 'B0', 3, 4, ctx.filter_epoch),
                state_deliveries={}, current_time=1.5, dt=.02)
            self.assertEqual(tree.participant_ids, {9, 1, 2, 3})
            self.assertTrue(any(v != (0.0, 0.0) for v in commands.values()))
            before = {node.robot_id: node.position.copy() for node in targets}
            for node in targets:
                main.apply_centralized_bfs_physics(node, runtime, commands, by_id,
                                                   anchor, [root, one, two, outsider], .02)
            self.assertTrue(any(node.position != before[node.robot_id] for node in targets))
            self.assertFalse(two.recovery_marked)

    def test_formation_delivers_hold_and_confirmed_complete_to_two_hops(self):
        ctx = context()
        anchor, root, one, two, three = (robot(i) for i in (0, 9, 1, 2, 3))
        root.role, root.role_branch = 'MARKER', 'B0'
        for node, x in ((anchor, -.5), (root, 0), (one, 1), (two, 2), (three, 3)):
            node.position.update(x, 0)
        scheduler = TwoHopFormationScheduler(ctx, started_at=10, timeout=5, message_timeout=.5,
                                               stable_rounds=3, max_retries=3)
        stage = None
        for i in range(40):
            now = 10 + i * .05
            stage = scheduler.step(anchor, (root, one, two, three), now=now,
                                   comm_range=1.1, line_of_sight=lambda a, b: True)
            for node in (one, two):
                if node.recovery_filter_formation_hold:
                    # Simulate the existing post-physics hold observation.
                    node.recovery_filter_hold_physics_observed = True
                    node.recovery_filter_hold_ready = True
            if stage == 'COMPLETE':
                break
        self.assertEqual(stage, 'COMPLETE')
        self.assertEqual(scheduler.tracker.expected, {1, 2})
        self.assertTrue(one.recovery_filter_formation_complete)
        self.assertTrue(two.recovery_filter_formation_complete)
        self.assertFalse(three.recovery_filter_active)

    def test_missing_hop2_ready_does_not_succeed(self):
        ctx = context()
        anchor, root, one, two = (robot(i) for i in (0, 9, 1, 2))
        root.role, root.role_branch = 'MARKER', 'B0'
        for node, x in ((anchor, -.5), (root, 0), (one, 1), (two, 2)):
            node.position.update(x, 0)
        scheduler = TwoHopFormationScheduler(ctx, started_at=0, timeout=.4, message_timeout=.2,
                                               stable_rounds=2, max_retries=0)
        seen_hold = False
        stages = []
        for i in range(25):
            stage = scheduler.step(anchor, (root, one, two), now=i*.05,
                                   comm_range=1.1, line_of_sight=lambda a, b: True)
            stages.append(stage)
            if one.recovery_filter_formation_hold:
                one.recovery_filter_hold_ready = True
            seen_hold |= two.recovery_filter_formation_hold
            if stage == 'FAILED':
                break
        self.assertTrue(seen_hold)
        self.assertNotIn('COMPLETE', stages)
        self.assertEqual(stages[-1], 'FAILED')
