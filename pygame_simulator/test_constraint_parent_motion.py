"""Focused motion tests that do not start the simulator environment."""

from dataclasses import replace
from importlib import import_module
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pygame_simulator.modules.centralized_bfs_avoidance import compute_bfs_local_avoidance
from pygame_simulator.modules.centralized_bfs_local_safety import (
    LocalSafetyObservation, recovery_reparent_nodes, search_feasible_joint_motion, validate_local_joint_commands,
)
from pygame_simulator.modules.centralized_bfs_navigation import (
    ParentObservation, compute_reconnection_target, couple_recovery_motion,
)
from pygame_simulator.modules.centralized_bfs_recovery import (
    BFSRecoveryInput, build_constraint_reparent_candidate, build_constraint_tree,
)


MODULES = 'pygame_simulator.modules.'


class Obstacles(SimpleNamespace):
    def __init__(self, walls=()):
        super().__init__(robot_id=1, sensing_range=10.0, static_obstacles=walls, robot_neighbors=())


class ConstraintParentMotionTests(unittest.TestCase):
    def setUp(self):
        self.data = BFSRecoveryInput(7, 'B', 0, {1}, {0: {1}, 1: {0}})
        self.tree = build_constraint_tree(self.data, {0: None, 1: 0}, anchor_id=9, generation=1)
        self.parent = ParentObservation(0, (0.8, 0.0), 0.5, 1, True, revision=0)

    def test_contact_search_and_invalid_observation(self):
        config = SimpleNamespace(DMLST_AVOIDANCE_PREDICTION_TIME=0.3, DMLST_AVOIDANCE_COLLISION_MARGIN=0.0,
                                 DMLST_AVOIDANCE_MAX_ANGLE=90.0, DMLST_AVOIDANCE_ANGLE_STEP=15.0,
                                 DMLST_AVOIDANCE_SPEED_RATIOS=(1.0, 0.5, 0.25))
        perception = SimpleNamespace(LocalObstacleObservation=Obstacles)

        def plan(parent, directions, *, collect_alternatives=False, walls=()):
            return compute_bfs_local_avoidance(
                self.tree, self.data, 1, parent, Obstacles(walls), observation_generation=1,
                robot_radius=0.5, recovery_speed=2.0, dt=0.1, communication_range=3.0,
                safe_communication_range=2.5, contact_directions=directions,
                physical_wall_risk=lambda v: 'PIXEL_WALL_AXIS' if v[1] > 0 else None,
                collect_alternatives=collect_alternatives)

        with patch.dict(sys.modules, {MODULES + 'config': config, MODULES + 'perception': perception}):
            engine = import_module(MODULES + 'dmlst_collision_avoidance')
            self.enterContext(patch.object(engine, 'LocalObstacleObservation', Obstacles))
            command = plan(self.parent, ((1.0, 0.0),))
            self.assertEqual(command.reason, 'PARENT_CONTACT_RELEASE')
            self.assertLess(command.velocity_local[1], 0)
            self.assertAlmostEqual(command.velocity_local[0], 0)

            coincident = replace(self.parent, relative_position_local=(0.0, 0.0))
            self.assertEqual(plan(coincident, ()).reason, 'ZERO_PARENT_DIRECTION:NO_CONTACT_GUIDANCE')
            released = plan(coincident, ((0.0, -1.0),))
            self.assertAlmostEqual(released.velocity_local[0], 0)
            self.assertLess(released.velocity_local[1], 0)
            stale = replace(coincident, revision=1)
            self.assertEqual(plan(stale, ((0.0, -1.0),)).reason, 'PARENT_OBSERVATION_INVALID')
            missing_link = replace(coincident, link_valid=False)
            self.assertEqual(plan(missing_link, ((0.0, -1.0),)).velocity_local, (0.0, 0.0))
            wall = SimpleNamespace(distance=0.4, segment_start_local=SimpleNamespace(x=-2.0, y=0.4),
                                   segment_end_local=SimpleNamespace(x=2.0, y=0.4))
            expanded = plan(coincident, ((0.0, -1.0),), collect_alternatives=True, walls=(wall,))
            self.assertGreater(len(expanded.alternatives), 2)
            self.assertTrue(any(abs(y) < 1e-10 and x < 0 for x, y in expanded.alternatives))
            self.assertTrue(all(y <= 0 for _, y in expanded.alternatives))

    def test_sph_cancellation_recovers_tangential_tracking(self):
        limits = dict(dt=0.1, max_speed=2.0, max_acceleration=10.0, parent=self.parent, robot_radius=0.5)
        velocity, _, note = couple_recovery_motion(
            (0.0, 0.0), (0.0, 2.0), (5.0, -10.0), motion_risk=lambda v: None, **limits)
        self.assertEqual(velocity, (0.0, 1.0))
        self.assertEqual(note, 'SPH_SUPPRESSED:NO_FORWARD_PROGRESS')
        stopped, _, note = couple_recovery_motion(
            (0.0, 0.0), (0.0, 2.0), (5.0, -10.0), motion_risk=lambda v: 'PIXEL_WALL_AXIS', **limits)
        self.assertEqual(stopped, (0.0, 0.0))
        self.assertEqual(note, 'RECOVERY_STEP_BLOCKED:PIXEL_WALL_AXIS')

    def test_joint_wall_contact_allows_release_but_preserves_radio_limit(self):
        wall = SimpleNamespace(segment_start_local=SimpleNamespace(x=0.0, y=0.3),
                               segment_end_local=SimpleNamespace(x=2.0, y=0.3))
        neighbor = SimpleNamespace(relative_position=SimpleNamespace(x=-1.0, y=0.0), relative_heading=0.0)
        observations = {1: LocalSafetyObservation(1, 0.5, {0: neighbor}, Obstacles((wall,)))}

        def check(velocity, *, comm=3.0, release=True):
            return validate_local_joint_commands(
                self.tree, observations, {1: velocity}, dt=0.1, comm_range=comm, safe_comm_range=comm,
                collision_margin=0.0, allow_wall_contact_release=release)

        self.assertFalse(check((0.0, -1.0)).blocked_ids)
        self.assertIn('WALL_COLLISION', check((0.0, -1.0), release=False).reasons)
        self.assertIn('WALL_CONTACT_WORSENS', check((0.0, 9.0)).reasons)
        self.assertIn('TREE_LINK', check((0.0, -1.0), comm=1.0).reasons)

    def test_preview_and_physics_share_alternate_wall_axis_checks(self):
        from pygame import Vector2

        environment = SimpleNamespace(EPSILON=1e-9)
        geometry = SimpleNamespace(physical_is_walkable=lambda pos, radius, **kwargs: not (pos.x > 0 and pos.y < 0.5))
        with patch.dict(sys.modules, {MODULES + 'single_junction_sph_dfs_environment': environment,
                                      MODULES + 'geometry': geometry}):
            control = import_module(MODULES + 'swarm_control')
            self.enterContext(patch.object(control, 'physical_is_walkable', geometry.physical_is_walkable))
            robot = SimpleNamespace(position=Vector2(), heading_deg=0, radius=0.5)
            for field in ('previous_position', 'velocity', 'acceleration', 'filtered_acceleration',
                          'commanded_velocity', 'observed_velocity'):
                setattr(robot, field, Vector2())

            self.assertEqual(control.preview_recovery_step_wall_risk(robot, (1, 1), 1, 2, None), 'PIXEL_WALL_AXIS')
            self.assertIsNone(control.preview_recovery_step_wall_risk(robot, (1, 1), 1, 2, None, alternate_axes=True))
            rejected = control.integrate_dmlst_local_command(
                robot, (1, 1), 1, (), 2, alternate_wall_axes=True, accept_position=lambda: False)
            self.assertIn('RADIO_LINK_ROLLBACK', rejected['reasons'])
            self.assertEqual(robot.position, (0.0, 0.0))
            moved = control.integrate_dmlst_local_command(robot, (1, 1), 1, (), 2, alternate_wall_axes=True)
            self.assertTrue(moved['moved'])
            self.assertEqual(robot.position, (1.0, 1.0))


class ConstraintJointSearchTests(unittest.TestCase):
    def setUp(self):
        self.data = BFSRecoveryInput(7, 'B', 0, {1, 2}, {0: {1, 2}, 1: {0, 2}, 2: {0, 1}})
        self.tree = build_constraint_tree(self.data, {0: None, 1: 0, 2: 1}, anchor_id=9, generation=1)

        def neighbor(x):
            return SimpleNamespace(relative_position=SimpleNamespace(x=x, y=0.0), relative_heading=0.0)

        self.observations = {
            1: LocalSafetyObservation(1, 0.2, {0: neighbor(-0.2)}, Obstacles()),
            2: LocalSafetyObservation(2, 0.2, {0: neighbor(0.75), 1: neighbor(0.95)}, Obstacles()),
        }

    def check(self, tree, commands, *, wall_risk=None):
        return validate_local_joint_commands(
            tree, self.observations, commands, dt=0.1, comm_range=1.0, safe_comm_range=1.0,
            collision_margin=0.0, physical_wall_risk=wall_risk, allow_wall_contact_release=True)

    def test_cooperative_search_keeps_radio_safe_if_either_robot_stops(self):
        requested = {1: (1.0, 0.0), 2: (1.0, 0.0)}
        initial = self.check(self.tree, requested)
        self.assertEqual(initial.blocked_ids, {1, 2})
        self.assertIn((2, 1), initial.blocked_links)
        result = search_feasible_joint_motion(
            self.tree, self.observations, requested, initial, focus_ids=set(),
            options_for=lambda rid: ((0.4, 0.0),) if rid == 1 else ((0.8, 0.0),),
            goals=requested, check=self.check, dt=0.1, comm_range=1.0,
            budget=8, cursor=None, option_offsets={},
        )
        self.assertEqual(result.resumed_ids, {1, 2})
        self.assertGreater(result.cooperative_evaluated, 0)
        self.assertLessEqual(result.evaluated, 8)
        for rid in (1, 2):
            commands = result.joint.commands | {rid: (0.0, 0.0)}
            self.assertFalse(self.check(self.tree, commands).blocked_ids)

    def test_budget_rotates_after_wall_rejection(self):
        requested = {1: (1.0, 0.0), 2: (1.0, 0.0)}

        def check(tree, commands):
            return self.check(tree, commands, wall_risk=lambda rid, velocity: 'PIXEL_WALL_AXIS' if velocity[0] > 0 else None)

        initial = check(self.tree, requested)
        offsets = {}
        options = dict(focus_ids=set(), options_for=lambda rid: ((0.0, 0.5),), goals=requested,
                       check=check, dt=0.1, comm_range=1.0, budget=1, option_offsets=offsets)
        first = search_feasible_joint_motion(self.tree, self.observations, requested, initial, cursor=None, **options)
        second = search_feasible_joint_motion(self.tree, self.observations, requested, initial, cursor=first.cursor, **options)
        self.assertEqual((first.cursor, second.cursor), (1, 2))
        self.assertEqual((first.evaluated, second.evaluated), (1, 1))
        self.assertEqual(first.joint.commands, {1: (0, 0), 2: (0, 0)})

    def test_limiting_child_reparent_can_free_its_predecessor(self):
        commands = {1: (1.0, 0.0), 2: (0.0, 0.0)}
        blocked = self.check(self.tree, commands)
        self.assertEqual(blocked.blocked_ids, {1})
        self.assertEqual(recovery_reparent_nodes(1, blocked.blocked_links), {1, 2})
        trial = build_constraint_reparent_candidate(self.data, self.tree, 2, 0, anchor_id=9).snapshot
        self.assertEqual(trial.connected_ids, self.tree.connected_ids)
        self.assertFalse(self.check(trial, commands).blocked_ids)

    def test_detached_component_link_is_enforced_without_a_marker_path(self):
        detached = BFSRecoveryInput(7, 'B', 0, {1, 2}, {0: set(), 1: {2}, 2: {1}})
        tree = build_constraint_tree(detached, {0: None, 1: None, 2: None}, anchor_id=9)
        args = dict(dt=0.1, comm_range=1.0, safe_comm_range=1.0, collision_margin=0.0,
                    protected_links=((2, 1),))
        risky = validate_local_joint_commands(tree, self.observations, {1: (1.0, 0.0)}, **args)
        self.assertEqual(risky.blocked_ids, {1})
        self.assertEqual(risky.blocked_links, {(2, 1)})
        safe = validate_local_joint_commands(tree, self.observations, {1: (0.25, 0.0), 2: (0.25, 0.0)}, **args)
        self.assertEqual(safe.blocked_ids, set())

    def test_reconnection_axis_requires_evidence_and_direct_sighting_overrides_memory(self):
        args = dict(corridor_axis=(1.0, 0.0), speed=2.0)
        self.assertEqual(compute_reconnection_target(visible_direction=None, remembered_direction=None, **args),
                         ((0.0, 0.0), 'WAITING_FOR_GUIDANCE'))
        self.assertEqual(compute_reconnection_target(visible_direction=None, remembered_direction=(-2, 1), **args),
                         ((-2.0, 0.0), 'RECONNECT_CORRIDOR_BEARING'))
        self.assertEqual(compute_reconnection_target(visible_direction=(0, 1), remembered_direction=(-2, 1), **args),
                         ((0.0, 2.0), 'RECONNECT_VISIBLE_ROOT_PATH'))
