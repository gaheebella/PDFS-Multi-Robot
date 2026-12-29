"""Exercise the production DFS branch lifecycle and Shepherd role transitions."""
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pygame
from pygame import Vector2
from pygame_simulator.modules import final_pdfs as sim


def branch(branch_id, x):
    return dict(id=branch_id, entrance_midpoint=Vector2(x, 0),
                branch_axis=Vector2(0, 1), entrance_tangent=Vector2(1, 0),
                entrance_a=Vector2(x - .5, 0), entrance_b=Vector2(x + .5, 0))


class RuntimeBranchLifecycleTests(unittest.TestCase):
    def test_initial_formation_locks_full_three_hop_cohort(self):
        geometry = dict(id='B0', entrance_midpoint=Vector2(10, 0),
                        branch_axis=Vector2(1, 0), entrance_tangent=Vector2(0, 1),
                        entrance_a=Vector2(10, -8), entrance_b=Vector2(10, 8))
        positions = [(10.1, 0), (10, -3), (10, 3), (10, -6), (10, 6), (10, 9), (7, 9)]
        robots = {rid: sim.environment.Robot(x, y, rid) for rid, (x, y) in enumerate(positions)}
        states = sim.initialize_runtime_branch_states([geometry])
        observation = SimpleNamespace(
            robot_ids=tuple(robots), lidar_robot_id=-1,
            relative_positions=tuple(robot.position for robot in robots.values()))
        with patch.object(sim.environment, 'COMM_RANGE', 3.2):
            self.assertTrue(sim.form_initial_junction_shepherd_boundaries(
                observation, robots, [geometry], states, set(robots)))
        self.assertEqual(states['B0']['initial_shepherd_ids'], set(range(6)))
        self.assertEqual(robots[6].role, 'NORMAL')

    def test_initial_formation_retries_coverage_and_accepts_deep_candidates(self):
        axis = Vector2(1, 0).rotate(2.5)
        tangent = axis.rotate(90)
        midpoint = 13.392 * axis
        geometry = dict(id='B1', entrance_midpoint=midpoint, branch_axis=axis,
                        entrance_tangent=tangent, entrance_a=midpoint - 8 * tangent,
                        entrance_b=midpoint + 8 * tangent)
        states = sim.initialize_runtime_branch_states([geometry])
        robots = {}
        for depth in (30, 1):
            for lateral in (0, -3, 3):
                rid = len(robots)
                position = midpoint + depth * axis + lateral * tangent
                robots[rid] = sim.environment.Robot(*position, rid)

        def observe(ids):
            return SimpleNamespace(robot_ids=tuple(ids), lidar_robot_id=-1,
                                   relative_positions=tuple(robots[rid].position for rid in ids))

        def form(ids):
            return sim.form_initial_junction_shepherd_boundaries(
                observe(ids), robots, [geometry], states, set(ids))

        trace = StringIO()
        with (patch.object(sim.environment, 'COMM_RANGE', 3.2),
              patch.object(sim.environment, 'simulation_time', 10.0), redirect_stdout(trace)):
            self.assertFalse(form(range(1)))
            self.assertTrue(all(robot.role == 'NORMAL' for robot in robots.values()))
            sim.environment.simulation_time = 11.5
            self.assertTrue(form(range(6)))
            self.assertEqual(states['B1']['initial_shepherd_ids'], {0, 1, 2})
            sim.create_initial_branch_markers(observe(range(6)), [geometry], states, robots)

        marker = robots[states['B1']['marker_id']]
        self.assertAlmostEqual((marker.position - midpoint).dot(axis), 30.0)
        self.assertTrue(all(robots[rid].role == 'NORMAL' for rid in range(3, 6)))
        self.assertEqual(trace.getvalue().count('[InitialShepherdFormationStarted]'), 1)
        self.assertIn(',inf) recruitment_lateral=', trace.getvalue())
        self.assertIn('seed_depth=30.000 shepherd_min_depth=30.000 shepherd_max_depth=30.000',
                      trace.getvalue())
        self.assertIn('started_at=10.000000 completed_at=11.500000', trace.getvalue())
        self.assertIn('marker_depth=30.000', trace.getvalue())

    def test_returned_cohort_reseals_with_physics_while_anchor_moves_away(self):
        env = sim.environment
        recovery = SimpleNamespace(session_id=7, branch_id='B2')
        center = Vector2(280.5, 156)
        old = dict(id='B2', entrance_midpoint=Vector2(13.5, 0),
                   branch_axis=Vector2(1, 0), entrance_tangent=Vector2(0, 1),
                   entrance_a=Vector2(13.5, -13), entrance_b=Vector2(13.5, 13))
        upcoming = dict(id='B1', entrance_midpoint=Vector2(0, -13),
                        branch_axis=Vector2(0, -1), entrance_tangent=Vector2(1, 0),
                        entrance_a=Vector2(-13, -13), entrance_b=Vector2(13, -13))
        floor = pygame.Surface((env.SCREEN_WIDTH, env.SCREEN_HEIGHT), pygame.SRCALPHA)
        pygame.draw.polygon(floor, (255, 255, 255, 255), sim.OUTER_BOUNDARY)
        pygame.draw.rect(floor, (0, 0, 0, 0), sim.OBSTACLE_RECT)
        states = sim.initialize_runtime_branch_states([old, upcoming])
        states['B2'].update(opened=True, visit_state='VISITED', marker_id=30, marker_state='VISITED')
        states['B1'].update(opened=True, visit_state='ACTIVE', marker_id=31)
        next_state = states['B1'].copy()
        witness = env.Robot(*center, 40)
        anchor = env.Robot(280.5, 138, 41)
        old_marker = env.Robot(315, 156, 30)
        next_marker = env.Robot(280.5, 130, 31)
        sim.freeze_role_robot(old_marker, 'MARKER', 'B2')
        sim.freeze_role_robot(next_marker, 'MARKER', 'B1')
        targets = [env.Robot(281 + rid % 3 / 2, 155 + rid / 5, rid) for rid in range(16)]
        protected = targets[-1]
        protected.initial_shepherd_branch_id = 'B1'
        protected.initial_shepherd_session_id = 9
        protected.initial_shepherd_seed_valid = True
        protected.recovery_filter_session_id = 8
        for robot in targets:
            robot.recovery_target_member = robot.recovery_junction_return_complete = True
            robot.recovery_target_session_id = 7
        by_id = {robot.robot_id: robot for robot in (*targets, witness, anchor, old_marker, next_marker)}
        old_packet = SimpleNamespace(branch_id='B2', recovery_session_id=7)
        new_packet = SimpleNamespace(branch_id='B1', recovery_session_id=8)
        inbox = {protected.robot_id: {0: old_packet, 1: new_packet}}
        slots = {}
        anchor_start = anchor.position.copy()
        with patch.object(env, 'walkable_mask', pygame.mask.from_surface(floor)):
            for _ in range(240):
                ids, positions = sim.observe_returned_cohort(
                    witness, anchor, by_id, {robot.robot_id for robot in targets}, Vector2(),
                    0, sim.ROBOT_SENSING_RANGE, observe=sim.build_individual_observation,
                    line_of_sight=sim._marker_sensor_line_of_sight)
                cohort = sim.reclosure_candidates(recovery, dict(zip(ids, positions)), by_id, old, upcoming)
                slots, corrections, row_ready = sim.plan_initial_shepherd_reclosure(old, cohort, by_id, slots)
                self.assertTrue(slots)
                if row_ready:
                    obs = SimpleNamespace(robot_ids=tuple(slots), lidar_robot_id=witness.robot_id,
                                          relative_positions=tuple(cohort[rid] for rid in slots))
                    self.assertTrue(sim.form_initial_junction_shepherd_boundaries(
                        obs, by_id, [old], states, set(slots), required_cohort=set(slots),
                        reclosure=True))
                    break
                self.assertTrue(states['B2']['opened'])
                for rid, error in corrections.items():
                    sim.apply_reclosure_slot_motion(by_id[rid], error, 0, .025)
                sim.integrate_anchor_local_command(anchor, Vector2(2, 0), -90, .025)
            else:
                self.fail(f'Reclosure slots did not settle: {slots=} {corrections=} '
                          f'velocities={[by_id[rid].velocity for rid in slots]}')

        sim.clear_finished_recovery(recovery, by_id.values(), (inbox,), preserve_session_id=8)
        self.assertLess(anchor.position.y, anchor_start.y)
        self.assertFalse(states['B2']['opened'])
        self.assertTrue(states['B2']['initial_sealed'])
        self.assertEqual(states['B2']['visit_state'], 'VISITED')
        self.assertEqual(states['B1'], next_state)
        self.assertNotIn(protected.robot_id, slots)
        self.assertEqual(protected.recovery_filter_session_id, 8)
        self.assertTrue(protected.initial_shepherd_seed_valid)
        self.assertFalse(protected.recovery_target_member)
        self.assertEqual(inbox[protected.robot_id], {1: new_packet})

    def form(self, branches, states, robots, observed):
        local = SimpleNamespace(
            robot_ids=tuple(observed),
            relative_positions=tuple(robots[rid].position for rid in observed),
            lidar_robot_id=-1,
        )
        return sim.form_initial_junction_shepherd_boundaries(
            local, robots, branches, states, set(observed))

    def test_root_setup_recovery_reclosure_and_next_exploration(self):
        branches = [branch('B0', 10), branch('B1', 30), branch('B2', 50)]
        states = sim.initialize_runtime_branch_states(branches)
        robots = {i: sim.environment.Robot(x, 0, i) for i, x in enumerate((10, 30, 50))}
        order = ['B0', 'B1', 'B2']
        self.assertTrue(self.form(branches, states, robots, robots))
        self.assertEqual(sim.find_next_unvisited_branch(order, states), 'B0')
        sim.select_runtime_branch('B0', states)
        sim.open_selected_branch('B0', states, robots, exploration_session_id=1)
        self.assertEqual(states['B0']['marker_state'], 'UNVISITED')
        self.assertEqual(robots[0].role, 'NORMAL')
        self.assertTrue(states['B0']['opened'])

        marker = sim.environment.Robot(10, 1, 10)
        marker.role = 'MARKER'
        marker.role_branch = 'B0'
        anchor = sim.environment.Robot(10, 2, 11)
        states['B0']['marker_id'] = marker.robot_id
        sim.mark_branch_visited('B0', states, reason='EXPLORATION_COMPLETE_DEAD_END')
        self.assertEqual(states['B0']['marker_state'], 'VISITED')
        self.assertEqual(sim.resolve_dmlst_root_marker(states, 'B0', [anchor, marker], anchor.robot_id),
                         marker.robot_id)
        self.assertTrue(states['B0']['opened'])
        self.assertFalse(states['B0']['recovery_reclosed'])
        self.assertEqual(states['B1']['visit_state'], 'UNVISITED')
        self.assertFalse(states['B1']['opened'])
        self.assertTrue(robots[2].role_frozen)

        next_id = sim.find_next_recovery_exploration_branch(order, states)
        self.assertEqual(next_id, 'B1')
        sim.select_runtime_branch(next_id, states)
        sim.open_selected_branch(next_id, states, robots, exploration_session_id=2)
        self.assertEqual(states['B1']['visit_state'], 'ACTIVE')
        self.assertEqual(robots[1].initial_shepherd_session_id, 2)
        self.assertEqual(sim.resolve_dmlst_root_marker(states, 'B0', [anchor, marker], anchor.robot_id),
                         marker.robot_id)
        self.assertFalse(states['B2']['opened'])

        sim.prepare_branch_reclosure(states['B0'])
        self.assertFalse(self.form(branches[:1], states, robots, ()))
        self.assertTrue(states['B0']['opened'])
        self.assertEqual(states['B0']['visit_state'], 'VISITED')
        self.assertTrue(self.form(branches[:1], states, robots, (0,)))
        self.assertFalse(states['B0']['opened'])
        self.assertTrue(robots[0].role_frozen)
        self.assertEqual(states['B0']['visit_state'], 'VISITED')

        with patch("pygame_simulator.modules.dfs_logic.release_shepherd_group") as release:
            sim.open_selected_branch(next_id, states, robots, exploration_session_id=2)
            release.assert_not_called()

    def test_marker_entry_does_not_complete_dfs_or_recovery(self):
        states = sim.initialize_runtime_branch_states([branch('B0', 10)])
        states['B0']['marker_id'] = 4
        sim.select_runtime_branch('B0', states)
        sim.record_branch_marker_visit('B0', states)

        self.assertEqual(states['B0']['marker_state'], 'VISITED')
        self.assertEqual(states['B0']['visit_state'], 'ACTIVE')
        self.assertFalse(sim.all_recovery_branches_reclosed(states))

    def test_verified_reclosure_and_closed_gate_are_both_required(self):
        states = sim.initialize_runtime_branch_states([branch('B0', 10)])
        state = states['B0']
        state.update(visit_state='VISITED', marker_state='VISITED', initial_sealed=True)
        del state['recovery_reclosed']  # An existing checkpoint can lack this field.
        self.assertFalse(sim.all_recovery_branches_reclosed(states))

        state.update(recovery_reclosed=True, opened=True)
        self.assertFalse(sim.all_recovery_branches_reclosed(states))
        state['opened'] = False
        self.assertTrue(sim.all_recovery_branches_reclosed(states))

    def test_constraint_terminal_keeps_branch_active_until_reclosure(self):
        order = ['B0', 'B1']
        states = sim.initialize_runtime_branch_states([branch(ident, x) for x, ident in enumerate(order)])
        states['B0'].update(marker_id=10, visit_state='ACTIVE', opened=True)
        sim.record_centralized_exploration_terminal('B0', states, reason='EXPLORATION_COMPLETE_MARKER')
        self.assertEqual(states['B0']['marker_state'], 'VISITED')
        self.assertEqual(states['B0']['visit_state'], 'ACTIVE')
        self.assertEqual(sim.find_next_recovery_exploration_branch(order, states), 'B1')
        self.assertFalse(states['B0']['recovery_reclosed'])

    def test_opposite_marker_counts_as_visited_and_a_sealed_gate_needs_no_reclosure(self):
        order = ['B2', 'B1', 'B0']
        states = sim.initialize_runtime_branch_states([branch(ident, x) for x, ident in enumerate(order)])
        for marker_id, ident in enumerate(order):
            states[ident].update(marker_id=marker_id, initial_sealed=True)
        states['B2'].update(visit_state='ACTIVE', opened=True)
        states['B1']['initial_shepherd_ids'].add(7)

        sim.mark_branch_visited('B2', states, reason='EXPLORATION_COMPLETE_MARKER')
        sim.mark_branch_visited('B1', states, reason='MARKER_REACHED_FROM_OPPOSITE_SIDE',
                                from_opposite_side=True)
        self.assertEqual(states['B2']['marker_state'], 'VISITED')
        self.assertEqual(states['B1']['visit_state'], 'VISITED')
        self.assertEqual(states['B1']['marker_state'], 'VISITED')
        self.assertEqual(states['B1']['initial_shepherd_ids'], {7})
        self.assertFalse(states['B1']['recovery_reclosed'])
        self.assertEqual(sim.find_next_recovery_exploration_branch(order, states), 'B0')

        states['B0'].update(visit_state='VISITED', marker_state='VISITED', recovery_reclosed=True)
        self.assertFalse(sim.all_recovery_branches_reclosed(states))
        states['B2'].update(opened=False, recovery_reclosed=True)
        self.assertTrue(sim.all_recovery_branches_reclosed(states))
        states['B1']['opened'] = True
        self.assertFalse(sim.all_recovery_branches_reclosed(states))

    def test_child_junction_records_are_independent_with_reused_branch_ids(self):
        parent_geometry = [branch('B0', 10)]
        child_geometry = [branch('B0', 30)]
        parent = sim.initialize_runtime_branch_states(parent_geometry)
        child = sim.initialize_runtime_branch_states(child_geometry)
        robots = {0: sim.environment.Robot(10, 0, 0), 1: sim.environment.Robot(30, 0, 1)}
        self.assertTrue(self.form(parent_geometry, parent, robots, (0,)))
        self.assertTrue(self.form(child_geometry, child, robots, (1,)))
        sim.select_runtime_branch('B0', child)
        sim.open_selected_branch('B0', child, robots, exploration_session_id=2)
        self.assertTrue(child['B0']['opened'])
        self.assertFalse(parent['B0']['opened'])
        self.assertEqual(parent['B0']['visit_state'], 'UNVISITED')
        self.assertTrue(robots[0].role_frozen)
