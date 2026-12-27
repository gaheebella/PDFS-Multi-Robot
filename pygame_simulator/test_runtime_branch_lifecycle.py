"""Exercise the production DFS branch lifecycle and Shepherd role transitions."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pygame import Vector2
from pygame_simulator.modules import final_pdfs as sim


def branch(branch_id, x):
    return dict(id=branch_id, entrance_midpoint=Vector2(x, 0),
                branch_axis=Vector2(0, 1), entrance_tangent=Vector2(1, 0),
                entrance_a=Vector2(x - .5, 0), entrance_b=Vector2(x + .5, 0))


class RuntimeBranchLifecycleTests(unittest.TestCase):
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
        self.assertEqual(robots[0].role, 'NORMAL')
        self.assertTrue(states['B0']['opened'])

        self.assertEqual(sim.open_next_recovery_branch(order, states, 'B0', robots, 2), 'B1')
        self.assertEqual(states['B1']['visit_state'], 'UNVISITED')
        self.assertTrue(states['B1']['opened'])
        self.assertTrue(robots[2].role_frozen)

        sim.prepare_branch_reclosure(states['B0'])
        self.assertFalse(self.form(branches[:1], states, robots, ()))
        self.assertTrue(states['B0']['opened'])
        self.assertEqual(states['B0']['visit_state'], 'ACTIVE')
        self.assertTrue(self.form(branches[:1], states, robots, (0,)))
        self.assertFalse(states['B0']['opened'])
        self.assertTrue(robots[0].role_frozen)
        sim.mark_branch_visited('B0', states, reason='RECOVERY_COMPLETE_AND_RECLOSURE_COMPLETE')
        self.assertEqual(states['B0']['visit_state'], 'VISITED')

        next_id = sim.find_next_unvisited_branch(order, states)
        self.assertEqual(next_id, 'B1')
        sim.select_runtime_branch(next_id, states)
        with patch("pygame_simulator.modules.dfs_logic.release_shepherd_group") as release:
            sim.open_selected_branch(next_id, states, robots, exploration_session_id=2)
            release.assert_not_called()
        self.assertEqual(states['B1']['visit_state'], 'ACTIVE')
        self.assertEqual(robots[1].initial_shepherd_session_id, 2)
        self.assertFalse(states['B2']['opened'])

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
