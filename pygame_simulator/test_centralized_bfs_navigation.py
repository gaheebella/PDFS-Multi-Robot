"""Isolated BFS Parent-following command tests; no physics is integrated."""

import math
import unittest

from pygame_simulator.modules.centralized_bfs_avoidance import compute_bfs_local_avoidance
from pygame_simulator.modules.centralized_bfs_recovery import (
    BFSRecoveryInput, build_bfs_tree, build_constraint_reparent_candidate, build_constraint_tree,
)
from pygame_simulator.modules.centralized_bfs_navigation import (
    ParentObservation, compute_parent_following,
)


class ParentFollowingTests(unittest.TestCase):
    def tree(self, graph, generation=1):
        data = BFSRecoveryInput(7, 'B0', 0, set(graph) - {0}, graph)
        return data, build_bfs_tree(data, generation=generation)

    def command(self, data, snapshot, node, observation, **options):
        args = dict(robot_radius=0.5, recovery_speed=2.0, dt=0.1)
        args.update(options)
        return compute_parent_following(snapshot, data, node, observation, **args)

    def test_connected_nodes_follow_local_vector(self):
        data, tree = self.tree({0: {1}, 1: {0, 2}, 2: {1}, 3: set()})
        obs = ParentObservation(1, (3, 4), 0.5, 1, True)
        self.assertEqual(self.command(data, tree, 2, obs).velocity_local, (1.2, 1.6))
        for node in (0, 3):
            self.assertEqual(self.command(data, tree, node, None).velocity_local, (0, 0))
        internal = ParentObservation(0, (-3, 0), 0.5, 1, True)
        self.assertEqual(self.command(data, tree, 1, internal).velocity_local, (-2, 0))

    def test_changed_parent_changes_direction(self):
        first, a = self.tree({0: {1}, 1: {0, 2}, 2: {1, 3}, 3: {2}}, 1)
        second, b = self.tree({0: {1}, 1: {0, 2, 3}, 2: {1}, 3: {1}}, 2)
        previous = self.command(first, a, 3, ParentObservation(2, (2, 0), 0.5, 1, True))
        changed = self.command(second, b, 3, ParentObservation(1, (0, -2), 0.5, 2, True))
        self.assertEqual(previous.velocity_local, (2, 0))
        self.assertEqual(changed.velocity_local, (0, -2))
        self.assertEqual(self.command(second, b, 3, ParentObservation(2, (2, 0), 0.5, 1, True)).velocity_local, (0, 0))

    def test_stale_missing_or_broken_link_stops(self):
        data, tree = self.tree({0: {1}, 1: {0}})
        for observation in (None, ParentObservation(0, (2, 0), 0.5, 0, True),
                            ParentObservation(0, (2, 0), 0.5, 1, False),
                            ParentObservation(5, (2, 0), 0.5, 1, True),
                            ParentObservation(0, (float('nan'), 0), 0.5, 1, True)):
            with self.subTest(observation=observation):
                self.assertEqual(self.command(data, tree, 1, observation).velocity_local, (0, 0))
        disconnected, _ = self.tree({0: set(), 1: set()})
        result = self.command(disconnected, tree, 1, ParentObservation(0, (2, 0), 0.5, 1, True))
        self.assertEqual(result.reason, 'PARENT_LINK_INVALID')

    def test_stop_distance_and_step_cap(self):
        data, tree = self.tree({0: {1}, 1: {0}})
        def command_at(distance):
            return self.command(data, tree, 1, ParentObservation(0, (distance, 0), 0.5, 1, True), dt=1)
        self.assertEqual(command_at(0).reason, 'ZERO_PARENT_DIRECTION')
        self.assertEqual(command_at(1).reason, 'PARENT_STOP_DISTANCE')
        command = command_at(1.25)
        self.assertAlmostEqual(command.velocity_local[0], 0.25)
        self.assertAlmostEqual(1.25 - command.velocity_local[0], 1.0)
        self.assertLess(3 - command_at(3).velocity_local[0], 3)
        self.assertEqual(command_at(1).velocity_local, (0, 0))

    def test_invalid_speed_radius_or_step(self):
        data, tree = self.tree({0: {1}, 1: {0}})
        for args in ({'robot_radius': 0}, {'recovery_speed': math.nan}, {'dt': 0}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.command(data, tree, 1, None, **args)

    def test_constraint_following_uses_live_parent_depth_and_revision(self):
        data = BFSRecoveryInput(7, 'B0', 0, {1, 2}, {0: {1, 2}, 1: {0, 2}, 2: {0, 1}})
        base = build_constraint_tree(data, {0: None, 1: 0, 2: 0}, anchor_id=9, generation=1)
        trial = build_constraint_reparent_candidate(data, base, 2, 1, anchor_id=9).snapshot
        self.assertEqual(trial.bfs_hop_by_id[1], trial.bfs_hop_by_id[2])
        leaf = ParentObservation(1, (0, -2), 0.5, 1, True, revision=trial.revision)
        internal = ParentObservation(0, (-2, 0), 0.5, 1, True, revision=trial.revision)
        self.assertEqual(self.command(data, trial, 2, leaf).velocity_local, (0, -2))
        self.assertEqual(self.command(data, trial, 1, internal).velocity_local, (-2, 0))

        stale = ParentObservation(1, (0, -2), 0.5, 1, True, revision=base.revision)
        command = compute_bfs_local_avoidance(
            trial, data, 2, stale, None, observation_generation=1,
            robot_radius=0.5, recovery_speed=2.0, dt=0.1,
            communication_range=3.0, safe_communication_range=2.5,
        )
        self.assertEqual(command.reason, 'PARENT_OBSERVATION_INVALID')
        self.assertEqual(command.velocity_local, (0, 0))


if __name__ == '__main__':
    unittest.main()
