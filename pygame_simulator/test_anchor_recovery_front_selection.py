"""Anchor speed inputs exclude only the Recovery targets that still owe Tree exit."""
from types import SimpleNamespace
from unittest import TestCase

from pygame_simulator.modules import final_pdfs
from pygame import Vector2


class AnchorRecoveryFrontSelectionTests(TestCase):
    def test_remaining_recovery_target_is_skipped_until_tree_exit(self):
        under_recovery = SimpleNamespace(role="NORMAL")
        exploring = SimpleNamespace(role="NORMAL")
        observation = SimpleNamespace(
            robot_ids=(1, 2), lidar_robot_id=99,
            relative_positions=(Vector2(1, 0), Vector2(0, 0)),
            velocities=(Vector2(2, 0), Vector2(1, 0)),
        )
        robots = {1: under_recovery, 2: exploring}
        pending_targets = frozenset({1})
        compute = final_pdfs.compute_branch_explore_anchor_speed_cap
        self.assertEqual(compute(
            observation, robots, 10, excluded_robot_ids=pending_targets)[1], 2)
        self.assertEqual(compute(
            observation, robots, 10, excluded_robot_ids=pending_targets - {1}),
            compute(observation, robots, 10))
        self.assertEqual(compute(
            observation, robots, 10, excluded_robot_ids=frozenset({1, 2}))[:2], (0., None))
