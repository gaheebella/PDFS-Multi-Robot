"""Dependency-free tests for Step 3 local motion evidence."""

from types import SimpleNamespace
import unittest

from pygame_simulator.modules.dmlst_recruitment import (
    LocalDisplacementObservation,
    expire_seed_motion,
    former_initial_shepherd_history_valid,
    reset_seed_motion_evidence,
    update_seed_motion_from_local_odometry,
)


class LocalMotionEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.robot = SimpleNamespace(
            was_initial_shepherd=True,
            initial_shepherd_seed_valid=True,
            initial_shepherd_branch_id="B0",
            initial_shepherd_session_id=3,
        )
        reset_seed_motion_evidence(self.robot)

    def observe(self, x, y, turn, timestamp):
        return update_seed_motion_from_local_odometry(
            self.robot, LocalDisplacementObservation(x, y, turn, timestamp),
            branch_id="B0", exploration_session_id=3,
            window_seconds=0.5, min_sample_distance=0.01,
            min_net_distance=0.05, min_coherence=0.55,
        )

    def test_straight_corridor_motion(self):
        self.assertTrue(self.observe(0.10, 0.0, 0.0, 0.0))
        self.assertTrue(self.observe(0.10, 0.0, 0.0, 0.1))
        self.assertTrue(self.robot.seed_motion_valid)
        self.assertGreater(self.robot.seed_motion_direction_local[0], 0.99)

    def test_corner_motion_adapts_after_old_window_expires(self):
        self.assertTrue(self.observe(0.10, 0.0, 0.0, 0.0))
        self.assertTrue(self.observe(0.0, 0.10, 0.0, 0.6))
        self.assertGreater(self.robot.seed_motion_direction_local[1], 0.99)

    def test_reverse_motion_is_not_a_coherent_direction(self):
        self.assertTrue(self.observe(0.10, 0.0, 0.0, 0.0))
        self.assertFalse(self.observe(-0.10, 0.0, 0.0, 0.1))
        self.assertFalse(self.robot.seed_motion_valid)
        self.assertEqual(self.robot.seed_exploration_evidence, "INVALID:INSUFFICIENT_MOTION")

    def test_stop_expires_then_restarts_with_new_motion(self):
        self.assertTrue(self.observe(0.10, 0.0, 0.0, 0.0))
        self.assertFalse(expire_seed_motion(self.robot, 0.6, max_age_seconds=0.5))
        self.assertTrue(self.observe(0.0, 0.10, 0.0, 0.7))
        self.assertTrue(self.robot.seed_motion_valid)

    def test_robot_rotation_reexpresses_direction_in_current_frame(self):
        self.assertTrue(self.observe(0.10, 0.0, 0.0, 0.0))
        self.assertTrue(self.observe(0.0, 0.0, 90.0, 0.1))
        direction = self.robot.seed_motion_direction_local
        self.assertAlmostEqual(direction[0], 0.0, places=6)
        self.assertLess(direction[1], -0.99)

    def test_motion_information_expires(self):
        self.assertTrue(self.observe(0.10, 0.0, 0.0, 0.0))
        self.assertFalse(expire_seed_motion(self.robot, 1.0, max_age_seconds=0.5))
        self.assertEqual(self.robot.seed_exploration_evidence, "INVALID:STALE")

    def test_history_survives_current_motion_expiry_for_same_session(self):
        self.assertTrue(self.observe(0.10, 0.0, 0.0, 0.0))
        self.assertFalse(expire_seed_motion(self.robot, 5.0, max_age_seconds=0.5))
        self.assertFalse(self.robot.seed_motion_valid)
        self.assertTrue(former_initial_shepherd_history_valid(
            self.robot, branch_id="B0", exploration_session_id=3))

    def test_retained_history_rotates_with_robot_local_frame(self):
        self.assertTrue(self.observe(0.10, 0.0, 0.0, 0.0))
        self.assertTrue(self.observe(0.0, 0.0, 90.0, 0.1))
        direction = self.robot.seed_exploration_history_direction_local
        self.assertAlmostEqual(direction[0], 0.0, places=6)
        self.assertLess(direction[1], -0.99)


if __name__ == "__main__":
    unittest.main()
