"""Small local-sensing → avoidance → production DMLST integrator fixture."""

import unittest

import pygame

import pygame_simulator.modules.single_junction_sph_dfs_environment as environment
from pygame_simulator.modules.dmlst_collision_avoidance import (
    choose_local_avoidance_velocity,
)
from pygame_simulator.modules.perception import build_local_obstacle_observation
from pygame_simulator.modules.swarm_control import integrate_dmlst_local_command


class DMLSTCollisionAvoidanceIntegrationTests(unittest.TestCase):
    def test_corrected_local_command_reaches_real_physics_without_robot_overlap(self):
        center = environment.junction_rect.center
        mover = environment.Robot(float(centerx := center[0]), float(center[1]), 1)
        # Start outside the physical disk-overlap threshold; the nominal
        # 0.3-second command would enter it, while a corrected command stays
        # outside through the same real integration interval.
        blocker = environment.Robot(float(centerx + 2.5), float(center[1]), 2)
        mover.heading_deg = 0.0
        sensed = build_local_obstacle_observation(
            mover, (mover, blocker), mover, sensing_range=3.0)
        result = choose_local_avoidance_velocity(
            pygame.Vector2(1.0, 0.0), sensed, robot_radius=mover.radius,
            communication_range=4.0, safe_communication_range=3.6,
            prediction_time=0.3,
        )
        self.assertTrue(result.movement_allowed)
        self.assertTrue(result.avoidance_applied)
        physics = integrate_dmlst_local_command(
            mover, result.corrected_velocity_local, 0.3, (mover, blocker), 1.0)
        self.assertTrue(physics['moved'])
        self.assertFalse(physics['reasons'])
        self.assertGreaterEqual(
            mover.position.distance_to(blocker.position), mover.radius + blocker.radius)

    def test_existing_overlap_can_only_move_farther_away(self):
        center = environment.junction_rect.center
        mover = environment.Robot(float(center[0]), float(center[1]), 3)
        blocker = environment.Robot(float(center[0] + mover.radius), float(center[1]), 4)
        result = integrate_dmlst_local_command(
            mover, (-1.0, 0.0), 0.1, (mover, blocker), 1.0)
        self.assertTrue(result['moved'])
        self.assertFalse(result['reasons'])
        self.assertGreater(mover.position.distance_to(blocker.position), mover.radius)


if __name__ == '__main__':
    unittest.main()
