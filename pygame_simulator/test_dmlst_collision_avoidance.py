"""Pure Robot-local DMLST collision-avoidance tests (not Main Loop wiring)."""

import unittest

import pygame

from pygame_simulator.modules.dmlst_collision_avoidance import (
    choose_local_avoidance_velocity,
)
from pygame_simulator.modules.perception import (
    LocalObstacleObservation,
    LocalStaticObstacleObservation,
    NeighborObservation,
)


RADIUS = 0.2
RANGE = 2.0
SAFE_RANGE = 1.0


def observation(*, robots=(), walls=(), sensing_range=1.0):
    return LocalObstacleObservation(1, sensing_range, tuple(walls), tuple(robots))


def neighbor(x, y, vx=0.0, vy=0.0, robot_id=2):
    return NeighborObservation(robot_id, pygame.Vector2(x, y),
                               pygame.Vector2(x, y).length(), 0.0,
                               pygame.Vector2(vx, vy))


def wall(start, end):
    start, end = pygame.Vector2(start), pygame.Vector2(end)
    closest = start  # Tests place the observer at local origin.
    return LocalStaticObstacleObservation(
        relative_position=closest, distance=closest.length(),
        bearing_degrees=closest.angle_to(pygame.Vector2(1, 0)) * -1.0,
        segment_start_local=start, segment_end_local=end,
    )


def choose(target=(1.0, 0.0), sensed=None, **kwargs):
    return choose_local_avoidance_velocity(
        pygame.Vector2(target), sensed or observation(), robot_radius=RADIUS,
        communication_range=RANGE, safe_communication_range=SAFE_RANGE,
        prediction_time=0.3, **kwargs)


class DMLSTCollisionAvoidanceTests(unittest.TestCase):
    def test_open_space_preserves_mid_angle_velocity(self):
        result = choose((1.0, 0.0))
        self.assertTrue(result.movement_allowed)
        self.assertFalse(result.avoidance_applied)
        self.assertEqual(result.corrected_velocity_local, (1.0, 0.0))

    def test_stopped_robot_in_front_is_avoided(self):
        result = choose((1.0, 0.0), observation(robots=(neighbor(0.5, 0.0),)))
        self.assertTrue(result.movement_allowed)
        self.assertTrue(result.avoidance_applied)
        self.assertNotEqual(result.corrected_velocity_local, (1.0, 0.0))

    def test_moving_robot_prediction_is_used(self):
        moving_toward = observation(robots=(neighbor(1.0, 0.0, vx=-2.0),))
        result = choose((1.0, 0.0), moving_toward)
        self.assertTrue(result.movement_allowed)
        self.assertTrue(result.avoidance_applied)

    def test_wall_and_corner_are_footprint_checked(self):
        front_wall = wall((0.5, -1.0), (0.5, 1.0))
        wall_result = choose((1.0, 0.0), observation(walls=(front_wall,)))
        self.assertTrue(wall_result.movement_allowed)
        self.assertTrue(wall_result.avoidance_applied)

        corner = observation(walls=(front_wall, wall((-1.0, 0.5), (1.0, 0.5))))
        corner_result = choose((1.0, 0.0), corner)
        self.assertTrue(corner_result.movement_allowed)
        self.assertTrue(corner_result.avoidance_applied)

    def test_speed_reduction_is_considered_before_direction_change(self):
        result = choose((1.0, 0.0), observation(robots=(neighbor(0.65, 0.0),)))
        self.assertTrue(result.movement_allowed)
        self.assertAlmostEqual(result.selected_bearing_degrees, 0.0)
        self.assertLess(result.selected_speed, 1.0)

    def test_parent_safe_range_excludes_outward_candidate(self):
        result = choose((1.0, 0.0), parent_relative_position=pygame.Vector2(-0.98, 0.0))
        self.assertTrue(result.movement_allowed)
        self.assertNotAlmostEqual(result.selected_bearing_degrees, 0.0)

    def test_outside_safe_range_only_allows_reconnection(self):
        stopped = choose((1.0, 0.0), parent_relative_position=pygame.Vector2(-1.2, 0.0))
        self.assertFalse(stopped.movement_allowed)
        self.assertIn('PARENT_RECONNECT_REQUIRED', stopped.stop_reason)
        returning = choose((-1.0, 0.0), parent_relative_position=pygame.Vector2(-1.2, 0.0))
        self.assertTrue(returning.movement_allowed)
        self.assertAlmostEqual(returning.selected_bearing_degrees, -180.0)

    def test_all_candidates_blocked_stops(self):
        blocked = observation(walls=(
            wall((0.19, -1.0), (0.19, 1.0)),
            wall((-1.0, -0.19), (1.0, -0.19)),
            wall((-1.0, 0.19), (1.0, 0.19)),
        ))
        result = choose((1.0, 0.0), blocked)
        self.assertFalse(result.movement_allowed)
        self.assertEqual(result.corrected_velocity_local, (0.0, 0.0))

    def test_previous_side_reduces_unnecessary_switching(self):
        # Forward is blocked.  The symmetric lateral alternatives are safe.
        sensed = observation(robots=(neighbor(0.4, 0.0),))
        result = choose((1.0, 0.0), sensed, previous_avoidance_bearing=45.0)
        self.assertGreater(result.selected_bearing_degrees, 0.0)

    def test_initial_contact_may_separate_but_not_worsen(self):
        contact = observation(robots=(neighbor(0.3, 0.0),))
        separating = choose((-1.0, 0.0), contact)
        self.assertTrue(separating.movement_allowed)
        worsening = choose((1.0, 0.0), contact)
        self.assertTrue(worsening.avoidance_applied or not worsening.movement_allowed)

    def test_out_of_range_information_is_not_an_input(self):
        # The LocalObstacleObservation intentionally carries no far robot.
        result = choose((1.0, 0.0), observation(sensing_range=1.0))
        self.assertEqual(result.corrected_velocity_local, (1.0, 0.0))

    def test_local_coordinate_rotation_is_consistent(self):
        east = choose((1.0, 0.0), observation(robots=(neighbor(0.5, 0.0),)))
        north = choose((0.0, 1.0), observation(robots=(neighbor(0.0, 0.5),)))
        self.assertEqual(east.movement_allowed, north.movement_allowed)
        self.assertAlmostEqual(east.selected_speed, north.selected_speed)

    def test_input_observation_is_not_mutated(self):
        robot_hit = neighbor(0.5, 0.0)
        static_hit = wall((0.5, -1.0), (0.5, 1.0))
        sensed = observation(robots=(robot_hit,), walls=(static_hit,))
        before = (robot_hit.relative_position.copy(), robot_hit.relative_velocity.copy(),
                  static_hit.segment_start_local.copy(), static_hit.segment_end_local.copy())
        choose((1.0, 0.0), sensed)
        self.assertEqual(robot_hit.relative_position, before[0])
        self.assertEqual(robot_hit.relative_velocity, before[1])
        self.assertEqual(static_hit.segment_start_local, before[2])
        self.assertEqual(static_hit.segment_end_local, before[3])


if __name__ == '__main__':
    unittest.main()
