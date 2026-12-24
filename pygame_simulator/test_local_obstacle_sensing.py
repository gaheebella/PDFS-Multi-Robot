"""Robot-local static and neighboring-robot obstacle sensing tests."""

from types import SimpleNamespace
import unittest

import pygame

from pygame_simulator.modules.perception import build_local_obstacle_observation


def robot(robot_id, x, y, heading=0.0, velocity=(0.0, 0.0)):
    return SimpleNamespace(
        robot_id=robot_id,
        position=pygame.Vector2(x, y),
        heading_deg=heading,
        velocity=pygame.Vector2(velocity),
    )


class LocalObstacleSensingTests(unittest.TestCase):
    def setUp(self):
        self.observer = robot(1, 0.0, 0.0)
        self.anchor = self.observer

    def observe(self, *, heading=0.0, sensing_range=5.0, segments=(), robots=None):
        self.observer.heading_deg = heading
        return build_local_obstacle_observation(
            self.observer, tuple(robots or (self.observer,)), self.anchor,
            sensing_range=sensing_range, static_segments=segments)

    def test_wall_inside_and_outside_short_range(self):
        wall = (pygame.Vector2(4.0, -2.0), pygame.Vector2(4.0, 2.0))
        observed = self.observe(segments=(wall,))
        self.assertEqual(len(observed.static_obstacles), 1)
        hit = observed.static_obstacles[0]
        self.assertAlmostEqual(hit.distance, 4.0)
        self.assertEqual(hit.relative_position, pygame.Vector2(4.0, 0.0))
        self.assertAlmostEqual(hit.bearing_degrees, 0.0)
        self.assertLessEqual(hit.segment_start_local.length(), 5.0)
        self.assertLessEqual(hit.segment_end_local.length(), 5.0)

        outside = (pygame.Vector2(5.1, -2.0), pygame.Vector2(5.1, 2.0))
        self.assertEqual(len(self.observe(segments=(outside,)).static_obstacles), 0)

    def test_heading_rotates_static_obstacle_into_robot_local_frame(self):
        wall = (pygame.Vector2(4.0, -2.0), pygame.Vector2(4.0, 2.0))
        observed = self.observe(heading=90.0, segments=(wall,))
        hit = observed.static_obstacles[0]
        self.assertAlmostEqual(hit.relative_position.x, 0.0, places=6)
        self.assertAlmostEqual(hit.relative_position.y, -4.0, places=6)
        self.assertAlmostEqual(hit.bearing_degrees, -90.0, places=6)

    def test_corner_returns_each_local_surface(self):
        vertical = (pygame.Vector2(4.0, 0.0), pygame.Vector2(4.0, 4.0))
        horizontal = (pygame.Vector2(0.0, 4.0), pygame.Vector2(4.0, 4.0))
        observed = self.observe(sensing_range=5.0, segments=(vertical, horizontal))
        self.assertEqual(len(observed.static_obstacles), 2)
        self.assertEqual(
            {round(hit.bearing_degrees) for hit in observed.static_obstacles},
            {0, 90},
        )

    def test_nearby_robot_reuses_local_position_and_velocity(self):
        neighbor = robot(2, 2.0, 0.0, velocity=(1.0, 0.0))
        observed = self.observe(heading=90.0, robots=(self.observer, neighbor))
        self.assertEqual(len(observed.robot_neighbors), 1)
        hit = observed.robot_neighbors[0]
        self.assertAlmostEqual(hit.relative_position.x, 0.0, places=6)
        self.assertAlmostEqual(hit.relative_position.y, -2.0, places=6)
        self.assertAlmostEqual(hit.relative_velocity.x, 0.0, places=6)
        self.assertAlmostEqual(hit.relative_velocity.y, -1.0, places=6)


if __name__ == '__main__':
    unittest.main()
