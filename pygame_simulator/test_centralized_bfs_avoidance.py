"""BFS target -> real local avoidance tests (no Main Loop or physics)."""

import unittest

import pygame

from pygame_simulator.modules.centralized_bfs_avoidance import compute_bfs_local_avoidance
from pygame_simulator.modules.centralized_bfs_navigation import ParentObservation
from pygame_simulator.modules.centralized_bfs_recovery import BFSRecoveryInput, build_bfs_tree
from pygame_simulator.modules.perception import (
    LocalObstacleObservation, LocalStaticObstacleObservation, NeighborObservation,
    build_local_obstacle_observation,
)


def wall(x1, y1, x2, y2):
    start, end = pygame.Vector2(x1, y1), pygame.Vector2(x2, y2)
    return LocalStaticObstacleObservation(start, start.length(), 0, start, end)


def neighbor(x, y):
    position = pygame.Vector2(x, y)
    return NeighborObservation(2, position, position.length(), 0, pygame.Vector2())


class BFSAvoidanceTests(unittest.TestCase):
    def setUp(self):
        self.data = BFSRecoveryInput(7, 'B0', 0, {1}, {0: {1}, 1: {0}})
        self.tree = build_bfs_tree(self.data, generation=4)

    def run_command(self, *, walls=(), robots=(), parent=(1, 0), safe_range=1.8,
                    generation=4, link=True):
        obstacles = LocalObstacleObservation(1, 2, tuple(walls), tuple(robots))
        return compute_bfs_local_avoidance(
            self.tree, self.data, 1, ParentObservation(0, parent, 0.2, 4, link),
            obstacles, observation_generation=generation, robot_radius=0.2,
            recovery_speed=1, dt=0.1, communication_range=2,
            safe_communication_range=safe_range)

    def test_straight_corridor(self):
        result = self.run_command(walls=(wall(-1, .6, 2, .6), wall(-1, -.6, 2, -.6)))
        self.assertEqual(result.reason, 'FOLLOW_PARENT')
        self.assertAlmostEqual(result.velocity_local[0], 1)

    def test_wall_corner_turn_or_stop(self):
        result = self.run_command(walls=(wall(.21, -1, .21, 1),
                                         wall(-1, .5, 1, .5)))
        self.assertEqual(result.reason, 'AVOIDANCE_TURN')
        self.assertNotAlmostEqual(result.velocity_local[1], 0)

    def test_blocking_robot_produces_corrected_motion(self):
        result = self.run_command(robots=(neighbor(.41, 0),))
        self.assertIn(result.reason, ('AVOIDANCE_TURN', 'AVOIDANCE_SLOW'))
        self.assertNotEqual(result.velocity_local, (1, 0))
        self.assertTrue(result.avoidance_result.movement_allowed)

    def test_link_constrained_corner_blocks_candidates(self):
        result = self.run_command(walls=(wall(.201, -1, .201, 1),),
                                  parent=(.41, 0), safe_range=.41)
        self.assertEqual(result.velocity_local, (0, 0))
        self.assertIn('PARENT_CONNECTIVITY', result.reason)

    def test_all_blocked_and_stale_data(self):
        walls = (wall(.19, -1, .19, 1), wall(-1, -.19, 1, -.19),
                 wall(-1, .19, 1, .19))
        result = self.run_command(walls=walls)
        self.assertEqual(result.velocity_local, (0, 0))
        self.assertIn('NO_SAFE_CANDIDATE', result.reason)
        self.assertEqual(self.run_command(generation=3).reason, 'OBSTACLE_OBSERVATION_INVALID')
        self.assertEqual(self.run_command(link=False).velocity_local, (0, 0))

    def test_corrected_command_with_existing_physics(self):
        import pygame_simulator.modules.single_junction_sph_dfs_environment as environment
        from pygame_simulator.modules.swarm_control import integrate_dmlst_local_command

        x, y = environment.junction_rect.center
        mover = environment.Robot(float(x), float(y), 1)
        blocker = environment.Robot(float(x + 2.5), float(y), 2)
        parent = environment.Robot(float(x + 5), float(y), 0)
        mover.heading_deg = 0
        sensed = build_local_obstacle_observation(
            mover, (mover, blocker, parent), mover, sensing_range=3.0)
        result = compute_bfs_local_avoidance(
            self.tree, self.data, 1, ParentObservation(0, (5, 0), parent.radius, 4, True),
            sensed, observation_generation=4, robot_radius=mover.radius,
            recovery_speed=1, dt=.3, communication_range=6, safe_communication_range=5.5)
        self.assertIn(result.reason, ('AVOIDANCE_TURN', 'AVOIDANCE_SLOW'))
        physics = integrate_dmlst_local_command(
            mover, result.velocity_local, .3, (mover, blocker, parent), 1)
        self.assertTrue(physics['moved'])
        self.assertFalse(physics['reasons'])
        self.assertGreaterEqual(mover.position.distance_to(blocker.position),
                                mover.radius + blocker.radius)


if __name__ == '__main__':
    unittest.main()
