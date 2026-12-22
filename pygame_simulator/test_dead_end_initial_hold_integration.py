"""Small physical-path integration checks for the Dead-end Recovery gate.

The fixture uses the production map LiDAR and the production distributed-hop
runtime.  It deliberately does not set a Dead-end flag: the no-gap condition
comes from ``AnchorLidar.scan`` at the top straight-corridor termination.
"""

import os
import unittest

os.environ.setdefault('SPH_DFS_LIBRARY_MODE', '1')

import pygame

from pygame_simulator.modules.anchor_control import stop_anchor
from pygame_simulator.modules.final_pdfs import update_distributed_backtracking_states
from pygame_simulator.modules.perception import AnchorLidar, LidarScan, find_branch_free_gap
from pygame_simulator.modules.robot_fsm import BacktrackingPhase, RobotMode
from pygame_simulator.modules.single_junction_sph_dfs_environment import Robot


class DeadEndInitialHoldIntegrationTests(unittest.TestCase):
    def test_real_lidar_dead_end_and_four_hop_recruitment_stay_stopped(self):
        # (300, 84), facing upward, is inside the production map's top
        # straight corridor immediately before its terminating wall.
        lidar = AnchorLidar()
        lidar.scan(pygame.Vector2(300, 84), -90.0)
        scan = LidarScan(lidar.angles, tuple(lidar.ranges), max(lidar.ranges))
        self.assertIsNone(find_branch_free_gap(scan))

        anchor = Robot(300, 84, 900)
        anchor.heading_deg = 0.0
        # The first robot is at the edge of Anchor range; 37-unit relay links
        # keep consecutive neighbours connected while excluding later robots
        # from a direct Anchor link, producing real hops 1--4.
        robots = [Robot(263 - 37 * index, 84, index + 1) for index in range(4)]
        for robot in robots:
            robot.role = 'NORMAL'
            robot.heading_deg = 0.0
        initial_anchor_position = anchor.position.copy()
        initial_anchor_heading = anchor.heading_deg
        stop_anchor(anchor)

        # Three real communication/FSM rounds are the same hop computation
        # used by RECOVERY_INITIAL_RECRUITMENT.
        for sequence in range(1, 4):
            update_distributed_backtracking_states(
                anchor, robots, BacktrackingPhase.INITIAL_RECRUITMENT,
                session_id=41, sequence=sequence, max_hop=4,
                current_time=float(sequence), timeout=1.0,
            )
            for robot in robots:
                if robot.role == 'SHEPHERD':
                    robot.recovery_initial_shepherd_hold = True
                    robot.recovery_initial_shepherd_session_id = 41
                    robot.recovery_initial_shepherd_hold_position = robot.position.copy()
                    robot.velocity.update(0.0, 0.0)
                    robot.acceleration.update(0.0, 0.0)
                    robot.commanded_velocity.update(0.0, 0.0)
                    robot.observed_velocity.update(0.0, 0.0)
            stop_anchor(anchor)

        recruited = [robot for robot in robots if robot.role == 'SHEPHERD']
        self.assertTrue(recruited)
        self.assertEqual({robot.anchor_hop for robot in recruited}, {1, 2, 3, 4})
        self.assertEqual(anchor.position, initial_anchor_position)
        self.assertEqual(anchor.heading_deg, initial_anchor_heading)
        for robot in recruited:
            self.assertTrue(robot.recovery_initial_shepherd_hold)
            self.assertEqual(robot.position, robot.recovery_initial_shepherd_hold_position)
            self.assertEqual(robot.velocity.length_squared(), 0.0)


if __name__ == '__main__':
    unittest.main()
