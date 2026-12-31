"""Verify Anchor-only Recovery steering, sampling, and wall-safe integration."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pygame

from pygame_simulator.modules import final_pdfs as sim
from pygame_simulator.modules import anchor_control as control


def recovery_map_mask():
    env = sim.environment
    floor = pygame.Surface((env.SCREEN_WIDTH, env.SCREEN_HEIGHT), pygame.SRCALPHA)
    pygame.draw.polygon(floor, (255, 255, 255, 255), sim.OUTER_BOUNDARY)
    pygame.draw.rect(floor, (0, 0, 0, 0), sim.OBSTACLE_RECT)
    return pygame.mask.from_surface(floor)


class RecoveryAnchorMotionTests(unittest.TestCase):
    def test_corridor_centering_resumes_after_junction_and_corner(self):
        lidar = sim.AnchorLidar()
        observations = (
            ((280, 172), -90.0, 1.0),
            ((282, 166), -90.0, None),
            ((280, 130), -90.0, 1.0),
            ((280, 100), -90.0, None),
            ((296, 90), 0.0, None),
            ((324, 91), 0.0, 7.0),
        )
        for position, yaw, perpendicular_error in observations:
            with self.subTest(position=position, yaw=yaw):
                scan = lidar.scan(pygame.Vector2(position), yaw)
                lateral, status = control.corridor_centering_speed(scan, 1.0)
                if perpendicular_error is None:
                    self.assertEqual(status, 'NO_VALID_CORRIDOR')
                    self.assertEqual(lateral, 0.0)
                else:
                    self.assertEqual(status, 'VALID_CORRIDOR')
                    self.assertAlmostEqual(lateral, control.corridor_lateral_speed(perpendicular_error))

    def test_oblique_scan_uses_perpendicular_wall_distances(self):
        scan = sim.AnchorLidar().scan(pygame.Vector2(314, 89), -40.0)
        left, right = sim.extract_lateral_wall_ranges(scan)
        self.assertGreater(left + right, 1.25 * sim.KNOWN_CORRIDOR_WIDTH)
        lateral, status = control.corridor_centering_speed(scan, 1.0)
        self.assertEqual(status, 'VALID_CORRIDOR')
        self.assertAlmostEqual(lateral, control.corridor_lateral_speed(19.0 - 8.0)
                               * math.cos(math.radians(40.0)))

        corner_scan = sim.AnchorLidar().scan(pygame.Vector2(280.592, 101.261), -74.8)
        self.assertEqual(control.corridor_centering_speed(corner_scan, 1.0),
                         (0.0, 'NO_VALID_CORRIDOR'))

    def test_corner_does_not_pair_wall_returns_from_ahead_and_behind(self):
        scan = sim.AnchorLidar().scan(pygame.Vector2(286.3943, 90.9329), -36.3)
        left, right = sim.extract_lateral_wall_ranges(scan)
        self.assertIsNotNone(control._recovery_corridor_angle(scan, left, right))
        self.assertEqual(control.corridor_centering_speed(scan, 1.0),
                         (0.0, 'NO_VALID_CORRIDOR'))

    def test_fixed_heading_and_free_gap_combine_speeds_once(self):
        anchor = sim.environment.Robot(280, 130, 299)
        lidar = sim.AnchorLidar()
        yaw, dt, capped_speed = -90.0, 0.005, 1.0
        scan = lidar.scan(anchor.position, yaw)
        observation = SimpleNamespace(lidar_scan=scan)
        lateral, _ = control.corridor_centering_speed(scan, capped_speed)
        with patch.object(control, 'integrate_anchor_local_command') as integrate:
            control.follow_corridor_locally(anchor, observation, yaw, dt, capped_speed)
        integrate.assert_called_once_with(anchor, pygame.Vector2(capped_speed, lateral), yaw, dt)

        gap = sim.find_branch_free_gap(scan)
        expected_yaw, expected_speed = control.free_gap_motion(scan, yaw, gap, dt, capped_speed)
        with patch.object(control, 'integrate_anchor_local_command') as integrate:
            new_yaw, _ = control.move_anchor_through_free_gap(anchor, scan, yaw, gap, dt, capped_speed)
        self.assertEqual(new_yaw, expected_yaw)
        turned_lateral = lateral * math.cos(math.radians(new_yaw - yaw))
        integrate.assert_called_once_with(anchor, pygame.Vector2(expected_speed, turned_lateral), new_yaw, dt)

        with patch.object(control, 'integrate_anchor_local_command') as integrate:
            new_yaw, _ = control.move_anchor_through_free_gap(anchor, scan, yaw, gap, dt, 0.0)
        self.assertEqual(new_yaw, expected_yaw)
        integrate.assert_called_once_with(anchor, pygame.Vector2(), new_yaw, dt)

    def test_straight_corridor_centers_using_real_pixels_and_lidar(self):
        env = sim.environment
        anchor = env.Robot(320, 151, 299)
        anchor.radius = 0.8 * sim.SIMULATION_LENGTH_SCALE
        lidar = sim.AnchorLidar()
        motion = control.RecoveryAnchorMotion()
        yaw = 177.0
        with patch.object(env, 'walkable_mask', recovery_map_mask()):
            lidar.scan(anchor.position, yaw)
            left, right = sim.extract_lateral_wall_ranges(lidar.last_scan)
            initial_error = abs(right - left)
            for _ in range(100):
                lidar.scan(anchor.position, yaw)
                yaw = motion.step(anchor, lidar, yaw, 0.005)
            lidar.scan(anchor.position, yaw)
            left, right = sim.extract_lateral_wall_ranges(lidar.last_scan)
        self.assertLess(abs(right - left), initial_error)
        self.assertLess(abs(sim.normalize_angle(yaw - 180.0)), 0.1)
        self.assertLess(anchor.position.x, 320)
        self.assertEqual(motion.wall_rejections, 0)

    def test_return_after_dead_end_reversal_moves_away_from_end_wall(self):
        env = sim.environment
        anchor = env.Robot(234, 152, 299)
        anchor.radius = 0.8 * sim.SIMULATION_LENGTH_SCALE
        lidar = sim.AnchorLidar()
        motion = control.RecoveryAnchorMotion()
        # The RMM start transition reverses the exploration heading.
        yaw = sim.normalize_angle(180.0 + 180.0)
        with patch.object(env, 'walkable_mask', recovery_map_mask()):
            for _ in range(100):
                lidar.scan(anchor.position, yaw)
                yaw = motion.step(anchor, lidar, yaw, 0.005)
        self.assertGreater(anchor.position.x, 235.5)
        self.assertGreater(anchor.position.y, 152)
        self.assertEqual(motion.wall_rejections, 0)

    def test_turn_reads_lateral_ranges_in_the_new_frame_and_integrates_once(self):
        before = Mock(spec=sim.LidarScan)
        after = Mock(spec=sim.LidarScan)
        lidar = SimpleNamespace(last_scan=before, scan=Mock(return_value=after))
        anchor = SimpleNamespace(position=pygame.Vector2(), heading_deg=0)
        motion = control.RecoveryAnchorMotion()
        dt = 0.01
        target_angle = 20.0
        with (patch.object(control, 'find_branch_free_gap', return_value=target_angle),
              patch.object(control, 'lidar_range_at_local_angle', return_value=30.0),
              patch.object(control, '_recovery_corridor_angle', return_value=target_angle),
              patch.object(control, 'extract_lateral_wall_ranges', side_effect=[(10, 14), (14, 10)]),
              patch.object(control, '_corridor_centering_walls', return_value=(0, 14, 10)) as fit,
              patch.object(control, 'integrate_anchor_local_command', return_value=pygame.Vector2(0.03, 0)) as integrate):
            yaw = motion.step(anchor, lidar, 0.0, dt)
        self.assertAlmostEqual(yaw, control.ANCHOR_MAX_TURN_RATE_DEG * dt)
        lidar.scan.assert_called_once_with(anchor.position, yaw)
        fit.assert_called_once_with(after, 0.0)
        turn_ratio = 1.0 - target_angle / 90.0
        expected_forward = control.ANCHOR_MIN_EXPLORE_SPEED + (
            control.ANCHOR_FORWARD_SPEED - control.ANCHOR_MIN_EXPLORE_SPEED
        ) * turn_ratio
        self.assertLess(expected_forward, control.BACKTRACK_ANCHOR_FORWARD_SPEED)
        integrate.assert_called_once_with(
            anchor, pygame.Vector2(expected_forward, control.corridor_lateral_speed(-4)), yaw, dt,
        )

    def test_stalled_anchor_turns_in_place_and_rejects_a_reverse_gap(self):
        scan = SimpleNamespace(max_range=80.0, angles_deg=(), ranges=())
        lidar = SimpleNamespace(last_scan=scan, scan=Mock(return_value=scan))
        anchor = SimpleNamespace(position=pygame.Vector2(), heading_deg=0)
        motion = control.RecoveryAnchorMotion(travel_heading=0.0, stopped_steps=3)
        with (patch.object(control, 'find_branch_free_gap', return_value=45.0),
              patch.object(control, 'lidar_range_at_local_angle', return_value=5.0),
              patch.object(control, 'extract_lateral_wall_ranges', return_value=(13, 13)),
              patch.object(control, '_recovery_corridor_angle', return_value=None),
              patch.object(control, 'integrate_anchor_local_command', return_value=pygame.Vector2()) as integrate):
            yaw = motion.step(anchor, lidar, 0.0, 0.01)
        self.assertGreater(yaw, 0)
        self.assertEqual(motion.reacquire_heading, 45.0)
        integrate.assert_called_once_with(anchor, pygame.Vector2(), yaw, 0.01)
        self.assertEqual(motion.wall_rejections, 0)
        self.assertIsNone(control._recovery_gap_away_from_contact(scan, 80.0, 60.0, 0.0))

    def test_stalled_anchor_holds_if_no_safe_alternative_exists(self):
        scan = SimpleNamespace(max_range=80.0, angles_deg=(0.0,), ranges=(5.0,))
        lidar = SimpleNamespace(last_scan=scan, scan=Mock())
        anchor = SimpleNamespace(position=pygame.Vector2(), heading_deg=0)
        motion = control.RecoveryAnchorMotion(travel_heading=0.0, stopped_steps=3)
        with (patch.object(control, 'find_branch_free_gap', return_value=0.0),
              patch.object(control, 'extract_lateral_wall_ranges', return_value=(4, 4)),
              patch.object(control, 'integrate_anchor_local_command', return_value=pygame.Vector2()) as integrate):
            motion.step(anchor, lidar, 0.0, 0.01)
        integrate.assert_called_once_with(anchor, pygame.Vector2(), 0.0, 0.01)
        self.assertEqual(motion.wall_rejections, 0)

    def test_missing_side_wall_removes_lateral_correction(self):
        angles = tuple(range(-180, 180))
        scan = sim.LidarScan(
            angles,
            tuple(min(80.0, -13 / math.sin(math.radians(deg))) if deg < 0 else 80.0
                  for deg in angles),
            80.0,
        )
        lidar = SimpleNamespace(last_scan=scan, scan=Mock())
        anchor = SimpleNamespace(position=pygame.Vector2(), heading_deg=0)
        with (patch.object(control, 'find_branch_free_gap', return_value=0.0),
              patch.object(control, 'lidar_range_at_local_angle', return_value=40.0),
              patch.object(control, 'extract_lateral_wall_ranges', return_value=(13, scan.max_range)),
              patch.object(control, 'integrate_anchor_local_command', return_value=pygame.Vector2(0.03, 0)) as integrate):
            control.RecoveryAnchorMotion().step(anchor, lidar, 0.0, 0.01)
        integrate.assert_called_once_with(anchor, pygame.Vector2(control.BACKTRACK_ANCHOR_FORWARD_SPEED, 0), 0.0, 0.01)
