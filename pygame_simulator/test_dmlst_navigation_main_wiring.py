"""Static Step-9 integration checks; pygame runtime is intentionally not required."""

from pathlib import Path
import unittest


class DMLSTNavigationMainWiringTests(unittest.TestCase):
    def setUp(self):
        self.source = Path(__file__).with_name('modules').joinpath('final_pdfs.py').read_text()
        self.swarm = Path(__file__).with_name('modules').joinpath('swarm_control.py').read_text()

    def test_recovery_runs_dynamic_cycle_and_mid_angle_factory(self):
        start = self.source.index("elif anchor_motion_mode == 'DMLST_RECOVERY':")
        end = self.source.index('elif anchor_motion_mode == "BACKTRACK_WAIT_SHEPHERD":', start)
        recovery = self.source[start:end]
        self.assertIn('run_dynamic_dmlst_round(', recovery)
        self.assertIn('build_dmlst_mid_angle_command_factory(', recovery)
        self.assertIn('line_of_sight=_marker_sensor_line_of_sight', recovery)

    def test_recovery_physics_bypasses_sph_and_following(self):
        start = self.source.index("and anchor_motion_mode == 'DMLST_RECOVERY'")
        end = self.source.index('# 초기화·실패·Recovery 대기', start)
        physics = self.source[start:end]
        self.assertIn('integrate_dmlst_local_command(', physics)
        self.assertIn("robot.following_type = 'STOP'", physics)
        self.assertIn('continue', physics)

    def test_dmlst_integrator_checks_walls_and_robot_disks(self):
        self.assertIn('def integrate_dmlst_local_command(', self.swarm)
        self.assertIn('physical_is_walkable(target, robot.radius)', self.swarm)
        self.assertIn("reasons.add('ROBOT')", self.swarm)


if __name__ == '__main__':
    unittest.main()
