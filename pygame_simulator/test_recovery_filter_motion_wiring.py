"""Regression checks for Target/Boundary-Hold Recovery motion gates."""

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parent / 'modules'


class RecoveryFilterMotionWiringTests(unittest.TestCase):
    def test_dynamic_gate_preserves_tree_checks_and_uses_target_rmm_boundary_hold(self):
        source = (ROOT / 'dmlst_dynamic.py').read_text()
        self.assertNotIn("'RECOVERY_FILTER_LOCKED'", source)
        self.assertIn("'NOT_RECOVERY_TARGET'", source)
        self.assertIn("'RMM_SESSION_NOT_RECEIVED'", source)
        self.assertIn("'RECOVERY_BOUNDARY_HOLD'", source)
        self.assertIn("getattr(robot, 'recovery_boundary_hold', False)", source)
        self.assertIn('robot.tree_state == TreeState.LEAF', source)
        self.assertIn('not unresolved', source)
        self.assertIn('not blocked and path_valid', source)

    def test_dmlst_physical_integration_checks_target_and_boundary_hold_before_command(self):
        source = (ROOT / 'final_pdfs.py').read_text()
        self.assertNotIn('recovery_filter_locked', source)
        self.assertIn("getattr(robot, 'recovery_target_member', False)", source)
        self.assertIn("not getattr(robot, 'recovery_boundary_hold', False)", source)
        self.assertIn('integrate_dmlst_local_command(', source)
        self.assertIn("robot.dmlst_command_velocity_local.update(0.0, 0.0)", source)


if __name__ == '__main__':
    unittest.main()
