"""Regression checks for optional local Boundary navigation selection."""

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parent / 'modules'


class RecoveryBoundaryNavigationWiringTests(unittest.TestCase):
    def test_factory_keeps_mid_angle_and_uses_local_rmm_gap_command(self):
        source = (ROOT / 'final_pdfs.py').read_text()
        self.assertIn('ENABLE_RECOVERY_BOUNDARY_NAVIGATION', source)
        self.assertIn('run_recovery_state_and_boundary_round(', source)
        self.assertIn('compute_recovery_gap_navigation(', source)
        self.assertIn('DirectRecoveryBoundaryNeighbor(', source)
        self.assertNotIn("getattr(other, 'recovery_boundary_active', False)", source)
        # STEP 3 wraps both nominal navigation sources in the same local
        # avoidance layer; Mid-angle must remain the nominal fallback.
        self.assertIn("), 'MID_ANGLE')", source)
        self.assertIn('apply_local_avoidance(', source)

    def test_boundary_selection_keeps_leaf_child_and_handover_guards(self):
        source = (ROOT / 'final_pdfs.py').read_text()
        self.assertIn('robot.tree_state == TreeState.LEAF', source)
        self.assertIn("not getattr(robot, 'dmlst_confirmed_child_ids', set())", source)
        self.assertIn("not getattr(robot, 'dmlst_pending_child_ids', set())", source)
        self.assertIn("not getattr(robot, 'dmlst_handover_motion_blocked', False)", source)


if __name__ == '__main__':
    unittest.main()
