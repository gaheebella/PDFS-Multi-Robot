"""Ensure the optional Recovery route uses its Filter/RMM BFS scheduler."""

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parent / 'modules'


class FilterRecruitmentWiringTests(unittest.TestCase):
    def test_root_rsm_starts_filter_scheduler_not_legacy_seed_scheduler(self):
        source = (ROOT / 'final_pdfs.py').read_text()
        self.assertIn("anchor_motion_mode = 'FILTER_RECOVERY_RECRUITMENT'", source)
        self.assertIn("elif anchor_motion_mode == 'FILTER_RECOVERY_RECRUITMENT':", source)
        self.assertIn('run_filter_based_recovery_recruitment_round(', source)
        self.assertIn('RecoveryMessageType.RECOVERY_RECRUITMENT', source)

    def test_scheduler_records_local_stability_and_holds_only_recruited_members(self):
        source = (ROOT / 'final_pdfs.py').read_text()
        self.assertIn('stabilization=LOCAL_BFS_ONLY branch_coverage=NOT_PROVEN', source)
        self.assertNotIn('recovery_filter_locked', source)
        self.assertIn("getattr(robot, 'conditional_recruitment_active', False)", source)
        self.assertIn("anchor_motion_mode == 'FILTER_RECOVERY_RECRUITMENT'", source)


if __name__ == '__main__':
    unittest.main()
