"""Static wiring checks that do not require pygame's runtime dependency."""

from pathlib import Path
import unittest

from pygame_simulator.modules.robot_fsm import BacktrackingPhase


class RecruitmentMainWiringTests(unittest.TestCase):
    def test_recruitment_phase_exists(self):
        self.assertEqual(BacktrackingPhase.DMLST_RECRUITMENT.value, 'DMLST_RECRUITMENT')

    def test_initial_hold_path_does_not_call_central_discovery(self):
        source = Path(__file__).with_name('modules').joinpath('final_pdfs.py').read_text()
        start = source.index("elif anchor_motion_mode == 'DMLST_INITIAL_HOLD':")
        end = source.index("elif anchor_motion_mode == 'DMLST_RECRUITMENT':", start)
        hold_path = source[start:end]
        self.assertNotIn('discover_dmlst_recovery_cohort(', hold_path)
        self.assertIn('decentralized_recruitment=True', hold_path)
        self.assertIn("anchor_motion_mode = 'DMLST_RECRUITMENT'", hold_path)

    def test_recruitment_round_uses_local_scheduler_and_unverified_scope(self):
        source = Path(__file__).with_name('modules').joinpath('final_pdfs.py').read_text()
        start = source.index("elif anchor_motion_mode == 'DMLST_RECRUITMENT':")
        end = source.index("elif anchor_motion_mode in ('DMLST_INITIALIZATION'", start)
        recruitment_path = source[start:end]
        self.assertIn('run_local_dmlst_recruitment_round(', recruitment_path)
        self.assertIn('scope=UNVERIFIED_SCOPE', recruitment_path)


if __name__ == '__main__':
    unittest.main()
