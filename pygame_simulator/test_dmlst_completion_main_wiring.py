"""Static safety checks for Step-10 completion wiring."""

from pathlib import Path
import unittest


class CompletionMainWiringTests(unittest.TestCase):
    def test_recovery_uses_local_marker_completion_without_branch_success(self):
        source = Path(__file__).with_name('modules').joinpath('final_pdfs.py').read_text()
        start = source.index("elif anchor_motion_mode == 'DMLST_RECOVERY':")
        end = source.index("elif anchor_motion_mode in ('DMLST_RECOVERY_TIMEOUT'", start)
        recovery = source[start:end]
        self.assertIn('evaluate_local_marker_completion(', recovery)
        self.assertIn('marker_completion_progress(', recovery)
        self.assertNotIn('mark_branch_visited(', recovery)
        self.assertNotIn("anchor_motion_mode = 'SELECT_NEXT_BRANCH'", recovery)

    def test_failure_outcomes_remain_stopped(self):
        source = Path(__file__).with_name('modules').joinpath('final_pdfs.py').read_text()
        self.assertIn('result=COMMUNICATION_FAILURE', source)
        self.assertIn('result=MOTION_STALLED', source)
        self.assertIn('result=TIMEOUT', source)


if __name__ == '__main__':
    unittest.main()
