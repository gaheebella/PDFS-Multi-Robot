"""STEP 9 wiring contracts: Recovery completion cannot bypass reclosure."""

from pathlib import Path
import unittest


class Step9ReclosureWiringTests(unittest.TestCase):
    def setUp(self):
        self.source = Path(__file__).with_name('modules').joinpath('final_pdfs.py').read_text()

    def test_reclosure_requires_verified_ledger_and_safe_tree_exit(self):
        self.assertIn('recovery_completion_ledger.completion_verified(', self.source)
        self.assertIn('and safe_tree_exit', self.source)
        self.assertIn("anchor_motion_mode = 'FINALIZE_BRANCH_RETURN'", self.source)

    def test_reform_passes_required_junction_receiver_state(self):
        start = self.source.index('elif anchor_motion_mode == "REFORM_VISITED_BRANCH_SHEPHERD":')
        end = self.source.index('elif anchor_motion_mode == "SELECT_NEXT_BRANCH":', start)
        reform = self.source[start:end]
        self.assertIn('junction_message_received_ids', reform)
        self.assertIn('RECOVERY_COMPLETE_AND_RECLOSURE_COMPLETE', reform)
        self.assertLess(reform.index('form_initial_junction_shepherd_boundaries('),
                        reform.index('mark_branch_visited('))

    def test_session_motion_releases_before_reclosure_and_caches_clear_after(self):
        finalize = self.source.index('elif anchor_motion_mode == "FINALIZE_BRANCH_RETURN":')
        reform = self.source.index('elif anchor_motion_mode == "REFORM_VISITED_BRANCH_SHEPHERD":')
        self.assertLess(self.source.index('robot.reset_dmlst_recovery()', finalize), reform)
        reform_tail = self.source[self.source.index('if resealed:', reform):]
        self.assertIn('recovery_jam_received.clear()', reform_tail)
        self.assertIn("anchor_motion_mode = \"SELECT_NEXT_BRANCH\"", reform_tail)


if __name__ == '__main__':
    unittest.main()
