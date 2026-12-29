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
        end = self.source.index('elif (anchor_motion_mode == "SELECT_NEXT_BRANCH"', start)
        reform = self.source[start:end]
        self.assertIn('junction_message_received_ids', reform)
        self.assertIn('RECOVERY_COMPLETE_AND_RECLOSURE_COMPLETE', reform)
        self.assertLess(reform.index('form_initial_junction_shepherd_boundaries('),
                        reform.index('mark_branch_visited('))

    def test_sequential_path_releases_only_finished_recovery_before_formation(self):
        finalize = self.source.index('elif anchor_motion_mode == "FINALIZE_BRANCH_RETURN":')
        reform = self.source.index('elif anchor_motion_mode == "REFORM_VISITED_BRANCH_SHEPHERD":')
        self.assertLess(self.source.index('clear_finished_recovery(dmlst_runtime.context', finalize), reform)
        reform_tail = self.source[self.source.index('if resealed:', reform):]
        self.assertIn('recovery_jam_received.clear()', reform_tail)
        self.assertIn("anchor_motion_mode = \"SELECT_NEXT_BRANCH\"", reform_tail)

    def test_bfs_reclosure_retires_session_only_after_slot_and_formation_ready(self):
        start = self.source.index('            if (ENABLE_CENTRALIZED_BFS_RECOVERY and recovery_reclosure_authorized')
        finish = self.source.index('# Run the Recovery session once per substep', start)
        reclosure = self.source[start:finish]
        self.assertIn('bfs_runtime.exited_ids & recovery_completion_ledger.arrived_ids', reclosure)
        self.assertIn('if (row_ready', reclosure)
        self.assertLess(reclosure.index('required_cohort=set(ids)'),
                        reclosure.index("state['recovery_reclosed'] = True"))
        self.assertLess(reclosure.index("state['recovery_reclosed'] = True"),
                        reclosure.index('mark_branch_visited('))
        self.assertLess(reclosure.index('mark_branch_visited('),
                        reclosure.index('clear_finished_recovery('))
        self.assertIn("if not departed:\n                            anchor_motion_mode = 'SELECT_NEXT_BRANCH'",
                      reclosure)


if __name__ == '__main__':
    unittest.main()
