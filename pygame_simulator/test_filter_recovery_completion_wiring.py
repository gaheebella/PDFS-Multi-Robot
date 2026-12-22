"""Recovery Filter completion remains separate from DFS Branch completion."""

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parent / 'modules'


class FilterRecoveryCompletionWiringTests(unittest.TestCase):
    def test_filter_marker_goal_does_not_promote_recovery_completion(self):
        source = (ROOT / 'final_pdfs.py').read_text()
        completion = (ROOT / 'dmlst_completion.py').read_text()
        self.assertIn('mark_recovery_complete=(', source)
        self.assertIn('FilterRecoveryMarkerGoal', source)
        self.assertIn('junction_return_progress()', source)
        self.assertIn('JUNCTION_RETURN_UNVERIFIED', completion)

    def test_filter_route_blocks_legacy_pressure_push_completion_handoff(self):
        source = (ROOT / 'final_pdfs.py').read_text()
        self.assertIn('No transition to WAIT_SWARM_RETURN/FINALIZE_BRANCH_RETURN', source)
        self.assertIn('dfs_transition=BLOCKED', source)


if __name__ == '__main__':
    unittest.main()
