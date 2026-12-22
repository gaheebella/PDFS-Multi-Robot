"""Static Step-11 checks; pygame is intentionally not required."""

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parent / 'modules'


class Step11WiringTests(unittest.TestCase):
    def test_renderer_keeps_confirmed_parent_guard_without_diagnostic_rings(self):
        source = (ROOT / 'rendering.py').read_text()
        self.assertIn('dmlst_parent_confirmation', source)
        self.assertNotIn('_draw_dmlst_recruitment_annotations', source)
        self.assertIn('ROBOT_OUTLINE_COLOR = (0, 0, 0)', source)
        self.assertIn('get_robot_body_color', source)

    def test_requested_active_path_debug_tags_are_wired(self):
        final = (ROOT / 'final_pdfs.py').read_text()
        dfs = (ROOT / 'dfs_logic.py').read_text()
        for token in ('[SeedMotionEvidence]', '[DMLSTRecruitmentStart]', '[DMLSTRecruitmentRound]',
                      '[DMLSTLocalJoin]', '[DMLSTLocalReject]', '[DMLSTScopeUnverified]',
                      '[DMLSTTreeReady]', '[DMLSTDynamicRound]', '[DMLSTParentHandover]',
                      '[DMLSTTreeStateTransition]', '[DMLSTNavigation]',
                      '[DMLSTConnectivityFailure]', '[DMLSTRecoveryComplete]'):
            self.assertIn(token, final)
        self.assertIn('[FormerInitialShepherd]', dfs)

    def test_anchor_return_is_not_falsely_logged_as_implemented(self):
        final = (ROOT / 'final_pdfs.py').read_text()
        self.assertNotIn("print('[AnchorReturnComplete]", final)


if __name__ == '__main__':
    unittest.main()
