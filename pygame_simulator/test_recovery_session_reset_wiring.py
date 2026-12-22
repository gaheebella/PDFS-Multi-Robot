"""Session-reset contract checks for Recovery Filter state and DMLST Tree reset."""

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parent / 'modules'


class RecoverySessionResetWiringTests(unittest.TestCase):
    def test_new_fsm_enums_and_robot_local_final_design_states_exist(self):
        fsm = (ROOT / 'robot_fsm.py').read_text()
        environment = (ROOT / 'single_junction_sph_dfs_environment.py').read_text()
        self.assertIn('class RecruitmentPhase', fsm)
        self.assertIn('class RecoveryNavigationPhase', fsm)
        for token in ('recovery_recruitment_seed', 'recovery_filter_and_receiver',
                      'recovery_recruitment_phase', 'recovery_target_member',
                      'recovery_boundary_hold', 'recovery_navigation_phase'):
            self.assertIn(token, environment)

    def test_tree_reset_preserves_same_session_and_full_session_reset_is_separate(self):
        environment = (ROOT / 'single_junction_sph_dfs_environment.py').read_text()
        self.assertIn('def reset_recovery_session(self, *, preserve_session_id=None):', environment)
        self.assertIn('self.reset_recovery_session(', environment)
        self.assertIn('preserve_session_id=preserve_recovery_session_id', environment)
        self.assertIn('preserve_marking = self.recovery_marking_session_id == preserve_session_id', environment)
        self.assertIn('preserve_filter = self.recovery_filter_session_id == preserve_session_id', environment)
        self.assertIn('self.recovery_target_session_id == preserve_session_id', environment)

    def test_initial_filter_hop_is_one(self):
        config = (ROOT / 'config.py').read_text()
        self.assertIn('RECOVERY_FILTER_MAX_HOPS = 1', config)


if __name__ == '__main__':
    unittest.main()
