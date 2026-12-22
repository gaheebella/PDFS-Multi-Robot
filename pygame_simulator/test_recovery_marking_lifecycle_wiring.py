"""Dead-end Recovery Marking lifecycle contracts, without starting pygame."""

from pathlib import Path
import unittest


SOURCE = (Path(__file__).resolve().parent / 'modules' / 'final_pdfs.py').read_text()


class RecoveryMarkingLifecycleWiringTests(unittest.TestCase):
    def test_dead_end_runs_initial_recruitment_and_hold_before_first_rmm(self):
        dead_end = SOURCE.index('backtrack_trigger_reason = "DEAD_END"')
        recruitment = SOURCE.index("anchor_motion_mode = 'RECOVERY_INITIAL_RECRUITMENT'", dead_end)
        hold = SOURCE.index("anchor_motion_mode = 'RECOVERY_INITIAL_HOLD'", recruitment)
        marking = SOURCE.index("anchor_motion_mode = 'RECOVERY_MARKING_START'", hold)
        self.assertLess(dead_end, recruitment)
        self.assertLess(recruitment, hold)
        self.assertLess(hold, marking)
        self.assertIn('[RecoveryInitialRecruitmentStart]', SOURCE)
        self.assertIn('[RecoveryInitialHoldReady]', SOURCE)
        self.assertIn('seed_direct_receivers=True', SOURCE)

    def test_rmm_records_direct_receipt_and_stops_at_root_marker(self):
        self.assertIn("robot.recovery_marking_reason = 'DIRECT_RMM_RECEIVED'", SOURCE)
        self.assertIn('recovery_marking_rmm_terminated = True', SOURCE)
        self.assertIn('and not recovery_marking_rmm_terminated', SOURCE)
        self.assertIn("anchor_motion_mode = 'RECOVERY_FILTER_FORMATION'", SOURCE)

    def test_filter_context_is_bound_to_recovery_context_before_marking(self):
        self.assertIn('bind_recovery_filter_recovery_session(', SOURCE)
        self.assertIn('recovery_session_id=recovery_marking_context.session_id', SOURCE)
        self.assertIn("anchor_motion_mode == 'RECOVERY_FILTER_FORMATION'", SOURCE)

    def test_marker_and_dead_end_marking_are_both_gated_by_initial_hold(self):
        marker = SOURCE.index('backtrack_trigger_reason = "MARKER"')
        marker_recruitment = SOURCE.index(
            "anchor_motion_mode = 'RECOVERY_INITIAL_RECRUITMENT'", marker)
        dead_end = SOURCE.index('backtrack_trigger_reason = "DEAD_END"')
        dead_end_recruitment = SOURCE.index(
            "anchor_motion_mode = 'RECOVERY_INITIAL_RECRUITMENT'", dead_end)
        marking_start = SOURCE.index("elif anchor_motion_mode == 'RECOVERY_MARKING_START':")
        self.assertLess(marker, marker_recruitment)
        self.assertLess(dead_end, dead_end_recruitment)
        self.assertIn('RecoveryMarkingBlocked', SOURCE[marking_start:marking_start + 1500])
        self.assertIn('recovery_initial_hold_ready_session_id', SOURCE)


if __name__ == '__main__':
    unittest.main()
