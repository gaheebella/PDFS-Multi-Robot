"""Regression checks for the optional Anchor Recovery Marking route."""

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parent / 'modules'


class RecoveryMarkingWiringTests(unittest.TestCase):
    def test_filter_trigger_uses_decentralized_context_and_marking_mode(self):
        source = (ROOT / 'final_pdfs.py').read_text()
        self.assertIn('decentralized_recruitment=True', source)
        self.assertIn("anchor_motion_mode = 'RECOVERY_MARKING'", source)
        self.assertIn('elif anchor_motion_mode == "RECOVERY_MARKING":', source)
        self.assertIn('message_type=RecoveryMessageType.RECOVERY_MARKING', source)
        self.assertIn("robot.recovery_marking_reason = 'DIRECT_RMM_RECEIVED'", source)

    def test_marking_uses_direct_one_hop_and_lidar_navigation(self):
        source = (ROOT / 'final_pdfs.py').read_text()
        self.assertIn('move_anchor_through_free_gap(', source)
        self.assertIn('relay_recovery_broadcast_round(', source)
        self.assertIn('RECOVERY_MARKING_BROADCAST_INTERVAL', source)
        self.assertIn('if ENABLE_RECOVERY_FILTER:', source)
        self.assertIn('BacktrackingPhase.INITIAL_RECRUITMENT', source)


if __name__ == '__main__':
    unittest.main()
