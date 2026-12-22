"""Ensure Filter Formation is deferred to Marker-local Recovery runtime."""

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parent / 'modules'


class RecoveryFilterWiringTests(unittest.TestCase):
    def test_branch_open_defers_filter_until_marker_local_formation(self):
        source = (ROOT / 'final_pdfs.py').read_text()
        self.assertIn('open_selected_branch(', source)
        self.assertIn("anchor_motion_mode == 'RECOVERY_FILTER_FORMATION'", source)
        self.assertIn('RecoveryFormationPhase.FORMATION_START', source)
        self.assertIn('RecoveryFormationPhase.HOLD_COMMAND', source)
        self.assertNotIn('start_recovery_filter_formation(marker, recovery_filter_context)', source)
        self.assertIn('relay_recovery_broadcast_round(', source)
        self.assertIn('update_recovery_filter_round(', source)

    def test_filter_is_feature_flagged_and_hop_bound_is_configured(self):
        config = (ROOT / 'config.py').read_text()
        self.assertIn('ENABLE_RECOVERY_FILTER = True', config)
        self.assertIn('RECOVERY_FILTER_MAX_HOPS =', config)


if __name__ == '__main__':
    unittest.main()
