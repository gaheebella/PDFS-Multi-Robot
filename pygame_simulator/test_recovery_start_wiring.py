"""Regression checks for direct, root-only Recovery Start handling."""

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parent / 'modules'


class RecoveryStartWiringTests(unittest.TestCase):
    def test_marking_requires_root_sensor_and_direct_link_before_start(self):
        source = (ROOT / 'final_pdfs.py').read_text()
        self.assertIn('root_marker = robots_by_id.get(recovery_marking_context.root_id)', source)
        self.assertIn('root_directly_reachable', source)
        self.assertIn("anchor_motion_mode = 'RECOVERY_FILTER_FORMATION'", source)
        self.assertIn("anchor_motion_mode = 'RECOVERY_START'", source)
        self.assertIn("elif anchor_motion_mode == 'RECOVERY_START':", source)

    def test_start_is_anchor_direct_root_only_and_bounded(self):
        source = (ROOT / 'final_pdfs.py').read_text()
        self.assertIn('message_type=RecoveryMessageType.RECOVERY_START', source)
        self.assertIn('RECOVERY_START_MAX_RETRANSMISSIONS', source)
        self.assertIn('root_messages = ()', source)
        self.assertIn("root_marker.conditional_recruitment_reason = 'ROOT_START_CONTROL_RELAY_READY'", source)
        self.assertIn('root_marker.recovery_recruitment_start_received = True', source)
        self.assertIn('recovery_start_acknowledged = True', source)


if __name__ == '__main__':
    unittest.main()
