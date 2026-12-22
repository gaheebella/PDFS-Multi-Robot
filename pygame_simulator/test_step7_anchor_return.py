"""STEP 7-2 protocol and runtime separation contracts."""

from pathlib import Path
import unittest

from pygame_simulator.modules.communication import (
    RecoveryBroadcastMessage, RecoveryMessageType, RecoveryRecruitmentPhaseCode,
    RecoveryStatusCode, build_recovery_broadcast,
)


def packet(sender_id=7, message_type=RecoveryMessageType.RECOVERY_START_ACK,
           session=12, sequence=3):
    return dict(sender_id=sender_id, anchor_id=1, marker_id=7, branch_id='B1',
                exploration_session_id=2, recovery_session_id=session,
                filter_epoch=0, sequence=sequence, timestamp=10.0,
                message_type=message_type, filter_hop=None, recruitment_hop=None,
                recovery_hop=None, rmm_received=False,
                recruitment_phase=RecoveryRecruitmentPhaseCode.INACTIVE,
                target_member=False, boundary_active=False,
                recovery_status=RecoveryStatusCode.UNKNOWN,
                junction_arrival_radius=0.0)


class Step7AnchorReturnTests(unittest.TestCase):
    def test_only_target_marker_can_ack_rsm(self):
        self.assertEqual(build_recovery_broadcast(**packet()).sender_id, 7)
        with self.assertRaisesRegex(ValueError, 'target Marker'):
            build_recovery_broadcast(**packet(sender_id=6))

    def test_runtime_has_explicit_ack_failure_and_independent_return(self):
        source = Path(__file__).with_name('modules').joinpath('final_pdfs.py').read_text()
        self.assertIn("message_type=RecoveryMessageType.RECOVERY_START_ACK", source)
        self.assertIn("anchor_motion_mode = 'RECOVERY_START_FAILED'", source)
        self.assertIn("recovery_anchor_return_phase = 'RETURN_TO_ENTRANCE'", source)
        self.assertIn("dmlst_recovery_runtime_active", source)
        self.assertIn("message_type=RecoveryMessageType.JAM", source)
        self.assertIn('RECOVERY_JUNCTION_ARRIVAL_RADIUS_FACTOR', source)


if __name__ == '__main__':
    unittest.main()
