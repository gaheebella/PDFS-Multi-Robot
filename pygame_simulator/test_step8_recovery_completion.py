"""STEP 8: local JAM arrival and monotonic completion aggregation."""

from types import SimpleNamespace
import unittest

from pygame_simulator.modules.communication import (
    RecoveryMessageType, build_recovery_broadcast,
)
from pygame_simulator.modules.dmlst_completion import (
    RecoveryCompletionLedger, evaluate_local_junction_arrival,
    evaluate_local_marker_completion,
)
from pygame_simulator.modules.robot_fsm import RecoveryNavigationPhase


def robot(target=True):
    return SimpleNamespace(
        recovery_target_member=target, recovery_target_session_id=9,
        dmlst_junction_return_complete=False, recovery_junction_return_complete=False,
        dmlst_recovery_complete=False, dmlst_completion_reason='NOT_COMPLETE',
        recovery_navigation_phase=RecoveryNavigationPhase.MID_ANGLE,
        recovery_hop_valid=True, dmlst_children_count=0,
        dmlst_confirmed_child_ids=set(), dmlst_pending_child_ids=set(),
        dmlst_child_dependency_records={}, dmlst_outgoing_transaction=None,
        dmlst_pending_parent_id=None, dmlst_handover_motion_blocked=False,
        dmlst_parent_valid=True,
    )


def jam(session=9, radius=2.0):
    return build_recovery_broadcast(
        sender_id=1, anchor_id=1, marker_id=7, branch_id='B',
        exploration_session_id=4, recovery_session_id=session, filter_epoch=2,
        sequence=1, timestamp=10.0, message_type=RecoveryMessageType.JAM,
        filter_hop=None, recruitment_hop=None, recovery_hop=None,
        rmm_received=False, junction_arrival_radius=radius)


def arrive(candidate, messages, distance):
    return evaluate_local_junction_arrival(
        candidate, messages, current_time=10.1, timeout=1.0, anchor_id=1,
        marker_id=7, branch_id='B', filter_epoch=2, exploration_session_id=4,
        recovery_session_id=9, anchor_relative_distance=distance)


class Step8RecoveryCompletionTests(unittest.TestCase):
    def test_marker_goal_is_not_junction_arrival_and_inf_is_normal_when_unseen(self):
        candidate = robot()
        result = evaluate_local_marker_completion(
            candidate, direct_root_marker_visible=False,
            direct_root_marker_distance=float('inf'), goal_radius=2.0,
            root_path_valid=True, mark_recovery_complete=False)
        self.assertFalse(result.complete)
        self.assertFalse(arrive(candidate, (), float('inf')).arrived)

    def test_jam_outside_radius_does_not_arrive(self):
        candidate = robot()
        self.assertEqual(arrive(candidate, (jam(),), 2.1).reason,
                         'OUTSIDE_JAM_ARRIVAL_RADIUS')
        self.assertFalse(candidate.dmlst_junction_return_complete)

    def test_matching_jam_and_local_anchor_range_arrive(self):
        candidate = robot()
        self.assertTrue(arrive(candidate, (jam(),), 2.0).arrived)
        self.assertTrue(candidate.dmlst_junction_return_complete)

    def test_wrong_session_and_non_target_do_not_count(self):
        self.assertFalse(arrive(robot(), (jam(session=8),), 1.0).arrived)
        self.assertEqual(arrive(robot(target=False), (jam(),), 1.0).reason,
                         'NOT_FROZEN_RECOVERY_TARGET')

    def test_ledger_deduplicates_and_preserves_handover_reports(self):
        ledger = RecoveryCompletionLedger(9, {2, 3})
        self.assertTrue(ledger.record(2, session_id=9, junction_arrived=True))
        self.assertFalse(ledger.record(2, session_id=9, junction_arrived=True))
        handover_copy = RecoveryCompletionLedger(9, {2, 3}, {2, 3})
        self.assertTrue(ledger.merge_after_handover(handover_copy))
        self.assertTrue(ledger.complete)
        self.assertFalse(ledger.completion_verified(participant_scope_verified=False))
        self.assertTrue(ledger.completion_verified(participant_scope_verified=True))


if __name__ == '__main__':
    unittest.main()
