"""Local Marker-goal completion tests; no world/map/pygame dependency."""

from types import SimpleNamespace
import unittest

from pygame_simulator.modules.dmlst_completion import (
    evaluate_local_marker_completion,
    marker_completion_progress,
)


def robot(**changes):
    values = dict(
        dmlst_recovery_complete=False, recovery_hop_valid=True,
        dmlst_children_count=0, dmlst_confirmed_child_ids=set(),
        dmlst_pending_child_ids=set(), dmlst_child_dependency_records={},
        dmlst_outgoing_transaction=None, dmlst_pending_parent_id=None,
        dmlst_handover_motion_blocked=False, dmlst_parent_valid=True,
    )
    values.update(changes)
    return SimpleNamespace(**values)


class RecoveryCompletionTests(unittest.TestCase):
    def test_direct_marker_goal_leaf_completes_and_retains_relay(self):
        candidate = robot()
        result = evaluate_local_marker_completion(
            candidate, direct_root_marker_visible=True, direct_root_marker_distance=2.0,
            goal_radius=2.2, root_path_valid=True)
        self.assertTrue(result.complete)
        self.assertTrue(result.relay_required)
        self.assertTrue(candidate.dmlst_recovery_complete)

    def test_hop_one_without_direct_marker_does_not_complete(self):
        candidate = robot()
        result = evaluate_local_marker_completion(
            candidate, direct_root_marker_visible=False, direct_root_marker_distance=0.0,
            goal_radius=2.2, root_path_valid=True)
        self.assertFalse(result.complete)
        self.assertEqual(result.reason, 'MARKER_NOT_DIRECTLY_OBSERVED')

    def test_child_or_handover_blocks_tree_release_completion(self):
        for changes in ({'dmlst_children_count': 1},
                        {'dmlst_confirmed_child_ids': {7}},
                        {'dmlst_outgoing_transaction': object()}):
            result = evaluate_local_marker_completion(
                robot(**changes), direct_root_marker_visible=True,
                direct_root_marker_distance=2.0, goal_radius=2.2, root_path_valid=True)
            self.assertFalse(result.complete)

    def test_marker_never_claims_unverified_scope_complete(self):
        messages = (SimpleNamespace(recovery_complete=True),)
        self.assertEqual(marker_completion_progress(
            participant_scope_verified=False, direct_messages=messages)['state'], 'UNVERIFIED_SCOPE')
        self.assertEqual(marker_completion_progress(
            participant_scope_verified=True, direct_messages=messages)['state'],
            'DIRECT_REPORTS_COMPLETE_NOT_BRANCH_PROOF')


if __name__ == '__main__':
    unittest.main()
