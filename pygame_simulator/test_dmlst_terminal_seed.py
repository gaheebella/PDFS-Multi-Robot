"""Direct-only Terminal Seed checks; no pygame simulator is required."""

from types import SimpleNamespace
import unittest

from pygame_simulator.modules.communication import (
    DMLSTRecruitmentEvidence, DMLSTRecruitmentSeedFlags,
    DMLSTRecruitmentState, build_dmlst_recruitment_broadcast,
)
from pygame_simulator.modules.dmlst_recruitment import (
    evaluate_terminal_seed_local, terminal_seed_matches_context,
    LocalRecruitmentContext,
)


def robot():
    return SimpleNamespace(robot_id=5, role='SHEPHERD', role_frozen=False)


class TerminalSeedTests(unittest.TestCase):
    def activate(self, item, **changes):
        values = dict(
            branch_id='B2', exploration_session_id=7, recovery_session_id=11,
            initial_backtracking_candidate=True, stationary_verified=True,
            anchor_directly_observed=True, anchor_direct_communication=True,
            anchor_line_of_sight=True, anchor_relative_x=2.0,
            anchor_relative_y=0.0, anchor_relative_heading_deg=0.0,
        )
        values.update(changes)
        return evaluate_terminal_seed_local(item, **values)

    def test_only_direct_stationary_rear_candidate_activates(self):
        item = robot()
        result = self.activate(item)
        self.assertTrue(result.valid)
        self.assertEqual((item.dmlst_terminal_seed_branch_id,
                          item.dmlst_terminal_seed_exploration_session_id,
                          item.dmlst_terminal_seed_recovery_session_id,
                          item.dmlst_terminal_hop), ('B2', 7, 11, 0))
        self.assertTrue(item.dmlst_terminal_seed_valid)

    def test_direct_front_or_missing_observation_is_rejected(self):
        front = self.activate(robot(), anchor_relative_x=-2.0)
        hidden = self.activate(robot(), anchor_directly_observed=False)
        self.assertEqual(front.reason, 'NOT_BEHIND_ANCHOR_PROGRESS')
        self.assertEqual(hidden.reason, 'ANCHOR_NOT_DIRECTLY_OBSERVED')

    def test_multi_hop_candidate_without_direct_anchor_is_rejected(self):
        result = self.activate(robot(), anchor_direct_communication=False)
        self.assertFalse(result.valid)
        self.assertEqual(result.reason, 'ANCHOR_NOT_DIRECT_COMMUNICATION')

    def test_terminal_seed_context_and_fixed_wire_fields(self):
        item = robot()
        self.assertTrue(self.activate(item).valid)
        context = LocalRecruitmentContext(
            root_id=3, branch_id='B2', exploration_session_id=7,
            recovery_session_id=11, current_time=4.0, message_timeout=.5,
            direct_root_marker_link=False, self_is_anchor=False,
            self_is_root_marker=False, self_is_other_marker=False,
            self_is_frozen_guard=False, is_initial_backtracking_shepherd=True,
            stationary_verified=True, terminal_seed_constraints_verified=True,
        )
        self.assertTrue(terminal_seed_matches_context(item, context))
        message = build_dmlst_recruitment_broadcast(
            sender_id=5, root_id=3, branch_id='B2', exploration_session_id=7,
            recovery_session_id=11, sequence=1, timestamp=4.0,
            seed_flags=DMLSTRecruitmentSeedFlags.INITIAL_BACKTRACKING_SHEPHERD,
            marker_hop=None, terminal_hop=0,
            exploration_evidence=DMLSTRecruitmentEvidence.DIRECT_ANCHOR_OBSERVATION,
            motion_direction_local=(0.0, 0.0), motion_valid=False,
            motion_confidence=0.0, motion_age=0.0,
            recruitment_state=DMLSTRecruitmentState.SEED_ADVERTISEMENT,
            evidence_is_direct=True)
        self.assertTrue(message.evidence_is_direct)
        self.assertEqual(message.terminal_hop, 0)


if __name__ == '__main__':
    unittest.main()
