"""Seed-based, phase-bounded Recovery Filter recruitment tests."""

from types import SimpleNamespace
import unittest

from pygame_simulator.modules.communication import (
    RecoveryMessageType, RecoveryRecruitmentPhaseCode, build_recovery_broadcast,
)
from pygame_simulator.modules.dmlst_recruitment import (
    compute_conditional_recruitment_hop, evaluate_filter_based_recruitment,
    finalize_recovery_target_membership, initialize_filter_recovery_member,
    is_recovery_eligible, receive_recruitment_start_control,
)
from pygame_simulator.modules.robot_fsm import RecruitmentPhase


def context():
    return SimpleNamespace(root_id=9, anchor_id=0, branch_id='B0',
                           exploration_session_id=3, session_id=4)


def robot(robot_id, **changes):
    values = dict(robot_id=robot_id, role='NORMAL', role_frozen=False,
                  recovery_filter_active=False, recovery_filter_hop_valid=False,
                  recovery_filter_branch_id=None, recovery_filter_root_marker_id=None,
                  recovery_filter_session_id=None,
                  recovery_marked=False, recovery_marking_session_id=None,
                  recovery_recruitment_seed=False,
                  recovery_recruitment_phase=RecruitmentPhase.INACTIVE,
                  recovery_recruitment_session_id=None,
                  recovery_recruitment_start_received=False,
                  recovery_recruitment_start_session_id=None,
                  recovery_recruitment_start_sequence=None,
                  recovery_target_member=False, recovery_target_session_id=None,
                  conditional_recruitment_active=False,
                  conditional_recruitment_session_id=None,
                  recovery_recruitment_hop=float('inf'),
                  recovery_recruitment_hop_valid=False, dmlst_active=False,
                  dmlst_session_id=None, dmlst_branch_id=None, dmlst_root_id=None)
    values.update(changes)
    return SimpleNamespace(**values)


def recruitment_packet(sender, hop, phase, sequence=1):
    return build_recovery_broadcast(
        sender_id=sender, anchor_id=0, marker_id=9, branch_id='B0',
        exploration_session_id=3, recovery_session_id=4, filter_epoch=5,
        sequence=sequence, timestamp=10.0,
        message_type=RecoveryMessageType.RECOVERY_RECRUITMENT,
        filter_hop=None, recruitment_hop=hop, recovery_hop=None,
        rmm_received=False,
        recruitment_phase=RecoveryRecruitmentPhaseCode[phase.name],
    )


def start_packet(sender=9, sequence=1):
    return build_recovery_broadcast(
        sender_id=sender, anchor_id=0, marker_id=9, branch_id='B0',
        exploration_session_id=3, recovery_session_id=4, filter_epoch=5,
        sequence=sequence, timestamp=10.0,
        message_type=RecoveryMessageType.RECRUITMENT_START_CONTROL,
        filter_hop=None, recruitment_hop=None, recovery_hop=None,
        rmm_received=False, origin_sender_id=0,
    )


class FilterRecoveryRecruitmentTests(unittest.TestCase):
    def test_dead_end_seed_starts_only_after_relayed_start_control(self):
        seed = robot(1, recovery_marked=True, recovery_marking_session_id=4,
                     recovery_recruitment_seed=True, recovery_recruitment_session_id=4)
        self.assertTrue(receive_recruitment_start_control(
            seed, context(), (start_packet(sender=2),), current_time=10.1, timeout=1.0,
            filter_epoch=5))
        result = evaluate_filter_based_recruitment(
            seed, context(), (), current_time=10.1, timeout=1.0, filter_epoch=5)
        self.assertTrue(result.member)
        self.assertEqual((result.recruitment_hop, result.phase),
                         (0, RecruitmentPhase.SEED))

    def test_branch_side_rmm_receiver_then_filter_receiver_are_included(self):
        before = robot(2, recovery_marked=True, recovery_marking_session_id=4)
        result = evaluate_filter_based_recruitment(
            before, context(), (recruitment_packet(1, 0, RecruitmentPhase.SEED),),
            current_time=10.1, timeout=1.0, filter_epoch=5)
        self.assertEqual(result.phase, RecruitmentPhase.BEFORE_FILTER)

        fr = robot(3, recovery_marked=True, recovery_marking_session_id=4,
                   recovery_filter_active=True, recovery_filter_hop_valid=True,
                   recovery_filter_branch_id='B0', recovery_filter_root_marker_id=9,
                   recovery_filter_session_id=4)
        result = evaluate_filter_based_recruitment(
            fr, context(), (recruitment_packet(2, 1, RecruitmentPhase.BEFORE_FILTER),),
            current_time=10.1, timeout=1.0, filter_epoch=5)
        self.assertEqual(result.phase, RecruitmentPhase.INSIDE_FILTER)

    def test_filter_only_and_post_filter_rmm_receiver_are_excluded(self):
        filter_only = robot(2, recovery_filter_active=True, recovery_filter_hop_valid=True,
                            recovery_filter_branch_id='B0', recovery_filter_root_marker_id=9,
                            recovery_filter_session_id=4)
        self.assertFalse(is_recovery_eligible(filter_only, context()))

        outside_after_filter = robot(3, recovery_marked=True, recovery_marking_session_id=4)
        result = evaluate_filter_based_recruitment(
            outside_after_filter, context(),
            (recruitment_packet(2, 1, RecruitmentPhase.INSIDE_FILTER),),
            current_time=10.1, timeout=1.0, filter_epoch=5)
        self.assertFalse(result.member)
        self.assertEqual(result.reason, 'NO_VALID_SEED_CONNECTED_RECRUITMENT_HOP')

    def test_filter_bypass_link_is_not_misclassified_as_target_path(self):
        bypass_receiver = robot(4, recovery_marked=True, recovery_marking_session_id=4)
        self.assertIsNone(compute_conditional_recruitment_hop(
            bypass_receiver, context(),
            (recruitment_packet(3, 2, RecruitmentPhase.INSIDE_FILTER),),
            current_time=10.1, timeout=1.0, filter_epoch=5))

    def test_anchor_other_marker_and_frozen_guard_are_excluded(self):
        for item in (
                robot(0, recovery_marked=True, recovery_marking_session_id=4),
                robot(2, role='MARKER', recovery_marked=True, recovery_marking_session_id=4),
                robot(3, role_frozen=True, recovery_marked=True, recovery_marking_session_id=4),
                robot(4)):
            self.assertFalse(is_recovery_eligible(item, context()))

    def test_target_membership_is_immutable_and_tree_init_is_separate(self):
        calls = []
        member = robot(1, conditional_recruitment_active=True,
                       conditional_recruitment_session_id=4,
                       recovery_recruitment_hop_valid=True,
                       recovery_recruitment_phase=RecruitmentPhase.INSIDE_FILTER)
        member.initialize_dmlst_recovery = lambda *args: calls.append(args)
        self.assertTrue(finalize_recovery_target_membership(member, context()))
        member.conditional_recruitment_active = False
        self.assertTrue(finalize_recovery_target_membership(member, context()))
        self.assertEqual(member.recovery_recruitment_phase, RecruitmentPhase.RECRUITED)
        self.assertTrue(initialize_filter_recovery_member(member, context()))
        self.assertEqual(calls, [(4, 'B0', 9)])


if __name__ == '__main__':
    unittest.main()
