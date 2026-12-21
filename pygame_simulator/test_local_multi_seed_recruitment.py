"""Local-only Step 5 recruitment-rule tests; no simulator world state is used."""

from types import SimpleNamespace
import unittest

from pygame_simulator.modules.communication import (
    DMLSTRecruitmentEvidence,
    DMLSTRecruitmentSeedFlags,
    DMLSTRecruitmentState,
    build_dmlst_recruitment_broadcast,
)
from pygame_simulator.modules.dmlst_recruitment import (
    DirectRecruitmentNeighbor,
    LocalRecruitmentContext,
    RecruitmentPolicy,
    RecruitmentState,
    evaluate_local_multi_seed_recruitment,
    initialize_root_connected_local_member,
    measure_recruitment_outcomes,
)


POLICY = RecruitmentPolicy(1.0, 0.55, 0.25)


def robot(*, former=False, motion=True):
    return SimpleNamespace(
        was_initial_shepherd=former,
        initial_shepherd_seed_valid=former,
        initial_shepherd_branch_id='B0' if former else None,
        initial_shepherd_session_id=3 if former else None,
        seed_motion_valid=motion,
        seed_motion_direction_local=(1.0, 0.0) if motion else None,
        seed_motion_timestamp=10.0 if motion else None,
        seed_motion_confidence=0.8 if motion else 0.0,
        seed_exploration_history_direction_local=(1.0, 0.0) if motion else None,
        seed_exploration_history_timestamp=10.0 if motion else None,
        seed_exploration_history_confidence=0.8 if motion else 0.0,
        seed_exploration_history_valid=bool(former and motion),
    )


def context(**changes):
    values = dict(
        root_id=9, branch_id='B0', exploration_session_id=3,
        recovery_session_id=4, current_time=10.2, message_timeout=1.0,
        direct_root_marker_link=False, self_is_anchor=False,
        self_is_root_marker=False, self_is_other_marker=False,
        self_is_frozen_guard=False, is_initial_backtracking_shepherd=False,
        stationary_verified=False, terminal_seed_constraints_verified=False,
        neighbors=(),
    )
    values.update(changes)
    return LocalRecruitmentContext(**values)


def message(sender, *, flags=DMLSTRecruitmentSeedFlags.NONE,
            state=DMLSTRecruitmentState.CANDIDATE, marker_hop=None,
            terminal_hop=None, direct=True, motion=False):
    return build_dmlst_recruitment_broadcast(
        sender_id=sender, root_id=9, branch_id='B0', exploration_session_id=3,
        recovery_session_id=4, sequence=1, timestamp=10.0, seed_flags=flags,
        marker_hop=marker_hop, terminal_hop=terminal_hop,
        exploration_evidence=(DMLSTRecruitmentEvidence.DIRECT_LOCAL_MOTION if motion
                              else DMLSTRecruitmentEvidence.NONE),
        motion_direction_local=(1.0, 0.0) if motion else (0.0, 0.0),
        motion_valid=motion, motion_confidence=0.8 if motion else 0.0,
        motion_age=0.1 if motion else 0.0, recruitment_state=state,
        evidence_is_direct=direct,
    )


class LocalMultiSeedRecruitmentTests(unittest.TestCase):
    def test_marker_one_hop_normal_is_rooted_member_regardless_of_side(self):
        self.assertEqual(evaluate_local_multi_seed_recruitment(
            robot(), context(direct_root_marker_link=True), POLICY), RecruitmentState.MEMBER)

    def test_anchor_other_marker_and_frozen_guard_are_excluded(self):
        for key in ('self_is_anchor', 'self_is_other_marker', 'self_is_frozen_guard'):
            self.assertEqual(evaluate_local_multi_seed_recruitment(
                robot(), context(**{key: True}, direct_root_marker_link=True), POLICY),
                RecruitmentState.UNDECIDED)

    def test_former_seed_and_independent_member_route_make_straight_normal_member(self):
        former = DirectRecruitmentNeighbor(
            message(1, flags=DMLSTRecruitmentSeedFlags.FORMER_INITIAL_SHEPHERD, motion=True),
            relative_x=-1.0, relative_y=0.0, relative_heading_deg=0.0,
            direct_observation_valid=True)
        route = DirectRecruitmentNeighbor(
            message(2, state=DMLSTRecruitmentState.MEMBER, marker_hop=1),
            relative_x=1.0, relative_y=0.0, relative_heading_deg=0.0,
            direct_observation_valid=True)
        self.assertEqual(evaluate_local_multi_seed_recruitment(
            robot(), context(neighbors=(former, route)), POLICY), RecruitmentState.MEMBER)

    def test_former_seed_without_rooted_route_stays_candidate(self):
        self.assertEqual(evaluate_local_multi_seed_recruitment(
            robot(former=True), context(), POLICY), RecruitmentState.CANDIDATE)

    def test_reverse_moving_former_is_not_a_seed(self):
        candidate = robot(former=True, motion=False)
        self.assertEqual(evaluate_local_multi_seed_recruitment(candidate, context(), POLICY),
                         RecruitmentState.UNDECIDED)

    def test_corner_relative_heading_converts_direct_former_direction(self):
        former = DirectRecruitmentNeighbor(
            message(1, flags=DMLSTRecruitmentSeedFlags.FORMER_INITIAL_SHEPHERD, motion=True),
            relative_x=0.0, relative_y=-1.0, relative_heading_deg=90.0,
            direct_observation_valid=True)
        route = DirectRecruitmentNeighbor(
            message(2, state=DMLSTRecruitmentState.MEMBER, marker_hop=2),
            relative_x=1.0, relative_y=0.0, relative_heading_deg=0.0,
            direct_observation_valid=True)
        self.assertEqual(evaluate_local_multi_seed_recruitment(
            robot(), context(neighbors=(former, route)), POLICY), RecruitmentState.MEMBER)

    def test_loop_or_disconnected_normal_without_independent_seed_stays_undecided(self):
        loop_route = DirectRecruitmentNeighbor(
            message(7, state=DMLSTRecruitmentState.MEMBER, marker_hop=1),
            relative_x=1.0, relative_y=0.0, relative_heading_deg=0.0,
            direct_observation_valid=True)
        self.assertEqual(evaluate_local_multi_seed_recruitment(
            robot(), context(neighbors=(loop_route,)), POLICY), RecruitmentState.UNDECIDED)

    def test_terminal_seed_requires_stationary_and_constraint_verification(self):
        self.assertEqual(evaluate_local_multi_seed_recruitment(
            robot(), context(is_initial_backtracking_shepherd=True,
                             stationary_verified=True,
                             terminal_seed_constraints_verified=True), POLICY),
            RecruitmentState.CANDIDATE)

    def test_ground_truth_metrics_are_evaluation_only(self):
        metrics = measure_recruitment_outcomes(
            {1: RecruitmentState.MEMBER, 2: RecruitmentState.UNDECIDED,
             3: RecruitmentState.MEMBER}, {1, 2})
        self.assertEqual((metrics.true_positive, metrics.false_positive,
                          metrics.false_negative, metrics.true_negative), (1, 1, 1, 0))

    def test_only_root_connected_member_can_initialize_its_own_dmlst_state(self):
        candidate = robot(former=True)
        candidate.dmlst_recruitment_state = RecruitmentState.CANDIDATE
        candidate.dmlst_recruitment_marker_hop = None
        candidate.initialize_dmlst_recovery = lambda *args: self.fail('candidate initialized')
        self.assertFalse(initialize_root_connected_local_member(candidate, context()))

        member = robot()
        member.dmlst_recruitment_state = RecruitmentState.MEMBER
        member.dmlst_recruitment_marker_hop = 1
        calls = []
        member.initialize_dmlst_recovery = lambda *args: calls.append(args)
        self.assertTrue(initialize_root_connected_local_member(member, context()))
        self.assertEqual(calls, [(4, 'B0', 9)])


if __name__ == '__main__':
    unittest.main()
