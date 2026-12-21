"""Pure local tests for synchronous dual-hop recruitment relay state."""

from types import SimpleNamespace
import unittest

from pygame_simulator.modules.communication import (
    DMLSTRecruitmentEvidence, DMLSTRecruitmentSeedFlags,
    DMLSTRecruitmentState, build_dmlst_recruitment_broadcast,
    build_dmlst_recruitment_relay, serialize_dmlst_recruitment_broadcast,
    DMLST_RECRUITMENT_BROADCAST_SIZE,
)
from pygame_simulator.modules.dmlst_recruitment import (
    DirectRecruitmentNeighbor, LocalRecruitmentContext,
    update_local_recruitment_hops,
)


def robot(robot_id):
    return SimpleNamespace(robot_id=robot_id)


def context(neighbors=(), now=1.0):
    return LocalRecruitmentContext(
        root_id=1, branch_id='B', exploration_session_id=2,
        recovery_session_id=3, current_time=now, message_timeout=.5,
        direct_root_marker_link=False, self_is_anchor=False,
        self_is_root_marker=False, self_is_other_marker=False,
        self_is_frozen_guard=False, is_initial_backtracking_shepherd=False,
        stationary_verified=False, terminal_seed_constraints_verified=False,
        neighbors=neighbors)


def message(sender, *, marker=None, terminal=None, marker_origin=None,
            terminal_origin=None, timestamp=1.0):
    return build_dmlst_recruitment_broadcast(
        sender_id=sender, root_id=1, branch_id='B', exploration_session_id=2,
        recovery_session_id=3, sequence=1, timestamp=timestamp,
        seed_flags=DMLSTRecruitmentSeedFlags.NONE, marker_hop=marker,
        terminal_hop=terminal, marker_origin_timestamp=marker_origin,
        terminal_origin_timestamp=terminal_origin,
        exploration_evidence=DMLSTRecruitmentEvidence.RELAYED_SESSION,
        motion_direction_local=(0.0, 0.0), motion_valid=False,
        motion_confidence=0.0, motion_age=0.0,
        recruitment_state=DMLSTRecruitmentState.RELAY, evidence_is_direct=False)


def neighbor(item):
    return DirectRecruitmentNeighbor(item, 1.0, 0.0, 0.0, True)


class BidirectionalRelayTests(unittest.TestCase):
    def test_independent_sources_produce_independent_hops(self):
        item = robot(9)
        update = update_local_recruitment_hops(
            item, context((neighbor(message(2, marker=2, marker_origin=.8)),
                           neighbor(message(3, terminal=4, terminal_origin=.9)))),
            is_root_marker=False, is_terminal_seed=False)
        self.assertEqual((update.marker_hop, update.marker_source_id), (3, 2))
        self.assertEqual((update.terminal_hop, update.terminal_source_id), (5, 3))

    def test_root_and_terminal_keep_zero_without_member_state(self):
        root = robot(1)
        terminal = robot(7)
        self.assertEqual(update_local_recruitment_hops(root, context(),
                         is_root_marker=True, is_terminal_seed=False).marker_hop, 0)
        self.assertEqual(update_local_recruitment_hops(terminal, context(),
                         is_root_marker=False, is_terminal_seed=True).terminal_hop, 0)

    def test_stale_origin_and_wrong_session_do_not_relay(self):
        stale = neighbor(message(2, marker=1, marker_origin=0.0, timestamp=1.0))
        wrong = neighbor(build_dmlst_recruitment_broadcast(
            sender_id=3, root_id=1, branch_id='other', exploration_session_id=2,
            recovery_session_id=3, sequence=1, timestamp=1.0,
            seed_flags=DMLSTRecruitmentSeedFlags.NONE, marker_hop=1, terminal_hop=None,
            exploration_evidence=DMLSTRecruitmentEvidence.RELAYED_SESSION,
            motion_direction_local=(0.0, 0.0), motion_valid=False,
            motion_confidence=0.0, motion_age=0.0,
            recruitment_state=DMLSTRecruitmentState.RELAY, evidence_is_direct=False))
        update = update_local_recruitment_hops(robot(8), context((stale, wrong)),
                                               is_root_marker=False, is_terminal_seed=False)
        self.assertIsNone(update.marker_hop)

    def test_relay_preserves_two_independent_origins_and_fixed_size(self):
        marker = message(2, marker=1, marker_origin=.2)
        terminal = message(3, terminal=2, terminal_origin=.4)
        relay = build_dmlst_recruitment_relay(
            sender_id=4, sequence=2, timestamp=1.0, received_message=marker,
            marker_source_message=marker, terminal_source_message=terminal)
        self.assertEqual((relay.marker_hop, relay.terminal_hop), (2, 3))
        self.assertEqual((relay.marker_origin_timestamp, relay.terminal_origin_timestamp), (.2, .4))
        self.assertFalse(relay.evidence_is_direct)
        self.assertEqual(len(serialize_dmlst_recruitment_broadcast(relay)),
                         DMLST_RECRUITMENT_BROADCAST_SIZE)


if __name__ == '__main__':
    unittest.main()
