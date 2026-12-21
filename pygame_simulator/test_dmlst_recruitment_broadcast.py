"""Wire and one-hop relay tests for Step 4 recruitment broadcasts."""

from dataclasses import dataclass
import unittest

from pygame_simulator.modules.communication import (
    DMLSTRecruitmentEvidence,
    DMLSTRecruitmentSeedFlags,
    DMLSTRecruitmentState,
    DMLST_RECRUITMENT_BROADCAST_SIZE,
    DMLSTNeighborMessage,
    build_dmlst_recruitment_broadcast,
    build_dmlst_recruitment_relay,
    build_dmlst_recruitment_session_announcement,
    deserialize_dmlst_recruitment_broadcast,
    is_dmlst_recruitment_message_valid,
    relay_dmlst_recruitment_broadcast_round,
    serialize_dmlst_neighbor_broadcast,
    serialize_dmlst_recruitment_broadcast,
)
from pygame_simulator.modules.robot_fsm import TreeState


@dataclass
class Vec:
    x: float
    y: float

    def __sub__(self, other):
        return Vec(self.x - other.x, self.y - other.y)

    def length(self):
        return (self.x ** 2 + self.y ** 2) ** 0.5


@dataclass
class Robot:
    robot_id: int
    position: Vec


def direct_message(sender_id=1, sequence=1, timestamp=10.0):
    return build_dmlst_recruitment_broadcast(
        sender_id=sender_id, root_id=9, branch_id='B0', exploration_session_id=3,
        recovery_session_id=4, sequence=sequence, timestamp=timestamp,
        seed_flags=(DMLSTRecruitmentSeedFlags.FORMER_INITIAL_SHEPHERD
                    | DMLSTRecruitmentSeedFlags.INITIAL_BACKTRACKING_SHEPHERD),
        marker_hop=1, terminal_hop=0,
        exploration_evidence=DMLSTRecruitmentEvidence.DIRECT_LOCAL_MOTION,
        motion_direction_local=(1.0, 0.0), motion_valid=True,
        motion_confidence=0.8, motion_age=0.1,
        recruitment_state=DMLSTRecruitmentState.SEED_ADVERTISEMENT,
        evidence_is_direct=True,
    )


class RecruitmentBroadcastTests(unittest.TestCase):
    def test_fixed_size_round_trip(self):
        message = direct_message()
        payload = serialize_dmlst_recruitment_broadcast(message)
        self.assertEqual(len(payload), DMLST_RECRUITMENT_BROADCAST_SIZE)
        decoded = deserialize_dmlst_recruitment_broadcast(payload)
        self.assertEqual(decoded.sender_id, message.sender_id)
        self.assertEqual(decoded.seed_flags, message.seed_flags)
        self.assertEqual(decoded.motion_direction_local, message.motion_direction_local)
        self.assertAlmostEqual(decoded.motion_confidence, message.motion_confidence, places=6)
        self.assertAlmostEqual(decoded.motion_age, message.motion_age, places=6)
        # Payload stays constant regardless of an unrelated swarm inventory.
        self.assertEqual(len(payload), len(serialize_dmlst_recruitment_broadcast(direct_message(77))))

    def test_session_and_timestamp_validation(self):
        message = direct_message()
        self.assertTrue(is_dmlst_recruitment_message_valid(
            message, 10.2, 0.5, root_id=9, branch_id='B0',
            exploration_session_id=3, recovery_session_id=4))
        self.assertFalse(is_dmlst_recruitment_message_valid(message, 11.0, 0.5))
        self.assertFalse(is_dmlst_recruitment_message_valid(message, 10.2, 0.5, branch_id='B1'))

    def test_duplicate_and_stale_messages_are_rejected(self):
        robots = (Robot(1, Vec(0, 0)), Robot(2, Vec(1, 0)))
        store = {}
        first = direct_message(sequence=4)
        result = relay_dmlst_recruitment_broadcast_round(
            robots, {1: first}, 2.0, 10.1, 1.0, line_of_sight=lambda *_: True,
            received_messages_by_robot=store)
        self.assertEqual(result[2], (first,))
        duplicate = relay_dmlst_recruitment_broadcast_round(
            robots, {1: first}, 2.0, 10.1, 1.0, line_of_sight=lambda *_: True,
            received_messages_by_robot=store)
        self.assertEqual(duplicate[2], ())
        stale = direct_message(sequence=3)
        rejected = relay_dmlst_recruitment_broadcast_round(
            robots, {1: stale}, 2.0, 10.1, 1.0, line_of_sight=lambda *_: True,
            received_messages_by_robot=store)
        self.assertEqual(rejected[2], ())

    def test_range_and_los_are_both_required(self):
        robots = (Robot(1, Vec(0, 0)), Robot(2, Vec(1, 0)), Robot(3, Vec(4, 0)))
        result = relay_dmlst_recruitment_broadcast_round(
            robots, {1: direct_message()}, 2.0, 10.1, 1.0,
            line_of_sight=lambda sender, receiver: receiver.robot_id != 2)
        self.assertEqual(result[2], ())
        self.assertEqual(result[3], ())

    def test_relay_clears_other_robots_local_motion(self):
        relay = build_dmlst_recruitment_relay(
            sender_id=2, sequence=1, timestamp=10.2, received_message=direct_message(),
            own_seed_flags=DMLSTRecruitmentSeedFlags.NONE)
        self.assertFalse(relay.motion_valid)
        self.assertEqual(relay.motion_direction_local, (0.0, 0.0))
        self.assertFalse(relay.evidence_is_direct)
        self.assertEqual(relay.exploration_evidence, DMLSTRecruitmentEvidence.RELAYED_SESSION)

    def test_anchor_session_reaches_marker_via_unjoined_normal_relay(self):
        anchor, normal, marker = Robot(0, Vec(0, 0)), Robot(1, Vec(1, 0)), Robot(9, Vec(2, 0))
        announcement = build_dmlst_recruitment_session_announcement(
            sender_id=0, root_id=9, branch_id='B0', exploration_session_id=3,
            recovery_session_id=4, sequence=1, timestamp=10.0)
        first = relay_dmlst_recruitment_broadcast_round(
            (anchor, normal, marker), {0: announcement}, 1.1, 10.1, 1.0,
            line_of_sight=lambda *_: True)
        self.assertEqual(first[1], (announcement,))
        relayed = build_dmlst_recruitment_relay(
            sender_id=1, sequence=1, timestamp=10.1, received_message=first[1][0])
        second = relay_dmlst_recruitment_broadcast_round(
            (anchor, normal, marker), {1: relayed}, 1.1, 10.2, 1.0,
            line_of_sight=lambda *_: True)
        self.assertEqual(second[9], (relayed,))

    def test_existing_dmlst_neighbor_wire_format_is_unchanged(self):
        message = DMLSTNeighborMessage(
            sender_id=1, session_id=2, sequence=3, timestamp=4.0, branch_id='B0',
            root_id=9, recovery_hop=1, hop_valid=True, children_count=0,
            selected_parent_id=9, pending_parent_id=None, parent_valid=True,
            stationary=True, tree_state=TreeState.LEAF, recovery_complete=False,
        )
        self.assertEqual(len(serialize_dmlst_neighbor_broadcast(message)), 61)


if __name__ == '__main__':
    unittest.main()
