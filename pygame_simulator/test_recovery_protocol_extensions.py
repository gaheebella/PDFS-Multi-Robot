"""Recovery extension packet contracts; no simulator main-loop wiring."""

from dataclasses import dataclass
import unittest

from pygame_simulator.modules.communication import (
    RECOVERY_BROADCAST_SIZE,
    RecoveryMessageType,
    RecoveryRecruitmentPhaseCode,
    RecoveryStatusCode,
    build_recovery_broadcast,
    deserialize_recovery_broadcast,
    relay_recovery_broadcast_round,
    serialize_recovery_broadcast,
)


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
    recovery_marked: bool = False


def packet(message_type, *, sender_id=0, session=4, sequence=1, **state):
    fields = dict(
        sender_id=sender_id, anchor_id=0, marker_id=9, branch_id='B0',
        exploration_session_id=3, recovery_session_id=session, filter_epoch=5,
        sequence=sequence, timestamp=10.0, message_type=message_type,
        filter_hop=1, recruitment_hop=2, recovery_hop=3, rmm_received=False,
    )
    fields.update(state)
    return build_recovery_broadcast(**fields)


class RecoveryProtocolExtensionTests(unittest.TestCase):
    def test_extension_packets_round_trip_at_one_fixed_size(self):
        cases = (
            packet(RecoveryMessageType.SEED_DESIGNATION),
            packet(RecoveryMessageType.RECRUITMENT_START_CONTROL, sender_id=1,
                   origin_sender_id=0),
            packet(RecoveryMessageType.RECRUITMENT_PHASE,
                   recruitment_phase=RecoveryRecruitmentPhaseCode.INSIDE_FILTER),
            packet(RecoveryMessageType.TARGET_MEMBERSHIP, target_member=True),
            packet(RecoveryMessageType.BOUNDARY_STATE, boundary_active=True),
            packet(RecoveryMessageType.JAM),
            packet(RecoveryMessageType.RECOVERY_STATUS,
                   recovery_status=RecoveryStatusCode.JUNCTION_ARRIVED),
        )
        for original in cases:
            with self.subTest(message_type=original.message_type):
                payload = serialize_recovery_broadcast(original)
                self.assertEqual(len(payload), RECOVERY_BROADCAST_SIZE)
                self.assertEqual(deserialize_recovery_broadcast(payload), original)

    def test_regular_robot_cannot_create_anchor_only_rmm_or_rsm(self):
        with self.assertRaises(ValueError):
            packet(RecoveryMessageType.RECOVERY_MARKING, sender_id=1)
        with self.assertRaises(ValueError):
            packet(RecoveryMessageType.RECOVERY_START, sender_id=1)

    def test_recruitment_start_relay_is_not_rmm_relay(self):
        relayed = packet(RecoveryMessageType.RECRUITMENT_START_CONTROL,
                         sender_id=1, origin_sender_id=0)
        robots = (Robot(0, Vec(0, 0)), Robot(1, Vec(1, 0)), Robot(2, Vec(2, 0)))
        delivered = relay_recovery_broadcast_round(
            robots, {1: relayed}, 1.5, 10.1, 1.0, line_of_sight=lambda *_: True)
        self.assertEqual(delivered[0], (relayed,))
        self.assertEqual(delivered[2], (relayed,))

    def test_old_session_is_rejected_and_new_session_is_delivered(self):
        robots = (Robot(0, Vec(0, 0)), Robot(1, Vec(1, 0)))
        old = packet(RecoveryMessageType.SEED_DESIGNATION, session=4)
        rejected = relay_recovery_broadcast_round(
            robots, {0: old}, 2.0, 10.1, 1.0, line_of_sight=lambda *_: True,
            recovery_session_id=5)
        self.assertEqual(rejected[1], ())
        fresh = packet(RecoveryMessageType.SEED_DESIGNATION, session=5)
        delivered = relay_recovery_broadcast_round(
            robots, {0: fresh}, 2.0, 10.1, 1.0, line_of_sight=lambda *_: True,
            recovery_session_id=5)
        self.assertEqual(delivered[1], (fresh,))

    def test_recovery_state_does_not_change_receiver_rmm_state(self):
        robots = (Robot(0, Vec(0, 0)), Robot(1, Vec(1, 0), recovery_marked=True))
        state = packet(RecoveryMessageType.RECOVERY_STATE, sender_id=0,
                       rmm_received=True)
        delivered = relay_recovery_broadcast_round(
            robots, {0: state}, 2.0, 10.1, 1.0, line_of_sight=lambda *_: True)
        self.assertEqual(delivered[1], (state,))
        self.assertTrue(robots[1].recovery_marked)


if __name__ == '__main__':
    unittest.main()
