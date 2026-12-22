"""Fixed-size Recovery broadcast validation and one-hop delivery tests."""

from dataclasses import dataclass
import unittest

from pygame_simulator.modules.communication import (
    RECOVERY_BROADCAST_SIZE,
    RecoveryMessageType,
    build_recovery_broadcast,
    deserialize_recovery_broadcast,
    is_recovery_broadcast_message_valid,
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


def message(*, sender_id=0, sequence=1, timestamp=10.0,
            message_type=RecoveryMessageType.RECOVERY_MARKING, rmm_received=False):
    return build_recovery_broadcast(
        sender_id=sender_id, anchor_id=0, marker_id=9,
        branch_id='B0', exploration_session_id=3, recovery_session_id=4, filter_epoch=5,
        sequence=sequence, timestamp=timestamp, message_type=message_type,
        filter_hop=1, recruitment_hop=2, recovery_hop=3,
        rmm_received=rmm_received,
    )


class RecoveryBroadcastTests(unittest.TestCase):
    def test_fixed_size_round_trip(self):
        original = message(message_type=RecoveryMessageType.RECOVERY_STATE,
                           rmm_received=True)
        payload = serialize_recovery_broadcast(original)
        self.assertEqual(len(payload), RECOVERY_BROADCAST_SIZE)
        decoded = deserialize_recovery_broadcast(payload)
        self.assertEqual(decoded, original)
        self.assertEqual(len(payload), len(serialize_recovery_broadcast(message())))

    def test_anchor_only_rmm_and_recovery_start(self):
        with self.assertRaises(ValueError):
            message(sender_id=1)
        with self.assertRaises(ValueError):
            message(sender_id=1, message_type=RecoveryMessageType.RECOVERY_START)
        state = message(sender_id=1, message_type=RecoveryMessageType.RECOVERY_STATE,
                        rmm_received=True)
        self.assertTrue(state.rmm_received)

    def test_session_and_expiration_validation(self):
        direct = message()
        self.assertTrue(is_recovery_broadcast_message_valid(
            direct, 10.2, 0.5, anchor_id=0, marker_id=9,
            branch_id='B0', filter_epoch=5, exploration_session_id=3,
            recovery_session_id=4))
        self.assertFalse(is_recovery_broadcast_message_valid(
            direct, 10.2, 0.5, recovery_session_id=99))
        self.assertFalse(is_recovery_broadcast_message_valid(direct, 11.0, 0.5))

    def test_duplicate_stale_and_wrong_sender_are_rejected(self):
        robots = (Robot(0, Vec(0, 0)), Robot(1, Vec(1, 0)))
        store = {}
        first = message(sequence=4)
        result = relay_recovery_broadcast_round(
            robots, {0: first}, 2.0, 10.1, 1.0, line_of_sight=lambda *_: True,
            received_messages_by_robot=store)
        self.assertEqual(result[1], (first,))
        duplicate = relay_recovery_broadcast_round(
            robots, {0: first}, 2.0, 10.1, 1.0, line_of_sight=lambda *_: True,
            received_messages_by_robot=store)
        self.assertEqual(duplicate[1], ())
        stale = message(sequence=3)
        rejected = relay_recovery_broadcast_round(
            robots, {0: stale}, 2.0, 10.1, 1.0, line_of_sight=lambda *_: True,
            received_messages_by_robot=store)
        self.assertEqual(rejected[1], ())
        wrong_sender = relay_recovery_broadcast_round(
            robots, {1: first}, 2.0, 10.1, 1.0, line_of_sight=lambda *_: True)
        self.assertEqual(wrong_sender[0], ())
        self.assertEqual(wrong_sender[1], ())

    def test_range_and_los_are_required(self):
        robots = (Robot(0, Vec(0, 0)), Robot(1, Vec(1, 0)), Robot(2, Vec(4, 0)))
        result = relay_recovery_broadcast_round(
            robots, {0: message()}, 2.0, 10.1, 1.0,
            line_of_sight=lambda sender, receiver: receiver.robot_id != 1)
        self.assertEqual(result[1], ())
        self.assertEqual(result[2], ())


if __name__ == '__main__':
    unittest.main()
