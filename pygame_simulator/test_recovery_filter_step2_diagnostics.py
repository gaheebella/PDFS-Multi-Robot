"""Regression diagnostics for existing two-hop protocol limitations.

These tests describe current behavior; they do not claim formation is safe or
change its configured hop limit.
"""
import unittest

from pygame_simulator.modules.communication import (
    RecoveryFormationPhase, relay_recovery_broadcast_round,
)
from pygame_simulator.modules.recovery_filter import (
    apply_filter_formation_control, build_filter_formation_control,
    build_recovery_filter_broadcast, start_filter_formation_attempt,
    update_recovery_filter_hop,
)
from pygame_simulator.test_recovery_filter import context, robot


class TwoHopCurrentProtocolDiagnostics(unittest.TestCase):
    def test_two_hop_member_does_not_receive_direct_root_hold(self):
        root, one, two = robot(9), robot(1), robot(2)
        root.position.update(0, 0)
        one.position.update(1, 0)
        two.position.update(2, 0)
        ctx = context()
        nodes = (root, one, two)
        kwargs = dict(comm_range=1.1, current_time=10, timeout=1,
                      line_of_sight=lambda a, b: True,
                      anchor_id=ctx.anchor_id, marker_id=ctx.root_marker_id,
                      branch_id=ctx.branch_id, filter_epoch=ctx.filter_epoch,
                      exploration_session_id=ctx.exploration_session_id,
                      recovery_session_id=ctx.recovery_session_id)
        start_filter_formation_attempt(root, ctx, 1)
        packet = build_recovery_filter_broadcast(root, ctx, sequence=1, timestamp=10, attempt_id=1)
        first = relay_recovery_broadcast_round(nodes, {9: packet}, **kwargs)
        self.assertEqual(update_recovery_filter_hop(one, first[1], ctx, current_time=10,
                                                   timeout=1, max_hops=2, attempt_id=1), 1)
        packet = build_recovery_filter_broadcast(one, ctx, sequence=2, timestamp=10, attempt_id=1)
        second = relay_recovery_broadcast_round(nodes, {1: packet}, **kwargs)
        self.assertEqual(update_recovery_filter_hop(two, second[2], ctx, current_time=10,
                                                   timeout=1, max_hops=2, attempt_id=1), 2)
        hop2_packet = build_recovery_filter_broadcast(two, ctx, sequence=3, timestamp=10, attempt_id=1)
        reply = relay_recovery_broadcast_round(nodes, {2: hop2_packet}, **kwargs)
        self.assertFalse(reply[9])
        hold = build_filter_formation_control(root, ctx, attempt_id=1,
                     phase=RecoveryFormationPhase.HOLD_COMMAND, sequence=4, timestamp=10)
        delivery = relay_recovery_broadcast_round(nodes, {9: hold}, **kwargs)
        apply_filter_formation_control(one, delivery[1], ctx, attempt_id=1, current_time=10, timeout=1)
        apply_filter_formation_control(two, delivery[2], ctx, attempt_id=1, current_time=10, timeout=1)
        self.assertTrue(one.recovery_filter_formation_hold)
        self.assertFalse(two.recovery_filter_formation_hold)
        self.assertFalse(two.recovery_filter_hold_ready)
        # The root can see one READY packet but not the actual hop-2 member.
        # This demonstrates why its current one-hop expected-ID gate cannot
        # establish that all two-hop members are held.
        one.recovery_filter_hold_ready = True
        ready = build_recovery_filter_broadcast(one, ctx, sequence=5, timestamp=10, attempt_id=1)
        root_delivery = relay_recovery_broadcast_round(nodes, {1: ready}, **kwargs)[9]
        held_at_root = {message.sender_id for message in root_delivery
                        if message.formation_phase is RecoveryFormationPhase.HOLD_READY}
        self.assertEqual(held_at_root, {1})
        self.assertNotIn(two.robot_id, held_at_root)


if __name__ == '__main__':
    unittest.main()
