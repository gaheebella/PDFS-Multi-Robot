"""Independent two-hop formation with real one-hop delivery."""
from dataclasses import replace
import unittest

from pygame_simulator.modules.communication import (
    RECOVERY_BROADCAST_SIZE, RecoveryFormationPhase as P,
    relay_recovery_broadcast_round, serialize_recovery_broadcast,
    deserialize_recovery_broadcast,
)
from pygame_simulator.modules.recovery_filter import (
    apply_filter_formation_control, build_filter_formation_control,
    build_recovery_filter_broadcast, start_filter_formation_attempt,
    update_recovery_filter_hop,
)
from pygame_simulator.modules.recovery_filter_two_hop import (
    TwoHopRootTracker, apply_two_hop_control, authorize_hop1_relay,
    build_applied_status, observe_two_hop_physical_hold,
    relay_hop2_status, relay_root_control,
)
from pygame_simulator.test_recovery_filter import context, robot


class TwoHopFilterTests(unittest.TestCase):
    def setUp(self):
        self.ctx = context()
        self.root, self.one, self.two, self.three = robot(9), robot(1), robot(2), robot(3)
        for item, x in zip((self.root, self.one, self.two, self.three), (0, 1, 2, 3)):
            item.position.update(x, 0)
        self.nodes = (self.root, self.one, self.two, self.three)
        self.kw = dict(comm_range=1.1, current_time=10, timeout=1,
                       line_of_sight=lambda a, b: True, anchor_id=0, marker_id=9,
                       branch_id='B0', filter_epoch=5, exploration_session_id=3,
                       recovery_session_id=4)
        start_filter_formation_attempt(self.root, self.ctx, 1)
        msg = self.ad(self.root, 1)
        direct = self.deliver(self.root, msg)
        self.assertEqual(update_recovery_filter_hop(self.one, direct[1], self.ctx,
                         current_time=10, timeout=1, max_hops=2, attempt_id=1), 1)
        self.relay = authorize_hop1_relay(self.one, self.ctx, attempt=1)
        self.assertIsNotNone(self.relay)
        direct = self.deliver(self.one, self.ad(self.one, 2))
        self.assertEqual(update_recovery_filter_hop(self.two, direct[2], self.ctx,
                         current_time=10, timeout=1, max_hops=2, attempt_id=1), 2)
        direct = self.deliver(self.two, self.ad(self.two, 3))
        self.assertIsNone(update_recovery_filter_hop(self.three, direct[3], self.ctx,
                          current_time=10, timeout=1, max_hops=2, attempt_id=1))

    def ad(self, node, sequence, timestamp=10):
        return build_recovery_filter_broadcast(node, self.ctx, sequence=sequence, timestamp=timestamp, attempt_id=1)

    def deliver(self, sender, message, now=10):
        return relay_recovery_broadcast_round(self.nodes, {sender.robot_id: message}, **{**self.kw, 'current_time': now})

    def tracker(self):
        return TwoHopRootTracker(self.ctx, 1, started_at=10, timeout=1, stable_rounds=3, max_retries=3)

    def discover(self, tracker):
        for seq in (4, 5, 6):
            one_status = self.ad(self.one, seq)
            two_status = self.ad(self.two, seq)
            relay = relay_hop2_status(two_status, self.ctx, relay=self.relay,
                                      attempt=1, now=10, timeout=1, known_hop2_ids={2})
            inbox = self.deliver(self.one, (one_status, relay))[9]
            tracker.observe(inbox, now=10)
            tracker.stabilize()
        self.assertEqual(tracker.expected, {1, 2})

    def control(self, phase, sequence, now=10):
        original = build_filter_formation_control(self.root, self.ctx, attempt_id=1,
                                                   phase=phase, sequence=sequence, timestamp=now)
        received = self.deliver(self.root, original, now=now)[1][0]
        apply_filter_formation_control(self.one, (received,), self.ctx, attempt_id=1, current_time=now, timeout=1)
        relay = relay_root_control(received, self.ctx, relay=self.relay, attempt=1, now=now, timeout=1)
        self.assertEqual(len(serialize_recovery_broadcast(relay)), RECOVERY_BROADCAST_SIZE)
        self.assertEqual(deserialize_recovery_broadcast(serialize_recovery_broadcast(relay)), relay)
        delivery = self.deliver(self.one, relay, now=now)
        self.assertEqual(apply_two_hop_control(self.two, delivery[2][0], self.ctx, attempt=1,
                                              now=now, timeout=1, direct_hop1_ids={1}), phase)
        self.assertFalse(delivery[3])
        return relay

    def test_hold_complete_after_actual_ready_and_applied_confirmation(self):
        tracker = self.tracker()
        self.discover(tracker)
        self.control(P.HOLD_COMMAND, 7)
        self.assertTrue(self.two.recovery_filter_formation_hold)
        self.assertFalse(tracker.request_complete(now=10))
        self.one.recovery_filter_hold_ready = True
        one_msg = self.ad(self.one, 8)
        tracker.observe(self.deliver(self.one, one_msg)[9], now=10)
        self.assertFalse(tracker.request_complete(now=10))
        self.two.recovery_filter_hold_physics_observed = True
        self.two.recovery_filter_hold_ready = True
        relay = relay_hop2_status(self.ad(self.two, 8), self.ctx, relay=self.relay,
                                  attempt=1, now=10, timeout=1, known_hop2_ids={2})
        tracker.observe(self.deliver(self.one, relay)[9], now=10)
        self.assertFalse(tracker.hold_ready(now=11.1))
        self.assertTrue(tracker.request_complete(now=10))
        self.control(P.FORMATION_COMPLETE, 9)
        self.assertTrue(self.two.recovery_filter_membership_finalized)
        self.assertFalse(tracker.complete(now=10))
        one_done = build_applied_status(self.one, self.ctx, attempt=1, sequence=10, timestamp=10)
        two_done = build_applied_status(self.two, self.ctx, attempt=1, sequence=10, timestamp=10)
        relay_done = relay_hop2_status(two_done, self.ctx, relay=self.relay,
                                       attempt=1, now=10, timeout=1, known_hop2_ids={2})
        tracker.observe(self.deliver(self.one, (one_done, relay_done))[9], now=10)
        self.assertTrue(tracker.complete(now=10))
        self.assertTrue(tracker.finish(now=10))
        self.assertFalse(tracker.timeout_step(12))

    def test_abort_ack_for_both_nodes_and_retry(self):
        tracker = self.tracker()
        self.discover(tracker)
        self.control(P.HOLD_COMMAND, 7)
        self.assertTrue(tracker.timeout_step(11))
        self.control(P.FORMATION_ABORT, 10, now=11)
        self.assertFalse(self.two.recovery_filter_formation_hold)
        one_ack = self.ad(self.one, 11, timestamp=11)
        two_ack = self.ad(self.two, 11, timestamp=11)
        relay = relay_hop2_status(two_ack, self.ctx, relay=self.relay,
                                  attempt=1, now=11, timeout=1, known_hop2_ids={2})
        tracker.observe(self.deliver(self.one, (one_ack, relay), now=11)[9], now=11)
        self.assertEqual(tracker.acks, {1, 2})
        self.assertEqual(tracker.retry(now=11.1, retries_used=0).attempt, 2)

    def test_missing_ready_timeout_abort_and_missing_release_ack(self):
        tracker = self.tracker()
        self.discover(tracker)
        self.control(P.HOLD_COMMAND, 7)
        self.one.recovery_filter_hold_ready = True
        tracker.observe(self.deliver(self.one, self.ad(self.one, 8))[9], now=10)
        self.assertFalse(tracker.complete(now=10))
        self.assertTrue(tracker.timeout_step(11))
        self.assertIsNone(tracker.retry(now=11, retries_used=0))
        tracker.timeout_step(12)
        self.assertEqual(tracker.stage, 'FAILED_RELEASE_ACK_TIMEOUT')

    def test_relay_or_hop2_disconnect_never_completes(self):
        for disconnected in ('relay', 'hop2'):
            with self.subTest(disconnected=disconnected):
                self.setUp()
                tracker = self.tracker()
                self.discover(tracker)
                self.control(P.HOLD_COMMAND, 7)
                self.two.recovery_filter_hold_ready = True
                if disconnected == 'hop2':
                    self.two.position.update(20, 0)
                else:
                    self.one.position.update(20, 0)
                delivered = self.deliver(self.two, self.ad(self.two, 8))[1]
                self.assertEqual(delivered, ())
                self.assertFalse(tracker.request_complete(now=10))
                self.assertTrue(tracker.timeout_step(11))

    def test_newer_nonready_status_revokes_prior_ready(self):
        tracker = self.tracker()
        self.discover(tracker)
        self.control(P.HOLD_COMMAND, 7)
        self.one.recovery_filter_hold_ready = True
        tracker.observe(self.deliver(self.one, self.ad(self.one, 8))[9], now=10)
        self.assertIn(1, tracker.ready)
        self.one.recovery_filter_hold_ready = False
        tracker.observe(self.deliver(self.one, self.ad(self.one, 9))[9], now=10)
        self.assertNotIn(1, tracker.ready)

    def test_duplicate_hop2_reports_via_multiple_relays_count_once(self):
        tracker = self.tracker()
        other = robot(4)
        other.position.update(1, .4)
        self.nodes = (*self.nodes, other)
        other.recovery_filter_active = True
        other.recovery_filter_hop = 1
        other.recovery_filter_hop_valid = True
        other.recovery_filter_branch_id = self.ctx.branch_id
        other.recovery_filter_session_id = self.ctx.recovery_session_id
        other.recovery_filter_epoch = self.ctx.filter_epoch
        other.recovery_filter_root_marker_id = self.ctx.root_marker_id
        other.recovery_filter_formation_attempt_id = 1
        other.recovery_filter_formation_ready = True
        for seq in (4, 5, 6):
            for hop1 in (self.one, other):
                tracker.observe(self.deliver(hop1, self.ad(hop1, seq))[9], now=10)
            origin = self.ad(self.two, seq)
            for hop1 in (self.one, other):
                credential = authorize_hop1_relay(hop1, self.ctx, attempt=1)
                relay = relay_hop2_status(origin, self.ctx, relay=credential,
                                          attempt=1, now=10, timeout=1, known_hop2_ids={2})
                tracker.observe(self.deliver(hop1, relay)[9], now=10)
            tracker.stabilize()
        self.assertEqual(tracker.expected, {1, 2, 4})

    def test_old_attempt_wrong_context_duplicates_and_hop3_rejected(self):
        tracker = self.tracker()
        self.discover(tracker)
        early = build_filter_formation_control(self.root, self.ctx, attempt_id=1,
                                               phase=P.FORMATION_COMPLETE, sequence=6, timestamp=10)
        premature = relay_root_control(early, self.ctx, relay=self.relay,
                                       attempt=1, now=10, timeout=1)
        self.assertIsNone(apply_two_hop_control(self.two, premature, self.ctx, attempt=1,
                                                now=10, timeout=1, direct_hop1_ids={1}))
        self.assertFalse(getattr(self.two, 'recovery_filter_formation_complete', False))
        relay = self.control(P.HOLD_COMMAND, 7)
        self.assertIsNone(apply_two_hop_control(self.two, relay, self.ctx, attempt=1,
                                                now=10, timeout=1, direct_hop1_ids={1}))
        self.assertIsNone(apply_two_hop_control(self.three, relay, self.ctx, attempt=1,
                                                now=10, timeout=1, direct_hop1_ids={1}))
        self.assertIsNone(apply_two_hop_control(self.two, relay, self.ctx, attempt=2,
                                                now=10, timeout=1, direct_hop1_ids={1}))
        self.assertIsNone(apply_two_hop_control(self.two, relay, context(branch_id='OTHER'),
                                                attempt=1, now=10, timeout=1, direct_hop1_ids={1}))
        self.assertIsNone(apply_two_hop_control(self.two, relay, context(recovery_session_id=99),
                                                attempt=1, now=10, timeout=1, direct_hop1_ids={1}))
        self.assertIsNone(apply_two_hop_control(self.two, relay, self.ctx, attempt=1,
                                                now=12, timeout=1, direct_hop1_ids={1}))
        self.assertIsNone(relay_root_control(relay, self.ctx,
                                             relay=authorize_hop1_relay(self.two, self.ctx, attempt=1),
                                             attempt=1, now=10, timeout=1))

    def test_delivery_dedup_is_scoped_by_origin_and_attempt(self):
        original = self.ad(self.two, 7)
        first = relay_hop2_status(original, self.ctx, relay=self.relay,
                                   attempt=1, now=10, timeout=1, known_hop2_ids={2})
        second = replace(first, origin_sender_id=5)
        store = {}
        kwargs = {**self.kw, 'received_messages_by_robot': store}
        delivered = relay_recovery_broadcast_round(self.nodes, {1: (first, second)}, **kwargs)[9]
        self.assertEqual({m.origin_sender_id for m in delivered}, {2, 5})
        self.assertFalse(relay_recovery_broadcast_round(self.nodes, {1: first}, **kwargs)[9])
        new_attempt = replace(first, formation_attempt_id=2, sequence=1)
        self.assertEqual(relay_recovery_broadcast_round(self.nodes, {1: new_attempt}, **kwargs)[9],
                         (new_attempt,))
        tracker = self.tracker()
        tracker.observe((new_attempt,), now=10)
        self.assertFalse(tracker.discovered)

    def test_actual_robot_hold_requires_observed_rest(self):
        import pygame_simulator.modules.single_junction_sph_dfs_environment as environment
        real = environment.Robot(2, 0, 2)
        self.two = real
        self.nodes = (self.root, self.one, self.two, self.three)
        from_one = self.deliver(self.one, self.ad(self.one, 3))[2]
        self.assertEqual(update_recovery_filter_hop(real, from_one, self.ctx,
                         current_time=10, timeout=1, max_hops=2, attempt_id=1), 2)
        self.control(P.HOLD_COMMAND, 7)
        self.assertFalse(observe_two_hop_physical_hold(real, self.ctx, attempt=1))
        real.velocity.update(1, 0)
        self.assertFalse(observe_two_hop_physical_hold(real, self.ctx, attempt=1))
        self.assertFalse(real.recovery_filter_hold_ready)
        real.velocity.update(0, 0)
        self.assertTrue(observe_two_hop_physical_hold(real, self.ctx, attempt=1))
        self.assertEqual(self.ad(real, 8).formation_phase, P.HOLD_READY)

    def test_start_control_anchor_to_marker_then_hop_advertisement(self):
        anchor, root, first, second = robot(0), robot(9), robot(1), robot(2)
        for node, x in ((anchor, -.5), (root, 0), (first, 1), (second, 2)):
            node.position.update(x, 0)
        nodes = (anchor, root, first, second)
        start = build_filter_formation_control(anchor, self.ctx, attempt_id=1,
                    phase=P.FORMATION_START, sequence=1, timestamp=10)
        delivered = relay_recovery_broadcast_round(nodes, {0: start}, **self.kw)
        self.assertEqual(apply_filter_formation_control(root, delivered[9], self.ctx,
                         attempt_id=1, current_time=10, timeout=1), P.FORMATION_START)
        root_ad = build_recovery_filter_broadcast(root, self.ctx, sequence=2, timestamp=10, attempt_id=1)
        delivered = relay_recovery_broadcast_round(nodes, {9: root_ad}, **self.kw)
        self.assertEqual(update_recovery_filter_hop(first, delivered[1], self.ctx, current_time=10,
                         timeout=1, max_hops=2, attempt_id=1), 1)
        first_ad = build_recovery_filter_broadcast(first, self.ctx, sequence=3, timestamp=10, attempt_id=1)
        delivered = relay_recovery_broadcast_round(nodes, {1: first_ad}, **self.kw)
        self.assertEqual(update_recovery_filter_hop(second, delivered[2], self.ctx, current_time=10,
                         timeout=1, max_hops=2, attempt_id=1), 2)
