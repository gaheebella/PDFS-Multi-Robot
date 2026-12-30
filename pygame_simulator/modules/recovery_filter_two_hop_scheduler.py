"""Experimental synchronous 2-hop Formation scheduler using real radio rounds.

The root tracks only reported nodes. Directed controls use the existing
``recovery_hop`` packet field as the intended node ID within this protocol;
the legacy one-hop protocol does not consume those packets.
"""
from collections import defaultdict
from dataclasses import replace

from .communication import RecoveryFormationPhase as Phase, RecoveryMessageType as Kind
from .communication import relay_recovery_broadcast_round
from .recovery_filter import (
    apply_filter_formation_control, build_filter_formation_control,
    update_recovery_filter_round,
)
from .recovery_filter_two_hop import (
    TwoHopRootTracker, apply_two_hop_control, authorize_hop1_relay,
    build_applied_status, relay_hop2_status, relay_root_control,
)


class TwoHopFormationScheduler:
    def __init__(self, context, *, started_at, timeout, message_timeout, stable_rounds, max_retries):
        self.context = context
        self.timeout, self.message_timeout = timeout, message_timeout
        self.stable_rounds, self.max_retries = stable_rounds, max_retries
        self.tracker = TwoHopRootTracker(context, 1, started_at=started_at, timeout=timeout,
            message_timeout=message_timeout, stable_rounds=stable_rounds, max_retries=max_retries)
        self.retries = 0
        self.sequence = 0
        self.credentials = {}
        self.known_hop2 = defaultdict(set)
        self.hop1_neighbors = defaultdict(set)

    def step(self, anchor, swarm, *, now, comm_range, line_of_sight, positions_stable=False):
        ctx, tracker = self.context, self.tracker
        if tracker.stage == 'COMPLETE' and now - tracker.started_at >= tracker.timeout:
            return 'FAILED'
        if tracker.stage != 'COMPLETE':
            tracker.timeout_step(now)
        if tracker.stage == 'FAILED_RELEASE_ACK_TIMEOUT':
            return 'FAILED'
        nodes = (anchor, *swarm)
        index = {node.robot_id: node for node in nodes}
        if len(index) != len(nodes) or ctx.root_marker_id not in index or anchor.robot_id != ctx.anchor_id:
            raise ValueError('invalid Filter root/anchor inventory')
        root = index[ctx.root_marker_id]
        if getattr(root, 'role', None) != 'MARKER' or getattr(root, 'role_branch', None) != ctx.branch_id:
            raise ValueError('invalid Filter marker')
        attempt = tracker.attempt
        participants = tuple(node for node in swarm if node.robot_id == ctx.root_marker_id or
                             (getattr(node, 'role', 'NORMAL') in ('NORMAL', 'SHEPHERD')
                              and not getattr(node, 'role_frozen', False)))
        self.sequence += 1
        sequence = self.sequence
        kwargs = dict(comm_range=comm_range, current_time=now, timeout=self.message_timeout,
                      line_of_sight=line_of_sight, anchor_id=ctx.anchor_id,
                      marker_id=ctx.root_marker_id, branch_id=ctx.branch_id,
                      filter_epoch=ctx.filter_epoch, exploration_session_id=ctx.exploration_session_id,
                      recovery_session_id=ctx.recovery_session_id, positions_stable=positions_stable)
        outgoing = defaultdict(list)
        if getattr(root, 'recovery_filter_formation_attempt_id', 0) != attempt:
            outgoing[anchor.robot_id].append(build_filter_formation_control(
                anchor, ctx, attempt_id=attempt, phase=Phase.FORMATION_START,
                sequence=sequence, timestamp=now))
        phase = {'HOLD': Phase.HOLD_COMMAND, 'COMPLETING': Phase.FORMATION_COMPLETE,
                 'ABORT': Phase.FORMATION_ABORT}.get(tracker.stage)
        if phase is not None:
            for target in sorted(tracker.expected):
                packet = build_filter_formation_control(root, ctx, attempt_id=attempt,
                                                        phase=phase, sequence=sequence, timestamp=now)
                outgoing[root.robot_id].append(replace(packet, recovery_hop=target))
        if tracker.stage == 'COMPLETE':
            outgoing[root.robot_id].append(build_filter_formation_control(
                root, ctx, attempt_id=attempt, phase=Phase.FORMATION_COMPLETE,
                sequence=sequence, timestamp=now))
        for node in participants:
            if (getattr(node, 'recovery_filter_formation_attempt_id', 0) != attempt
                    or getattr(node, 'recovery_filter_formation_session_id', None) != ctx.recovery_session_id):
                continue
            ad = build_applied_status(node, ctx, attempt=attempt, sequence=sequence, timestamp=now)
            if ad is not None:
                outgoing[node.robot_id].append(ad)
        direct = relay_recovery_broadcast_round(nodes, outgoing, **kwargs)
        for node in (anchor, *participants):
            for message in direct.get(node.robot_id, ()):
                if (message.message_type is Kind.FILTER_FORMATION_CONTROL and
                        (message.formation_phase is Phase.FORMATION_START or
                         message.recovery_hop == node.robot_id or
                         tracker.stage == 'COMPLETE' and node.robot_id == anchor.robot_id)):
                    apply_filter_formation_control(node, (message,), ctx, attempt_id=attempt,
                                                   current_time=now, timeout=self.message_timeout)
        if tracker.stage == 'DISCOVERY' and getattr(root, 'recovery_filter_formation_attempt_id', 0) == attempt:
            update_recovery_filter_round(participants, direct, ctx, current_time=now,
                                         timeout=self.message_timeout, max_hops=2, attempt_id=attempt)
        forwarded = defaultdict(list)
        for node in participants:
            credential = authorize_hop1_relay(node, ctx, attempt=attempt)
            if credential is not None:
                self.credentials[node.robot_id] = credential
            credential = self.credentials.get(node.robot_id)
            if credential is None:
                continue
            for message in direct.get(node.robot_id, ()):
                if message.message_type is Kind.FILTER_FORMATION_CONTROL:
                    relay = relay_root_control(message, ctx, relay=credential, attempt=attempt,
                                               now=now, timeout=self.message_timeout)
                    if relay is not None:
                        forwarded[node.robot_id].append(relay)
                elif message.message_type is Kind.FILTER_FORMATION:
                    if message.filter_hop == 2:
                        self.known_hop2[node.robot_id].add(message.sender_id)
                    relay = relay_hop2_status(message, ctx, relay=credential, attempt=attempt,
                                               now=now, timeout=self.message_timeout,
                                               known_hop2_ids=self.known_hop2[node.robot_id])
                    if relay is not None:
                        forwarded[node.robot_id].append(relay)
        for node in participants:
            for message in direct.get(node.robot_id, ()):
                if (message.message_type is Kind.FILTER_FORMATION and message.filter_hop == 1
                        and message.formation_attempt_id == attempt):
                    self.hop1_neighbors[node.robot_id].add(message.sender_id)
        forwarded_delivery = relay_recovery_broadcast_round(nodes, forwarded, **kwargs)
        for node in participants:
            for message in forwarded_delivery.get(node.robot_id, ()):
                if message.message_type is Kind.FILTER_CONTROL_RELAY and message.recovery_hop == node.robot_id:
                    apply_two_hop_control(node, message, ctx, attempt=attempt, now=now,
                                          timeout=self.message_timeout,
                                          direct_hop1_ids=self.hop1_neighbors[node.robot_id])
        tracker.observe(direct.get(root.robot_id, ()), now=now)
        tracker.observe(forwarded_delivery.get(root.robot_id, ()), now=now)
        if tracker.stage == 'DISCOVERY':
            tracker.stabilize()
        elif tracker.stage == 'HOLD':
            tracker.request_complete(now=now)
        elif tracker.stage == 'COMPLETING':
            tracker.finish(now=now)
        if tracker.stage == 'COMPLETE':
            return 'COMPLETE' if getattr(anchor, 'recovery_filter_formation_complete', False) else 'WAIT_ANCHOR'
        tracker.timeout_step(now)
        if tracker.stage == 'ABORT' and tracker.acks == set(tracker.expected):
            next_tracker = tracker.retry(now=now, retries_used=self.retries)
            if next_tracker is None:
                return 'FAILED'
            self.tracker = next_tracker
            self.retries += 1
            self.credentials.clear()
            self.known_hop2.clear()
            self.hop1_neighbors.clear()
        if tracker.stage == 'FAILED_RELEASE_ACK_TIMEOUT':
            return 'FAILED'
        return tracker.stage
