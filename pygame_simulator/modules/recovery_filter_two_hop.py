"""Independent two-hop Filter message relay and root-local confirmation.

Only already received one-hop packets are relayed.  The root tracker counts
observed origins, never the simulator inventory; discovery completeness is not
established by this protocol.  This module is not wired into the main loop.
"""
from dataclasses import dataclass, replace

from .communication import (
    RecoveryBroadcastMessage, RecoveryFormationPhase as Phase, RecoveryMessageType as Kind,
    build_recovery_broadcast, is_recovery_broadcast_message_valid,
)
from .recovery_filter import apply_filter_formation_control, build_recovery_filter_broadcast


def _valid(message, context, attempt, now, timeout):
    return (isinstance(message, RecoveryBroadcastMessage)
            and is_recovery_broadcast_message_valid(
                message, now, timeout, anchor_id=context.anchor_id,
                marker_id=context.root_marker_id, branch_id=context.branch_id,
                filter_epoch=context.filter_epoch,
                exploration_session_id=context.exploration_session_id,
                recovery_session_id=context.recovery_session_id,
                formation_attempt_id=attempt))


@dataclass(frozen=True)
class Hop1Relay:
    relay_id: int
    context: object
    attempt: int


def authorize_hop1_relay(robot, context, *, attempt):
    """Capture an attempt's validated Hop-1 identity, including for abort ACKs."""
    if (getattr(robot, 'robot_id', None) in (context.anchor_id, context.root_marker_id)
            or not getattr(robot, 'recovery_filter_active', False)
            or not getattr(robot, 'recovery_filter_hop_valid', False)
            or getattr(robot, 'recovery_filter_hop', None) != 1
            or getattr(robot, 'recovery_filter_branch_id', None) != context.branch_id
            or getattr(robot, 'recovery_filter_session_id', None) != context.recovery_session_id
            or getattr(robot, 'recovery_filter_epoch', None) != context.filter_epoch
            or getattr(robot, 'recovery_filter_root_marker_id', None) != context.root_marker_id
            or getattr(robot, 'recovery_filter_formation_attempt_id', None) != attempt):
        return None
    return Hop1Relay(robot.robot_id, context, attempt)


def relay_root_control(message, context, *, relay, attempt, now, timeout):
    """Hop 1 forwards a directly received Marker control, retaining its age."""
    if (not isinstance(relay, Hop1Relay) or relay.context != context or relay.attempt != attempt
            or not _valid(message, context, attempt, now, timeout)
            or message.message_type is not Kind.FILTER_FORMATION_CONTROL
            or message.sender_id != context.root_marker_id
            or message.formation_phase not in (Phase.HOLD_COMMAND, Phase.FORMATION_COMPLETE,
                                               Phase.FORMATION_ABORT)):
        return None
    return build_recovery_broadcast(**{
        **message.__dict__, 'sender_id': relay.relay_id,
        'message_type': Kind.FILTER_CONTROL_RELAY,
        'origin_sender_id': context.root_marker_id,
    })


def apply_two_hop_control(robot, message, context, *, attempt, now, timeout,
                          direct_hop1_ids):
    """Apply a directly received relay only to this attempt's Hop 2 member.

    ``direct_hop1_ids`` is the receiver's fresh, validated one-hop neighbor
    evidence, not a global inventory.  Hop 3 cannot process or forward it.
    """
    if (not _valid(message, context, attempt, now, timeout)
            or message.message_type is not Kind.FILTER_CONTROL_RELAY
            or message.origin_sender_id != context.root_marker_id
            or message.sender_id not in direct_hop1_ids
            or getattr(robot, 'recovery_filter_hop', None) != 2
            or getattr(robot, 'recovery_filter_formation_attempt_id', None) != attempt
            or getattr(robot, 'recovery_filter_formation_session_id', None) != context.recovery_session_id):
        return None
    order = {Phase.HOLD_COMMAND: 1, Phase.FORMATION_COMPLETE: 2, Phase.FORMATION_ABORT: 3}
    rank = order.get(message.formation_phase)
    previous = getattr(robot, '_two_hop_control_state', None)
    if rank is None or (previous is not None and previous[:2] == (context.recovery_session_id, attempt)
                        and (message.sequence <= previous[2] or rank < previous[3])):
        return None
    if (message.formation_phase is Phase.FORMATION_COMPLETE
            and (previous is None or previous[:2] != (context.recovery_session_id, attempt)
                 or previous[3] != 1 or not getattr(robot, 'recovery_filter_formation_hold', False)
                 or not getattr(robot, 'recovery_filter_hold_physics_observed', False)
                 or not getattr(robot, 'recovery_filter_hold_ready', False))):
        return None
    # Normalize an already validated relay only for the existing local state
    # transition; it is never transmitted as a direct Marker packet.
    normalized = replace(message, sender_id=context.root_marker_id,
                         message_type=Kind.FILTER_FORMATION_CONTROL,
                         origin_sender_id=None)
    accepted = apply_filter_formation_control(robot, (normalized,), context,
                                               attempt_id=attempt, current_time=now, timeout=timeout)
    if accepted is not None:
        robot._two_hop_control_state = (context.recovery_session_id, attempt, message.sequence, rank)
    return accepted


def relay_hop2_status(message, context, *, relay, attempt, now, timeout,
                      known_hop2_ids):
    """Forward an actually received Hop 2 status or its post-abort ACK."""
    if (not isinstance(relay, Hop1Relay) or relay.context != context or relay.attempt != attempt
            or message is None or not _valid(message, context, attempt, now, timeout)
            or message.message_type is not Kind.FILTER_FORMATION
            or message.sender_id not in known_hop2_ids
            or not (message.filter_hop == 2 or
                    (message.filter_hop is None and message.formation_phase is Phase.RELEASE_ACK))):
        return None
    return build_recovery_broadcast(**{
        **message.__dict__, 'sender_id': relay.relay_id, 'message_type': Kind.FILTER_STATUS_RELAY,
        'origin_sender_id': message.sender_id,
    })


def build_applied_status(robot, context, *, attempt, sequence, timestamp):
    """Advertise COMPLETE only after this node has actually applied it."""
    packet = build_recovery_filter_broadcast(robot, context, sequence=sequence,
                                             timestamp=timestamp, attempt_id=attempt)
    if (packet is not None and getattr(robot, 'recovery_filter_formation_complete', False)
            and getattr(robot, 'recovery_filter_formation_attempt_id', None) == attempt
            and getattr(robot, 'recovery_filter_formation_session_id', None) == context.recovery_session_id):
        packet = replace(packet, formation_phase=Phase.FORMATION_COMPLETE)
    return packet


def observe_two_hop_physical_hold(robot, context, *, attempt):
    """Call after physics; READY requires two observations and actual rest."""
    if (getattr(robot, 'recovery_filter_hop', None) != 2
            or getattr(robot, 'recovery_filter_formation_session_id', None) != context.recovery_session_id
            or getattr(robot, 'recovery_filter_formation_attempt_id', None) != attempt
            or not getattr(robot, 'recovery_filter_formation_hold', False)):
        return False
    if not getattr(robot, 'recovery_filter_hold_physics_observed', False):
        robot.recovery_filter_hold_physics_observed = True
        return False
    position = getattr(robot, 'recovery_filter_hold_position', None)
    if (position is None or robot.position.distance_to(position) > 1e-6
            or any(getattr(robot, field).length_squared() > 1e-12
                   for field in ('velocity', 'acceleration', 'commanded_velocity', 'observed_velocity'))):
        return False
    robot.recovery_filter_hold_ready = True
    robot.recovery_filter_formation_phase = int(Phase.HOLD_READY)
    return True


class TwoHopRootTracker:
    """Root-local observed members, HOLD confirmations, and abort ACKs."""

    def __init__(self, context, attempt, *, started_at, timeout, stable_rounds, max_retries,
                 message_timeout=None):
        if (type(attempt) is not int or attempt < 1 or timeout <= 0
                or type(stable_rounds) is not int or stable_rounds < 1
                or type(max_retries) is not int or max_retries < 0):
            raise ValueError('invalid formation attempt settings')
        self.context, self.attempt = context, attempt
        self.started_at, self.timeout = started_at, timeout
        self.message_timeout = timeout if message_timeout is None else message_timeout
        if self.message_timeout <= 0:
            raise ValueError('invalid message timeout')
        self.stable_required, self.max_retries = stable_rounds, max_retries
        self.stage = 'DISCOVERY'
        self.hop1 = set()
        self.discovered = set()
        self.expected = frozenset()
        self.ready = set()
        self.acks = set()
        self.applied = set()
        self._sequences = {}
        self._last_seen = {}
        self._paths = {}
        self._last_members = None
        self._round_members = set()
        self._stable = 0

    def observe(self, inbox, *, now):
        """Only fresh directly received/relayed origin status contributes."""
        for m in tuple(inbox):
            if not _valid(m, self.context, self.attempt, now, self.message_timeout):
                continue
            if m.message_type is Kind.FILTER_FORMATION and (
                    m.filter_hop == 1 or (m.sender_id in self.hop1 and
                    m.filter_hop is None and m.formation_phase is Phase.RELEASE_ACK)):
                origin, hop = m.sender_id, 1
                self.hop1.add(origin)
            elif (m.message_type is Kind.FILTER_STATUS_RELAY and m.sender_id in self.hop1
                  and m.origin_sender_id not in (None, self.context.anchor_id, self.context.root_marker_id)
                  and (m.filter_hop == 2 or (m.filter_hop is None and m.formation_phase is Phase.RELEASE_ACK))):
                origin, hop = m.origin_sender_id, 2
            else:
                continue
            if origin in (self.context.anchor_id, self.context.root_marker_id):
                continue
            previous = self._sequences.get(origin)
            if previous is not None and m.sequence <= previous:
                continue
            self._sequences[origin] = m.sequence
            self._last_seen[origin] = m.timestamp
            if hop == 2:
                self._paths[origin] = m.sender_id
            if self.stage == 'DISCOVERY' and m.filter_hop == hop and m.formation_phase in (Phase.FORMATION_READY, Phase.HOLD_READY):
                self.discovered.add(origin)
                self._round_members.add(origin)
            elif self.stage == 'HOLD' and origin in self.expected:
                if m.formation_phase is Phase.HOLD_READY:
                    self.ready.add(origin)
                else:
                    self.ready.discard(origin)
            elif self.stage == 'COMPLETING' and origin in self.expected:
                if m.formation_phase is Phase.FORMATION_COMPLETE:
                    self.applied.add(origin)
                else:
                    self.applied.discard(origin)
            elif self.stage == 'ABORT' and origin in self.expected and m.formation_phase is Phase.RELEASE_ACK:
                self.acks.add(origin)

    def stabilize(self):
        if self.stage != 'DISCOVERY':
            return False
        current = frozenset(self._round_members)
        self._round_members.clear()
        if not current or not self.hop1.intersection(current):
            self._stable, self._last_members = 0, None
            return False
        self._stable = self._stable + 1 if current == self._last_members else 1
        self._last_members = current
        if self._stable >= self.stable_required:
            self.expected = current
            self.discovered = set(current)
            self.stage = 'HOLD'
            return True
        return False

    def _fresh(self, now):
        return (all(0 <= now - self._last_seen.get(node, float('-inf')) <= self.message_timeout
                    for node in self.expected)
                and all(node not in self._paths or self._paths[node] in self.expected
                        and 0 <= now - self._last_seen.get(self._paths[node], float('-inf')) <= self.message_timeout
                        for node in self.expected))

    def hold_ready(self, *, now):
        return (self.stage == 'HOLD' and bool(self.expected) and self.ready == set(self.expected)
                and self._fresh(now))

    def request_complete(self, *, now):
        if not self.hold_ready(now=now):
            return False
        self.stage = 'COMPLETING'
        return True

    def complete(self, *, now):
        return (self.stage == 'COMPLETING' and bool(self.expected)
                and self.applied == set(self.expected) and self._fresh(now))

    def finish(self, *, now):
        if not self.complete(now=now):
            return False
        self.stage = 'COMPLETE'
        return True

    def timeout_step(self, now):
        if now - self.started_at < self.timeout:
            return False
        if self.stage in ('DISCOVERY', 'HOLD', 'COMPLETING'):
            if self.stage == 'DISCOVERY':
                self.expected = frozenset(self.discovered)
            self.stage, self.started_at = 'ABORT', now
            return True
        if self.stage == 'ABORT' and self.acks != set(self.expected):
            self.stage = 'FAILED_RELEASE_ACK_TIMEOUT'
        return False

    def retry(self, *, now, retries_used):
        if (self.stage != 'ABORT' or self.acks != set(self.expected)
                or retries_used >= self.max_retries or not 0 <= now - self.started_at < self.timeout
                or not self._fresh(now)):
            return None
        return TwoHopRootTracker(self.context, self.attempt + 1, started_at=now,
                                 timeout=self.timeout, stable_rounds=self.stable_required,
                                 max_retries=self.max_retries, message_timeout=self.message_timeout)
