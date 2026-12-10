from dataclasses import dataclass
import math
import struct

from .robot_fsm import (
    RobotMode,
    BacktrackingPhase,
    RecruitmentInformation,
)


# =========================================================
# Legacy Individual Robot Information
# =========================================================

@dataclass(frozen=True)
class RobotHopInformation:
    """Compatibility type retained while receivers migrate to local messages."""

    robot_id: int
    hop: float
    visible_from_anchor: bool
    is_behind_anchor: bool


# =========================================================
# Fixed-size Broadcast Messages
# =========================================================

@dataclass(frozen=True)
class AnchorBroadcastMessage:
    """Anchor-wide task state; its payload does not scale with robot count."""

    session_id: int
    sequence: int
    timestamp: float
    mode: RobotMode
    phase: BacktrackingPhase
    max_hop: int


@dataclass(frozen=True)
class NeighborBroadcastMessage:
    """A robot's fixed-size, locally computed distributed-state message."""

    sender_id: int
    session_id: int
    sequence: int
    timestamp: float
    hop: float
    anchor_relative_x: float
    anchor_relative_y: float
    anchor_relative_heading: float
    pose_valid: bool


# Network byte order makes the packet layout and size deterministic on every host.
# uint32 sender/session/sequence + float64 timestamp + four float32 values + uint8 flag
_NEIGHBOR_BROADCAST_FORMAT = "!IIIdffffB"
NEIGHBOR_BROADCAST_SIZE = struct.calcsize(_NEIGHBOR_BROADCAST_FORMAT)


def serialize_neighbor_broadcast(
    message: NeighborBroadcastMessage,
) -> bytes:
    """Encode a NeighborBroadcastMessage into its 37-byte wire representation."""

    return struct.pack(
        _NEIGHBOR_BROADCAST_FORMAT,
        message.sender_id,
        message.session_id,
        message.sequence,
        message.timestamp,
        message.hop,
        message.anchor_relative_x,
        message.anchor_relative_y,
        message.anchor_relative_heading,
        int(message.pose_valid),
    )


def deserialize_neighbor_broadcast(
    payload: bytes,
) -> NeighborBroadcastMessage:
    """Decode exactly one fixed-size NeighborBroadcastMessage packet."""

    if len(payload) != NEIGHBOR_BROADCAST_SIZE:
        raise ValueError(
            "invalid NeighborBroadcastMessage payload size: "
            f"expected {NEIGHBOR_BROADCAST_SIZE}, got {len(payload)}"
        )

    (
        sender_id,
        session_id,
        sequence,
        timestamp,
        hop,
        anchor_relative_x,
        anchor_relative_y,
        anchor_relative_heading,
        pose_valid,
    ) = struct.unpack(_NEIGHBOR_BROADCAST_FORMAT, payload)

    return NeighborBroadcastMessage(
        sender_id=sender_id,
        session_id=session_id,
        sequence=sequence,
        timestamp=timestamp,
        hop=hop,
        anchor_relative_x=anchor_relative_x,
        anchor_relative_y=anchor_relative_y,
        anchor_relative_heading=anchor_relative_heading,
        pose_valid=bool(pose_valid),
    )


# =========================================================
# Message Validation and Sequence
# =========================================================

def is_message_valid(
    message,
    current_time,
    timeout,
    session_id=None,
    sequence=None,
):

    if message is None:
        return False

    if session_id is not None and message.session_id != session_id:
        return False

    if sequence is not None and message.sequence != sequence:
        return False

    elapsed_time = current_time - message.timestamp
    return 0.0 <= elapsed_time <= timeout


def is_new_message(
    incoming_message,
    previous_message,
):

    if incoming_message is None:
        return False

    if previous_message is None:
        return True

    incoming_key = (
        incoming_message.session_id,
        incoming_message.sequence,
    )
    previous_key = (
        previous_message.session_id,
        previous_message.sequence,
    )
    return incoming_key > previous_key


# =========================================================
# Individual Recruitment and Neighbor State
# =========================================================

def get_own_recruitment_info(
    robot_id,
    message,
    current_time,
    timeout,
):
    """Read locally advertised information; Anchor messages carry no robot list."""

    if not isinstance(message, NeighborBroadcastMessage):
        return RecruitmentInformation()

    if message.sender_id != robot_id or not is_message_valid(
        message,
        current_time,
        timeout,
    ):
        return RecruitmentInformation()

    return RecruitmentInformation(
        hop=message.hop,
        visible_from_anchor=False,
        is_behind_anchor=False,
        is_valid=(
            message.pose_valid
            and math.isfinite(message.hop)
            and message.hop >= 1
        ),
    )


def get_neighbor_hop_information(
    message,
    current_time,
    timeout,
    session_id=None,
    sequence=None,
):
    """Return valid neighbor Hop values from fixed-size local broadcasts."""

    if isinstance(message, NeighborBroadcastMessage):
        candidates = (message,)
    elif isinstance(message, dict):
        candidates = message.values()
    elif message is None or isinstance(message, AnchorBroadcastMessage):
        candidates = ()
    else:
        candidates = message

    neighbor_hops = {}
    for message in candidates:
        if not isinstance(message, NeighborBroadcastMessage):
            continue
        if not is_message_valid(
            message,
            current_time,
            timeout,
            session_id,
            sequence,
        ):
            continue
        if not (1 <= message.hop < float("inf")):
            continue

        previous = neighbor_hops.get(message.sender_id)
        if previous is None or message.hop < previous:
            neighbor_hops[message.sender_id] = message.hop

    return neighbor_hops


# =========================================================
# Anchor Common Broadcast Generation
# =========================================================

def build_anchor_broadcast(
    observation,
    hops,
    session_id,
    sequence,
    current_time,
    mode,
    phase,
    max_hop,
):
    """Build the common Anchor packet.

    ``observation`` and ``hops`` remain accepted temporarily so existing callers
    can migrate independently; neither is serialized into the packet.
    """

    del observation, hops
    return AnchorBroadcastMessage(
        session_id=session_id,
        sequence=sequence,
        timestamp=current_time,
        mode=mode,
        phase=phase,
        max_hop=max_hop,
    )


def build_neighbor_broadcast(
    sender_id,
    session_id,
    sequence,
    current_time,
    hop,
    anchor_relative_x,
    anchor_relative_y,
    anchor_relative_heading,
    pose_valid,
):
    """Build one robot's fixed-size local-state packet."""

    return NeighborBroadcastMessage(
        sender_id=sender_id,
        session_id=session_id,
        sequence=sequence,
        timestamp=current_time,
        hop=hop,
        anchor_relative_x=anchor_relative_x,
        anchor_relative_y=anchor_relative_y,
        anchor_relative_heading=anchor_relative_heading,
        pose_valid=pose_valid,
    )


# =========================================================
# Broadcast Relay
# =========================================================

def relay_broadcast_round(
    anchor,
    robots,
    anchor_message,
    comm_range,
    current_time,
    timeout,
):
    """Relay the Anchor's common task message only."""

    participants = [
        robot for robot in robots
        if robot.robot_id != anchor.robot_id
    ]
    transmitters = []

    if is_message_valid(anchor_message, current_time, timeout):
        transmitters.append((anchor, anchor_message))

    for robot in participants:
        message = robot.latest_anchor_message
        if is_message_valid(message, current_time, timeout):
            transmitters.append((robot, message))

    received_ids = set()
    for receiver in participants:
        newest_message = None
        for sender, message in transmitters:
            if sender.robot_id == receiver.robot_id:
                continue
            if (sender.position - receiver.position).length() > comm_range:
                continue
            if is_new_message(message, newest_message):
                newest_message = message

        if newest_message is None:
            continue
        if receiver.receive_anchor_broadcast(
            newest_message,
            current_time,
            timeout,
        ):
            received_ids.add(receiver.robot_id)

    return received_ids


def relay_neighbor_broadcast_round(
    robots,
    outgoing_messages,
    comm_range,
    current_time,
    timeout,
    session_id=None,
    sequence=None,
):
    """Deliver local broadcasts by range, separately from the Anchor relay.

    The return value maps receiver IDs to valid neighboring packets received in
    this round. Robot instances own persistence and sequence replacement.
    """

    transmitters = [
        (robot, outgoing_messages.get(robot.robot_id))
        for robot in robots
    ]
    deliveries = {}
    for receiver in robots:
        received = []
        for sender, message in transmitters:
            if sender.robot_id == receiver.robot_id:
                continue
            if not isinstance(message, NeighborBroadcastMessage):
                continue
            if not is_message_valid(
                message,
                current_time,
                timeout,
                session_id,
                sequence,
            ):
                continue
            if (sender.position - receiver.position).length() <= comm_range:
                received.append(message)
        deliveries[receiver.robot_id] = tuple(received)

    return deliveries
