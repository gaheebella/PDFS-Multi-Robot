"""Session-local handoff of a stationary Junction reference."""

from dataclasses import dataclass, field
import math

import pygame

from .communication import RecoveryMessageType, is_recovery_broadcast_message_valid
from .dmlst_completion import LocalJunctionArrival, record_junction_arrival


def junction_interior_radius(center, corners, robot_radius):
    """Bound a robot-center disk by the four locally measured Junction edges."""
    distances = []
    for start, end in zip(corners, (*corners[1:], corners[0])):
        edge = end - start
        length = edge.length()
        if not length:
            return 0.0
        distances.append(edge.cross(center - start) / length)
    if min(distances) <= 0 <= max(distances):
        return 0.0
    clearance = min(map(abs, distances)) - robot_radius
    return max(0.0, math.floor(clearance * 65536) / 65536)


@dataclass
class JunctionHandoff:
    """A non-target held at a directly observed offset from the centered Anchor."""

    robot_id: int | None = None
    last_docking_progress_at: float = 0.0
    closest_distance: float = float("inf")
    settled_position: pygame.Vector2 | None = None
    reference_offset: pygame.Vector2 | None = None
    arrival_radius: float = 0.0
    next_broadcast_at: float = 0.0
    sequence: int = 0
    departed: bool = False
    center_shift: pygame.Vector2 = field(default_factory=pygame.Vector2)
    acknowledged: bool = False

    def certify(self, robot, relative_position, arrival_radius, frame_rotation, *, clearance=0.0):
        # Round down to an exactly representable float32 so encoding cannot
        # enlarge the disk proved to lie inside the original arrival circle.
        radius = math.floor((arrival_radius - relative_position.length()) * 65536) / 65536
        if radius <= clearance:
            return False
        self.settled_position = robot.position.copy()
        self.reference_offset = relative_position.rotate(frame_rotation)
        self.arrival_radius = radius
        return True

    def held(self, robot):
        return (self.settled_position is not None
                and robot.position == self.settled_position
                and robot.velocity.length_squared() == 0)


def valid_witness_message(messages, *, witness_id, current_time, timeout, anchor_id,
                          marker_id, branch_id, filter_epoch, exploration_session_id,
                          recovery_session_id):
    if witness_id is None:
        return None
    return next((packet for packet in messages
                 if packet.message_type is RecoveryMessageType.JUNCTION_WITNESS
                 and packet.sender_id == witness_id
                 and packet.origin_sender_id == anchor_id
                 and is_recovery_broadcast_message_valid(
                     packet, current_time, timeout, anchor_id=anchor_id, marker_id=marker_id,
                     branch_id=branch_id, filter_epoch=filter_epoch,
                     exploration_session_id=exploration_session_id,
                     recovery_session_id=recovery_session_id)), None)


def evaluate_witness_arrival(robot, messages, *, witness_relative_distance, defer_completion=False, **session):
    if not (getattr(robot, 'recovery_target_member', False)
            and getattr(robot, 'recovery_target_session_id', None) == session['recovery_session_id']):
        return LocalJunctionArrival(False, 'NOT_FROZEN_RECOVERY_TARGET')
    if not math.isfinite(witness_relative_distance) or witness_relative_distance < 0:
        return LocalJunctionArrival(False, 'WITNESS_NOT_DIRECTLY_OBSERVED')
    packet = valid_witness_message(messages, **session)
    if packet is None or witness_relative_distance > packet.junction_arrival_radius:
        return LocalJunctionArrival(False, 'NO_WITNESS_ARRIVAL_PROOF')
    record_junction_arrival(robot, defer_completion=defer_completion)
    return LocalJunctionArrival(True, 'DIRECT_WITNESS_AND_CENTER_BOUND', packet.sender_id)


def observe_returned_cohort(witness, anchor, robots_by_id, returned_ids, reference_offset,
                            junction_yaw, sensing_range, *, observe, line_of_sight):
    """Express the connected returned cohort in the witnessed Junction frame."""
    from collections import deque

    robots = tuple(robots_by_id[rid] for rid in sorted(returned_ids)) + (witness,)
    local_poses = {witness.robot_id: (reference_offset, witness.heading_deg - junction_yaw)}
    frontier = deque([witness.robot_id])
    while frontier:
        observer_id = frontier.popleft()
        observer = robots_by_id[observer_id]
        origin, heading = local_poses[observer_id]
        for peer in observe(observer, robots, anchor, sensing_range).neighbors:
            if peer.robot_id in local_poses or not line_of_sight(observer, robots_by_id[peer.robot_id]):
                continue
            local_poses[peer.robot_id] = (origin + peer.relative_position.rotate(heading),
                                         heading + peer.relative_heading)
            frontier.append(peer.robot_id)
    ids = tuple(rid for rid in local_poses if rid != witness.robot_id)
    return ids, tuple(local_poses[rid][0] for rid in ids)


def reclosure_candidates(context, positions, robots_by_id, branch, next_branch):
    """Find returned NORMALs still near this Junction or its closing entrance."""
    result = {}
    entrance = branch['entrance_midpoint']
    axis = branch['branch_axis'].normalize()
    tangent = branch['entrance_tangent'].normalize()
    half_width = branch['entrance_a'].distance_to(branch['entrance_b']) / 2
    for rid, position in positions.items():
        robot = robots_by_id[rid]
        if (robot.role != 'NORMAL' or getattr(robot, 'role_frozen', False)
                or getattr(robot, 'role_branch', None) not in (None, context.branch_id)
                or not robot.recovery_junction_return_complete
                or robot.recovery_target_session_id != context.session_id
                or not robot.recovery_target_member):
            continue
        if next_branch is not None:
            next_id = next_branch['id']
            next_offset = position - next_branch['entrance_midpoint']
            if (getattr(robot, 'exploration_branch_id', None) == next_id
                    or getattr(robot, 'initial_shepherd_branch_id', None) == next_id
                    or next_offset.dot(next_branch['branch_axis'].normalize()) >= 0
                    and abs(next_offset.dot(next_branch['entrance_tangent'].normalize()))
                    <= next_branch['entrance_a'].distance_to(next_branch['entrance_b']) / 2):
                continue
        offset = position - entrance
        if (position.length() <= entrance.length() + half_width
                or abs(offset.dot(axis)) <= half_width and abs(offset.dot(tangent)) <= half_width):
            result[rid] = position
    return result


def filter_context_matches_recovery(filter_context, recovery_context):
    """Match the Filter by its session, Branch, Marker and exploration identity."""
    return (
        filter_context is not None
        and (filter_context.recovery_session_id, filter_context.branch_id,
             filter_context.root_marker_id, filter_context.exploration_session_id,
             filter_context.anchor_id)
        == (recovery_context.session_id, recovery_context.branch_id,
            recovery_context.root_id, recovery_context.exploration_session_id,
            recovery_context.anchor_id)
    )


def clear_finished_recovery(context, robots, caches, *, preserve_session_id=None):
    """Retire only facts owned by the Recovery session that just reclosed."""
    scope_fields = (
        'dmlst_session_id', 'dmlst_recruitment_session_id', 'recovery_target_session_id',
        'recovery_marking_session_id', 'recovery_filter_session_id', 'recovery_rmm_session_id',
        'recovery_filter_formation_session_id', 'recovery_filter_finalized_session_id',
        'recovery_recruitment_session_id', 'conditional_recruitment_session_id', 'recovery_start_session_id',
        'recovery_initial_shepherd_session_id', 'recovery_boundary_session_id',
        'recovery_status_session_id',
    )
    for robot in robots:
        if not any(getattr(robot, name, None) == context.session_id for name in scope_fields):
            continue
        if getattr(robot, 'dmlst_session_id', None) not in (None, context.session_id):
            continue
        if getattr(robot, 'recovery_target_session_id', None) == context.session_id:
            robot.recovery_target_basis = frozenset()
        robot.reset_dmlst_recovery(
            preserve_recovery_session_id=preserve_session_id,
            preserve_recruitment=(preserve_session_id is not None
                                  and robot.dmlst_recruitment_session_id == preserve_session_id),
        )
    for cache in caches:
        for receiver_id, inbox in tuple(cache.items()):
            for key, packet in tuple(inbox.items()):
                if (getattr(packet, 'recovery_session_id', None) == context.session_id
                        and getattr(packet, 'branch_id', None) == context.branch_id):
                    del inbox[key]
            if not inbox:
                del cache[receiver_id]
