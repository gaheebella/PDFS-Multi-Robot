"""Session-local handoff of a stationary Junction reference."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import TYPE_CHECKING

import pygame

from .anchor_control import RecoveryAnchorMotion
from .communication import RecoveryMessageType, is_recovery_broadcast_message_valid
from .dmlst_completion import LocalJunctionArrival, record_junction_arrival


if TYPE_CHECKING:
    from .centralized_bfs_runtime import CentralizedBFSRuntime
    from .dfs_logic import DMLSTRecoveryContext
    from .dmlst_completion import RecoveryCompletionLedger
    from .recovery_boundary import RecoveryBoundaryContext
    from .recovery_filter import RecoveryFilterContext
    from .recovery_filter_two_hop_scheduler import TwoHopFormationScheduler
    from .recovery_run_metrics import RecoveryRunMetrics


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


@dataclass
class DMLSTInitializationRuntime:
    context: object
    started_at: float
    stage: str = 'BFS'
    stable_rounds: int = 0
    failure: str | None = None
    last_report: tuple | None = None
    discovery_outside_ids: frozenset[int] = frozenset()
    discovery_unknown_ids: frozenset[int] = frozenset()
    participant_scope_verified: bool = False
    allow_unverified_scope_recovery: bool = False


@dataclass
class BranchRecoverySession:
    """Recovery protocol state, retained from the terminal event through reclosure."""

    junction_id: str
    branch_state: dict = field(default_factory=dict)
    branch_geometry: dict = field(default_factory=dict)
    junction_reference_yaw_deg: float | None = None
    recovery_complete: bool = False
    reclosure_complete: bool = False
    retired: bool = False
    transferred_to_global_session_id: int | None = None
    opened_guard_ids: frozenset[int] = frozenset()
    target_membership: dict[int, frozenset[str]] = field(default_factory=dict)
    metrics: RecoveryRunMetrics | None = None
    reclosure_corrections: dict = field(default_factory=dict)
    dmlst_runtime: DMLSTInitializationRuntime | None = None
    bfs_runtime: CentralizedBFSRuntime | None = None
    live_recovery_filter_context: RecoveryFilterContext | None = None
    live_recovery_marking_context: DMLSTRecoveryContext | None = None
    live_recovery_filter_attempt: int | None = None
    bfs_commands: dict = field(default_factory=dict)
    dmlst_stop_ids: set[int] = field(default_factory=set)
    dmlst_stationary_positions: dict = field(default_factory=dict)
    dmlst_recruitment_context: DMLSTRecoveryContext | None = None
    dmlst_recruitment_received: dict = field(default_factory=dict)
    dmlst_recruitment_sequence: int = 0
    dmlst_recruitment_started_at: float | None = None
    dmlst_recruitment_last_change_at: float | None = None
    dmlst_recovery_motion_decisions: dict = field(default_factory=dict)
    dmlst_recovery_last_status: tuple | None = None
    dmlst_recovery_started_at: float | None = None
    dmlst_recovery_last_progress_at: float | None = None
    dmlst_rng: random.Random = field(default_factory=random.Random)
    dmlst_initial_hold_started_at: float | None = None
    dmlst_initial_hold_positions: dict = field(default_factory=dict)
    dmlst_initial_hold_duration: float = 0.5
    dmlst_initial_hold_timeout: float = 5.0
    dmlst_initial_hold_deadline: float | None = None
    recovery_initial_recruitment_started_at: float | None = None
    recovery_initial_recruitment_deadline: float | None = None
    recovery_initial_recruitment_last_ids: frozenset[int] = frozenset()
    recovery_initial_recruitment_stable_rounds: int = 0
    recovery_initial_recruitment_required_rounds: int = 3
    recovery_initial_hold_started_at: float | None = None
    recovery_initial_hold_positions: dict = field(default_factory=dict)
    recovery_initial_hold_deadline: float | None = None
    recovery_initial_hold_physics_observed: bool = False
    recovery_initial_hold_ready_session_id: int | None = None
    recovery_initial_recruitment_last_diagnostic_sequence: int = -1
    recovery_filter_context: RecoveryFilterContext | None = None
    recovery_filter_sequence: int = 0
    recovery_filter_received: dict = field(default_factory=dict)
    recovery_filter_last_report: object | None = None
    recovery_filter_formation_complete: bool = False
    recovery_filter_formation_last_membership: frozenset[int] | None = None
    recovery_filter_formation_stable_rounds: int = 0
    recovery_filter_formation_required_rounds: int = 3
    recovery_filter_formation_attempt_id: int = 0
    two_hop_formation: TwoHopFormationScheduler | None = None
    recovery_filter_formation_started_at: float | None = None
    recovery_filter_formation_control_sequence: int = 0
    recovery_filter_formation_expected_ids: frozenset[int] = frozenset()
    recovery_filter_formation_hold_sent: bool = False
    recovery_filter_formation_abort_sent: bool = False
    recovery_filter_formation_release_expected_ids: frozenset[int] = frozenset()
    recovery_filter_formation_retry_count: int = 0
    recovery_filter_formation_last_hold_diagnostic: tuple | None = None
    recovery_filter_formation_release_started_at: float | None = None
    recovery_marking_context: DMLSTRecoveryContext | None = None
    recovery_marking_sequence: int = 0
    recovery_marking_next_broadcast_at: float | None = None
    recovery_marking_received: dict = field(default_factory=dict)
    recovery_marking_rmm_terminated: bool = False
    recovery_marking_return_yaw_deg: float | None = None
    recovery_start_sequence: int = 0
    recovery_start_sent_count: int = 0
    recovery_start_next_broadcast_at: float | None = None
    recovery_start_received: dict = field(default_factory=dict)
    recovery_start_ack_received: dict = field(default_factory=dict)
    recovery_start_acknowledged: bool = False
    recovery_anchor_return_phase: str = 'INACTIVE'
    recovery_jam_sequence: int = 0
    recovery_jam_next_broadcast_at: float | None = None
    recovery_jam_received: dict = field(default_factory=dict)
    recovery_status_received: dict = field(default_factory=dict)
    recovery_completion_ledger: RecoveryCompletionLedger | None = None
    recovery_reclosure_authorized: bool = False
    recovery_reclosure_slots: dict = field(default_factory=dict)
    dmlst_recovery_runtime_active: bool = False
    recovery_state_sequence: int = 0
    recovery_state_next_broadcast_at: float | None = None
    recovery_state_received: dict = field(default_factory=dict)
    recovery_state_deliveries: dict = field(default_factory=dict)
    recovery_boundary_context: RecoveryBoundaryContext | None = None
    static_boundary_formation_started_at: float | None = None
    filter_recruitment_received: dict = field(default_factory=dict)
    filter_recruitment_sequence: int = 0
    filter_recruitment_started_at: float | None = None
    filter_recruitment_last_change_at: float | None = None
    recovery_next_opened_branch: str | None = None
    recovery_selected_branch_id: str | None = None
    recovery_center_corners: tuple[pygame.Vector2, ...] | None = None
    recovery_center_arrival_radius: float = 0.0
    recovery_anchor_motion: RecoveryAnchorMotion = field(default_factory=RecoveryAnchorMotion)
    recovery_reclosure_branch_id: str | None = None
    junction_handoff: JunctionHandoff = field(default_factory=JunctionHandoff)
    attempted_witness_ids: set[int] = field(default_factory=set)
    parallel_recovery_failure: str | None = None
    initial_backtracking_shepherd_ids: set[int] = field(default_factory=set)
    transferred_to_parent_session_id: int | None = None
    parent_link_child: str | None = None
    parent_link_ids: frozenset[int] = frozenset()
    parent_link_relay_ids: frozenset[int] = frozenset()
    parent_link_blocked: str | None = None
    parent_link_departed: bool = False
    observed_branch_ids: frozenset[int] = frozenset()

    @property
    def key(self):
        context = self.recovery_marking_context
        return (self.junction_id, context.branch_id, context.session_id)

    @property
    def session_id(self):
        context = self.recovery_marking_context
        return context.session_id if context is not None else None

    @property
    def initial_boundary_ids(self):
        return self.bfs_runtime.initial_boundary_ids if self.bfs_runtime is not None else frozenset()

    @property
    def initial_boundary_created(self):
        return self.initial_boundary_created_at is not None

    @property
    def initial_boundary_created_at(self):
        return self.bfs_runtime.initial_boundary_created_at if self.bfs_runtime is not None else None

    @property
    def static_boundary_ids(self):
        return self.bfs_runtime.static_boundary_ids if self.bfs_runtime is not None else frozenset()

    @property
    def static_boundary_hold_active(self):
        return bool(self.static_boundary_ids)

    def ready_to_start_boundary_recovery(self, robots_by_id, *, current_time):
        """Require an initialized Branch tree and a physically held first Boundary."""
        runtime = self.bfs_runtime
        initialization = self.dmlst_runtime
        boundary_ids = self.initial_boundary_ids
        # The creation step zeros the commands. Confirm the hold after that physics step.
        created_at = self.initial_boundary_created_at
        if (self.retired or self.recovery_complete or self.transferred_to_global_session_id is not None
                or self.parallel_recovery_failure is not None or self.dmlst_recovery_runtime_active
                or self.dmlst_recovery_started_at is not None or not self.recovery_start_acknowledged
                or runtime is None or not runtime.uses_constraint_tree or runtime.moving_root
                or initialization is None or initialization.failure is not None
                or initialization.stage not in ('READY', 'READY_UNVERIFIED_EXPERIMENT')
                or initialization.context != runtime.context or self.recovery_marking_context != runtime.context
                or not runtime.matches_completion_ledger(self.recovery_completion_ledger)
                or created_at is None or not boundary_ids
                or boundary_ids != self.static_boundary_ids or not boundary_ids <= runtime.target_ids
                or current_time <= created_at):
            return False

        context = runtime.context
        snapshot = runtime.tree.snapshot
        marker = robots_by_id.get(context.root_id)
        if (marker is None or marker.role != 'MARKER' or marker.role_branch != context.branch_id
                or snapshot is None
                or (snapshot.recovery_session_id, snapshot.branch_id, snapshot.root_id)
                != (context.session_id, context.branch_id, context.root_id)):
            return False

        for rid in boundary_ids:
            robot = robots_by_id.get(rid)
            if (robot is None or not robot.recovery_boundary_static_hold
                    or not robot.recovery_boundary_active
                    or robot.recovery_boundary_session_id != context.session_id
                    or robot.recovery_boundary_branch_id != context.branch_id
                    or not robot.recovery_target_member
                    or robot.recovery_target_session_id != context.session_id
                    or robot.position != robot.previous_position
                    or robot.velocity.length_squared() != 0
                    or robot.acceleration.length_squared() != 0
                    or robot.filtered_acceleration.length_squared() != 0
                    or robot.observed_velocity.length_squared() != 0
                    or robot.commanded_velocity.length_squared() != 0
                    or robot.dmlst_command_velocity_local.length_squared() != 0
                    or getattr(robot, 'angular_velocity', 0.0) != 0
                    or robot.heading_turn_target_deg is not None):
                return False
        return True

    def motion_ids(self):
        """Own Tree participants through safe exit, plus the held Junction reference."""
        if self.retired:
            return set()
        ids = {self.recovery_marking_context.root_id, *self.reclosure_corrections}
        if self.parent_link_child is not None and self.bfs_runtime is None:
            ids.update(self.parent_link_ids)
        if self.junction_handoff.robot_id is not None and not (
                self.junction_handoff.departed and self.recovery_complete):
            ids.add(self.junction_handoff.robot_id)
        if self.bfs_runtime is not None:
            ids.update(self.bfs_runtime.active_ids | self.bfs_runtime.junction_approach_ids | self.static_boundary_ids)
        return ids


def recovery_motion_owners(sessions, robots):
    """Map each physical controller to the globally allocated Recovery session ID."""
    live = {session.session_id: session for session in sessions.values()
            if not session.retired}
    owners = {}

    def claim(robot_id, session_id):
        if owners.setdefault(robot_id, session_id) != session_id:
            raise ValueError(f'Robot {robot_id} has conflicting Recovery motion owners')

    for session_id, session in live.items():
        for robot_id in session.motion_ids():
            claim(robot_id, session_id)
    for robot in robots:
        if getattr(robot, 'recovery_boundary_static_hold', False) and robot.recovery_boundary_session_id is not None:
            claim(robot.robot_id, robot.recovery_boundary_session_id)
        for active, session_id in (
            (robot.dmlst_active, robot.dmlst_session_id),
            (robot.recovery_initial_shepherd_hold, robot.recovery_initial_shepherd_session_id),
            (robot.recovery_filter_formation_hold, robot.recovery_filter_formation_session_id),
            (robot.conditional_recruitment_active, robot.conditional_recruitment_session_id),
        ):
            if active and session_id in live:
                session = live[session_id]
                if (session.recovery_completion_ledger is not None
                        and robot.robot_id in session.recovery_completion_ledger.arrived_ids):
                    continue
                claim(robot.robot_id, session_id)
    return owners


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
        if getattr(robot, 'recovery_boundary_static_hold', False):
            continue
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
