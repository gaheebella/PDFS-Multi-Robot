"""Anchor-rooted final return and the ownership handoff from Branch Recovery."""

from dataclasses import dataclass, field
import math

import pygame

from .utils import simulation_event
from . import single_junction_sph_dfs_environment as environment
from .anchor_control import corridor_centering_speed, stop_anchor
from .backtracking_shepherd import release_robot_to_normal
from .centralized_bfs_recovery import validate_constraint_tree_snapshot
from .centralized_bfs_runtime import CentralizedBFSRuntime
from .communication import GlobalRecoveryMessage, broadcast_global_recovery_round, is_global_recovery_message_valid
from .config import GLOBAL_RECOVERY_ANCHOR_MAX_SPEED, RECOVERY_MARKING_BROADCAST_INTERVAL, WALL_CONTACT_RADIUS
from .dmlst_completion import BaseReturnLedger
from .perception import lidar_range_at_local_angle
from .recovery_boundary import stop_static_boundary_motion
from .robot_fsm import GlobalNavigationPhase, GlobalRecoveryPhase, RecoveryNavigationPhase, RobotMode, TreeState


@dataclass(frozen=True)
class GlobalRecoveryContext:
    session_id: int
    anchor_id: int
    branch_id: str = 'GLOBAL'

    @property
    def root_id(self):
        return self.anchor_id


@dataclass
class GlobalRecovery:
    context: GlobalRecoveryContext
    phase: GlobalRecoveryPhase = GlobalRecoveryPhase.INITIALIZATION
    target_ids: frozenset[int] = frozenset()
    marker_ids: frozenset[int] = frozenset()
    initial_shepherd_ids: frozenset[int] = frozenset()
    static_boundary_ids: frozenset[int] = frozenset()
    unknown_ids: frozenset[int] = frozenset()
    runtime: CentralizedBFSRuntime | None = None
    anchor_return: BaseReturnLedger | None = None
    target_return: BaseReturnLedger | None = None
    transferred_sessions: dict = field(default_factory=dict)
    owns_motion: bool = False
    deployment_ids: frozenset[int] = frozenset()
    inherited_ids: frozenset[int] = frozenset()
    grm_recruited_ids: frozenset[int] = frozenset()
    legacy_target_ids: frozenset[int] = frozenset()
    legacy_return_evidence: BaseReturnLedger | None = None
    grm_sequence: int = 0
    last_grm_sent_at: float | None = None
    grm_received: dict = field(default_factory=dict)
    relay_peers: dict = field(default_factory=dict)
    pending_branch_owners: dict = field(default_factory=dict)
    pending_hold_ids: set = field(default_factory=set)
    base_route_bearings: dict = field(default_factory=dict)
    junction_route_bearings: dict = field(default_factory=dict)
    anchor_progress: float = 0.0

    @property
    def legacy_marker_staging(self):
        return 'deferred_marker_ids' in self.__dict__

    def motion_owners(self):
        if not self.owns_motion:
            return {}
        # Validate an old checkpoint's ownership before upgrading it.
        followers = (self.normal_ids | self.released_marker_ids
                     if self.legacy_marker_staging else self.target_ids)
        return dict.fromkeys(followers | {self.context.anchor_id}, self.context.session_id)

    @property
    def follower_ids(self):
        return self.deployment_ids - {self.context.anchor_id}

    @property
    def not_recruited_ids(self):
        return self.follower_ids - self.target_ids

    def capture_deployment(self, swarm, dfs_branches, branch_sessions):
        """Freeze completion scope and authorize relays from existing Branch cohorts."""
        by_id = {robot.robot_id: robot for robot in swarm}
        anchor_id = self.context.anchor_id
        self.deployment_ids = frozenset(by_id) | {anchor_id}
        groups = {}
        known = set()
        previously_owned = self.motion_owners().keys()
        for junction_id, (_, branches) in dfs_branches.junctions.items():
            for branch_id, state in branches.items():
                guards = set(state.get('initial_shepherd_ids', ())) | set(state.get('backtrack_shepherd_ids', ()))
                boundaries = set(state.get('initial_boundary_ids', ())) | set(state.get('static_boundary_ids', ()))
                marker = None if state.get('marker_released') else state.get('marker_id')
                known.update(guards | boundaries)
                group = groups.setdefault((junction_id, branch_id), set())
                if marker is not None:
                    known.add(marker)
                    group.add(marker)
                    self.marker_ids |= {marker}
                group.update(rid for rid in guards & by_id.keys() if by_id[rid].role == 'SHEPHERD')
                group.update(rid for rid in boundaries & by_id.keys() if by_id[rid].recovery_boundary_static_hold)
        for record in dfs_branches.backtracking_history.values():
            known.add(record.context.root_id)
            if record.initial_boundary_report is not None:
                known.add(record.initial_boundary_report.origin_sender_id)
        for session in branch_sessions:
            context = session.recovery_marking_context
            if context is None:
                continue
            cohort = self.unreturned_branch_ids(session)
            known.update(set(session.target_membership) | cohort | {context.root_id})
            if session.recovery_completion_ledger is not None:
                known.update(session.recovery_completion_ledger.target_ids)
            if session.bfs_runtime is not None:
                known.update(session.bfs_runtime.target_ids)
            group = groups.setdefault((session.junction_id, context.branch_id), set())
            group.update(cohort | {context.root_id})
            if session.key in self.transferred_sessions and session.bfs_runtime is not None:
                group.update(session.bfs_runtime.active_ids & previously_owned)
            group.update(rid for rid in session.initial_backtracking_shepherd_ids & by_id.keys()
                         if by_id[rid].role == 'SHEPHERD')
            group.update(rid for rid in session.static_boundary_ids & by_id.keys()
                         if by_id[rid].recovery_boundary_static_hold)
            witness = session.junction_handoff.robot_id
            if witness is not None:
                known.add(witness)
                if not session.retired:
                    group.add(witness)
        self.marker_ids |= frozenset(rid for rid, robot in by_id.items() if robot.role == 'MARKER')
        self.unknown_ids |= known - self.deployment_ids
        peers = {}
        for group in groups.values():
            live = (group & by_id.keys()) - {anchor_id}
            for rid in live:
                peers.setdefault(rid, set()).update(live - {rid})
        self.relay_peers = peers

    @staticmethod
    def unreturned_branch_ids(session):
        if session.retired or session.recovery_complete:
            return set()
        targets = set(session.target_membership)
        if session.bfs_runtime is not None:
            targets.update(session.bfs_runtime.target_ids)
        ledger = session.recovery_completion_ledger
        if ledger is not None:
            targets = (targets | ledger.target_ids) - ledger.arrived_ids
        if session.bfs_runtime is not None:
            targets.difference_update(session.bfs_runtime.exited_ids - session.bfs_runtime.junction_approach_ids)
        return targets

    def collect_targets(self, swarm, branch_sessions, deliveries):
        """Initialize only from unreturned Branch targets and actual GRM receipt."""
        observed = {robot.robot_id: robot for robot in swarm}
        inherited = set().union(*(self.unreturned_branch_ids(session) for session in branch_sessions))
        self.unknown_ids |= inherited - self.deployment_ids
        self.inherited_ids = frozenset(
            rid for rid in inherited & observed.keys()
            if getattr(observed[rid], 'recovery_navigation_phase', None)
            is not RecoveryNavigationPhase.RETURNED_TO_NORMAL)
        self.grm_recruited_ids = frozenset(deliveries) - self.inherited_ids
        self.target_ids = self.inherited_ids | self.grm_recruited_ids
        self.target_return = BaseReturnLedger(self.target_ids)
        self.anchor_return = BaseReturnLedger(frozenset({self.context.anchor_id}))
        self.runtime = CentralizedBFSRuntime(
            self.context, self.target_ids, start_acknowledged=True, use_constraint_tree=True, moving_root=True)
        self.phase = GlobalRecoveryPhase.TREE_INITIALIZATION

    def broadcast_due(self, anchor, swarm, *, now, timeout, line_of_sight):
        if (self.last_grm_sent_at is not None
                and now < self.last_grm_sent_at + RECOVERY_MARKING_BROADCAST_INTERVAL):
            return {}
        packet = GlobalRecoveryMessage(
            self.context.session_id, self.context.anchor_id, anchor.robot_id,
            self.grm_sequence, now, True, anchor.heading_deg, self.anchor_progress)
        deliveries = broadcast_global_recovery_round(
            anchor, swarm, packet, session_id=self.context.session_id,
            comm_range=environment.COMM_RANGE, now=now, timeout=timeout,
            line_of_sight=line_of_sight, relay_peers=self.relay_peers, received=self.grm_received)
        self.grm_sequence += 1
        self.last_grm_sent_at = now
        simulation_event(f'[GlobalGRM] session={packet.session_id} seq={packet.sequence} '
                         f'direct={sum(p.sender_id == anchor.robot_id for p in deliveries.values())} '
                         f'relayed={sum(p.sender_id != anchor.robot_id for p in deliveries.values())}')
        return deliveries

    def add_grm_targets(self, deliveries):
        added = frozenset(deliveries) - self.target_ids
        if added:
            self.runtime.add_global_targets(added)
            self.target_return.add_targets(added)
            if self.legacy_return_evidence is not None:
                self.target_return.merge_evidence(self.legacy_return_evidence, added)
            self.target_ids |= added
            self.grm_recruited_ids |= added
        return added

    def upgrade_checkpoint(self, swarm, dfs_branches, branch_sessions):
        """Retain historical ownership and Base evidence without fabricating GRM receipts."""
        self.capture_deployment(swarm, dfs_branches, branch_sessions)
        if self.legacy_marker_staging:
            owned = frozenset(self.normal_ids | self.released_marker_ids)
            ledgers = (self.normal_return, self.marker_return)
            self.legacy_return_evidence = BaseReturnLedger(ledgers[0].target_ids | ledgers[1].target_ids)
            self.target_return = BaseReturnLedger(owned)
            for ledger in ledgers:
                self.legacy_return_evidence.merge_evidence(ledger, ledger.target_ids)
                self.target_return.merge_evidence(ledger, owned)
            self.target_ids = owned
            for name in ('normal_ids', 'deferred_marker_ids', 'released_marker_ids', 'normal_return', 'marker_return'):
                del self.__dict__[name]
            if self.phase is GlobalRecoveryPhase.COMPLETE and self.not_recruited_ids:
                self.phase = GlobalRecoveryPhase.ACTIVE_RECOVERY
        self.legacy_target_ids = self.target_ids
        self.grm_received = {}
        self.grm_sequence = 0
        self.last_grm_sent_at = None
        self.pending_branch_owners = {}
        self.pending_hold_ids = set()
        self.base_route_bearings = {}
        self.junction_route_bearings = {}
        self.anchor_progress = 0.0

    def validate_checkpoint_membership(self, robots_by_id):
        owned = self.motion_owners()
        if (self.deployment_ids != frozenset(robots_by_id)
                or not self.target_ids <= self.follower_ids
                or self.target_ids != (self.inherited_ids | self.grm_recruited_ids | self.legacy_target_ids)
                or not self.grm_recruited_ids <= self.grm_received.keys()
                or not self.grm_received.keys() <= self.target_ids
                or not self.pending_branch_owners.keys() <= self.not_recruited_ids
                or not self.pending_hold_ids <= self.not_recruited_ids
                or not self.base_route_bearings.keys() <= self.target_ids
                or not self.junction_route_bearings.keys() <= self.target_ids
                or type(self.grm_sequence) is not int or self.grm_sequence < 0
                or (self.grm_sequence == 0) != (self.last_grm_sent_at is None)
                or {rid for rid, robot in robots_by_id.items()
                    if getattr(robot, 'global_recovery_session_id', None) == self.context.session_id} != owned.keys()
                or any(robots_by_id[rid].role != 'NORMAL' or robots_by_id[rid].role_frozen
                       or robots_by_id[rid].recovery_boundary_static_hold for rid in self.target_ids)):
            raise ValueError('Global checkpoint deployment, receipt, or motion ownership is inconsistent')
        for rid, packet in self.grm_received.items():
            if (not is_global_recovery_message_valid(packet, getattr(packet, 'timestamp', None), 0,
                    session_id=self.context.session_id, anchor_id=self.context.anchor_id)
                    or packet.sequence >= self.grm_sequence or packet.timestamp > self.last_grm_sent_at
                    or (packet.sender_id != self.context.anchor_id
                        and rid not in self.relay_peers.get(packet.sender_id, ()))):
                raise ValueError('invalid persisted Global GRM receipt')

    def validate_tree(self):
        runtime = self.runtime
        if (runtime is None or runtime.context != self.context or not runtime.moving_root
                or not runtime.uses_constraint_tree or runtime.target_ids != self.target_ids
                or runtime.active_ids != self.target_ids or runtime.stationary_ids
                or runtime.tree.snapshot is None
                or runtime.tree.snapshot.participant_ids != self.target_ids | {self.context.anchor_id}
                or self.target_return is None or self.target_return.target_ids != self.target_ids
                or self.anchor_return is None or self.anchor_return.target_ids != {self.context.anchor_id}):
            raise ValueError('Global Tree and return ledgers must match registered membership')
        validate_constraint_tree_snapshot(runtime.tree_graph_input, runtime.tree.snapshot, anchor_id=None)

    def transfer_motion(self, anchor, robots_by_id, ids, *, active_sessions=None, branch_owners=None):
        """Reset control only for newly Global-owned robots."""
        ids = frozenset(ids)
        if anchor.robot_id != self.context.anchor_id or not ids <= self.target_ids & robots_by_id.keys():
            raise ValueError('invalid Global motion handoff')
        if not self.owns_motion:
            self.validate_tree()
            self.anchor_return.observe(anchor, initial=True)
            self.pending_branch_owners = dict(branch_owners or {})
            for key, session in active_sessions.items():
                session.dmlst_recovery_runtime_active = False
                session.retired = True
                session.transferred_to_global_session_id = self.context.session_id
                self.transferred_sessions[key] = session
                witness = session.junction_handoff
                if witness.robot_id in self.follower_ids and witness.settled_position is not None:
                    self.pending_hold_ids.add(witness.robot_id)
            active_sessions.clear()
            anchor.global_recovery_session_id = self.context.session_id
            anchor.tree_state = TreeState.ROOT
            self.owns_motion = True
            self.phase = GlobalRecoveryPhase.ACTIVE_RECOVERY

        for rid in sorted(ids):
            robot = robots_by_id[rid]
            self.pending_branch_owners.pop(rid, None)
            self.pending_hold_ids.discard(rid)
            for session in self.transferred_sessions.values():
                session.bfs_commands.pop(rid, None)
                session.dmlst_recovery_motion_decisions.pop(rid, None)
                session.reclosure_corrections.pop(rid, None)
            if robot.role == 'SHEPHERD':
                self.initial_shepherd_ids |= {rid}
            if robot.recovery_boundary_static_hold:
                self.static_boundary_ids |= {rid}
            robot.recovery_boundary_static_hold = False
            release_robot_to_normal(robot)
            robot.reset_dmlst_recovery()
            robot.recovery_target_basis = frozenset()
            robot.dmlst_recruitment_hold_stationary = False
            robot.mode = RobotMode.EXPLORATION
            robot.phase = None
            stop_static_boundary_motion(robot)
            robot.global_recovery_session_id = self.context.session_id
            self.target_return.observe(robot, initial=True)
        if ids:
            simulation_event(f'[GlobalRolesReleased] session={self.context.session_id} '
                             f'added={sorted(ids)} targets={len(self.target_ids)}')

    def observe_returns(self, anchor, robots_by_id, commands):
        """Record physical Base arrivals while retaining all live Tree relays."""
        self.anchor_return.observe(anchor)
        snapshot = self.runtime.tree.snapshot
        for rid in sorted(self.target_ids):
            robot = robots_by_id[rid]
            if self.target_return.observe(robot):
                simulation_event(f'[GlobalRobotBaseArrived] session={self.context.session_id} id={rid} '
                      f'former_marker={rid in self.marker_ids}')
            if rid in self.target_return.arrived_ids:
                phase = GlobalNavigationPhase.BASE_RETURN_COMPLETE
            elif rid in self.target_return.gate_passed_ids:
                phase = GlobalNavigationPhase.BASE_GATE_PASSED
            elif commands.get(rid, (0.0, 0.0)) != (0.0, 0.0):
                phase = GlobalNavigationPhase.RECOVERING
            elif rid in snapshot.connected_ids:
                phase = GlobalNavigationPhase.CONNECTED
            else:
                phase = GlobalNavigationPhase.NOT_CONNECTED
            robot.global_navigation_phase = phase

        if (self.anchor_return.complete and self.target_ids == self.follower_ids
                and self.follower_ids <= self.target_return.arrived_ids
                and not self.unknown_ids):
            self.phase = GlobalRecoveryPhase.COMPLETE
            stop_anchor(anchor)
            for rid in self.target_ids:
                stop_anchor(robots_by_id[rid])
            simulation_event(f'[GlobalRecoveryComplete] session={self.context.session_id} '
                  f'targets={len(self.target_ids)} markers={len(self.marker_ids)}')


def global_base_root_command(anchor, scan, dt):
    """Use the existing return-heading corridor controller and local wall clearance."""
    front = lidar_range_at_local_angle(scan, 0.0)
    clearance = math.ceil(max(anchor.radius, WALL_CONTACT_RADIUS)) + 0.5
    speed = min(GLOBAL_RECOVERY_ANCHOR_MAX_SPEED, max(0.0, (front - clearance) / dt))
    lateral, _ = corridor_centering_speed(scan, speed)
    velocity = pygame.Vector2(speed, lateral)
    if velocity.length() > GLOBAL_RECOVERY_ANCHOR_MAX_SPEED:
        velocity.scale_to_length(GLOBAL_RECOVERY_ANCHOR_MAX_SPEED)
    return tuple(velocity)
