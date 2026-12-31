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
from .config import GLOBAL_RECOVERY_ANCHOR_MAX_SPEED, WALL_CONTACT_RADIUS
from .dmlst_completion import BaseReturnLedger
from .perception import lidar_range_at_local_angle
from .recovery_boundary import stop_static_boundary_motion
from .robot_fsm import GlobalNavigationPhase, GlobalRecoveryPhase, RobotMode, TreeState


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

    def collect_targets(self, swarm, dfs_branches, branch_sessions):
        """Freeze the deployed follower census independently of current connectivity."""
        observed_ids = {robot.robot_id for robot in swarm} - {self.context.anchor_id}
        states = [state for _, branches in dfs_branches.junctions.values() for state in branches.values()]
        known_markers = {state['marker_id'] for state in states if state.get('marker_id') is not None}
        known_markers.update(robot.robot_id for robot in swarm if robot.role == 'MARKER')
        shepherd_history = {rid for state in states for role in ('initial_shepherd_ids', 'backtrack_shepherd_ids')
                             for rid in state.get(role, ())}
        boundary_history = {rid for state in states for role in ('initial_boundary_ids', 'static_boundary_ids')
                            for rid in state.get(role, ())}
        for record in dfs_branches.backtracking_history.values():
            known_markers.add(record.context.root_id)
            if record.initial_boundary_report is not None:
                boundary_history.add(record.initial_boundary_report.origin_sender_id)
        known_targets = set()
        for session in branch_sessions:
            if session.recovery_marking_context is not None:
                known_markers.add(session.recovery_marking_context.root_id)
            shepherd_history.update(session.opened_guard_ids | session.initial_backtracking_shepherd_ids)
            boundary_history.update(session.initial_boundary_ids | session.static_boundary_ids)
            known_targets.update(session.target_membership)
            if session.recovery_completion_ledger is not None:
                known_targets.update(session.recovery_completion_ledger.target_ids)
            if session.bfs_runtime is not None:
                known_targets.update(session.bfs_runtime.target_ids)
            if session.junction_handoff.robot_id is not None:
                known_targets.add(session.junction_handoff.robot_id)
        shepherd_history.update(robot.robot_id for robot in swarm
                                if robot.role == 'SHEPHERD' or robot.recovery_initial_shepherd_hold)
        boundary_history.update(robot.robot_id for robot in swarm if robot.recovery_boundary_static_hold)

        self.target_ids = frozenset(observed_ids)
        self.marker_ids = frozenset(known_markers - {self.context.anchor_id})
        self.initial_shepherd_ids = self.target_ids & shepherd_history
        self.static_boundary_ids = self.target_ids & boundary_history
        self.unknown_ids = frozenset(
            (known_targets | known_markers | shepherd_history | boundary_history)
            - observed_ids - {self.context.anchor_id})
        self.target_return = BaseReturnLedger(self.target_ids)
        self.anchor_return = BaseReturnLedger(frozenset({self.context.anchor_id}))
        self.runtime = CentralizedBFSRuntime(
            self.context, self.target_ids, start_acknowledged=True, use_constraint_tree=True, moving_root=True)
        simulation_event(f'[GlobalTargetCollected] session={self.context.session_id} targets={len(self.target_ids)} '
              f'initial_shepherds={len(self.initial_shepherd_ids)} static_boundaries={len(self.static_boundary_ids)} '
              f'markers={len(self.marker_ids)} unclassified={sorted(self.unknown_ids)}')
        self.phase = GlobalRecoveryPhase.TREE_INITIALIZATION

    def upgrade_legacy_census(self, swarm, dfs_branches, branch_sessions):
        """Merge the old ledgers after the saved ownership and robot digest are checked."""
        legacy_markers = self.deferred_marker_ids
        legacy_owners = self.normal_ids | self.released_marker_ids
        normal_return, marker_return = self.normal_return, self.marker_return
        anchor_return = self.anchor_return
        unknown = self.unknown_ids
        self.collect_targets(swarm, dfs_branches, branch_sessions)
        self.unknown_ids |= (legacy_owners | legacy_markers | unknown) - self.target_ids
        self.marker_ids |= legacy_markers
        self.anchor_return = anchor_return
        for ledger in (normal_return, marker_return):
            self.target_return.gate_passed_ids.update(ledger.gate_passed_ids & self.target_ids)
            self.target_return.arrived_ids.update(ledger.arrived_ids & self.target_ids)
            self.target_return.initial_base_ids.update(ledger.initial_base_ids & self.target_ids)
        for name in ('normal_ids', 'deferred_marker_ids', 'released_marker_ids', 'normal_return', 'marker_return'):
            del self.__dict__[name]
        self.owns_motion = False
        return legacy_markers - legacy_owners

    def validate_tree(self):
        runtime = self.runtime
        if (runtime is None or runtime.context != self.context or not runtime.moving_root
                or not runtime.uses_constraint_tree or runtime.target_ids != self.target_ids
                or runtime.active_ids != self.target_ids or runtime.stationary_ids
                or runtime.tree.snapshot is None
                or runtime.tree.snapshot.participant_ids != self.target_ids | {self.context.anchor_id}
                or self.target_return is None or self.target_return.target_ids != self.target_ids
                or self.anchor_return is None or self.anchor_return.target_ids != {self.context.anchor_id}):
            raise ValueError('Global Tree and return ledgers must cover the full deployed census')
        validate_constraint_tree_snapshot(runtime.tree_graph_input, runtime.tree.snapshot, anchor_id=None)

    def transfer_motion(self, anchor, robots_by_id, active_sessions, *, initial_follower_ids=None):
        """Release all followers and publish ownership in one simulator step."""
        if self.owns_motion or self.phase is not GlobalRecoveryPhase.TREE_INITIALIZATION:
            raise ValueError('Global ownership transfer requires a pending handoff')
        self.validate_tree()
        if anchor.robot_id != self.context.anchor_id or not self.target_ids <= robots_by_id.keys():
            raise ValueError('Global ownership transfer requires the observed Anchor and all deployed followers')

        for key, session in active_sessions.items():
            session.dmlst_recovery_runtime_active = False
            session.bfs_commands.clear()
            session.dmlst_recovery_motion_decisions.clear()
            session.reclosure_corrections.clear()
            session.retired = True
            session.transferred_to_global_session_id = self.context.session_id
            self.transferred_sessions[key] = session
        active_sessions.clear()

        if initial_follower_ids is None:
            initial_follower_ids = self.target_ids
            self.anchor_return.observe(anchor, initial=True)
        for rid in sorted(self.target_ids):
            robot = robots_by_id[rid]
            robot.recovery_boundary_static_hold = False
            release_robot_to_normal(robot)
            robot.reset_dmlst_recovery()
            robot.recovery_target_basis = frozenset()
            robot.dmlst_recruitment_hold_stationary = False
            robot.mode = RobotMode.EXPLORATION
            robot.phase = None
            stop_static_boundary_motion(robot)
            robot.global_recovery_session_id = self.context.session_id
            if rid in initial_follower_ids:
                self.target_return.observe(robot, initial=True)
        anchor.global_recovery_session_id = self.context.session_id
        anchor.tree_state = TreeState.ROOT
        self.owns_motion = True
        self.phase = GlobalRecoveryPhase.ACTIVE_RECOVERY
        simulation_event(f'[GlobalRolesReleased] session={self.context.session_id} targets={len(self.target_ids)} '
              f'markers={len(self.marker_ids & self.target_ids)} shepherds={len(self.initial_shepherd_ids)} '
              f'static_boundaries={len(self.static_boundary_ids)}')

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

        if (self.anchor_return.complete and self.target_return.complete and not self.unknown_ids
                and self.marker_ids <= self.target_return.arrived_ids):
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
