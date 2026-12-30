"""Anchor-rooted final return and the ownership handoff from Branch Recovery."""

from dataclasses import dataclass, field
import math

import pygame

from . import single_junction_sph_dfs_environment as environment
from .anchor_control import corridor_centering_speed, stop_anchor
from .backtracking_shepherd import release_robot_to_normal
from .centralized_bfs_runtime import CentralizedBFSRuntime
from .config import BACKTRACK_ANCHOR_FORWARD_SPEED, DMLST_MAX_SPEED, WALL_CONTACT_RADIUS
from .dmlst_completion import BaseReturnLedger
from .perception import lidar_range_at_local_angle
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
    normal_ids: frozenset[int] = frozenset()
    deferred_marker_ids: frozenset[int] = frozenset()
    released_marker_ids: frozenset[int] = frozenset()
    initial_shepherd_ids: frozenset[int] = frozenset()
    static_boundary_ids: frozenset[int] = frozenset()
    unknown_ids: frozenset[int] = frozenset()
    runtime: CentralizedBFSRuntime | None = None
    anchor_return: BaseReturnLedger | None = None
    normal_return: BaseReturnLedger | None = None
    marker_return: BaseReturnLedger | None = None
    transferred_sessions: dict = field(default_factory=dict)
    owns_motion: bool = False

    def motion_owners(self):
        if not self.owns_motion:
            return {}
        # Deferred Markers are reserved by the Global FSM but remain fixed.
        return dict.fromkeys(self.normal_ids | self.released_marker_ids | {self.context.anchor_id},
                             self.context.session_id)

    def collect_targets(self, swarm, dfs_branches, branch_sessions):
        """Freeze the deployment census separately from current radio reachability."""
        observed_ids = {robot.robot_id for robot in swarm}
        known_markers = {
            state['marker_id']
            for _, states in dfs_branches.junctions.values()
            for state in states.values()
            if state.get('marker_id') is not None
        }
        known_markers.update(robot.robot_id for robot in swarm if robot.role == 'MARKER')
        known_markers.update(session.recovery_marking_context.root_id for session in branch_sessions
                             if session.recovery_marking_context is not None)
        self.deferred_marker_ids = frozenset(known_markers & observed_ids)
        self.normal_ids = frozenset(robot.robot_id for robot in swarm
                                    if robot.role in ('NORMAL', 'SHEPHERD')
                                    and robot.robot_id not in known_markers)
        self.unknown_ids = frozenset((observed_ids | known_markers) - self.normal_ids - self.deferred_marker_ids)
        shepherd_history = {rid for session in branch_sessions for rid in (
            session.opened_guard_ids | session.initial_backtracking_shepherd_ids)}
        shepherd_history.update(
            robot.robot_id for robot in swarm
            if robot.role == 'SHEPHERD' or robot.recovery_initial_shepherd_hold)
        self.initial_shepherd_ids = self.normal_ids & shepherd_history
        self.static_boundary_ids = frozenset(
            robot.robot_id for robot in swarm
            if robot.robot_id in self.normal_ids and robot.recovery_boundary_static_hold
        )
        self.normal_return = BaseReturnLedger(self.normal_ids)
        self.marker_return = BaseReturnLedger(self.deferred_marker_ids)
        self.anchor_return = BaseReturnLedger(frozenset({self.context.anchor_id}))
        self.runtime = CentralizedBFSRuntime(
            self.context, self.normal_ids | self.deferred_marker_ids,
            start_acknowledged=True, use_constraint_tree=True, moving_root=True)
        self.runtime.deferred_ids = self.deferred_marker_ids
        self.runtime.stationary_ids.update(self.deferred_marker_ids)
        print(f'[GlobalTargetCollected] session={self.context.session_id} normals={len(self.normal_ids)} '
              f'initial_shepherds={len(self.initial_shepherd_ids)} static_boundaries={len(self.static_boundary_ids)} '
              f'markers={len(self.deferred_marker_ids)} unclassified={sorted(self.unknown_ids)}')
        self.phase = GlobalRecoveryPhase.TREE_INITIALIZATION

    def transfer_motion(self, anchor, robots_by_id, active_sessions):
        """Commit the prepared Global controller before releasing any Branch holds."""
        if self.runtime.tree.snapshot is None or self.owns_motion:
            raise ValueError('Global ownership transfer requires a prepared Tree and a pending handoff')
        for rid in self.normal_ids | self.deferred_marker_ids | {self.context.anchor_id}:
            robots_by_id[rid].global_recovery_session_id = self.context.session_id
        # Archive the exact Branch membership and Tree. Release robot-local holds
        # without altering the historical runtime or its completion ledger.
        for rid in sorted(self.normal_ids):
            robot = robots_by_id[rid]
            robot.recovery_boundary_static_hold = False
            release_robot_to_normal(robot)
            robot.reset_dmlst_recovery()
            robot.mode = RobotMode.EXPLORATION
            self.normal_return.observe(robot, initial=True)
        for key, session in active_sessions.items():
            session.dmlst_recovery_runtime_active = False
            session.retired = True
            session.transferred_to_global_session_id = self.context.session_id
            self.transferred_sessions[key] = session
        active_sessions.clear()
        anchor.tree_state = TreeState.ROOT
        self.anchor_return.observe(anchor, initial=True)
        self.owns_motion = True
        self.phase = GlobalRecoveryPhase.ACTIVE_RECOVERY
        if self.static_boundary_ids:
            print(f'[StaticBoundaryReleased] session={self.context.session_id} ids={sorted(self.static_boundary_ids)}')
        if self.initial_shepherd_ids:
            print(f'[InitialShepherdReleased] session={self.context.session_id} ids={sorted(self.initial_shepherd_ids)}')

    def release_markers(self, robots_by_id):
        """Activate the original Marker robots once the ordinary census is home."""
        if self.phase is not GlobalRecoveryPhase.MARKER_RELEASE or not self.normal_return.complete or self.unknown_ids:
            return
        for rid in sorted(self.deferred_marker_ids):
            robot = robots_by_id[rid]
            release_robot_to_normal(robot)
            robot.reset_dmlst_recovery()
            robot.mode = RobotMode.EXPLORATION
            self.marker_return.observe(robot, initial=True)
        self.runtime.active_ids.update(self.deferred_marker_ids)
        self.runtime.stationary_ids.difference_update(self.deferred_marker_ids)
        self.runtime.deferred_ids = frozenset()
        self.released_marker_ids = self.deferred_marker_ids
        self.phase = GlobalRecoveryPhase.MARKER_RECOVERY
        print(f'[GlobalMarkerRelease] session={self.context.session_id} ids={sorted(self.released_marker_ids)}')

    def observe_returns(self, anchor, robots_by_id, commands):
        """Update evidence after the physical substep, without removing live relays."""
        self.anchor_return.observe(anchor)
        snapshot = self.runtime.tree.snapshot
        for ledger, ids, log_name in (
            (self.normal_return, self.normal_ids, 'GlobalRobotBaseArrived'),
            (self.marker_return, self.released_marker_ids, 'GlobalMarkerBaseArrived'),
        ):
            for rid in sorted(ids):
                robot = robots_by_id[rid]
                if ledger.observe(robot):
                    print(f'[{log_name}] session={self.context.session_id} id={rid}')
                if rid in ledger.arrived_ids:
                    phase = GlobalNavigationPhase.BASE_RETURN_COMPLETE
                elif rid in ledger.gate_passed_ids:
                    phase = GlobalNavigationPhase.BASE_GATE_PASSED
                elif commands.get(rid, (0.0, 0.0)) != (0.0, 0.0):
                    phase = GlobalNavigationPhase.RECOVERING
                elif rid in snapshot.connected_ids:
                    phase = GlobalNavigationPhase.CONNECTED
                else:
                    phase = GlobalNavigationPhase.NOT_CONNECTED
                robot.global_navigation_phase = phase
        if self.phase is GlobalRecoveryPhase.ACTIVE_RECOVERY and self.normal_return.complete and not self.unknown_ids:
            self.phase = GlobalRecoveryPhase.NORMAL_RETURN_COMPLETE
            print(f'[GlobalNormalRecoveryComplete] session={self.context.session_id} count={len(self.normal_ids)}')
        elif self.phase is GlobalRecoveryPhase.NORMAL_RETURN_COMPLETE and self.normal_return.complete:
            if self.deferred_marker_ids:
                self.phase = GlobalRecoveryPhase.MARKER_RELEASE
        final_cohort = (self.phase is GlobalRecoveryPhase.MARKER_RECOVERY
                        or (self.phase is GlobalRecoveryPhase.NORMAL_RETURN_COMPLETE
                            and not self.deferred_marker_ids))
        if (final_cohort and self.anchor_return.complete
                and self.normal_return.complete and self.marker_return.complete and not self.unknown_ids):
            self.phase = GlobalRecoveryPhase.COMPLETE
            stop_anchor(anchor)
            for rid in self.normal_ids | self.released_marker_ids:
                stop_anchor(robots_by_id[rid])
            print(f'[GlobalRecoveryComplete] session={self.context.session_id} '
                  f'normals={len(self.normal_ids)} markers={len(self.deferred_marker_ids)}')


def global_base_root_command(anchor, scan, dt):
    """Use the existing return-heading corridor controller and local wall clearance."""
    front = lidar_range_at_local_angle(scan, 0.0)
    clearance = math.ceil(max(anchor.radius, WALL_CONTACT_RADIUS)) + 0.5
    speed = min(BACKTRACK_ANCHOR_FORWARD_SPEED, DMLST_MAX_SPEED, max(0.0, (front - clearance) / dt))
    lateral, _ = corridor_centering_speed(scan, speed)
    velocity = pygame.Vector2(speed, lateral)
    if velocity.length() > DMLST_MAX_SPEED:
        velocity.scale_to_length(DMLST_MAX_SPEED)
    return tuple(velocity)
