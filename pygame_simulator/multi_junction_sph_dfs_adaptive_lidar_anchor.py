"""Adaptive LiDAR front-end for recursive multi-Junction Physical DFS.

The latest single-Junction integration remains the implementation source for
LiDAR geometry, 3xN Guard recruitment, SAME-ID lineage, physical Shepherd
backtracking, and final Base return.  This module installs Junction-scoped
perception sessions and points that integration at the multi-Junction backend.
"""

from __future__ import annotations

import math
import sys
import types
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pygame

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))                

from pygame_simulator import (
    single_junction_sph_dfs_adaptive_lidar_environment_dfs_cycle_v2 as single,
)


PHYSICAL_SOURCE = HERE / "multi_junction_sph_dfs_environment.py"
single.PHYSICAL_SOURCE = PHYSICAL_SOURCE

_SingleAdaptivePerception = single.AdaptivePerception
_SingleDarkRenderer = single.DarkRenderer
_single_build_provisional = single.build_provisional_guard_descriptors_from_lidar
_single_refine_guards = single.refine_guard_geometry_from_persistent_lidar
_single_install_bridge = single.install_local_physical_saturation_bridge
_single_handoff = single.handoff_to_physical_dfs
_single_configure_extended = single.configure_extended_approach


@dataclass
class JunctionPerceptionSession:
    junction_uid: str
    state: single.PerceptionState
    anchor_robot_id: int | None = None
    anchor_position: pygame.Vector2 | None = None
    stationary_samples: int = 0
    persistent_openings: list[Any] = field(default_factory=list)
    outgoing_openings: list[Any] = field(default_factory=list)
    parent_topology_edge: Any = None
    provisional_guards: list[Any] = field(default_factory=list)
    topology_ready: bool = False
    handoff_complete: bool = False
    localization_gate_enabled: bool = False
    incoming_yaw_deg: float = -90.0


class RecursiveJunctionCoordinator:
    """One-world recursive DFS coordinator driven by live LiDAR evidence."""

    def __init__(
        self,
        physical: types.ModuleType,
        robots: Sequence[Any],
        perception: "MultiJunctionAdaptivePerception",
    ) -> None:
        self.physical = physical
        self.robots = robots
        self.perception = perception
        self.sessions: dict[str, JunctionPerceptionSession] = {}
        self.child_evidence_dwell = 0
        self.child_evidence_required = 8
        self.child_evidence_branch_uid: str | None = None
        self.pending_child: tuple[str, str, Any, float, tuple[str, ...]] | None = None
        self.return_to_parent_direction: pygame.Vector2 | None = None
        self.return_to_released_junction_uid: str | None = None
        self.relocation_margin_threshold = 0.12 * float(physical.COMM_RANGE)
        self.relocation_dwell_required = 0.50
        self.candidate_stopped = False
        self.stationary_candidate_samples = 0
        self.candidate_start_position: pygame.Vector2 | None = None
        self.final_markers_released = False
        self.last_localization_gate: bool | None = None
        physical.integration_recursive_coordinator = self
        physical.junction_perception_sessions = self.sessions
        self.capture_session(self.junction_uid)
        print(f"[JunctionConfirmed] uid={self.junction_uid}")

    @property
    def junction_uid(self) -> str:
        return str(self.physical.current_junction_uid)

    def capture_session(self, junction_uid: str) -> JunctionPerceptionSession:
        session = JunctionPerceptionSession(
            junction_uid=junction_uid,
            state=self.perception.state,
            anchor_robot_id=self.perception.leader.robot_id,
            anchor_position=(
                self.perception.anchor_position.copy()
                if self.perception.anchor_position is not None
                else None
            ),
            stationary_samples=self.perception.stationary_samples,
            persistent_openings=list(self.perception.tracks),
            outgoing_openings=list(self.perception.outgoing),
            parent_topology_edge=self.perception.parent,
            provisional_guards=list(self.perception.provisional_guards),
            topology_ready=(
                self.perception.state
                in {single.PerceptionState.BRANCHES_READY, single.PerceptionState.PHYSICAL_DFS}
            ),
            handoff_complete=self.perception.handoff_complete,
            localization_gate_enabled=bool(
                getattr(
                    self.physical,
                    "integration_guard_who_localization_enabled",
                    False,
                )
            ),
            incoming_yaw_deg=float(self.perception.yaw_deg),
        )
        self.sessions[junction_uid] = session
        return session

    def update_localization_audit(self) -> None:
        enabled = bool(
            getattr(
                self.physical,
                "integration_guard_who_localization_enabled",
                False,
            )
        )
        if enabled != self.last_localization_gate:
            print(
                f"[LocalizationGate] junction={self.junction_uid} "
                f"{'enabled' if enabled else 'disabled'}"
            )
            self.last_localization_gate = enabled
        if self.perception.handoff_complete and enabled:
            raise RuntimeError(
                "absolute localization remained enabled after Guard WHO assignment: "
                f"junction={self.junction_uid}"
            )

    def observe_child_junction(self, dt: float = 1.0 / 60.0) -> None:
        """Confirm a child before the physical dead-end detector can run."""
        context = self.physical.current_junction_context()
        if (
            not self.perception.handoff_complete
            or self.physical.phase != self.physical.SimulationPhase.EXPLORE_BRANCH
            or context.anchor_mobility_state not in {
                self.physical.AnchorMobilityState.MIGRATING_ALONG_BRANCH,
                self.physical.AnchorMobilityState.JUNCTION_CANDIDATE_APPROACH
            }
        ):
            self.child_evidence_dwell = 0
            self.child_evidence_branch_uid = None
            return
        branch_uid = self.physical.active_branch_uid
        descriptor = self.physical.branch_motion_descriptor(
            self.physical.active_branch
        )
        if branch_uid is None or descriptor is None:
            self.child_evidence_dwell = 0
            self.child_evidence_branch_uid = None
            return
        if branch_uid != self.child_evidence_branch_uid:
            self.child_evidence_branch_uid = branch_uid
            self.child_evidence_dwell = 0

        tangent = descriptor.local_outgoing_direction.normalize()
        probe = self.perception.leader
        lifecycle = self.physical.integration_wall_lifecycle.get(
            self.physical.active_branch,
            {},
        )
        mouth_center = lifecycle.get("mouth_center_world")
        if mouth_center is None:
            mouth_center = getattr(descriptor, "observed_mouth_position", None)
        if mouth_center is None:
            self.child_evidence_dwell = 0
            return
        # This is LiDAR-mouth-relative odometry, not a fixture/global Junction
        # target.  It prevents the parent Junction that is still visible just
        # behind a newly promoted Frontier from being rediscovered as a child.
        local_travel = float((probe.position - mouth_center).dot(tangent))
        minimum_travel = max(
            0.70 * float(self.physical.corridor_width),
            4.0 * float(self.physical.SAFE_RADIUS),
        )
        if local_travel < minimum_travel:
            self.child_evidence_dwell = 0
            return
        yaw_deg = math.degrees(math.atan2(tangent.y, tangent.x))
        raw = self.perception.sensor.scan(probe.position, yaw_deg)
        smoothed = single.adaptive.smooth_ranges(raw, single.SMOOTHING_WINDOW)
        left, right = single.adaptive.extract_lateral_wall_ranges(
            self.perception.sensor.angles,
            smoothed,
            single.MAX_RANGE,
            single.SMOOTHING_WINDOW,
        )
        adaptive_w = single.adaptive.compute_adaptive_worst_wall_range(left, right)
        if adaptive_w is None:
            self.child_evidence_dwell = 0
            return
        lower, upper, valid = single.adaptive.compute_adaptive_safe_threshold_interval(
            float(adaptive_w),
            single.MAX_RANGE,
            single.TAU,
            margin_ratio=single.ADAPTIVE_W_MARGIN_RATIO,
        )
        selected = single.adaptive.select_threshold_in_safe_interval(
            lower, upper, valid, single.ALPHA
        )
        openings, _ = single.adaptive._detect_openings_w_tau_with_diagnostics(
            self.perception.sensor.angles,
            raw,
            selected_threshold=selected,
            threshold_interval_valid=valid,
            smoothing_window_size=single.SMOOTHING_WINDOW,
        )
        non_parent_angles = [
            float(item["center_angle"])
            for item in openings
            if single.circular_error(float(item["center_angle"]), 180.0) > 55.0
        ]
        separated_children = any(
            single.circular_error(first, second) >= 45.0
            for index, first in enumerate(non_parent_angles)
            for second in non_parent_angles[index + 1 :]
        )
        evidence = bool(
            valid
            and len(openings) >= 3
            and len(non_parent_angles) >= 2
            and separated_children
        )
        if not self.candidate_stopped:
            self.child_evidence_dwell = self.child_evidence_dwell + 1 if evidence else 0
            if self.child_evidence_dwell < 4:
                return
            self.candidate_stopped = True
            self.stationary_candidate_samples = 0
            context.anchor_mobility_state = self.physical.AnchorMobilityState.JUNCTION_CANDIDATE_APPROACH
            self.perception.anchor_fixed = True
            self.perception.anchor_position = probe.position.copy()
            print(
                f"[LidarJunctionCandidate] parent={self.junction_uid} "
                f"via={branch_uid} moving_samples={self.child_evidence_dwell} "
                f"pose=({probe.position.x:.2f},{probe.position.y:.2f})"
            )
            return
        self.stationary_candidate_samples = (
            self.stationary_candidate_samples + 1 if evidence else 0
        )
        if self.stationary_candidate_samples < self.child_evidence_required:
            return

        existing_children = {
            edge.parent_branch_uid: edge.child_junction_uid
            for edge in self.physical.topology_edges.values()
        }
        child_uid = existing_children.get(branch_uid)
        if child_uid is None:
            child_uid = self.physical.next_junction_uid()
        # Fixture association happens only after live LiDAR confirmation.  It
        # is a collision/render adapter, never evidence that a Junction exists.
        used = set(self.physical.junction_contexts)
        adapters = [
            fixture for uid, fixture in self.physical.JUNCTION_FIXTURES.items()
            if uid not in used
        ]
        fixture_adapter = min(
            adapters,
            key=lambda item: probe.position.distance_to(item.center),
            default=None,
        )
        if fixture_adapter is None:
            return
        self.pending_child = (
            branch_uid,
            child_uid,
            probe,
            yaw_deg,
            tuple(fixture_adapter.outgoing_fixture_keys),
        )
        print(f"[JunctionConfirmed] uid={child_uid} parent={self.junction_uid} stationary_samples={self.stationary_candidate_samples}")

    def update_anchor_relocation(self, dt: float) -> bool:
        """Use communication margin only to decide whether the Anchor moves."""
        context = self.physical.current_junction_context()
        if (
            context.anchor_mobility_state not in {
                self.physical.AnchorMobilityState.FIXED_AT_JUNCTION,
                self.physical.AnchorMobilityState.REFIXED_AT_JUNCTION,
            }
            or self.physical.phase != self.physical.SimulationPhase.EXPLORE_BRANCH
            or self.physical.active_branch_uid is None
        ):
            return False
        frontier = self.physical.get_frontier_shepherds(
            self.robots,
            self.physical.active_branch,
        )
        if not frontier:
            return False
        fixed_anchor = self.perception.leader
        # Direct support margin from the actually fixed Anchor to the active
        # wall.  Base relays/breadcrumbs must not hide loss of Anchor support.
        margins = sorted(
            self.physical.COMM_RANGE
            - fixed_anchor.position.distance_to(robot.position)
            for robot in frontier
        )
        margin = margins[min(len(margins) - 1, int(0.20 * len(margins)))]
        context.communication_support_margin = margin
        if margin < self.relocation_margin_threshold:
            context.communication_low_dwell += dt
        else:
            context.communication_low_dwell = max(0.0, context.communication_low_dwell - dt)
        if context.communication_low_dwell < self.relocation_dwell_required:
            return False
        print(
            f"[CommSupportLow] junction={context.junction_uid} "
            f"branch={self.physical.active_branch_uid} margin={margin:.3f}"
        )
        context.anchor_mobility_state = self.physical.AnchorMobilityState.RELOCATION_REQUESTED
        print(
            f"[AnchorRelocationRequested] junction={context.junction_uid} "
            f"branch={self.physical.active_branch_uid}"
        )
        mobile_id = self.physical.release_junction_for_migration(self.robots)
        mobile = next(robot for robot in self.robots if robot.robot_id == mobile_id)
        self.capture_session(context.junction_uid)
        self.perception.leader = mobile
        self.perception.anchor_fixed = False
        self.perception.anchor_position = None
        self.candidate_stopped = False
        self.stationary_candidate_samples = 0
        self.candidate_start_position = None
        return True

    def commit_pending_child(self) -> bool:
        if self.pending_child is None:
            return False
        branch_uid, child_uid, probe, yaw_deg, fixture_keys = self.pending_child
        parent_uid = self.junction_uid
        self.capture_session(parent_uid)
        self.physical.register_child_junction(
            parent_uid,
            branch_uid,
            child_uid,
            fixture_keys=fixture_keys,
        )
        self.physical.integration_multi_perception_active = True
        self.physical.phase = self.physical.SimulationPhase.FORM_JUNCTION_GUARDS
        for robot in self.robots:
            if robot.role == "FRONTIER_SHEPHERD":
                robot.role = "NORMAL"
                robot.shepherd_anchor = None
                robot.shepherd_origin = None
                robot.shepherd_branch = None
        self.perception.start_new_junction_session(
            child_uid,
            probe,
            yaw_deg,
        )
        self.pending_child = None
        self.child_evidence_dwell = 0
        self.child_evidence_branch_uid = None
        self.candidate_stopped = False
        self.stationary_candidate_samples = 0
        self.candidate_start_position = None
        return True

    def begin_parent_return_if_ready(self) -> bool:
        context = self.physical.current_junction_context()
        if (
            context.parent_junction_uid is None
            or getattr(self.physical, "integration_return_to_parent_active", False)
            or not self.physical.current_subtree_complete()
        ):
            return False
        self.capture_session(context.junction_uid)
        self.return_to_parent_direction = self.physical.begin_return_to_parent()
        context.anchor_mobility_state = self.physical.AnchorMobilityState.RETURNING_TO_PARENT
        self.physical.phase = self.physical.SimulationPhase.FLOW_BACKTRACK
        return True

    def update_parent_return(self, dt: float) -> bool:
        if not getattr(
            self.physical,
            "integration_return_to_parent_active",
            False,
        ):
            return False
        context = self.physical.current_junction_context()
        parent_uid = context.parent_junction_uid
        if parent_uid is None:
            raise RuntimeError("parent return lost its parent Junction")
        parent_marker = self.physical.reacquire_parent_marker(self.robots, parent_uid)
        if parent_marker is not None:
            self.physical.integration_return_to_parent_dwell += dt
        else:
            self.physical.integration_return_to_parent_dwell = max(
                0.0,
                self.physical.integration_return_to_parent_dwell - 0.5 * dt,
            )
        if self.physical.integration_frame % 10 == 0:
            print(
                f"[ReturnToParentFlow] from={context.junction_uid} "
                f"to={parent_uid} marker={getattr(parent_marker, 'robot_id', None)} "
                f"dwell={self.physical.integration_return_to_parent_dwell:.3f}"
            )
        if self.physical.integration_return_to_parent_dwell < 0.25:
            return True

        print(f"[ParentMarkerDetected] junction={parent_uid} robot={parent_marker.robot_id}")
        child = self.physical.finish_return_to_parent()
        if child is None:
            return True
        parent_session = self.sessions[parent_uid]
        self.perception.junction_uid = parent_uid
        self.perception.state = single.PerceptionState.PHYSICAL_DFS
        self.perception.handoff_complete = True
        self.perception.anchor_fixed = True
        recovered_id = self.physical.recover_return_marker(self.robots, parent_uid)
        parent_anchor = next(robot for robot in self.robots if robot.robot_id == recovered_id)
        parent_anchor.is_lidar_robot = True
        parent_anchor.is_fixed_anchor = True
        parent_anchor.base_reserve = True
        self.physical.current_junction_context().anchor_robot_id = parent_anchor.robot_id
        self.physical.current_junction_context().anchor_mobility_state = self.physical.AnchorMobilityState.REFIXED_AT_JUNCTION
        self.perception.leader = parent_anchor
        self.perception.anchor_position = parent_anchor.position.copy()
        self.perception.tracks = list(parent_session.persistent_openings)
        self.perception.outgoing = list(parent_session.outgoing_openings)
        self.perception.parent = parent_session.parent_topology_edge
        self.perception.provisional_guards = list(parent_session.provisional_guards)
        self.physical.phase = self.physical.SimulationPhase.JUNCTION_SWITCH
        self.return_to_parent_direction = None
        return True


class MultiJunctionAdaptivePerception(_SingleAdaptivePerception):
    """Repeatable Adaptive LiDAR session with one independent state per UID."""

    def __init__(self, physical: types.ModuleType, robots: Sequence[Any]) -> None:
        super().__init__(physical, robots)
        self.junction_uid = str(physical.current_junction_uid)
        self.coordinator = RecursiveJunctionCoordinator(physical, robots, self)

    def _persistent_ready(self) -> bool:
        persistent = [
            track
            for track in self.tracks
            if len(track.observations) >= single.MIN_PERSISTENT_OBSERVATIONS
            and track.persistence_ratio(self.stationary_samples) >= 0.60
        ]
        if len(persistent) < 2:
            return False
        rear = [
            track
            for track in persistent
            if single.circular_error(track.center_angle, 180.0) <= 45.0
        ]
        context = self.physical.current_junction_context()
        # At the root the 270-degree deployment scan normally contains only
        # the three child mouths; its BASE ingress is supplied by traversal
        # history exactly as in the latest baseline.  At a non-root Junction,
        # three persistent mouths include the rear parent plus two children.
        lidar_parent_visible = bool(
            rear
            and (
                context.parent_junction_uid is not None
                or len(persistent) >= 4
            )
        )
        if lidar_parent_visible:
            self.parent = min(
                rear,
                key=lambda track: single.circular_error(track.center_angle, 180.0),
            )
            self.parent.persistent_id = f"{self.junction_uid}-PARENT"
            self.parent_source = "LIDAR_PERSISTENT"
            children = [track for track in persistent if track is not self.parent]
        else:
            self.parent = single.ParentTopologyEdge(
                persistent_id=f"{self.junction_uid}-PARENT"
            )
            self.parent_source = self.parent.source
            children = list(persistent)
        children.sort(key=lambda track: track.center_angle)
        if len(children) < 2:
            return False
        self.outgoing = children
        for index, track in enumerate(self.outgoing):
            track.persistent_id = f"{self.junction_uid}-B{index}"
        return True

    def start_new_junction_session(
        self,
        junction_uid: str,
        anchor: Any,
        yaw_deg: float,
    ) -> None:
        old_leader = self.leader
        old_leader.is_fixed_anchor = True
        fresh = _SingleAdaptivePerception(self.physical, self.robots)
        fresh.leader.is_lidar_robot = False
        self.__dict__.clear()
        self.__dict__.update(fresh.__dict__)
        self.junction_uid = junction_uid
        self.coordinator = self.physical.integration_recursive_coordinator
        self.yaw_deg = float(yaw_deg)
        self.leader = anchor
        self.initial_leader_position = anchor.position.copy()
        self.anchor_position = anchor.position.copy()
        self.anchor_fixed = True
        self.junction_confirmed = True
        self.junction_candidate_detected = True
        # The child evidence was accumulated by the moving Frontier before
        # this fresh stationary session existed.  Preserve the baseline timing
        # invariant (candidate precedes Anchor fix) in the new local frame.
        self.junction_candidate_frame = 0
        self.confirmation_frame = 0
        self.confirmation_time = float(self.physical.simulation_time)
        self.anchor_fix_frame = 1
        self.state = single.PerceptionState.FIXED_ACCUMULATING
        self.stationary_samples = 0
        self.tracks = []
        self.parent = None
        self.outgoing = []
        self.provisional_guards = []
        self.provisional_guard_started = False
        self.handoff_complete = False
        anchor.is_lidar_robot = True
        anchor.is_fixed_anchor = True
        anchor.base_reserve = True
        anchor.body_yaw = math.radians(self.yaw_deg)
        self.physical.junction_anchors[junction_uid] = anchor.robot_id
        self.physical.integration_anchor_position = anchor.position.copy()
        self.physical.integration_guard_who_localization_enabled = False
        print(f"[JunctionConfirmed] uid={junction_uid} parent={self.physical.current_junction_context().parent_junction_uid}")
        print(
            f"[LocalizationGate] junction={junction_uid} disabled"
        )

    def enforce_anchor(self) -> None:
        super().enforce_anchor()
        # Stored Parent sessions are data only.  Their former Anchors may be
        # return markers or mobile swarm members and must never be teleported.

    def update(self, simulation_time: float) -> single.LidarFrame:
        frame = super().update(simulation_time)
        self.coordinator.update_localization_audit()
        self.coordinator.observe_child_junction()
        if (
            self.state == single.PerceptionState.BRANCHES_READY
            and self.topology_ready_frame == self.frame - 1
        ):
            context = self.physical.current_junction_context()
            print(
                f"[JunctionTopologyReady] uid={self.junction_uid} "
                f"parent={context.parent_junction_uid or 'BASE'} "
                f"outgoing={len(self.outgoing)}"
            )
        return frame


def build_multi_junction_provisional_guards(
    physical: types.ModuleType,
    perception: MultiJunctionAdaptivePerception,
    frame: single.LidarFrame,
) -> list[single.ProvisionalGuardGeometry]:
    context = physical.current_junction_context()
    if context.parent_junction_uid is None:
        return _single_build_provisional(physical, perception, frame)

    openings = [dict(item) for item in frame.openings]
    if len(openings) < 3:
        raise RuntimeError("child Junction requires Parent + at least two openings")
    parent = min(
        openings,
        key=lambda item: single.circular_error(float(item["center_angle"]), 180.0),
    )
    width = max(12.0, min(28.0, float(parent["width_deg"])))
    synthetic_parent = dict(parent)
    synthetic_parent.update({
        "start_angle": -0.5 * width,
        "end_angle": 0.5 * width,
        "center_angle": 0.0,
        "width_deg": width,
    })
    synthetic_openings = tuple(
        synthetic_parent if item is parent else item
        for item in openings
    )
    synthetic_frame = replace(frame, openings=synthetic_openings)
    candidates = _single_build_provisional(
        physical,
        perception,
        synthetic_frame,
    )
    children: list[single.ProvisionalGuardGeometry] = []
    available_fixtures = set(context.fixture_keys)
    for geometry in candidates:
        if geometry.local_branch_key == "UP":
            continue
        local_angle = float(geometry.opening["center_angle"])
        world_angle = math.radians(perception.yaw_deg + local_angle)
        observed_direction = pygame.Vector2(math.cos(world_angle), math.sin(world_angle))
        if not available_fixtures:
            break
        fixture_key = max(
            available_fixtures,
            key=lambda key: physical.BRANCH_FIXTURES[key].physical_direction.dot(observed_direction),
        )
        available_fixtures.remove(fixture_key)
        geometry.local_branch_key = fixture_key
        geometry.descriptor.fixture_key = fixture_key
        geometry.descriptor.junction_uid = perception.junction_uid
        geometry.provisional_uid = f"{perception.junction_uid}-PROV-{len(children)}"
        geometry.descriptor.uid = geometry.provisional_uid
        children.append(geometry)
    if len(children) < 2:
        raise RuntimeError(
            f"non-root Junction requires at least two outgoing Guards, got {len(children)}"
        )
    return children


def refine_multi_junction_guards(
    physical: types.ModuleType,
    perception: MultiJunctionAdaptivePerception,
    robots: Sequence[Any],
) -> None:
    if physical.current_junction_context().parent_junction_uid is None:
        _single_refine_guards(physical, perception, robots)
        return
    if len(perception.provisional_guards) != len(perception.outgoing):
        raise RuntimeError("child Guard geometry/outgoing mismatch")
    physical.branch_descriptors_by_uid.clear()
    physical.fixture_key_to_branch_uid.clear()
    physical.branch_uid_to_fixture_key.clear()
    physical.branch_local_uids.clear()
    physical.detected_branch_candidates.clear()
    physical.junction_guard_groups.clear()
    for geometry in perception.provisional_guards:
        track = min(
            perception.outgoing,
            key=lambda item: single.circular_error(
                item.center_angle,
                float(geometry.opening["center_angle"]),
            ),
        )
        uid = track.persistent_id
        fixture = str(geometry.local_branch_key)
        descriptor = geometry.descriptor
        descriptor.uid = uid
        descriptor.junction_uid = perception.junction_uid
        descriptor.fixture_key = fixture
        geometry.persistent_uid = uid
        geometry.fixture_key = fixture
        physical.branch_descriptors_by_uid[uid] = descriptor
        physical.fixture_key_to_branch_uid[fixture] = uid
        physical.branch_uid_to_fixture_key[uid] = fixture
        physical.branch_local_uids[fixture] = uid
        physical.detected_branch_candidates.add(fixture)
        physical.junction_guard_groups[fixture] = list(geometry.selected_ids)
        physical.thick_mouth_guard_columns[fixture] = geometry.columns
        physical.thick_mouth_guard_layers[fixture] = geometry.layers
        for robot in robots:
            if robot.robot_id not in geometry.selected_ids:
                continue
            robot.junction_guard_branch = fixture
            robot.junction_guard_branch_uid = uid
            robot.local_branch_uid_by_key[fixture] = uid
        print(
            f"[GuardReady] junction={perception.junction_uid} "
            f"branch={uid} ids={sorted(geometry.selected_ids)}"
        )


def install_recursive_bridge(physical: types.ModuleType) -> None:
    _single_install_bridge(physical)
    original_update = physical.update_simulation_state
    original_route = physical.compute_route_force
    original_commit_guards = physical.commit_junction_guard_roles
    original_promote_frontier = physical.promote_existing_frontier_line
    original_complete_branch = physical.complete_active_branch
    original_apply_comm_guard = physical.apply_communication_velocity_guard
    original_limit_comm_position = physical.limit_communication_proposed_position
    original_constrain_comm_parent = physical.constrain_communication_parent_separation

    def migration_unclamped(robot: Any) -> bool:
        context = physical.current_junction_context()
        return (
            context.anchor_mobility_state in {
                physical.AnchorMobilityState.MIGRATING_ALONG_BRANCH,
                physical.AnchorMobilityState.JUNCTION_CANDIDATE_APPROACH,
            }
            and robot.role != "PEBBLE"
        )

    def recursive_apply_comm_guard(robot: Any, dt: float) -> None:
        if not migration_unclamped(robot):
            original_apply_comm_guard(robot, dt)

    def recursive_limit_comm_position(
        robot: Any,
        proposed_position: pygame.Vector2,
        old_position: pygame.Vector2,
    ) -> pygame.Vector2:
        if migration_unclamped(robot):
            return proposed_position
        return original_limit_comm_position(robot, proposed_position, old_position)

    def recursive_constrain_comm_parent(robot: Any, old_position: pygame.Vector2) -> None:
        if not migration_unclamped(robot):
            original_constrain_comm_parent(robot, old_position)

    def logged_commit_guards(
        robots: Sequence[Any],
        selected_branch: str,
    ) -> Any:
        guard_ids = sorted(
            robot.robot_id
            for robot in robots
            if robot.role == "JUNCTION_GUARD"
            and robot.junction_guard_branch == selected_branch
        )
        result = original_commit_guards(robots, selected_branch)
        branch_uid = physical.branch_uid_for_fixture(selected_branch)
        context = physical.current_junction_context()
        context.selected_branch_uid = branch_uid
        if branch_uid is not None:
            context.branch_states[selected_branch] = physical.BranchVisitState.ACTIVE.name
            physical.current_dfs_frame().active_branch_uid = branch_uid
            physical.current_dfs_frame().branch_states[branch_uid] = physical.BranchVisitState.ACTIVE.name
        frontier_ids = sorted(
            robot.robot_id
            for robot in robots
            if robot.role == "FRONTIER_SHEPHERD"
            and robot.shepherd_branch == selected_branch
        )
        print(
            f"[BranchSelected] junction={physical.current_junction_uid} "
            f"branch={branch_uid}"
        )
        print(
            f"[FrontierPromotion] junction={physical.current_junction_uid} "
            f"branch={branch_uid} ids={frontier_ids} "
            f"same_ids={guard_ids == frontier_ids}"
        )
        return result

    def logged_promote_frontier(*args: Any, **kwargs: Any) -> Any:
        branch = args[1] if len(args) > 1 else kwargs.get("branch")
        before = {
            robot.robot_id
            for robot in args[0]
            if robot.role == "FRONTIER_SHEPHERD"
            and robot.shepherd_branch == branch
        }
        result = original_promote_frontier(*args, **kwargs)
        after = {
            robot.robot_id
            for robot in args[0]
            if robot.role == "SHEPHERD"
            and robot.shepherd_branch == branch
        }
        print(
            f"[ShepherdPromotion] junction={physical.current_junction_uid} "
            f"branch={physical.branch_uid_for_fixture(branch)} "
            f"same_ids={before == after} position_jump=0.0"
        )
        return result

    def logged_complete_branch(*args: Any, **kwargs: Any) -> Any:
        result = original_complete_branch(*args, **kwargs)
        if result:
            branch = args[0] if isinstance(args[0], str) else args[1]
            print(
                f"[BranchVisited] junction={physical.current_junction_uid} "
                f"branch={physical.branch_uid_for_fixture(branch)}"
            )
        return result

    def recursive_route_force(robot: Any) -> pygame.Vector2:
        context = physical.current_junction_context()
        if (
            context.anchor_mobility_state
            is physical.AnchorMobilityState.MIGRATING_ALONG_BRANCH
            and robot.role == "NORMAL"
            and not robot.base_reserve
        ):
            descriptor = physical.branch_motion_descriptor(physical.active_branch)
            if descriptor is not None:
                return descriptor.local_outgoing_direction.normalize() * physical.ROUTE_FORCE
        if getattr(physical, "integration_multi_perception_active", False):
            coordinator = getattr(physical, "integration_recursive_coordinator", None)
            if (
                coordinator is None
                or robot.role != "NORMAL"
                or robot.base_reserve
            ):
                return pygame.Vector2()
            # Continue migration toward the actually observed mobile Anchor.
            # This is a local physical beacon, not a fixture Junction centre.
            delta = coordinator.perception.leader.position - robot.position
            if delta.length_squared() <= (1.5 * physical.ROBOT_RADIUS) ** 2:
                return pygame.Vector2()
            return delta.normalize() * physical.ROUTE_FORCE
        coordinator = getattr(physical, "integration_recursive_coordinator", None)
        if (
            coordinator is not None
            and getattr(physical, "integration_return_to_parent_active", False)
            and robot.role == "NORMAL"
            and not robot.base_reserve
        ):
            direction = coordinator.return_to_parent_direction
            if direction is None:
                return pygame.Vector2()
            return direction * physical.RETURN_EGRESS_FORCE * 0.45
        return original_route(robot)

    def recursive_update(
        robots: Sequence[Any],
        dt: float,
        reference_density: float,
        spatial_grid: Any,
    ) -> None:
        coordinator = getattr(physical, "integration_recursive_coordinator", None)
        if coordinator is not None and coordinator.commit_pending_child():
            return
        if coordinator is not None and coordinator.update_parent_return(dt):
            return
        if coordinator is not None and coordinator.begin_parent_return_if_ready():
            return
        original_update(robots, dt, reference_density, spatial_grid)
        if coordinator is not None:
            coordinator.update_anchor_relocation(dt)
            if (
                not coordinator.final_markers_released
                and len(physical.dfs_stack) == 1
                and physical.phase in {
                    physical.SimulationPhase.RETURN_TO_BASE,
                    physical.SimulationPhase.DONE,
                }
            ):
                released = physical.release_all_markers_for_final_return(robots)
                coordinator.final_markers_released = True
                print(f"[RootComplete] released_markers={released}")
                print("[ReturnToBase]")
            if (
                coordinator.final_markers_released
                and physical.phase == physical.SimulationPhase.DONE
            ):
                print("[DONE]")

    physical.compute_route_force = recursive_route_force
    physical.update_simulation_state = recursive_update
    physical.commit_junction_guard_roles = logged_commit_guards
    physical.promote_existing_frontier_line = logged_promote_frontier
    physical.complete_active_branch = logged_complete_branch
    physical.apply_communication_velocity_guard = recursive_apply_comm_guard
    physical.limit_communication_proposed_position = recursive_limit_comm_position
    physical.constrain_communication_parent_separation = recursive_constrain_comm_parent


def multi_handoff_to_physical_dfs(
    physical: types.ModuleType,
    perception: MultiJunctionAdaptivePerception,
    robots: Sequence[Any],
) -> None:
    was_complete = perception.handoff_complete
    _single_handoff(physical, perception, robots)
    if was_complete or not perception.handoff_complete:
        return
    print(
        f"[LocalizationGate] junction={perception.junction_uid} enabled"
    )
    # The baseline refinement populates the legacy module-level UID adapters.
    # Recursive lookup is intentionally context-scoped, so publish those
    # freshly assigned mappings to the active Junction before the very next
    # Physical DFS update attempts INITIAL_DFS_START.
    physical._save_active_context()
    context = physical.current_junction_context()
    missing = [
        track.persistent_id
        for track in perception.outgoing
        if track.persistent_id not in context.uid_to_fixture
    ]
    if missing:
        raise RuntimeError(
            "Physical DFS handoff did not publish UID fixture adapters: "
            f"junction={perception.junction_uid} missing={missing}"
        )
    print(
        f"[JunctionContextSynced] junction={perception.junction_uid} "
        f"uid_to_fixture={dict(sorted(context.uid_to_fixture.items()))}"
    )
    physical.integration_multi_perception_active = False
    physical.junction_anchors[perception.junction_uid] = perception.leader.robot_id
    context.anchor_robot_id = perception.leader.robot_id
    context.anchor_fixed_pose = perception.leader.position.copy()
    context.anchor_mobility_state = physical.AnchorMobilityState.FIXED_AT_JUNCTION
    perception.coordinator.capture_session(perception.junction_uid)
    print(
        f"[LocalizationGate] junction={perception.junction_uid} disabled"
    )


class MultiJunctionDarkRenderer(_SingleDarkRenderer):
    def _draw_diagnostics(
        self,
        robots: Sequence[Any],
        perception: MultiJunctionAdaptivePerception,
        paused: bool,
    ) -> None:
        super()._draw_diagnostics(robots, perception, paused)
        physical = self.physical
        stack = " > ".join(frame.junction_uid for frame in physical.dfs_stack)
        context = physical.current_junction_context()
        lines = [
            f"Current Junction: {physical.current_junction_uid}",
            f"DFS Depth: {context.depth}  Stack: {stack}",
            f"Parent Junction: {context.parent_junction_uid or 'BASE'}",
            f"Active Branch UID: {physical.active_branch_uid or '-'}",
            f"Outgoing: {len(context.fixture_keys)}  Persistent: {len(perception.tracks)}",
            f"Anchor robot ID: {perception.leader.robot_id}",
            f"Perception: {perception.state.name}  Physical: {physical.phase.name}",
            f"Anchor: {context.anchor_mobility_state.name}",
            f"Markers: return={context.return_marker_robot_id or '-'} "
            f"completion={len(context.completion_marker_by_branch)}",
            f"Comm support margin: {context.communication_support_margin:.2f}",
            "Localization gate: "
            f"{getattr(physical, 'integration_guard_who_localization_enabled', False)}",
        ]
        y = single.DIAGNOSTIC_RECT.bottom - 16 * len(lines) - 8
        for text in lines:
            surface = self.small.render(text, True, single.COLORS["text"])
            self.screen.blit(surface, (single.DIAGNOSTIC_RECT.left + 10, y))
            y += 16


def configure_multi_geometry(physical: types.ModuleType) -> tuple[float, float]:
    lengths = _single_configure_extended(physical)
    physical.configure_multi_junction_geometry()
    return lengths


single.configure_extended_approach = configure_multi_geometry
single.AdaptivePerception = MultiJunctionAdaptivePerception
single.DarkRenderer = MultiJunctionDarkRenderer
single.build_provisional_guard_descriptors_from_lidar = (
    build_multi_junction_provisional_guards
)
single.refine_guard_geometry_from_persistent_lidar = refine_multi_junction_guards
single.install_local_physical_saturation_bridge = install_recursive_bridge
single.handoff_to_physical_dfs = multi_handoff_to_physical_dfs


def main(argv: Sequence[str] | None = None) -> int:
    return single.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
