"""Recursive multi-Junction adapter over the latest Physical DFS backend.

The authoritative SPH, robot, communication, Guard/Frontier/Shepherd lineage,
and physical backtracking implementation is loaded from the current
``single_junction_sph_dfs_environment.py`` definition section.  This module
adds only the two-Junction fixture and Junction-scoped topology/runtime state.
It deliberately owns no second world and no second robot array.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Any, Optional

import pygame


HERE = Path(__file__).resolve().parent
SINGLE_JUNCTION_SOURCE = HERE / "single_junction_sph_dfs_environment.py"


def _load_latest_single_junction_definitions() -> None:
    source = SINGLE_JUNCTION_SOURCE.read_text(encoding="utf-8")
    marker = "robots, reference_density, color_reference_density " + "= initialize_simulation()"
    if marker not in source:
        raise RuntimeError("latest Physical DFS definition marker not found")
    definitions = source[: source.index(marker)]
    exec(
        compile(definitions, str(SINGLE_JUNCTION_SOURCE), "exec"),
        globals(),
    )


_load_latest_single_junction_definitions()


class RecursiveJunctionPhase(Enum):
    ACTIVE = auto()
    DISCOVER_CHILD_JUNCTION = auto()
    RETURN_TO_PARENT_JUNCTION = auto()
    SUBTREE_COMPLETE = auto()


class AnchorMobilityState(Enum):
    """Physical Anchor lifecycle; communication never confirms topology."""

    FIXED_AT_JUNCTION = auto()
    RELOCATION_REQUESTED = auto()
    PROBING_ALONG_BRANCH = auto()
    MIGRATING_ALONG_BRANCH = auto()
    JUNCTION_CANDIDATE_APPROACH = auto()
    FIXED_ACCUMULATING = auto()
    REFIXED_AT_JUNCTION = auto()
    RETURNING_TO_PARENT = auto()


class MarkerType(Enum):
    BRANCH_COMPLETION = auto()
    JUNCTION_RETURN = auto()


class BranchVisitState(Enum):
    UNVISITED = auto()
    ACTIVE = auto()
    ACTIVE_CHILD = auto()
    VISITED = auto()


@dataclass
class MarkerRecord:
    """Local marker memory.  No fixture centre or global route is stored."""

    marker_type: MarkerType
    robot_id: int
    junction_uid: str
    branch_uid: str | None = None
    parent_junction_uid: str | None = None
    completion_epoch: int | None = None
    dfs_depth: int = 0
    suspended_active_branch_uid: str | None = None
    local_ingress_direction: pygame.Vector2 | None = None
    local_return_direction: pygame.Vector2 | None = None


@dataclass(frozen=True)
class BranchFixture:
    """Collision/render adapter; never a DFS branch-choice input."""

    fixture_key: str
    junction_uid: str
    corridor_rect: pygame.Rect
    physical_direction: pygame.Vector2
    length: float
    dead_end_rect: pygame.Rect | None
    early_capture_rect: pygame.Rect | None
    terminates_in_junction: bool = False


@dataclass(frozen=True)
class JunctionFixture:
    """Physical free-space adapter for one Junction."""

    junction_uid: str
    rect: pygame.Rect
    center: pygame.Vector2
    incoming_fixture_key: str
    outgoing_fixture_keys: tuple[str, ...]


@dataclass
class TopologyEdgeRecord:
    edge_uid: str
    parent_junction_uid: str
    parent_branch_uid: str
    child_junction_uid: str | None = None
    completion_epoch: int | None = None


@dataclass
class JunctionDFSFrame:
    junction_uid: str
    parent_junction_uid: str | None
    parent_branch_uid: str | None
    parent_edge_uid: str | None
    incoming_direction_local: pygame.Vector2 | None = None
    return_direction_local: pygame.Vector2 | None = None
    branch_uids: list[str] = field(default_factory=list)
    branch_states: dict[str, str] = field(default_factory=dict)
    active_branch_uid: str | None = None
    return_marker_robot_id: int | None = None
    completion_marker_by_branch: dict[str, int] = field(default_factory=dict)
    depth: int = 0

    @property
    def incoming_branch_uid(self) -> str | None:
        """Compatibility name used by the first recursive adapter."""
        return self.parent_branch_uid

    @property
    def active_child_uid(self) -> str | None:
        return self.active_branch_uid

    @active_child_uid.setter
    def active_child_uid(self, value: str | None) -> None:
        self.active_branch_uid = value

    @property
    def completed_child_uids(self) -> set[str]:
        return {
            uid for uid, state in self.branch_states.items()
            if state == BranchVisitState.VISITED.name
        }


# Backwards-compatible public spelling for the initial adapter.
DFSFrame = JunctionDFSFrame


@dataclass
class JunctionRuntimeContext:
    junction_uid: str
    parent_junction_uid: str | None
    parent_edge_uid: str | None
    depth: int
    fixture_keys: tuple[str, ...]
    branch_states: dict[str, str]
    gate_states: dict[str, str]
    parent_return_direction: pygame.Vector2 | None = None
    descriptors: dict[str, Any] = field(default_factory=dict)
    fixture_to_uid: dict[str, str] = field(default_factory=dict)
    uid_to_fixture: dict[str, str] = field(default_factory=dict)
    local_uids: dict[str, str] = field(default_factory=dict)
    guard_groups: dict[str, list[int]] = field(default_factory=dict)
    wall_lifecycle: dict[str, dict[str, Any]] = field(default_factory=dict)
    pending_pebbles: dict[str, int] = field(default_factory=dict)
    anchor_robot_id: int | None = None
    selected_branch_uid: str | None = None
    recursive_phase: RecursiveJunctionPhase = RecursiveJunctionPhase.ACTIVE
    saturation_state: Any = None
    branch_order_plan: list[str] = field(default_factory=list)
    branch_fixture_order_plan: list[str] = field(default_factory=list)
    detected_candidates: set[str] = field(default_factory=set)
    distributed_consensus_uid: str | None = None
    anchor_mobility_state: AnchorMobilityState = AnchorMobilityState.FIXED_AT_JUNCTION
    anchor_fixed_pose: pygame.Vector2 | None = None
    return_marker_robot_id: int | None = None
    completion_marker_by_branch: dict[str, int] = field(default_factory=dict)
    communication_support_margin: float = float("inf")
    communication_low_dwell: float = 0.0
    legacy_branch_runtime: dict[str, Any] = field(default_factory=dict)
    tracker_states: dict[str, dict[str, Any]] = field(default_factory=dict)
    return_to_parent_active: bool = False
    return_to_parent_dwell: float = 0.0


J0_UID = "J0"
J1_UID = "J1"

# The existing RIGHT corridor terminates at the centre of J1.  This is a
# collision fixture fact only; discovery is still gated by live LiDAR evidence.
J1_CENTER = pygame.Vector2(
    center_x + half_width + right_length,
    center_y,
)
J1_RECT = pygame.Rect(
    round(J1_CENTER.x - half_width),
    round(J1_CENTER.y - half_width),
    corridor_width,
    corridor_width,
)
J1_UP_RECT = pygame.Rect(
    round(J1_CENTER.x - half_width),
    round(J1_CENTER.y - half_width - normal_length),
    corridor_width,
    normal_length,
)
J1_DOWN_RECT = pygame.Rect(
    round(J1_CENTER.x - half_width),
    round(J1_CENTER.y + half_width),
    corridor_width,
    normal_length,
)

J0_FIXTURE_KEYS = ("UP", "LEFT", "RIGHT")
J1_FIXTURE_KEYS = ("J1_UP", "J1_DOWN")

JUNCTION_FIXTURES: dict[str, JunctionFixture] = {
    J0_UID: JunctionFixture(
        junction_uid=J0_UID,
        rect=junction_rect.copy(),
        center=pygame.Vector2(center_x, center_y),
        incoming_fixture_key="BOTTOM",
        outgoing_fixture_keys=J0_FIXTURE_KEYS,
    ),
    J1_UID: JunctionFixture(
        junction_uid=J1_UID,
        rect=J1_RECT.copy(),
        center=J1_CENTER.copy(),
        incoming_fixture_key="RIGHT",
        outgoing_fixture_keys=J1_FIXTURE_KEYS,
    ),
}

_off_map_rect = pygame.Rect(-10000, -10000, 1, 1)
BRANCH_FIXTURES: dict[str, BranchFixture] = {
    "UP": BranchFixture(
        "UP", J0_UID, up_rect.copy(), pygame.Vector2(0.0, -1.0),
        float(normal_length), dead_end_regions["UP"].copy(),
        early_capture_regions["UP"].copy(),
    ),
    "LEFT": BranchFixture(
        "LEFT", J0_UID, left_rect.copy(), pygame.Vector2(-1.0, 0.0),
        float(normal_length), dead_end_regions["LEFT"].copy(),
        early_capture_regions["LEFT"].copy(),
    ),
    "RIGHT": BranchFixture(
        "RIGHT", J0_UID, right_rect.copy(), pygame.Vector2(1.0, 0.0),
        float(right_length), None, None, terminates_in_junction=True,
    ),
    "J1_UP": BranchFixture(
        "J1_UP", J1_UID, J1_UP_RECT.copy(), pygame.Vector2(0.0, -1.0),
        float(normal_length),
        pygame.Rect(J1_UP_RECT.left, J1_UP_RECT.top, corridor_width, END_REGION_DEPTH),
        pygame.Rect(J1_UP_RECT.left, J1_UP_RECT.top, corridor_width, EARLY_CAPTURE_DEPTH),
    ),
    "J1_DOWN": BranchFixture(
        "J1_DOWN", J1_UID, J1_DOWN_RECT.copy(), pygame.Vector2(0.0, 1.0),
        float(normal_length),
        pygame.Rect(
            J1_DOWN_RECT.left,
            J1_DOWN_RECT.bottom - END_REGION_DEPTH,
            corridor_width,
            END_REGION_DEPTH,
        ),
        pygame.Rect(
            J1_DOWN_RECT.left,
            J1_DOWN_RECT.bottom - EARLY_CAPTURE_DEPTH,
            corridor_width,
            EARLY_CAPTURE_DEPTH,
        ),
    ),
}

# Extend compatibility registries used by the latest physical implementation.
BRANCH_DIRECTIONS.update({
    key: fixture.physical_direction.copy()
    for key, fixture in BRANCH_FIXTURES.items()
})
BRANCH_LENGTHS.update({
    key: fixture.length
    for key, fixture in BRANCH_FIXTURES.items()
})
BRANCH_TARGET_NODE.update({
    "J1_UP": "J1_UP_TARGET",
    "J1_DOWN": "J1_DOWN_TARGET",
})
TOPOLOGY_ADJACENCY.update({
    "J1": {"J0", "J1_UP_TARGET", "J1_DOWN_TARGET"},
    "J1_UP_TARGET": {"J1"},
    "J1_DOWN_TARGET": {"J1"},
})
dead_end_regions.update({
    key: fixture.dead_end_rect.copy()
    for key, fixture in BRANCH_FIXTURES.items()
    if fixture.dead_end_rect is not None
})
early_capture_regions.update({
    key: fixture.early_capture_rect.copy()
    for key, fixture in BRANCH_FIXTURES.items()
    if fixture.early_capture_rect is not None
})
# J0 RIGHT is a traversed topology edge, never a terminal dead end.
dead_end_regions["RIGHT"] = _off_map_rect.copy()
early_capture_regions["RIGHT"] = _off_map_rect.copy()


def _refresh_multi_fixture_geometry() -> None:
    """Place J1 at the *configured* J0 RIGHT end.

    The latest Adaptive front-end first normalizes the legacy asymmetric
    RIGHT length.  Recompute every collision-only J1 fixture afterwards so
    physical depth, LiDAR discovery, and rendering describe the same map.
    """
    global J1_CENTER, J1_RECT, J1_UP_RECT, J1_DOWN_RECT

    J1_CENTER.update(center_x + half_width + right_length, center_y)
    J1_RECT.update(
        round(J1_CENTER.x - half_width),
        round(J1_CENTER.y - half_width),
        corridor_width,
        corridor_width,
    )
    J1_UP_RECT.update(
        round(J1_CENTER.x - half_width),
        round(J1_CENTER.y - half_width - normal_length),
        corridor_width,
        normal_length,
    )
    J1_DOWN_RECT.update(
        round(J1_CENTER.x - half_width),
        round(J1_CENTER.y + half_width),
        corridor_width,
        normal_length,
    )
    JUNCTION_FIXTURES[J1_UID] = JunctionFixture(
        junction_uid=J1_UID,
        rect=J1_RECT.copy(),
        center=J1_CENTER.copy(),
        incoming_fixture_key="RIGHT",
        outgoing_fixture_keys=J1_FIXTURE_KEYS,
    )
    BRANCH_FIXTURES["RIGHT"] = BranchFixture(
        "RIGHT", J0_UID, right_rect.copy(), pygame.Vector2(1.0, 0.0),
        float(right_length), None, None, terminates_in_junction=True,
    )
    BRANCH_FIXTURES["J1_UP"] = BranchFixture(
        "J1_UP", J1_UID, J1_UP_RECT.copy(), pygame.Vector2(0.0, -1.0),
        float(normal_length),
        pygame.Rect(J1_UP_RECT.left, J1_UP_RECT.top, corridor_width, END_REGION_DEPTH),
        pygame.Rect(J1_UP_RECT.left, J1_UP_RECT.top, corridor_width, EARLY_CAPTURE_DEPTH),
    )
    BRANCH_FIXTURES["J1_DOWN"] = BranchFixture(
        "J1_DOWN", J1_UID, J1_DOWN_RECT.copy(), pygame.Vector2(0.0, 1.0),
        float(normal_length),
        pygame.Rect(J1_DOWN_RECT.left, J1_DOWN_RECT.bottom - END_REGION_DEPTH, corridor_width, END_REGION_DEPTH),
        pygame.Rect(J1_DOWN_RECT.left, J1_DOWN_RECT.bottom - EARLY_CAPTURE_DEPTH, corridor_width, EARLY_CAPTURE_DEPTH),
    )
    for key in ("RIGHT", "J1_UP", "J1_DOWN"):
        BRANCH_DIRECTIONS[key] = BRANCH_FIXTURES[key].physical_direction.copy()
        BRANCH_LENGTHS[key] = BRANCH_FIXTURES[key].length
    dead_end_regions["J1_UP"] = BRANCH_FIXTURES["J1_UP"].dead_end_rect.copy()
    dead_end_regions["J1_DOWN"] = BRANCH_FIXTURES["J1_DOWN"].dead_end_rect.copy()
    early_capture_regions["J1_UP"] = BRANCH_FIXTURES["J1_UP"].early_capture_rect.copy()
    early_capture_regions["J1_DOWN"] = BRANCH_FIXTURES["J1_DOWN"].early_capture_rect.copy()


def _multi_cross_boundary() -> list[tuple[float, float]]:
    """Return one simple polygon describing the J0/J1 free-space union."""
    x0 = center_x
    y0 = center_y
    h = half_width
    length = normal_length
    x1 = J1_CENTER.x
    return [
        (x0 - h, y0 - h - length),
        (x0 + h, y0 - h - length),
        (x0 + h, y0 - h),
        (x1 - h, y0 - h),
        (x1 - h, y0 - h - length),
        (x1 + h, y0 - h - length),
        (x1 + h, y0 + h + length),
        (x1 - h, y0 + h + length),
        (x1 - h, y0 + h),
        (x0 + h, y0 + h),
        (x0 + h, y0 + h + base_length),
        (x0 - h, y0 + h + base_length),
        (x0 - h, y0 + h),
        (x0 - h - length, y0 + h),
        (x0 - h - length, y0 - h),
        (x0 - h, y0 - h),
    ]


def configure_multi_junction_geometry() -> tuple[float, float]:
    """Install the two-Junction collision mask without changing SPH scales."""
    global cross_points, floor_surface, walkable_mask
    global SCREEN_WIDTH, right_rect

    _refresh_multi_fixture_geometry()
    required_width = int(J1_CENTER.x + half_width + 40)
    SCREEN_WIDTH = max(SCREEN_WIDTH, required_width)
    cross_points = _multi_cross_boundary()
    right_rect = pygame.Rect(
        center_x + half_width,
        center_y - half_width,
        round(right_length),
        corridor_width,
    )
    # Refresh RIGHT once more because its adapter stores a Rect copy.
    BRANCH_FIXTURES["RIGHT"] = BranchFixture(
        "RIGHT", J0_UID, right_rect.copy(), pygame.Vector2(1.0, 0.0),
        float(right_length), None, None, terminates_in_junction=True,
    )
    floor_surface = pygame.Surface(
        (SCREEN_WIDTH, SCREEN_HEIGHT),
        pygame.SRCALPHA,
    )
    floor_surface.fill((0, 0, 0, 0))
    pygame.draw.polygon(floor_surface, (255, 255, 255, 255), cross_points)
    walkable_mask = pygame.mask.from_surface(floor_surface)
    # The latest integration's baseline geometry pass reinstalls RIGHT as a
    # terminal branch before this adapter runs.  Keep that shared corridor
    # non-terminal; live LiDAR evidence, not this fixture flag, decides whether
    # a child Junction has been reached.
    dead_end_regions["RIGHT"] = _off_map_rect.copy()
    early_capture_regions["RIGHT"] = _off_map_rect.copy()
    print(
        f"[MultiMap] J0=({center_x:.1f},{center_y:.1f}) "
        f"J1=({J1_CENTER.x:.1f},{J1_CENTER.y:.1f}) "
        f"J1_outgoing={len(J1_FIXTURE_KEYS)}"
    )
    return float(base_length), float(base_length)


configure_multi_junction_geometry()


_single_get_robot_region = get_robot_region


def get_robot_region(position: pygame.Vector2) -> str:
    point = (int(position.x), int(position.y))
    if J1_RECT.collidepoint(point):
        return "J1_JUNCTION"
    if J1_UP_RECT.collidepoint(point):
        return "J1_UP"
    if J1_DOWN_RECT.collidepoint(point):
        return "J1_DOWN"
    return _single_get_robot_region(position)


def is_region_allowed(position: pygame.Vector2) -> bool:
    return get_robot_region(position) in {
        "BOTTOM", "JUNCTION", "UP", "LEFT", "RIGHT",
        "J1_JUNCTION", "J1_UP", "J1_DOWN",
    }


def is_walkable(position: pygame.Vector2, radius: float) -> bool:
    x = int(round(position.x))
    y = int(round(position.y))
    pixel_radius = max(1, int(round(radius)))
    diagonal = int(round(pixel_radius / 2**0.5))
    for dx, dy in (
        (0, 0), (pixel_radius, 0), (-pixel_radius, 0),
        (0, pixel_radius), (0, -pixel_radius),
        (diagonal, diagonal), (diagonal, -diagonal),
        (-diagonal, diagonal), (-diagonal, -diagonal),
    ):
        px, py = x + dx, y + dy
        if not (0 <= px < SCREEN_WIDTH and 0 <= py < SCREEN_HEIGHT):
            return False
        if walkable_mask.get_at((px, py)) == 0:
            return False
    return is_region_allowed(position)


def get_branch_entrance(branch: str) -> pygame.Vector2:
    fixture = BRANCH_FIXTURES.get(branch)
    if fixture is None:
        raise ValueError(f"Unknown branch fixture: {branch}")
    junction = JUNCTION_FIXTURES[fixture.junction_uid]
    return junction.center + fixture.physical_direction * half_width


def get_region_entrance(region: str) -> pygame.Vector2 | None:
    if region == "BOTTOM":
        return pygame.Vector2(center_x, center_y + half_width)
    if region == "J1_JUNCTION":
        return J1_CENTER.copy()
    if region in BRANCH_FIXTURES:
        return get_branch_entrance(region)
    return None


def get_branch_tip_target(branch: str) -> pygame.Vector2:
    fixture = BRANCH_FIXTURES[branch]
    return (
        get_branch_entrance(branch)
        + fixture.physical_direction * (fixture.length - 18.0)
    )


def branch_progress_position(position: pygame.Vector2, branch: str) -> float:
    fixture = BRANCH_FIXTURES[branch]
    return float(position.dot(fixture.physical_direction))


def branch_progress(robot: "Robot", branch: str) -> float:
    return branch_progress_position(robot.position, branch)


def branch_depth_from_junction(
    position: pygame.Vector2,
    branch: str,
) -> float:
    fixture = BRANCH_FIXTURES[branch]
    depth = (position - get_branch_entrance(branch)).dot(
        fixture.physical_direction
    )
    return clamp(depth, 0.0, fixture.length)


def branch_point_at_depth(branch: str, depth: float) -> pygame.Vector2:
    fixture = BRANCH_FIXTURES[branch]
    return (
        get_branch_entrance(branch)
        + fixture.physical_direction
        * clamp(depth, 0.0, fixture.length)
    )


def _new_runtime_context(
    junction_uid: str,
    parent_junction_uid: str | None,
    parent_edge_uid: str | None,
    depth: int,
    fixture_keys: tuple[str, ...] | None = None,
) -> JunctionRuntimeContext:
    fixtures = fixture_keys
    if fixtures is None:
        fixture = JUNCTION_FIXTURES.get(junction_uid)
        if fixture is None:
            raise RuntimeError(
                "collision adapter must publish fixture keys after LiDAR confirmation: "
                f"{junction_uid}"
            )
        fixtures = fixture.outgoing_fixture_keys
    return JunctionRuntimeContext(
        junction_uid=junction_uid,
        parent_junction_uid=parent_junction_uid,
        parent_edge_uid=parent_edge_uid,
        depth=depth,
        fixture_keys=fixtures,
        branch_states={key: "UNVISITED" for key in fixtures},
        gate_states={key: "OPEN" for key in fixtures},
    )


junction_contexts: dict[str, JunctionRuntimeContext] = {
    J0_UID: _new_runtime_context(J0_UID, None, None, 0),
}
junctions[J0_UID].branch_states = junction_contexts[J0_UID].branch_states
junctions[J0_UID].gate_states = junction_contexts[J0_UID].gate_states
junction_perception_sessions: dict[str, Any] = {}
junction_anchors: dict[str, int] = {}
topology_edges: dict[str, TopologyEdgeRecord] = {}
marker_registry: dict[int, MarkerRecord] = {}
junction_uid_counter = 1
dfs_stack: list[DFSFrame] = [
    JunctionDFSFrame(
        junction_uid=J0_UID,
        parent_junction_uid=None,
        parent_branch_uid=None,
        parent_edge_uid=None,
        branch_states={},
        depth=0,
    ),
]
current_junction_uid = J0_UID
integration_wall_lifecycle: dict[str, dict[str, Any]] = {}
integration_return_to_parent_active = False
integration_return_to_parent_dwell = 0.0


def current_junction_context() -> JunctionRuntimeContext:
    return junction_contexts[current_junction_uid]


def current_dfs_frame() -> JunctionDFSFrame:
    if not dfs_stack:
        raise RuntimeError("DFS stack is empty")
    return dfs_stack[-1]


def next_junction_uid() -> str:
    """Allocate runtime topology identity independently of map fixtures."""
    global junction_uid_counter
    while f"J{junction_uid_counter}" in junction_contexts:
        junction_uid_counter += 1
    uid = f"J{junction_uid_counter}"
    junction_uid_counter += 1
    return uid


def _sync_frame_from_context(context: JunctionRuntimeContext) -> None:
    frame = next(
        (item for item in reversed(dfs_stack) if item.junction_uid == context.junction_uid),
        None,
    )
    if frame is None:
        return
    frame.branch_uids = list(context.fixture_to_uid.values())
    frame.branch_states = {
        context.fixture_to_uid.get(key, key): state
        for key, state in context.branch_states.items()
    }
    frame.active_branch_uid = context.selected_branch_uid
    frame.return_marker_robot_id = context.return_marker_robot_id
    frame.completion_marker_by_branch = dict(context.completion_marker_by_branch)


def _ensure_legacy_branch_registries(fixture_keys: tuple[str, ...]) -> None:
    """Extend baseline dictionaries that were initialized with J0 keys only."""
    zero_maps = (
        current_visited_branch_leakage,
        thick_mouth_guard_layers,
        thick_mouth_guard_columns,
        last_distributed_vote_counts,
    )
    false_maps = (branch_dead_end_confirmed, branch_backflow_started)
    float_maps = (effective_branch_widths, observed_dead_end_depths)
    for key in fixture_keys:
        for mapping in zero_maps:
            mapping.setdefault(key, 0)
        for mapping in false_maps:
            mapping.setdefault(key, False)
        for mapping in float_maps:
            mapping.setdefault(key, 0.0)
        BRANCH_COLORS.setdefault(key, BRANCH_COLORS["UP"])
        PROXY_POINT_COLORS.setdefault(key, PROXY_POINT_COLORS["UP"])

    metric_defaults = {
        "visited_branch_reentry_counts": 0,
        "visited_branch_reentry_robot_ids": set,
        "visited_branch_max_inside": 0,
        "visited_branch_robot_seconds": 0.0,
        "exploration_leak_reentry_counts": 0,
        "exploration_leak_reentry_robot_ids": set,
        "exploration_leak_max_inside": 0,
        "exploration_leak_robot_seconds": 0.0,
    }
    for name, default in metric_defaults.items():
        mapping = getattr(metrics, name)
        for key in fixture_keys:
            mapping.setdefault(key, default() if callable(default) else default)

    tracker = globals().get("junction_inference_tracker")
    if tracker is not None:
        for key in fixture_keys:
            tracker.cohort_counts.setdefault(key, 0)
            tracker.cohort_travel.setdefault(key, 0.0)
            tracker.cohort_depth.setdefault(key, 0.0)
            tracker.cohort_dwell.setdefault(key, 0.0)
            tracker.cohort_member_ids.setdefault(key, set())


def _save_active_context() -> None:
    context = current_junction_context()
    context.branch_states = dict(branch_states)
    context.gate_states = dict(branch_gate_states)
    context.descriptors = dict(branch_descriptors_by_uid)
    context.fixture_to_uid = dict(fixture_key_to_branch_uid)
    context.uid_to_fixture = dict(branch_uid_to_fixture_key)
    context.local_uids = dict(branch_local_uids)
    context.guard_groups = {
        key: list(value) for key, value in junction_guard_groups.items()
    }
    context.wall_lifecycle = dict(
        globals().get("integration_wall_lifecycle", {})
    )
    context.pending_pebbles = dict(pending_pebble_robot_ids)
    context.selected_branch_uid = active_branch_uid
    context.branch_order_plan = list(branch_order_plan)
    context.branch_fixture_order_plan = list(branch_fixture_order_plan)
    context.detected_candidates = set(detected_branch_candidates)
    context.distributed_consensus_uid = distributed_consensus_branch
    # Remaining baseline singleton views that carry branch/Junction history.
    # They are rebound on context activation; robots/time/Base stay global.
    for name in (
        "branch_dead_end_confirmed",
        "branch_backflow_started",
        "previous_branch_direction",
        "junction_switch_timer",
        "final_gather_timer",
        "shepherd_form_timer",
        "pressure_push_timer",
        "flow_establish_timer",
        "shepherd_flow_timer",
        "pre_shepherd_branch",
        "draining_branch",
    ):
        value = globals().get(name)
        if isinstance(value, dict):
            value = dict(value)
        elif isinstance(value, pygame.Vector2):
            value = value.copy()
        context.legacy_branch_runtime[name] = value
    for tracker_name in (
        "saturation_tracker",
        "branch_continuity_tracker",
        "junction_consensus_tracker",
        "junction_inference_tracker",
        "dead_end_inference_tracker",
    ):
        tracker = globals().get(tracker_name)
        if tracker is not None:
            context.tracker_states[tracker_name] = copy.deepcopy(tracker.__dict__)
    _sync_frame_from_context(context)


def activate_junction_context(
    junction_uid: str,
    *,
    save_current: bool = True,
) -> JunctionRuntimeContext:
    """Rebind legacy singleton views to the selected Junction context."""
    global current_junction_uid, CURRENT_JUNCTION_ID, BRANCHES
    global branch_states, branch_gate_states
    global branch_descriptors_by_uid, fixture_key_to_branch_uid
    global branch_uid_to_fixture_key, branch_local_uids
    global junction_guard_groups, pending_pebble_robot_ids
    global active_branch_uid, active_branch
    global integration_wall_lifecycle
    global branch_order_plan, branch_fixture_order_plan
    global detected_branch_candidates, distributed_consensus_branch

    if junction_uid not in junction_contexts:
        raise KeyError(f"unknown Junction context: {junction_uid}")
    if save_current and current_junction_uid in junction_contexts:
        _save_active_context()
    current_junction_uid = junction_uid
    CURRENT_JUNCTION_ID = junction_uid
    context = junction_contexts[junction_uid]
    frame = next(
        (item for item in reversed(dfs_stack) if item.junction_uid == junction_uid),
        None,
    )
    if frame is not None and frame.branch_uids:
        for branch_uid, state in frame.branch_states.items():
            fixture_key = context.uid_to_fixture.get(branch_uid)
            if fixture_key is not None:
                context.branch_states[fixture_key] = state
        context.selected_branch_uid = frame.active_branch_uid
        context.return_marker_robot_id = frame.return_marker_robot_id
        context.completion_marker_by_branch = dict(
            frame.completion_marker_by_branch
        )
    BRANCHES = tuple(context.fixture_keys)
    _ensure_legacy_branch_registries(BRANCHES)
    branch_states = context.branch_states
    branch_gate_states = context.gate_states
    branch_descriptors_by_uid = context.descriptors
    fixture_key_to_branch_uid = context.fixture_to_uid
    branch_uid_to_fixture_key = context.uid_to_fixture
    branch_local_uids = context.local_uids
    junction_guard_groups = context.guard_groups
    pending_pebble_robot_ids = context.pending_pebbles
    integration_wall_lifecycle = context.wall_lifecycle
    active_branch_uid = context.selected_branch_uid
    selected_fixture = context.uid_to_fixture.get(context.selected_branch_uid or "")
    active_branch = selected_fixture or (BRANCHES[0] if BRANCHES else None)
    branch_order_plan = context.branch_order_plan
    branch_fixture_order_plan = context.branch_fixture_order_plan
    detected_branch_candidates = context.detected_candidates
    distributed_consensus_branch = context.distributed_consensus_uid
    defaults: dict[str, Any] = {
        "branch_dead_end_confirmed": {key: False for key in BRANCHES},
        "branch_backflow_started": {key: False for key in BRANCHES},
        "previous_branch_direction": (
            context.parent_return_direction.copy()
            if context.parent_return_direction is not None
            else pygame.Vector2(0.0, -1.0)
        ),
        "junction_switch_timer": 0.0,
        "final_gather_timer": 0.0,
        "shepherd_form_timer": 0.0,
        "pressure_push_timer": 0.0,
        "flow_establish_timer": 0.0,
        "shepherd_flow_timer": 0.0,
        "pre_shepherd_branch": None,
        "draining_branch": None,
    }
    for name, default in defaults.items():
        value = context.legacy_branch_runtime.get(name, default)
        if isinstance(value, dict):
            value = dict(value)
            for key in BRANCHES:
                value.setdefault(key, False)
        elif isinstance(value, pygame.Vector2):
            value = value.copy()
        globals()[name] = value
    for tracker_name in (
        "saturation_tracker",
        "branch_continuity_tracker",
        "junction_consensus_tracker",
        "junction_inference_tracker",
        "dead_end_inference_tracker",
    ):
        tracker = globals().get(tracker_name)
        if tracker is None:
            continue
        state = context.tracker_states.get(tracker_name)
        if state is None:
            if hasattr(tracker, "reset"):
                tracker.reset()
        else:
            tracker.__dict__.clear()
            tracker.__dict__.update(copy.deepcopy(state))
    print(
        f"[JunctionContextActivated] uid={junction_uid} "
        f"depth={context.depth} outgoing={len(BRANCHES)}"
    )
    return context


def get_junction_state(junction_id: str | None = None) -> JunctionState:
    uid = junction_id or current_junction_uid
    return junctions[uid]


def register_child_junction(
    parent_junction_uid: str,
    parent_branch_uid: str,
    child_junction_uid: str | None = None,
    *,
    fixture_keys: tuple[str, ...] | None = None,
) -> DFSFrame:
    """Create/reuse a child context only after live perception confirms it."""
    global junctions
    if child_junction_uid is None:
        child_junction_uid = next_junction_uid()
    _save_active_context()
    edge_uid = f"E:{parent_junction_uid}:{parent_branch_uid}"
    edge = topology_edges.get(edge_uid)
    if edge is None:
        edge = TopologyEdgeRecord(
            edge_uid=edge_uid,
            parent_junction_uid=parent_junction_uid,
            parent_branch_uid=parent_branch_uid,
            child_junction_uid=child_junction_uid,
        )
        topology_edges[edge_uid] = edge
    if child_junction_uid not in junction_contexts:
        parent_depth = junction_contexts[parent_junction_uid].depth
        parent_descriptor = junction_contexts[parent_junction_uid].descriptors.get(
            parent_branch_uid
        )
        junction_contexts[child_junction_uid] = _new_runtime_context(
            child_junction_uid,
            parent_junction_uid,
            edge_uid,
            parent_depth + 1,
            fixture_keys,
        )
        if parent_descriptor is not None:
            junction_contexts[
                child_junction_uid
            ].parent_return_direction = (
                parent_descriptor.local_return_direction.normalize()
            )
        fixture = JUNCTION_FIXTURES.get(child_junction_uid)
        if fixture is None:
            # Runtime identity is not a fixture key.  The physical adapter may
            # associate any observed Junction with a collision-only fixture.
            fixture = JunctionFixture(
                junction_uid=child_junction_uid,
                rect=pygame.Rect(0, 0, 0, 0),
                center=pygame.Vector2(),
                incoming_fixture_key="LOCAL_INGRESS",
                outgoing_fixture_keys=tuple(fixture_keys or ()),
            )
        junctions[child_junction_uid] = JunctionState(
            junction_id=child_junction_uid,
            rect=fixture.rect.copy(),
            branch_edges={
                key: BranchEdge(
                    edge_id=f"{child_junction_uid}:{key}",
                    source_junction_id=child_junction_uid,
                    target_node_id=None,
                    direction=key,
                    length=BRANCH_FIXTURES[key].length,
                )
                for key in fixture.outgoing_fixture_keys
            },
            branch_states=junction_contexts[child_junction_uid].branch_states,
            gate_states=junction_contexts[child_junction_uid].gate_states,
            parent_junction_id=parent_junction_uid,
            parent_edge_id=edge_uid,
            depth=parent_depth + 1,
        )
    parent_frame = dfs_stack[-1]
    parent_frame.active_child_uid = parent_branch_uid
    parent_frame.branch_states[parent_branch_uid] = BranchVisitState.ACTIVE_CHILD.name
    parent_context = junction_contexts[parent_junction_uid]
    parent_fixture_key = parent_context.uid_to_fixture.get(parent_branch_uid)
    if parent_fixture_key is not None:
        parent_context.branch_states[parent_fixture_key] = BranchVisitState.ACTIVE_CHILD.name
    child_context = junction_contexts[child_junction_uid]
    frame = JunctionDFSFrame(
        junction_uid=child_junction_uid,
        parent_junction_uid=parent_junction_uid,
        parent_branch_uid=parent_branch_uid,
        parent_edge_uid=edge_uid,
        incoming_direction_local=(
            -child_context.parent_return_direction
            if child_context.parent_return_direction is not None else None
        ),
        return_direction_local=child_context.parent_return_direction,
        branch_states={},
        depth=child_context.depth,
    )
    if not dfs_stack or dfs_stack[-1].junction_uid != child_junction_uid:
        dfs_stack.append(frame)
    activate_junction_context(child_junction_uid, save_current=False)
    _ensure_legacy_branch_registries(tuple(current_junction_context().fixture_keys))
    print(
        f"[DFSStackPush] stack={[item.junction_uid for item in dfs_stack]}"
    )
    return frame


def _robot_by_id(robots: list[Any] | tuple[Any, ...], robot_id: int | None) -> Any | None:
    if robot_id is None:
        return None
    return next((robot for robot in robots if robot.robot_id == robot_id), None)


def _clear_physical_role(robot: Any) -> None:
    """Release a wall member without changing its physical position."""
    robot.role = "NORMAL"
    robot.junction_guard_anchor = None
    robot.junction_guard_branch = None
    robot.junction_guard_branch_uid = None
    robot.shepherd_anchor = None
    robot.shepherd_origin = None
    robot.shepherd_branch = None
    robot.shepherd_return_direction = None
    robot.frontier_local_lateral = None
    robot.relay_anchor = None
    robot.relay_index = -1
    robot.is_fixed_anchor = False
    robot.base_reserve = False


def _make_marker(robot: Any, record: MarkerRecord) -> None:
    """Convert in place: marker creation never teleports a robot."""
    robot.role = "PEBBLE"
    robot.pebble_anchor = robot.position.copy()
    robot.velocity.update(0.0, 0.0)
    robot.acceleration.update(0.0, 0.0)
    robot.marker_type = record.marker_type
    robot.marker_junction_uid = record.junction_uid
    robot.marker_parent_junction_uid = record.parent_junction_uid
    robot.marker_dfs_depth = record.dfs_depth
    robot.marker_suspended_active_branch_uid = record.suspended_active_branch_uid
    robot.pebble_branch_uid = record.branch_uid
    robot.pebble_branch_key = (
        junction_contexts[record.junction_uid].uid_to_fixture.get(
            record.branch_uid
        )
        if record.branch_uid is not None
        else None
    )
    robot.pebble_state = (
        "VISITED"
        if record.marker_type is MarkerType.BRANCH_COMPLETION
        else "JUNCTION_RETURN"
    )
    robot.pebble_ingress_direction_local = (
        record.local_ingress_direction.copy()
        if record.local_ingress_direction is not None else None
    )
    robot.pebble_return_direction_local = (
        record.local_return_direction.copy()
        if record.local_return_direction is not None else None
    )
    marker_registry[robot.robot_id] = record


def release_junction_for_migration(
    robots: list[Any] | tuple[Any, ...],
    preferred_mobile_id: int | None = None,
) -> int:
    """Collapse Parent walls to O(visited branches) local markers.

    Returns the new mobile Anchor robot id.  The fixed Anchor itself becomes
    the return marker at its already-observed pose, so no marker is teleported.
    """
    context = current_junction_context()
    frame = current_dfs_frame()
    if context.anchor_mobility_state not in {
        AnchorMobilityState.RELOCATION_REQUESTED,
        AnchorMobilityState.FIXED_AT_JUNCTION,
        AnchorMobilityState.REFIXED_AT_JUNCTION,
        AnchorMobilityState.FIXED_ACCUMULATING,
    }:
        raise RuntimeError(f"invalid Junction release state: {context.anchor_mobility_state.name}")
    print(f"[JunctionReleaseStart] junction={context.junction_uid}")

    # Reuse existing local Pebbles whenever possible.  A completed branch has
    # exactly one marker; an unvisited branch has none.
    for fixture_key, state in context.branch_states.items():
        branch_uid = context.fixture_to_uid.get(fixture_key, fixture_key)
        existing_ids = [
            robot_id for robot_id, marker in marker_registry.items()
            if marker.marker_type is MarkerType.BRANCH_COMPLETION
            and marker.junction_uid == context.junction_uid
            and marker.branch_uid == branch_uid
        ]
        if state == BranchVisitState.VISITED.name:
            if existing_ids:
                context.completion_marker_by_branch[branch_uid] = existing_ids[0]
                continue
            candidates = [
                robot for robot in robots
                if robot.role == "PEBBLE" and (
                    robot.pebble_branch_uid == branch_uid
                    or robot.pebble_branch_key == fixture_key
                )
            ]
            if not candidates:
                candidates = [
                    robot for robot in robots
                    if robot.role in {"SHEPHERD", "JUNCTION_GUARD", "NORMAL"}
                    and (
                        robot.shepherd_branch == fixture_key
                        or robot.junction_guard_branch == fixture_key
                    )
                ]
            if not candidates:
                raise RuntimeError(f"no local robot available for completion marker {branch_uid}")
            marker_robot = candidates[0]
            descriptor = context.descriptors.get(branch_uid)
            ingress = getattr(marker_robot, "local_ingress_tangents_by_uid", {}).get(branch_uid)
            return_direction = (
                descriptor.local_return_direction.copy()
                if descriptor is not None else (
                    -ingress if ingress is not None else None
                )
            )
            record = MarkerRecord(
                MarkerType.BRANCH_COMPLETION,
                marker_robot.robot_id,
                context.junction_uid,
                branch_uid=branch_uid,
                completion_epoch=int(globals().get("branch_completion_epoch", 0)),
                dfs_depth=context.depth,
                local_ingress_direction=ingress,
                local_return_direction=return_direction,
            )
            _make_marker(marker_robot, record)
            context.completion_marker_by_branch[branch_uid] = marker_robot.robot_id
            print(
                f"[CompletionMarkerCreated] junction={context.junction_uid} "
                f"branch={branch_uid} robot={marker_robot.robot_id}"
            )
        else:
            # ACTIVE/ACTIVE_CHILD/UNVISITED never get completion markers.
            for robot_id in existing_ids:
                marker_registry.pop(robot_id, None)
                robot = _robot_by_id(robots, robot_id)
                if robot is not None:
                    _clear_physical_role(robot)
            context.completion_marker_by_branch.pop(branch_uid, None)

    fixed_anchor = _robot_by_id(robots, context.anchor_robot_id)
    if fixed_anchor is None:
        raise RuntimeError(f"fixed Anchor missing at {context.junction_uid}")
    lidar_ids = [
        robot.robot_id for robot in robots
        if getattr(robot, "is_lidar_robot", False)
    ]
    if fixed_anchor.robot_id in lidar_ids:
        return_candidates = [
            robot for robot in robots
            if robot.robot_id != fixed_anchor.robot_id
            and robot.robot_id not in context.completion_marker_by_branch.values()
            and robot.role in {
                "NORMAL", "JUNCTION_GUARD", "FRONTIER_SHEPHERD",
                "SHEPHERD", "PEBBLE",
            }
        ]
        if not return_candidates:
            raise RuntimeError("no non-LiDAR robot available for Return Marker")
        return_marker = min(
            return_candidates,
            key=lambda robot: robot.position.distance_to(fixed_anchor.position),
        )
    else:
        return_marker = fixed_anchor
    context.anchor_fixed_pose = fixed_anchor.position.copy()
    return_record = MarkerRecord(
        MarkerType.JUNCTION_RETURN,
        return_marker.robot_id,
        context.junction_uid,
        parent_junction_uid=context.parent_junction_uid,
        dfs_depth=context.depth,
        suspended_active_branch_uid=context.selected_branch_uid,
        local_return_direction=context.parent_return_direction,
    )
    _make_marker(return_marker, return_record)
    context.return_marker_robot_id = return_marker.robot_id
    frame.return_marker_robot_id = return_marker.robot_id
    print(f"[ReturnMarkerCreated] junction={context.junction_uid} robot={return_marker.robot_id}")

    # The persistent LiDAR robot is never converted into a marker.  It becomes
    # the mobile Anchor candidate below without changing identity or pose.
    if fixed_anchor.robot_id in lidar_ids:
        fixed_anchor.role = "NORMAL"
        fixed_anchor.base_reserve = False
        fixed_anchor.is_fixed_anchor = False

    marker_ids = set(context.completion_marker_by_branch.values()) | {return_marker.robot_id}
    released = 0
    for robot in robots:
        if robot.robot_id in marker_ids:
            continue
        if robot.role in {"JUNCTION_GUARD", "FRONTIER_SHEPHERD", "SHEPHERD", "PEBBLE", "RELAY", "TRUNK_RELAY"} or (getattr(robot, "is_lidar_robot", False) and robot.robot_id != fixed_anchor.robot_id):
            _clear_physical_role(robot)
            robot.is_lidar_robot = False
            released += 1
    print(f"[RolesReleasedToNormal] junction={context.junction_uid} count={released}")

    # Promote an already mobile robot; its current pose is preserved. Selection
    # uses the LiDAR-derived local branch frame, never a fixture direction or a
    # known Child Junction position.
    normals = [robot for robot in robots if robot.role == "NORMAL" and not robot.base_reserve]
    if not normals:
        raise RuntimeError("no robot available for mobile Anchor")
    descriptor = context.descriptors.get(context.selected_branch_uid or "")
    if descriptor is not None:
        tangent = descriptor.local_outgoing_direction.normalize()
        normal = pygame.Vector2(-tangent.y, tangent.x)
        mouth = getattr(descriptor, "observed_mouth_position", None)
        if mouth is None:
            mouth = context.anchor_fixed_pose
        if mouth is None:
            raise RuntimeError("local mouth frame missing for Anchor migration")
        centerline_candidates = [
            robot
            for robot in normals
            if abs((robot.position - mouth).dot(normal))
            <= 0.35 * float(corridor_width)
        ]
        if not centerline_candidates:
            minimum_lateral = min(
                abs((robot.position - mouth).dot(normal)) for robot in normals
            )
            centerline_candidates = [
                robot
                for robot in normals
                if abs((robot.position - mouth).dot(normal))
                <= minimum_lateral + ROBOT_RADIUS
            ]
        preferred = next((
            robot for robot in centerline_candidates
            if robot.robot_id == preferred_mobile_id
        ), None)
        mobile_anchor = preferred or max(
            centerline_candidates,
            key=lambda robot: (robot.position - mouth).dot(tangent),
        )
        migration_lateral = (mobile_anchor.position - mouth).dot(normal)
    else:
        mobile_anchor = normals[0]
        migration_lateral = math.nan
    mobile_anchor.is_lidar_robot = True
    context.anchor_robot_id = mobile_anchor.robot_id
    junction_anchors[context.junction_uid] = mobile_anchor.robot_id
    context.anchor_mobility_state = AnchorMobilityState.MIGRATING_ALONG_BRANCH
    _sync_frame_from_context(context)
    print(
        f"[AnchorMigrationStart] from={context.junction_uid} "
        f"via={context.selected_branch_uid} robot={mobile_anchor.robot_id} "
        f"local_lateral={migration_lateral:.3f}"
    )
    return mobile_anchor.robot_id


def reacquire_parent_marker(
    robots: list[Any] | tuple[Any, ...],
    parent_junction_uid: str,
) -> Any | None:
    """Return the locally sensed Parent marker, never a fixture centre."""
    context = junction_contexts[parent_junction_uid]
    marker_id = context.return_marker_robot_id
    marker = _robot_by_id(robots, marker_id)
    if marker is None or marker_registry.get(marker_id, None) is None:
        return None
    sensing_robots = [
        robot for robot in robots
        if robot.robot_id != marker_id and robot.role != "PEBBLE"
    ]
    detected = any(
        robot.position.distance_to(marker.position) <= COMM_RANGE
        and has_line_of_sight(robot.position, marker.position)
        for robot in sensing_robots
    )
    return marker if detected else None


def recover_return_marker(robots: list[Any] | tuple[Any, ...], junction_uid: str) -> int | None:
    context = junction_contexts[junction_uid]
    marker_id = context.return_marker_robot_id
    marker = _robot_by_id(robots, marker_id)
    if marker is not None:
        marker_registry.pop(marker_id, None)
        _clear_physical_role(marker)
        marker.marker_type = None
    context.return_marker_robot_id = None
    frame = current_dfs_frame()
    frame.return_marker_robot_id = None
    return marker_id


def release_all_markers_for_final_return(robots: list[Any] | tuple[Any, ...]) -> int:
    """Root completion recovers every physical marker for Base return."""
    released = 0
    for robot in robots:
        if robot.role != "PEBBLE":
            continue
        _clear_physical_role(robot)
        robot.marker_type = None
        released += 1
    marker_registry.clear()
    for context in junction_contexts.values():
        context.return_marker_robot_id = None
        context.completion_marker_by_branch.clear()
    return released


def complete_current_subtree() -> DFSFrame | None:
    """Pop a non-root Junction and complete its parent edge on return."""
    if len(dfs_stack) <= 1:
        print("[RootComplete]")
        return None
    child = dfs_stack.pop()
    parent = dfs_stack[-1]
    if child.incoming_branch_uid is not None:
        parent.active_child_uid = None
        parent.branch_states[child.incoming_branch_uid] = BranchVisitState.VISITED.name
        parent_context = junction_contexts[parent.junction_uid]
        parent_descriptor = parent_context.descriptors.get(
            child.incoming_branch_uid
        )
        fixture_key = parent_context.uid_to_fixture.get(child.incoming_branch_uid)
        if parent_descriptor is not None:
            parent_descriptor.visit_state = "VISITED"
            fixture_key = parent_descriptor.fixture_key or fixture_key
        if fixture_key is not None:
            parent_context.branch_states[fixture_key] = BranchVisitState.VISITED.name
        edge = topology_edges.get(child.parent_edge_uid or "")
        if edge is not None:
            edge.completion_epoch = int(
                globals().get("branch_completion_epoch", 0)
            )
    activate_junction_context(parent.junction_uid)
    print(f"[JunctionSubtreeComplete] junction={child.junction_uid}")
    print(
        f"[ReturnToParent] from={child.junction_uid} to={parent.junction_uid}"
    )
    print(
        f"[DFSStackPop] popped={child.junction_uid} "
        f"stack={[item.junction_uid for item in dfs_stack]}"
    )
    print(
        f"[ParentBranchCompleted] junction={parent.junction_uid} "
        f"branch={child.incoming_branch_uid}"
    )
    print(f"[ParentContextRestored] junction={parent.junction_uid}")
    return child


def current_subtree_complete() -> bool:
    frame = current_dfs_frame()
    return bool(frame.branch_states) and all(
        state == BranchVisitState.VISITED.name
        for state in frame.branch_states.values()
    )


def begin_return_to_parent() -> pygame.Vector2:
    global integration_return_to_parent_active
    global integration_return_to_parent_dwell
    context = current_junction_context()
    if context.parent_junction_uid is None:
        raise RuntimeError("root Junction has no parent return")
    direction = context.parent_return_direction
    if direction is None or direction.length_squared() <= EPSILON:
        raise RuntimeError(
            f"missing local parent return direction: {context.junction_uid}"
        )
    context.recursive_phase = RecursiveJunctionPhase.RETURN_TO_PARENT_JUNCTION
    context.return_to_parent_active = True
    context.return_to_parent_dwell = 0.0
    integration_return_to_parent_active = True
    integration_return_to_parent_dwell = 0.0
    print(f"[ChildSubtreeComplete] junction={context.junction_uid}")
    print(
        f"[ReturnToParentStart] from={context.junction_uid} "
        f"to={context.parent_junction_uid}"
    )
    return direction.normalize()


def finish_return_to_parent() -> DFSFrame | None:
    global integration_return_to_parent_active
    global integration_return_to_parent_dwell
    context = current_junction_context()
    context.return_to_parent_active = False
    context.return_to_parent_dwell = 0.0
    integration_return_to_parent_active = False
    integration_return_to_parent_dwell = 0.0
    child = complete_current_subtree()
    if child is not None and child.incoming_branch_uid is not None:
        print(
            f"[ParentChildCompleted] junction={current_junction_uid} "
            f"child_branch={child.incoming_branch_uid}"
        )
    return child


def branch_fixture_for_uid(branch_uid: str | None) -> str | None:
    """Translate DFS identity to a fixture key only at the physics boundary."""
    if branch_uid is None:
        return None
    for context in junction_contexts.values():
        fixture_key = context.uid_to_fixture.get(branch_uid)
        if fixture_key is not None:
            return fixture_key
    return None


print("[JunctionDetected] uid=J0")
print("[DFSStackPush] stack=['J0']")


robots, reference_density, color_reference_density = initialize_simulation()
