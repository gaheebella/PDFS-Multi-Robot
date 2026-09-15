from __future__ import annotations

import math
import os
from dataclasses import dataclass

import pygame


# Import the original simulator as a library.  Its own Robot class and SPH
# update functions remain the single implementation of robot behavior.
os.environ["SPH_DFS_LIBRARY_MODE"] = "1"
from pygame_simulator import single_junction_sph_dfs_environment as environment


# =========================================================
# Map geometry
# =========================================================

MAP_SCALE = 0.5
REFERENCE_ORIGIN = pygame.Vector2(78, 39)
MAP_ORIGIN = pygame.Vector2(205, 55)

REFERENCE_OUTER_BOUNDARY = (
    (208, 39),
    (524, 39),
    (524, 346),
    (302, 346),
    (302, 460),
    (208, 460),
    (208, 346),
    (78, 346),
    (78, 253),
    (208, 253),
)

REFERENCE_OBSTACLE = pygame.Rect(302, 133, 133, 120)


def scale_point(point: tuple[int, int]) -> tuple[int, int]:
    position = (
        MAP_ORIGIN
        + (pygame.Vector2(point) - REFERENCE_ORIGIN) * MAP_SCALE
    )

    return round(position.x), round(position.y)


OUTER_BOUNDARY = tuple(
    scale_point(point)
    for point in REFERENCE_OUTER_BOUNDARY
)

OBSTACLE_RECT = pygame.Rect(
    scale_point(REFERENCE_OBSTACLE.topleft),
    (
        round(REFERENCE_OBSTACLE.width * MAP_SCALE),
        round(REFERENCE_OBSTACLE.height * MAP_SCALE),
    ),
)

BASE_POSITION = pygame.Vector2(
    scale_point((255, 460))
)


BASE_CORRIDOR_TOP_LEFT = scale_point((208, 346))
BASE_CORRIDOR_BOTTOM_RIGHT = scale_point((302, 460))

BASE_CORRIDOR_RECT = pygame.Rect(
    BASE_CORRIDOR_TOP_LEFT,
    (
        BASE_CORRIDOR_BOTTOM_RIGHT[0]
        - BASE_CORRIDOR_TOP_LEFT[0],

        BASE_CORRIDOR_BOTTOM_RIGHT[1]
        - BASE_CORRIDOR_TOP_LEFT[1],
    ),
)


# The Anchor has the same 360-degree ray sensor used by the LiDAR reference
# simulation.  Only the Anchor owns this long-range sensor.
LIDAR_RAYS = 360
LIDAR_MAX_RANGE = 150.0
W_TAU_NOISE_FRACTION = 0.05
W_TAU_ALPHA = 0.30
ADAPTIVE_W_MARGIN_RATIO = 0.05
W_TAU_MERGE_GAP_DEG = 3.0
W_TAU_MIN_OPENING_WIDTH_DEG = 5.0
W_TAU_BOUNDARY_SEARCH_DEG = 6.0
W_TAU_GRADIENT_MAD_SCALE = 4.0
W_TAU_MIN_GRADIENT_THRESHOLD = 0.05
ANCHOR_YAW_DEG = -90.0
ANCHOR_FORWARD_SPEED = 18.0
ANCHOR_CENTERING_SPEED = 18.0
ANCHOR_LATERAL_GAIN = 0.8
ANCHOR_MAX_LATERAL_SPEED = 6.0
ANCHOR_LOCAL_CENTER_GAIN = 2.0
ANCHOR_LOCAL_CENTER_TOLERANCE = 1.0
ANCHOR_CENTER_STABLE_SCANS = 8

ANCHOR_ENTRANCE_STATIONARY_SCANS = 16
LATERAL_BASELINE_SAMPLES = 10
TAU = LIDAR_MAX_RANGE * W_TAU_NOISE_FRACTION
LATERAL_RANGE_JUMP_THRESHOLD = 2.0 * TAU
STATIONARY_MIN_PERSISTENT_OBSERVATIONS = 72
STATIONARY_PERSISTENCE_RATIO = 0.60
STATIONARY_ASSOCIATION_TOLERANCE_DEG = max(
    2.0 * W_TAU_MERGE_GAP_DEG,
    W_TAU_MIN_OPENING_WIDTH_DEG,
)
ANCHOR_TARGET_SAMPLE_TOLERANCE = 2.0
FRONT_OPENING_MAX_ABS_ANGLE = 45.0

# Map-template dimensions are known, but the controller never receives its
# position in that map.
KNOWN_CORRIDOR_WIDTH = (302.0 - 208.0) * MAP_SCALE
KNOWN_JUNCTION_DEPTH = (346.0 - 253.0) * MAP_SCALE
FRONT_EDGE_SEARCH_DEG = 60.0
FRONT_MOUTH_WIDTH_MIN_RATIO = 0.65
FRONT_MOUTH_WIDTH_MAX_RATIO = 1.35
FRONT_MOUTH_LATERAL_TOLERANCE = KNOWN_CORRIDOR_WIDTH * 0.35

BACKTRACK_SHEPHERD_ONE_HOP_RANGE = 18.0

# This is selected from the initial deployment's row/column topology, before
# the simulation begins.  It is not inferred from runtime world positions.
INITIAL_ANCHOR_ID: int | None = None

_ROLE_DEBUG_LAST: dict[str, str] = {}


def role_debug(key: str, message: str) -> None:
    """Print role diagnostics only when the state represented by a key changes."""
    if _ROLE_DEBUG_LAST.get(key) != message:
        _ROLE_DEBUG_LAST[key] = message
        print(message)


def compute_adaptive_worst_wall_range(
    left_range: float | None,
    right_range: float | None,
) -> float | None:
    if (
        left_range is None
        or right_range is None
        or not math.isfinite(left_range)
        or not math.isfinite(right_range)
        or left_range <= 0.0
        or right_range <= 0.0
    ):
        return None
    return math.hypot(left_range + right_range, max(left_range, right_range))


def select_adaptive_w_tau_threshold(adaptive_w: float | None) -> float | None:
    if adaptive_w is None:
        return None
    lower = adaptive_w * (1.0 + ADAPTIVE_W_MARGIN_RATIO)
    upper = LIDAR_MAX_RANGE * (1.0 - W_TAU_NOISE_FRACTION)
    if lower >= upper:
        return None
    return lower + W_TAU_ALPHA * (upper - lower)


def _rect_wall_segments(rectangle: pygame.Rect) -> tuple[tuple[pygame.Vector2, pygame.Vector2], ...]:
    """Return the four wall segments of a rectangular obstacle."""
    top_left = pygame.Vector2(rectangle.topleft)
    top_right = pygame.Vector2(rectangle.topright)
    bottom_right = pygame.Vector2(rectangle.bottomright)
    bottom_left = pygame.Vector2(rectangle.bottomleft)
    return (
        (top_left, top_right),
        (top_right, bottom_right),
        (bottom_right, bottom_left),
        (bottom_left, top_left),
    )


LIDAR_WALL_SEGMENTS = tuple(
    (
        pygame.Vector2(OUTER_BOUNDARY[index]),
        pygame.Vector2(OUTER_BOUNDARY[(index + 1) % len(OUTER_BOUNDARY)]),
    )
    for index in range(len(OUTER_BOUNDARY))
) + _rect_wall_segments(OBSTACLE_RECT)


@dataclass(frozen=True)
class LidarScan:
    """Anchor-local angle/range observation, independent of map coordinates."""

    angles_deg: tuple[float, ...]
    ranges: tuple[float, ...]
    max_range: float


@dataclass(frozen=True)
class LocalObservation:
    """The runtime boundary: relative swarm state plus one Anchor LiDAR scan."""

    timestamp: float
    robot_ids: tuple[int, ...]
    relative_positions: tuple[pygame.Vector2, ...]
    velocities: tuple[pygame.Vector2, ...]
    lidar_robot_id: int
    lidar_scan: LidarScan


def smooth_ranges(ranges: tuple[float, ...] | list[float], window_size: int = 5) -> tuple[float, ...]:
    """Circular moving-average smoothing from the LiDAR reference pipeline."""
    if window_size <= 0 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer")
    half = window_size // 2
    count = len(ranges)
    return tuple(
        sum(ranges[(index + offset) % count] for offset in range(-half, half + 1))
        / window_size
        for index in range(count)
    )


def circular_range_gradient(scan: LidarScan) -> tuple[float, ...]:
    """Forward circular range gradient used to identify opening boundaries."""
    count = len(scan.angles_deg)
    return tuple(
        scan.ranges[(index + 1) % count] - scan.ranges[index]
        for index in range(count)
    )


def extract_lateral_wall_ranges(scan: LidarScan, window_size: int = 5) -> tuple[float, float]:
    """Return body-relative left (-90°) and right (+90°) LiDAR ranges."""
    smoothed = smooth_ranges(scan.ranges, window_size)

    def lateral_median(target_angle: float) -> float:
        nearby = [
            measured_range
            for angle, measured_range in zip(scan.angles_deg, smoothed)
            if abs(((angle - target_angle + 180.0) % 360.0) - 180.0) <= 2.0
        ]
        return sorted(nearby)[len(nearby) // 2]

    right_range = lateral_median(90.0)
    left_range = lateral_median(-90.0)

    return left_range, right_range


class AnchorLidar:
    """Local 360-degree LiDAR adapted from the attached LiDAR simulator."""

    def __init__(self) -> None:
        self.angles = tuple(
            -180.0 + 360.0 * index / LIDAR_RAYS
            for index in range(LIDAR_RAYS)
        )
        self.ranges = [LIDAR_MAX_RANGE] * LIDAR_RAYS
        self.open_support = [False] * LIDAR_RAYS
        self.opening_groups: list[dict] = []
        self.last_valid_left_wall_range: float | None = None
        self.last_valid_right_wall_range: float | None = None
        self.last_valid_adaptive_w: float | None = None
        self.active_adaptive_w: float | None = None
        self.selected_w_tau_threshold: float | None = None
        self.threshold_interval_valid = False
        self.threshold_locked = False
        self.locked_w_tau_threshold: float | None = None
        self.locked_adaptive_w: float | None = None
        self.junction_evidence = False
        self.lateral_range_history: list[tuple[float, float]] = []
        self.lateral_baseline_left: float | None = None
        self.lateral_baseline_right: float | None = None
        self.stationary_samples = 0
        self.stationary_tracks: list[dict] = []
        self.last_scan = LidarScan(
            self.angles,
            tuple(self.ranges),
            LIDAR_MAX_RANGE,
        )

    @staticmethod
    def _ray_hit(
        origin: pygame.Vector2,
        direction: pygame.Vector2,
        segment: tuple[pygame.Vector2, pygame.Vector2],
    ) -> float | None:
        start, end = segment
        edge = end - start
        denominator = direction.x * edge.y - direction.y * edge.x
        if abs(denominator) < 1.0e-10:
            return None

        offset = start - origin
        ray_t = (offset.x * edge.y - offset.y * edge.x) / denominator
        segment_t = (offset.x * direction.y - offset.y * direction.x) / denominator
        if ray_t >= 0.0 and -1.0e-9 <= segment_t <= 1.0 + 1.0e-9:
            return ray_t
        return None

    def scan(self, position: pygame.Vector2, yaw_degrees: float) -> LidarScan:
        """Measure wall ranges using only the Anchor's local pose and rays."""
        ranges: list[float] = []
        for angle in self.angles:
            radians = math.radians(yaw_degrees + angle)
            direction = pygame.Vector2(math.cos(radians), math.sin(radians))
            hits = (
                self._ray_hit(position, direction, wall)
                for wall in LIDAR_WALL_SEGMENTS
            )
            nearest = min(
                (hit for hit in hits if hit is not None),
                default=LIDAR_MAX_RANGE,
            )
            ranges.append(min(LIDAR_MAX_RANGE, nearest))
        self.ranges = ranges
        self.last_scan = LidarScan(
            self.angles,
            tuple(ranges),
            LIDAR_MAX_RANGE,
        )
        left_range, right_range = extract_lateral_wall_ranges(
            self.last_scan,
            window_size=5,
        )
        current_w = None
        if (
            left_range < LIDAR_MAX_RANGE - 1.0
            and right_range < LIDAR_MAX_RANGE - 1.0
        ):
            current_w = compute_adaptive_worst_wall_range(
                left_range,
                right_range,
            )
        if not self.threshold_locked and current_w is not None:
            self.last_valid_left_wall_range = left_range
            self.last_valid_right_wall_range = right_range
            self.last_valid_adaptive_w = current_w
        if self.threshold_locked:
            self.active_adaptive_w = self.locked_adaptive_w
            self.selected_w_tau_threshold = self.locked_w_tau_threshold
        else:
            self.active_adaptive_w = (
                current_w if current_w is not None else self.last_valid_adaptive_w
            )
            self.selected_w_tau_threshold = select_adaptive_w_tau_threshold(
                self.active_adaptive_w
            )
        self.threshold_interval_valid = self.selected_w_tau_threshold is not None
        self._classify_openings()
        self.junction_evidence = (
            self.threshold_interval_valid and len(self.opening_groups) >= 3
        )
        return self.last_scan

    def _classify_openings(self) -> None:
        """Infer opening sectors solely from the Anchor's local scan."""
        smoothed = smooth_ranges(self.last_scan.ranges, window_size=5)
        threshold = self.selected_w_tau_threshold
        if threshold is None:
            self.open_support = [False] * LIDAR_RAYS
            self.opening_groups = []
            return

        self.open_support = [value >= threshold for value in smoothed]
        gradients = [
            smoothed[(index + 1) % LIDAR_RAYS] - smoothed[index]
            for index in range(LIDAR_RAYS)
        ]
        self.opening_groups = []

        for start in range(LIDAR_RAYS):
            if not self.open_support[start] or self.open_support[(start - 1) % LIDAR_RAYS]:
                continue
            indices = [start]
            cursor = (start + 1) % LIDAR_RAYS
            while self.open_support[cursor] and cursor != start:
                indices.append(cursor)
                cursor = (cursor + 1) % LIDAR_RAYS
            if len(indices) < 5:
                continue

            coarse_start = (indices[0] - 1) % LIDAR_RAYS
            coarse_end = indices[-1] % LIDAR_RAYS
            start_candidates = [
                (coarse_start + delta) % LIDAR_RAYS
                for delta in range(-6, 7)
            ]
            end_candidates = [
                (coarse_end + delta) % LIDAR_RAYS
                for delta in range(-6, 7)
            ]
            start_index = max(start_candidates, key=lambda index: gradients[index])
            end_index = (min(end_candidates, key=lambda index: gradients[index]) + 1) % LIDAR_RAYS
            start_angle = self.angles[start_index]
            end_angle = self.angles[end_index]
            width = (end_angle - start_angle) % 360.0
            if width < 5.0 or width >= 359.0:
                continue
            center_angle = ((start_angle + width / 2.0 + 180.0) % 360.0) - 180.0
            start_rad = math.radians(start_angle)
            end_rad = math.radians(end_angle)
            mouth_a = pygame.Vector2(
                smoothed[start_index] * math.cos(start_rad),
                smoothed[start_index] * math.sin(start_rad),
            )
            mouth_b = pygame.Vector2(
                smoothed[end_index] * math.cos(end_rad),
                smoothed[end_index] * math.sin(end_rad),
            )
            mouth_vector = mouth_b - mouth_a
            if mouth_vector.length_squared() <= environment.EPSILON:
                continue

            mouth_tangent = mouth_vector.normalize()
            branch_axis = pygame.Vector2(
                -mouth_tangent.y,
                mouth_tangent.x,
            )
            center_rad = math.radians(center_angle)
            opening_direction = pygame.Vector2(
                math.cos(center_rad),
                math.sin(center_rad),
            )
            if branch_axis.dot(opening_direction) < 0.0:
                branch_axis *= -1.0

            self.opening_groups.append(
                {
                    "start_angle": start_angle,
                    "end_angle": end_angle,
                    "center_angle": center_angle,
                    "mouth_a": mouth_a,
                    "mouth_b": mouth_b,
                    "mouth_midpoint": (mouth_a + mouth_b) * 0.5,
                    "mouth_tangent": mouth_tangent,
                    "branch_axis": branch_axis,
                }
            )


def world_offset_to_anchor_local(
    offset: pygame.Vector2,
    yaw_degrees: float,
) -> pygame.Vector2:
    """Rotate a world-frame offset into Anchor forward/right coordinates."""
    yaw = math.radians(yaw_degrees)
    forward = pygame.Vector2(math.cos(yaw), math.sin(yaw))
    right = pygame.Vector2(-math.sin(yaw), math.cos(yaw))
    return pygame.Vector2(offset.dot(forward), offset.dot(right))


def anchor_local_to_world(
    local_vector: pygame.Vector2,
    yaw_degrees: float,
) -> pygame.Vector2:
    """Rotate an Anchor forward/right vector back into world coordinates."""
    yaw = math.radians(yaw_degrees)
    forward = pygame.Vector2(math.cos(yaw), math.sin(yaw))
    right = pygame.Vector2(-math.sin(yaw), math.cos(yaw))
    return forward * local_vector.x + right * local_vector.y


def build_local_observation(
    anchor: environment.Robot,
    robots: list[environment.Robot],
    lidar: AnchorLidar,
    anchor_yaw_degrees: float,
) -> LocalObservation:
    """Expose only Anchor-relative swarm state and the latest local scan."""
    return LocalObservation(
        timestamp=environment.simulation_time,
        robot_ids=tuple(robot.robot_id for robot in robots),
        relative_positions=tuple(
            world_offset_to_anchor_local(
                robot.position - anchor.position,
                anchor_yaw_degrees,
            )
            for robot in robots
        ),
        velocities=tuple(
            world_offset_to_anchor_local(
                robot.observed_velocity,
                anchor_yaw_degrees,
            )
            for robot in robots
        ),
        lidar_robot_id=anchor.robot_id,
        lidar_scan=lidar.last_scan,
    )


class LocalObservationBuilder:
    """Explicit simulator-ground-truth to local-runtime observation boundary."""

    @staticmethod
    def build(
        anchor: environment.Robot,
        robots: list[environment.Robot],
        lidar: AnchorLidar,
        anchor_yaw_degrees: float,
    ) -> LocalObservation:
        return build_local_observation(
            anchor,
            robots,
            lidar,
            anchor_yaw_degrees,
        )


def lidar_detects_junction(lidar: AnchorLidar) -> bool:
    """Junction evidence from the adaptive W-tau detector only."""
    return bool(lidar.junction_evidence)


def circular_error(first: float, second: float) -> float:
    return abs((first - second + 180.0) % 360.0 - 180.0)


def lidar_range_at_local_angle(scan: LidarScan, target_angle: float) -> float:
    index = min(
        range(len(scan.angles_deg)),
        key=lambda item: circular_error(scan.angles_deg[item], target_angle),
    )
    return float(scan.ranges[index])


def update_junction_entrance_detector(
    lidar: AnchorLidar,
) -> tuple[bool, float, float, float, float]:
    left = lidar_range_at_local_angle(lidar.last_scan, -90.0)
    right = lidar_range_at_local_angle(lidar.last_scan, 90.0)
    history = lidar.lateral_range_history
    if len(history) < LATERAL_BASELINE_SAMPLES:
        history.append((left, right))
        return False, left, right, 0.0, 0.0
    window = history[-LATERAL_BASELINE_SAMPLES:]
    baseline_left = sorted(value[0] for value in window)[LATERAL_BASELINE_SAMPLES // 2]
    baseline_right = sorted(value[1] for value in window)[LATERAL_BASELINE_SAMPLES // 2]
    delta_left, delta_right = left - baseline_left, right - baseline_right
    reached = (
        delta_left > LATERAL_RANGE_JUMP_THRESHOLD
        and delta_right > LATERAL_RANGE_JUMP_THRESHOLD
    )
    if reached:
        lidar.lateral_baseline_left = baseline_left
        lidar.lateral_baseline_right = baseline_right
    else:
        history.append((left, right))
        if len(history) > 30:
            del history[:-30]
    return reached, left, right, delta_left, delta_right


def freeze_stationary_threshold(lidar: AnchorLidar) -> None:
    adaptive_w = compute_adaptive_worst_wall_range(
        lidar.lateral_baseline_left,
        lidar.lateral_baseline_right,
    )
    threshold = select_adaptive_w_tau_threshold(adaptive_w)
    if adaptive_w is None or threshold is None:
        raise RuntimeError("Missing lateral corridor baseline.")
    lidar.threshold_locked = True
    lidar.locked_adaptive_w = lidar.active_adaptive_w = adaptive_w
    lidar.locked_w_tau_threshold = lidar.selected_w_tau_threshold = threshold
    lidar.stationary_samples = 0
    lidar.stationary_tracks.clear()

def update_stationary_junction_confirmation(
    lidar: AnchorLidar,
) -> bool:

    lidar.stationary_samples += 1

    for opening in lidar.opening_groups:

        center = opening["center_angle"]

        match = next(
            (
                track
                for track in lidar.stationary_tracks
                if circular_error(
                    center,
                    track["center"],
                )
                <= STATIONARY_ASSOCIATION_TOLERANCE_DEG
            ),
            None,
        )

        if match is None:

            lidar.stationary_tracks.append(
                {
                    "center": center,
                    "observations": 1,
                }
            )

        else:

            match["observations"] += 1

    persistent_tracks = [
        track
        for track in lidar.stationary_tracks
        if (
            track["observations"]
            >= STATIONARY_MIN_PERSISTENT_OBSERVATIONS
            and
            track["observations"]
            / lidar.stationary_samples
            >= STATIONARY_PERSISTENCE_RATIO
        )
    ]

    if lidar.stationary_samples % 10 == 0:

        left_range = lidar_range_at_local_angle(
            lidar.last_scan,
            -90.0,
        )

        front_range = lidar_range_at_local_angle(
            lidar.last_scan,
            0.0,
        )

        right_range = lidar_range_at_local_angle(
            lidar.last_scan,
            90.0,
        )

        print(
            "[StationaryJunctionDebug] "
            f"samples={lidar.stationary_samples} "
            f"T={lidar.selected_w_tau_threshold:.2f} "
            f"ranges="
            f"L:{left_range:.2f},"
            f"F:{front_range:.2f},"
            f"R:{right_range:.2f} "
            f"opening_count={len(lidar.opening_groups)} "
            f"opening_angles="
            f"{[round(o['center_angle'], 1) for o in lidar.opening_groups]} "
            f"tracks="
            f"{[(round(t['center'], 1), t['observations']) for t in lidar.stationary_tracks]} "
            f"persistent={len(persistent_tracks)}"
        )

    return len(persistent_tracks) >= 3


def stop_anchor(anchor: environment.Robot) -> None:
    """Clear every dynamic state of the independently controlled Anchor."""
    anchor.velocity.update(0.0, 0.0)
    anchor.acceleration.update(0.0, 0.0)
    anchor.commanded_velocity.update(0.0, 0.0)
    anchor.observed_velocity.update(0.0, 0.0)


def integrate_anchor_local_command(
    anchor: environment.Robot,
    local_velocity: pygame.Vector2,
    yaw_degrees: float,
    dt: float,
) -> pygame.Vector2:
    """Actuate a local command and return actual local-frame odometry."""
    previous_position = anchor.position.copy()
    world_velocity = anchor_local_to_world(local_velocity, yaw_degrees)
    next_position = anchor.position + world_velocity * dt
    anchor.previous_position.update(anchor.position)

    if environment.is_walkable(next_position, anchor.radius):
        anchor.position.update(next_position)
        anchor.velocity.update(world_velocity)
    else:
        anchor.velocity.update(0.0, 0.0)

    anchor.acceleration.update(0.0, 0.0)
    anchor.commanded_velocity.update(anchor.velocity)
    anchor.observed_velocity.update(anchor.velocity)
    return world_offset_to_anchor_local(
        anchor.position - previous_position,
        yaw_degrees,
    )


def follow_corridor_locally(
    anchor: environment.Robot,
    observation: LocalObservation,
    yaw_degrees: float,
    dt: float,
) -> None:
    """Move forward while centring from only local left/right LiDAR returns."""
    left_range, right_range = extract_lateral_wall_ranges(observation.lidar_scan)
    lateral_error = right_range - left_range
    lateral_speed = max(
        -ANCHOR_MAX_LATERAL_SPEED,
        min(
            ANCHOR_MAX_LATERAL_SPEED,
            ANCHOR_LATERAL_GAIN * lateral_error,
        ),
    )
    integrate_anchor_local_command(
        anchor,
        pygame.Vector2(ANCHOR_FORWARD_SPEED, lateral_speed),
        yaw_degrees,
        dt,
    )


def extract_front_mouth_corners(
    lidar: AnchorLidar,
) -> tuple[
    pygame.Vector2,
    pygame.Vector2,
] | None:

    if len(lidar.opening_groups) < 3:
        print(
            "[FrontCornerFail] "
            f"reason=NOT_ENOUGH_OPENINGS "
            f"count={len(lidar.opening_groups)}"
        )
        return None

    scan = lidar.last_scan

    smoothed = smooth_ranges(
        scan.ranges,
        window_size=5,
    )

    # =====================================================
    # 1. LEFT / FRONT / RIGHT opening 구분
    # =====================================================

    front_opening = min(
        lidar.opening_groups,
        key=lambda opening: abs(
            normalize_angle(
                opening["center_angle"]
            )
        ),
    )

    left_opening = min(
        lidar.opening_groups,
        key=lambda opening: circular_error(
            opening["center_angle"],
            -90.0,
        ),
    )

    right_opening = min(
        lidar.opening_groups,
        key=lambda opening: circular_error(
            opening["center_angle"],
            90.0,
        ),
    )

    if (
        front_opening is left_opening
        or front_opening is right_opening
        or left_opening is right_opening
    ):
        print(
            "[FrontCornerFail] "
            "reason=DUPLICATED_OPENING"
        )
        return None

    left_angle = normalize_angle(
        left_opening["center_angle"]
    )

    front_angle = normalize_angle(
        front_opening["center_angle"]
    )

    right_angle = normalize_angle(
        right_opening["center_angle"]
    )

    # =====================================================
    # 2. 두 opening 사이에서 가장 가까운 wall point
    #    = 물리적인 Junction corner
    # =====================================================

    def find_corner_between(
        angle_a: float,
        angle_b: float,
    ) -> tuple[
        pygame.Vector2,
        float,
        float,
    ] | None:

        lower = min(angle_a, angle_b)
        upper = max(angle_a, angle_b)

        indices = [
            index
            for index, angle
            in enumerate(scan.angles_deg)
            if lower <= angle <= upper
        ]

        if not indices:
            return None

        corner_index = min(
            indices,
            key=lambda index: smoothed[index],
        )

        corner_angle = (
            scan.angles_deg[corner_index]
        )

        corner_range = (
            smoothed[corner_index]
        )

        radians = math.radians(
            corner_angle
        )

        corner = pygame.Vector2(
            corner_range * math.cos(radians),
            corner_range * math.sin(radians),
        )

        return (
            corner,
            corner_angle,
            corner_range,
        )

    left_result = find_corner_between(
        left_angle,
        front_angle,
    )

    right_result = find_corner_between(
        front_angle,
        right_angle,
    )

    if (
        left_result is None
        or right_result is None
    ):
        print(
            "[FrontCornerFail] "
            "reason=NO_CORNER"
        )
        return None

    (
        front_left,
        front_left_angle,
        front_left_range,
    ) = left_result

    (
        front_right,
        front_right_angle,
        front_right_range,
    ) = right_result

    if front_left.y > front_right.y:
        front_left, front_right = (
            front_right,
            front_left,
        )

        front_left_angle, front_right_angle = (
            front_right_angle,
            front_left_angle,
        )

        front_left_range, front_right_range = (
            front_right_range,
            front_left_range,
        )

    print(
        "[FrontMouthCorners] "
        f"opening_angles="
        f"L:{left_angle:.1f},"
        f"F:{front_angle:.1f},"
        f"R:{right_angle:.1f} "
        f"corner_angles="
        f"FL:{front_left_angle:.1f},"
        f"FR:{front_right_angle:.1f} "
        f"FL=({front_left.x:.2f},"
        f"{front_left.y:.2f}) "
        f"FR=({front_right.x:.2f},"
        f"{front_right.y:.2f}) "
        f"ranges="
        f"{front_left_range:.2f},"
        f"{front_right_range:.2f}"
    )

    return (
        front_left,
        front_right,
    )


def get_lateral_opening(
    lidar: AnchorLidar,
    target_angle: float,
) -> dict | None:
    """Select one lateral opening nearest the requested local bearing."""
    candidates = [
        opening
        for opening in lidar.opening_groups
        if abs(
            normalize_angle(opening["center_angle"] - target_angle)
        ) <= 60.0
    ]
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda opening: abs(
            normalize_angle(opening["center_angle"] - target_angle)
        ),
    )


def extract_base_entrance_corners(
    lidar: AnchorLidar,
) -> tuple[pygame.Vector2, pygame.Vector2] | None:
    """Return the Base-side corners of the stationary lateral openings."""
    left_opening = get_lateral_opening(lidar, -90.0)
    right_opening = get_lateral_opening(lidar, 90.0)
    if left_opening is None or right_opening is None:
        return None

    base_left = min(
        (left_opening["mouth_a"], left_opening["mouth_b"]),
        key=lambda point: point.x,
    ).copy()
    base_right = min(
        (right_opening["mouth_a"], right_opening["mouth_b"]),
        key=lambda point: point.x,
    ).copy()
    if base_left.y > base_right.y:
        base_left, base_right = base_right, base_left

    base_width = (base_right - base_left).length()
    base_midpoint = (base_left + base_right) * 0.5
    if not (
        KNOWN_CORRIDOR_WIDTH * 0.65
        <= base_width
        <= KNOWN_CORRIDOR_WIDTH * 1.35
    ):
        print("[RejectBaseCorners] " f"reason=width width={base_width:.2f}")
        return None
    if abs(base_midpoint.x) > 8.0:
        print("[RejectBaseCorners] " f"reason=depth mid_x={base_midpoint.x:.2f}")
        return None
    return base_left, base_right


def diagonal_segment_intersection(
    first_start: pygame.Vector2,
    first_end: pygame.Vector2,
    second_start: pygame.Vector2,
    second_end: pygame.Vector2,
) -> pygame.Vector2 | None:
    """Return an intersection only when it lies inside both diagonal segments."""
    first_direction = first_end - first_start
    second_direction = second_end - second_start
    determinant = first_direction.cross(second_direction)
    if abs(determinant) <= environment.EPSILON:
        return None

    offset = second_start - first_start
    first_t = offset.cross(second_direction) / determinant
    second_t = offset.cross(first_direction) / determinant
    if not (0.0 <= first_t <= 1.0 and 0.0 <= second_t <= 1.0):
        return None
    return first_start + first_direction * first_t


def estimate_local_junction_center(
    base_left: pygame.Vector2,
    base_right: pygame.Vector2,
    front_left: pygame.Vector2,
    front_right: pygame.Vector2,
) -> pygame.Vector2 | None:

    center = diagonal_segment_intersection(
        base_left,
        front_right,
        base_right,
        front_left,
    )

    if center is None:

        print(
            "[JunctionCenterFail] "
            "reason=DIAGONALS_DO_NOT_INTERSECT "
            f"BL={base_left} "
            f"BR={base_right} "
            f"FL={front_left} "
            f"FR={front_right}"
        )

        return None

    print(
        "[JunctionDiagonalGeometry] "
        f"BL=({base_left.x:.2f},"
        f"{base_left.y:.2f}) "
        f"BR=({base_right.x:.2f},"
        f"{base_right.y:.2f}) "
        f"FL=({front_left.x:.2f},"
        f"{front_left.y:.2f}) "
        f"FR=({front_right.x:.2f},"
        f"{front_right.y:.2f}) "
        f"C=({center.x:.2f},"
        f"{center.y:.2f})"
    )

    return center


def move_anchor_to_locked_center(
    anchor: environment.Robot,
    locked_target_local: pygame.Vector2,
    traveled_local: pygame.Vector2,
    yaw_degrees: float,
    dt: float,
) -> tuple[bool, pygame.Vector2]:
    """Transit using a stationary-scan target and local odometry only."""
    remaining = locked_target_local - traveled_local
    print(
        "[AnchorCenterTransit] "
        f"target=({locked_target_local.x:.2f},{locked_target_local.y:.2f}) "
        f"travel=({traveled_local.x:.2f},{traveled_local.y:.2f}) "
        f"remaining=({remaining.x:.2f},{remaining.y:.2f})"
    )

    if remaining.length() <= ANCHOR_LOCAL_CENTER_TOLERANCE:
        stop_anchor(anchor)
        return True, pygame.Vector2()

    forward_speed = max(
        -ANCHOR_CENTERING_SPEED,
        min(
            ANCHOR_CENTERING_SPEED,
            ANCHOR_LOCAL_CENTER_GAIN * remaining.x,
        ),
    )
    lateral_speed = max(
        -ANCHOR_MAX_LATERAL_SPEED,
        min(
            ANCHOR_MAX_LATERAL_SPEED,
            ANCHOR_LOCAL_CENTER_GAIN * remaining.y,
        ),
    )
    local_delta = integrate_anchor_local_command(
        anchor,
        pygame.Vector2(forward_speed, lateral_speed),
        yaw_degrees,
        dt,
    )
    return False, local_delta


def normalize_angle(
    angle: float,
) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def angle_inside_sector(
    angle: float,
    start: float,
    end: float,
) -> bool:
    angle = angle % 360.0
    start = start % 360.0
    end = end % 360.0

    if start <= end:
        return start <= angle <= end

    return angle >= start or angle <= end


def robot_is_inside_branch_from_local_scan(
    position: pygame.Vector2, branch: dict,
) -> bool:
    robot_range = position.length()
    if robot_range <= environment.EPSILON:
        return False
    angle = normalize_angle(math.degrees(math.atan2(position.y, position.x)))
    if not angle_inside_sector(angle, branch["start_angle"], branch["end_angle"]):
        return False
    direction = position / robot_range
    mouth_vector = branch["mouth_b"] - branch["mouth_a"]
    denominator = direction.cross(mouth_vector)
    if abs(denominator) <= environment.EPSILON:
        return False
    mouth_range = branch["mouth_a"].cross(mouth_vector) / denominator
    segment_ratio = branch["mouth_a"].cross(direction) / denominator
    return mouth_range >= 0.0 and 0.0 <= segment_ratio <= 1.0 and robot_range >= mouth_range - environment.EPSILON


def branch_mouth_is_physically_sealed(branch: dict, positions: list[pygame.Vector2]) -> tuple[bool, float]:
    a, b = branch["mouth_a"], branch["mouth_b"]
    vector = b - a
    width = vector.length()
    if width <= environment.EPSILON:
        return False, float("inf")
    tangent = vector / width
    midpoint = (a + b) * 0.5
    intervals = []
    for position in positions:
        depth = (position - midpoint).dot(branch["branch_axis"])
        if not 0.0 <= depth <= environment.ROBOT_RADIUS:
            continue
        lateral = (position - a).dot(tangent)
        span = math.sqrt(max(environment.ROBOT_RADIUS**2 - depth**2, 0.0))
        intervals.append((max(0.0, lateral - span), min(width, lateral + span)))
    if not intervals:
        return False, width
    covered, gap = 0.0, 0.0
    for left, right in sorted(intervals):
        gap = max(gap, left - covered)
        covered = max(covered, right)
    gap = max(gap, width - covered)
    return gap <= environment.EPSILON, gap


def register_outgoing_branches(
    lidar: AnchorLidar,
) -> list[dict]:
    """Use local LiDAR openings only; the rear opening is the parent corridor."""
    if not lidar.opening_groups:
        return []

    parent = min(
        lidar.opening_groups,
        key=lambda opening: abs(
            normalize_angle(opening["center_angle"] - 180.0)
        ),
    )
    branches: list[dict] = []

    for index, opening in enumerate(
        opening
        for opening in lidar.opening_groups
        if opening is not parent
    ):
        branch = dict(opening)
        branch["id"] = f"B{index}"
        branches.append(branch)

    return branches


def freeze_role_robot(
    robot: environment.Robot,
    role: str,
    branch_id: str,
) -> None:
    """Assign a local role and retain the robot at its current physical pose."""
    robot.role = role
    robot.role_branch = branch_id
    robot.role_frozen = True
    robot.role_frozen_position = robot.position.copy()
    robot.previous_position.update(robot.position)
    robot.velocity.update(0.0, 0.0)
    robot.acceleration.update(0.0, 0.0)
    robot.filtered_acceleration.update(0.0, 0.0)
    robot.commanded_velocity.update(0.0, 0.0)
    robot.observed_velocity.update(0.0, 0.0)
def form_initial_junction_shepherd_boundaries(
    observation: LocalObservation,
    robots_by_id: dict[int, environment.Robot],
    branches: list[dict],
    branch_states: dict,
) -> bool:
    """Freeze all inside-mouth robots only after a mouth is fully sealed."""
    all_sealed = True
    for branch in branches:
        state = branch_states[branch["id"]]
        if state.get("initial_sealed", False):
            continue
        candidates = [
            (robot_id, position)
            for robot_id, position in zip(
                observation.robot_ids, observation.relative_positions
            )
            if robot_id != observation.lidar_robot_id
            and robots_by_id[robot_id].role == "NORMAL"
            and robot_is_inside_branch_from_local_scan(position, branch)
        ]
        sealed, max_gap = branch_mouth_is_physically_sealed(
            branch, [position for _, position in candidates]
        )
        role_debug(
            f"mouth-{branch['id']}",
            f"[BranchMouthCoverage] branch={branch['id']} "
            f"candidates={len(candidates)} sealed={sealed} max_gap={max_gap:.3f}",
        )
        if not sealed:
            all_sealed = False
            continue
        for robot_id, _ in candidates:
            robot = robots_by_id[robot_id]
            freeze_role_robot(robot, "SHEPHERD", branch["id"])
            state["initial_shepherd_ids"].add(robot_id)
        state["initial_sealed"] = True
        print(
            "[BranchShepherdBoundaryLocked] "
            f"branch={branch['id']} shepherds={len(candidates)} max_gap={max_gap:.3f}"
        )
    return all_sealed


def assign_mobile_shepherd_role(robot: environment.Robot, branch_id: str) -> None:
    """Assign a mobile backtracking Shepherd without freezing its motion."""
    robot.role = "SHEPHERD"
    robot.role_branch = branch_id
    robot.role_frozen = False


def form_backtrack_shepherd_group(
    observation: LocalObservation,
    robots_by_id: dict[int, environment.Robot],
    active_branch_id: str,
    trigger_reason: str,
) -> set[int]:
    """Prepare one-hop mobile Shepherds for a future backtracking phase."""
    shepherd_ids: set[int] = set()
    for robot_id, local_position in zip(
        observation.robot_ids, observation.relative_positions
    ):
        if robot_id == observation.lidar_robot_id:
            continue
        robot = robots_by_id[robot_id]
        if (
            robot.role == "NORMAL"
            and local_position.length() <= BACKTRACK_SHEPHERD_ONE_HOP_RANGE
        ):
            assign_mobile_shepherd_role(robot, active_branch_id)
            shepherd_ids.add(robot_id)
    print(
        "[BacktrackShepherdFormed] "
        f"branch={active_branch_id} reason={trigger_reason} "
        f"count={len(shepherd_ids)} ids={sorted(shepherd_ids)}"
    )
    return shepherd_ids
COLORS = {
    "background": (10, 13, 18),
    "panel": (21, 27, 35),
    "floor": (31, 42, 54),
    "wall": (76, 156, 196),
    "text": (226, 232, 240),
    "muted": (125, 139, 156),

    "normal_beam": (242, 242, 242),
    "open_beam": (145, 60, 220),
    "group_edge": (255, 184, 76),

    "leader": (255, 225, 55),
    "detected": (255, 83, 92),
    "shepherd": (94, 191, 235),
    "marker": (255, 165, 0),
}

WINDOW_SIZE = (640, 420)
MAP_PANEL = pygame.Rect(150, 25, 340, 320)


def draw_map(
    surface: pygame.Surface,
    font: pygame.font.Font,
) -> None:

    pygame.draw.rect(
        surface,
        COLORS["panel"],
        MAP_PANEL,
        border_radius=8,
    )

    pygame.draw.polygon(
        surface,
        COLORS["floor"],
        OUTER_BOUNDARY,
    )

    pygame.draw.polygon(
        surface,
        COLORS["wall"],
        OUTER_BOUNDARY,
        width=2,
    )

    # Central obstacle
    pygame.draw.rect(
        surface,
        COLORS["background"],
        OBSTACLE_RECT,
    )

    pygame.draw.rect(
        surface,
        COLORS["wall"],
        OBSTACLE_RECT,
        width=2,
    )

    label = font.render(
        "Base",
        True,
        COLORS["text"],
    )

    label_rect = label.get_rect(
        midtop=(
            round(BASE_POSITION.x),
            round(BASE_POSITION.y) + 6,
        )
    )

    surface.blit(
        label,
        label_rect,
    )


def draw_robots(
    surface: pygame.Surface,
    robots: list[environment.Robot],
    color_reference_density: float,
    anchor: environment.Robot,
    lidar: AnchorLidar,
    junction_detected: bool,
) -> None:
    robot_color = (220, 225, 230)
    display_radius = 2.0

    # Only render sparse rays that the LiDAR actually classifies as opening
    # support.  Wall/corridor rays deliberately remain invisible.
    open_ray_stride = 4
    for ray_index, (angle, measured_range, is_open) in enumerate(zip(
        lidar.angles,
        lidar.ranges,
        lidar.open_support,
    )):
        if not is_open or ray_index % open_ray_stride != 0:
            continue
        radians = math.radians(ANCHOR_YAW_DEG + angle)
        endpoint = anchor.position + pygame.Vector2(
            math.cos(radians),
            math.sin(radians),
        ) * measured_range
        pygame.draw.line(
            surface,
            COLORS["open_beam"],
            anchor.position,
            endpoint,
            width=1,
        )

    for robot in robots:
        if robot is anchor:
            continue
        if robot.role == "SHEPHERD":
            robot_color_for_role = COLORS["shepherd"]
        elif robot.role == "MARKER":
            robot_color_for_role = COLORS["marker"]
        else:
            robot_color_for_role = robot_color
        pygame.draw.circle(
            surface,
            robot_color_for_role,
            (round(robot.position.x), round(robot.position.y)),
            display_radius,
        )

    pygame.draw.circle(
        surface,
        COLORS["leader"],
        (round(anchor.position.x), round(anchor.position.y)),
        3.0,
    )
    if junction_detected:
        pygame.draw.circle(
            surface,
            COLORS["detected"],
            (round(anchor.position.x), round(anchor.position.y)),
            6.0,
            width=2,
        )

    if anchor.velocity.length_squared() > environment.EPSILON:
        direction = anchor.velocity.normalize()
        endpoint = anchor.position + direction * 16.0
        pygame.draw.line(
            surface,
            COLORS["open_beam"],
            anchor.position,
            endpoint,
            width=3,
        )


def create_staggered_grid_robots(
    robot_count: int,
) -> list[environment.Robot]:
    """Create a lattice and preassign its deployment-topology centre Anchor."""
    global INITIAL_ANCHOR_ID

    INITIAL_ANCHOR_ID = None
    robots: list[environment.Robot] = []
    spawn_slots: list[tuple[int, int, int, int]] = []
    dx = environment.GRID_SPACING
    dy = math.sqrt(3.0) / 3.0 * dx

    usable_left = (
        environment.center_x
        - environment.half_width
        + environment.ROBOT_RADIUS
        + environment.INITIAL_GRID_SIDE_MARGIN
    )
    usable_right = (
        environment.center_x
        + environment.half_width
        - environment.ROBOT_RADIUS
        - environment.INITIAL_GRID_SIDE_MARGIN
    )
    top = (
        environment.center_y
        + environment.half_width
        + 12.0 * environment.MAP_SCALE
    )
    bottom = (
        environment.center_y
        + environment.half_width
        + environment.base_length
        - environment.ROBOT_RADIUS
        - 7.0 * environment.MAP_SCALE
    )
    max_columns = max(1, int((usable_right - usable_left) // dx) + 1)

    robot_id = 0
    row = 0
    while robot_id < robot_count:
        y = bottom - row * dy
        if y < top:
            print(f"Warning: only {len(robots)} robots fit.")
            break

        row_count = max_columns if row % 2 == 0 else max(1, max_columns - 1)
        row_width = (row_count - 1) * dx
        row_left = environment.center_x - 0.5 * row_width

        for column in range(row_count):
            if robot_id >= robot_count:
                break

            robot = environment.Robot(
                row_left + column * dx,
                y,
                robot_id,
            )
            robots.append(robot)
            spawn_slots.append((row, column, row_count, robot_id))
            robot_id += 1
        row += 1

    if not spawn_slots:
        return robots

    used_rows = sorted({row for row, _, _, _ in spawn_slots})
    center_row = used_rows[len(used_rows) // 2]
    center_row_slots = [
        item for item in spawn_slots if item[0] == center_row
    ]
    _, _, _, INITIAL_ANCHOR_ID = min(
        center_row_slots,
        key=lambda item: abs(item[1] - (item[2] - 1) / 2.0),
    )
    print(
        "[InitialAnchor] "
        f"id={INITIAL_ANCHOR_ID} row={center_row} "
        "source=DEPLOYMENT_CENTER_SLOT"
    )
    return robots


def compute_sph_only_forces(
    robots: list[environment.Robot],
    physics_grid,
) -> None:
    """HydroSwarm Eqs. (12)-(14): f_SPH = f_press + f_vis."""
    h_sq = environment.SMOOTHING_LENGTH**2

    for robot_i in robots:
        pressure_force = pygame.Vector2()
        viscosity_force = pygame.Vector2()

        for robot_j in environment.iter_physics_neighbor_candidates(
            robot_i,
            physics_grid,
        ):
            if robot_i is robot_j:
                continue

            r_ij = robot_i.position - robot_j.position
            distance_sq = r_ij.length_squared()

            if (
                distance_sq <= environment.EPSILON
                or distance_sq > h_sq
            ):
                continue

            gradient = environment.spiky_gradient(
                r_ij,
                environment.SMOOTHING_LENGTH,
            )
            pressure_coefficient = (
                robot_i.pressure
                / max(robot_i.density**2, environment.EPSILON)
                + robot_j.pressure
                / max(robot_j.density**2, environment.EPSILON)
            )
            pressure_force += -pressure_coefficient * gradient

            v_ij = robot_i.velocity - robot_j.velocity
            approach = v_ij.dot(r_ij)
            if approach < 0.0:
                mu_ij = (
                    environment.SMOOTHING_LENGTH
                    * approach
                    / (
                        distance_sq
                        + 0.01 * environment.SMOOTHING_LENGTH**2
                    )
                )
                c_i_sq = (
                    robot_i.pressure
                    + environment.PRESSURE_GAIN * robot_i.density
                ) / max(robot_i.density, environment.EPSILON)
                c_j_sq = (
                    robot_j.pressure
                    + environment.PRESSURE_GAIN * robot_j.density
                ) / max(robot_j.density, environment.EPSILON)
                c_ij = 0.5 * (
                    math.sqrt(max(c_i_sq, 0.0))
                    + math.sqrt(max(c_j_sq, 0.0))
                )
                mean_density = 0.5 * (
                    robot_i.density + robot_j.density
                )
                pi_ij = (
                    -environment.VISCOSITY_XI1 * c_ij * mu_ij
                    + environment.VISCOSITY_XI2 * mu_ij**2
                ) / max(mean_density, environment.EPSILON)
                viscosity_force += -pi_ij * gradient

        pressure_force = environment.limit_vector(
            pressure_force,
            environment.SPH_PRESSURE_FORCE_LIMIT,
        )
        viscosity_force = environment.limit_vector(
            viscosity_force,
            environment.SPH_VISCOSITY_FORCE_LIMIT,
        )
        robot_i.acceleration = environment.limit_vector(
            pressure_force + viscosity_force,
            environment.MAX_ACCELERATION,
        )
        robot_i.filtered_acceleration.update(robot_i.acceleration)
        robot_i.last_sph_pressure_force = pressure_force.length()
        robot_i.last_goal_force = 0.0


# =========================================================
# Main
# =========================================================

def main() -> None:

    pygame.init()

    pygame.display.set_caption("Half-Scale Map | Original SPH Base Ingress")

    screen = pygame.display.set_mode(
        WINDOW_SIZE
    )

    clock = pygame.time.Clock()

    font = pygame.font.Font(
        None,
        22,
    )

    # Reuse the original map variables with the half-scale map's Base,
    # Junction, and three immediate branch corridors.
    environment.MAP_SCALE = MAP_SCALE
    environment.center_x = (BASE_CORRIDOR_RECT.left + BASE_CORRIDOR_RECT.right) / 2.0
    environment.center_y = BASE_CORRIDOR_RECT.top - BASE_CORRIDOR_RECT.width / 2.0
    environment.corridor_width = BASE_CORRIDOR_RECT.width
    environment.half_width = BASE_CORRIDOR_RECT.width // 2
    environment.normal_length = scale_point((208, 253))[1] - scale_point((208, 39))[1]
    environment.right_length = scale_point((524, 253))[0] - scale_point((302, 253))[0]
    environment.base_length = BASE_CORRIDOR_RECT.height
    environment.cross_points = list(OUTER_BOUNDARY)
    environment.junction_rect = pygame.Rect(
        scale_point((208, 253)),
        (BASE_CORRIDOR_RECT.width, BASE_CORRIDOR_RECT.width),
    )
    environment.up_rect = pygame.Rect(
        scale_point((208, 39)),
        (BASE_CORRIDOR_RECT.width, environment.normal_length),
    )
    environment.left_rect = pygame.Rect(
        scale_point((78, 253)),
        (scale_point((208, 253))[0] - scale_point((78, 253))[0], BASE_CORRIDOR_RECT.width),
    )
    environment.right_rect = pygame.Rect(
        scale_point((302, 253)),
        (environment.right_length, BASE_CORRIDOR_RECT.width),
    )
    environment.bottom_rect = BASE_CORRIDOR_RECT.copy()
    environment.BRANCH_LENGTHS.update(
        UP=float(environment.normal_length),
        LEFT=float(environment.left_rect.width),
        RIGHT=float(environment.right_length),
    )
    environment.BASE_POSITION = BASE_POSITION.copy()
    environment.BASE_COMPRESSION_CENTER = BASE_POSITION.copy()
    environment.JUNCTION_STAGING_POSITION = pygame.Vector2(environment.junction_rect.center)
    environment.INITIAL_INGRESS_TARGET_Y = environment.junction_rect.top - 18.0 * environment.MAP_SCALE
    environment.floor_surface = pygame.Surface(
        (environment.SCREEN_WIDTH, environment.SCREEN_HEIGHT),
        pygame.SRCALPHA,
    )
    environment.floor_surface.fill((0, 0, 0, 0))
    pygame.draw.polygon(environment.floor_surface, (255, 255, 255, 255), environment.cross_points)
    environment.walkable_mask = pygame.mask.from_surface(environment.floor_surface)

    environment.ROBOT_COUNT = 350
    environment.ROBOT_RADIUS = 1.0
    environment.GRID_SPACING = 2.8
    environment.GRID_ROW_SPACING = environment.GRID_SPACING
    environment.INITIAL_GRID_SIDE_MARGIN = 2.0
    environment.SMOOTHING_LENGTH = 15.0
    environment.SAFE_RADIUS = 7.5 * MAP_SCALE
    environment.SPH_CELL_SIZE = environment.SMOOTHING_LENGTH
    environment.REFERENCE_EQUILIBRIUM_SPACING = 5.0
    environment.INITIAL_WALL_RESTITUTION = 0.0
    environment.PRESSURE_GAIN = 160.0
    environment.VISCOSITY_XI1 = 0.7
    environment.VISCOSITY_XI2 = 0.7
    environment.SPH_PRESSURE_FORCE_LIMIT = 35.0
    environment.SPH_VISCOSITY_FORCE_LIMIT = 45.0
    environment.MAX_ACCELERATION = 45.0
    environment.INITIAL_SAFE_MAX_SPEED = 6.0
    environment.INITIAL_JUNCTION_MAX_SPEED = 6.0
    environment.COMM_RANGE = 18.0
    environment.COMM_SAFE_DISTANCE = 15.0
    environment.COMM_BARRIER_START = 15.0
    environment.COMM_GUARD_START = 12.0
    environment.COMM_GUARD_HARD_LIMIT = float("inf")
    environment.CELL_SIZE = max(
        environment.SMOOTHING_LENGTH,
        environment.COMM_RANGE,
    )
    environment.create_grid_robots = create_staggered_grid_robots
    robots, reference_density, color_reference_density = environment.initialize_simulation()

    if INITIAL_ANCHOR_ID is None:
        raise RuntimeError("Initial Anchor was not assigned.")

    robots_by_id = {
        robot.robot_id: robot
        for robot in robots
    }
    anchor = robots_by_id[INITIAL_ANCHOR_ID]
    swarm_robots = [robot for robot in robots if robot is not anchor]
    anchor_lidar = AnchorLidar()
    junction_detected = False
    junction_entrance_stopped = False
    anchor_locally_centered = False
    anchor_center_stable_count = 0
    entrance_target_samples: list[pygame.Vector2] = []
    locked_center_target_local: pygame.Vector2 | None = None
    anchor_center_traveled_local = pygame.Vector2()
    base_entrance_corners_local: (
        tuple[pygame.Vector2, pygame.Vector2] | None
    ) = None

    confirmed_branches: list[dict] = []
    branch_states: dict = {}
    branch_roles_assigned = False

    anchor_lidar.scan(anchor.position, ANCHOR_YAW_DEG)

    running = True

    while running:

        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                running = False

        frame_dt = max(clock.tick(environment.FPS) / 1000.0, 1.0 / 240.0)
        frame_dt = min(frame_dt, environment.INITIAL_INGRESS_MAX_DT)

        substep_dt = frame_dt / 8.0
        for substep_index in range(8):
            environment.simulation_time += substep_dt

            anchor_lidar.scan(anchor.position, ANCHOR_YAW_DEG)
            observation = LocalObservationBuilder.build(
                anchor,
                robots,
                anchor_lidar,
                ANCHOR_YAW_DEG,
            )

            if not junction_entrance_stopped:
                entrance_reached = False
                if substep_index == 0:
                    entrance_reached, _, _, _, _ = update_junction_entrance_detector(
                        anchor_lidar
                    )
                if entrance_reached:
                    junction_entrance_stopped = True
                    stop_anchor(anchor)
                    freeze_stationary_threshold(anchor_lidar)
                    left_wall = anchor_lidar.lateral_baseline_left
                    right_wall = anchor_lidar.lateral_baseline_right
                    if left_wall is None or right_wall is None:
                        raise RuntimeError(
                            "No valid Base corridor wall calibration before Junction."
                        )
                    entrance_target_samples.clear()
                    locked_center_target_local = None
                    base_entrance_corners_local = (
                        pygame.Vector2(0.0, -left_wall),
                        pygame.Vector2(0.0, right_wall),
                    )
                    anchor_center_traveled_local.update(0.0, 0.0)
                    anchor_center_stable_count = 0
                    print(
                        "[JunctionEntranceDetected] "
                        f"W={anchor_lidar.locked_adaptive_w:.2f} "
                        f"T={anchor_lidar.locked_w_tau_threshold:.2f} "
                        f"BL=(0.00,{-left_wall:.2f}) "
                        f"BR=(0.00,{right_wall:.2f})"
                    )
                else:
                    follow_corridor_locally(
                        anchor,
                        observation,
                        ANCHOR_YAW_DEG,
                        substep_dt,
                    )
            elif not junction_detected:
                stop_anchor(anchor)
                if substep_index == 0 and update_stationary_junction_confirmation(anchor_lidar):
                    junction_detected = True
                    print("[JunctionConfirmed]")
            elif (
                not anchor_locally_centered
                and locked_center_target_local is None
            ):
                stop_anchor(anchor)

                if (
                    substep_index == 0
                    and base_entrance_corners_local is not None
                ):
                    base_left, base_right = base_entrance_corners_local
                    front_corners = extract_front_mouth_corners(anchor_lidar)
                    if front_corners is None:
                        candidate = None
                    else:
                        front_left, front_right = front_corners
                        candidate = estimate_local_junction_center(
                        base_left,
                        base_right,
                        front_left,
                        front_right,
                        )
                    if candidate is None:
                        entrance_target_samples.clear()
                        print(
                            "[EntranceStationaryScan] "
                            "diagonal_center=NOT_AVAILABLE"
                        )
                    else:
                        if entrance_target_samples:
                            previous = entrance_target_samples[-1]
                            if (
                                candidate - previous
                            ).length() > ANCHOR_TARGET_SAMPLE_TOLERANCE:
                                entrance_target_samples.clear()

                        entrance_target_samples.append(candidate.copy())
                        print(
                            "[EntranceStationaryScan] "
                            f"center_candidate=({candidate.x:.2f},"
                            f"{candidate.y:.2f}) "
                            f"samples={len(entrance_target_samples)}/"
                            f"{ANCHOR_ENTRANCE_STATIONARY_SCANS}"
                        )
                        if (
                            len(entrance_target_samples)
                            >= ANCHOR_ENTRANCE_STATIONARY_SCANS
                        ):
                            total = pygame.Vector2()
                            for sample in entrance_target_samples:
                                total += sample
                            locked_center_target_local = (
                                total / len(entrance_target_samples)
                            )
                            anchor_center_traveled_local.update(0.0, 0.0)
                            print(
                                "[JunctionCenterTargetLocked] "
                                f"target=({locked_center_target_local.x:.2f},"
                                f"{locked_center_target_local.y:.2f})"
                            )
            elif not anchor_locally_centered:
                centered_now, local_delta = move_anchor_to_locked_center(
                    anchor,
                    locked_center_target_local,
                    anchor_center_traveled_local,
                    ANCHOR_YAW_DEG,
                    substep_dt,
                )
                anchor_center_traveled_local += local_delta
                if centered_now:
                    if substep_index == 0:
                        anchor_center_stable_count += 1
                else:
                    anchor_center_stable_count = 0

                if anchor_center_stable_count >= ANCHOR_CENTER_STABLE_SCANS:
                    anchor_locally_centered = True
                    stop_anchor(anchor)
                    print(
                        "[AnchorLocallyCentered] "
                        f"target=({locked_center_target_local.x:.2f},"
                        f"{locked_center_target_local.y:.2f}) "
                        f"travel=({anchor_center_traveled_local.x:.2f},"
                        f"{anchor_center_traveled_local.y:.2f})"
                    )
            else:
                stop_anchor(anchor)

            if anchor_locally_centered:
                # Normal robots retain the original HydroSwarm SPH-only
                # motion: f_SPH = f_press + f_vis.
                physics_grid = environment.build_physics_grid(swarm_robots)
                environment.compute_densities(swarm_robots, physics_grid)
                environment.compute_pressures(swarm_robots, reference_density)
                compute_sph_only_forces(swarm_robots, physics_grid)
                for robot in swarm_robots:
                    if getattr(robot, "role_frozen", False):
                        frozen_position = robot.role_frozen_position
                        robot.position.update(frozen_position)
                        robot.previous_position.update(frozen_position)
                        robot.velocity.update(0.0, 0.0)
                        robot.acceleration.update(0.0, 0.0)
                        robot.filtered_acceleration.update(0.0, 0.0)
                        robot.commanded_velocity.update(0.0, 0.0)
                        robot.observed_velocity.update(0.0, 0.0)
                        continue
                    robot.update(substep_dt)
            else:
                # The independently moving Anchor must finish local centring
                # before the initially deployed SPH swarm is released.
                for robot in swarm_robots:
                    robot.velocity.update(0.0, 0.0)
                    robot.acceleration.update(0.0, 0.0)
                    robot.filtered_acceleration.update(0.0, 0.0)
                    robot.commanded_velocity.update(0.0, 0.0)
                    robot.observed_velocity.update(0.0, 0.0)

        # Refresh the visual scan after the final Anchor pose of this frame.
        anchor_lidar.scan(anchor.position, ANCHOR_YAW_DEG)
        observation = LocalObservationBuilder.build(
            anchor,
            robots,
            anchor_lidar,
            ANCHOR_YAW_DEG,
        )

        if anchor_locally_centered and not confirmed_branches:
            confirmed_branches = register_outgoing_branches(anchor_lidar)
            branch_states = {
                branch["id"]: {
                    "initial_shepherd_ids": set(),
                    "initial_sealed": False,
                }
                for branch in confirmed_branches
            }
            if confirmed_branches:
                print(
                    "[BranchSectorsRegistered] "
                    + " ".join(
                        f'{branch["id"]}:{branch["start_angle"]:.1f}'
                        f'~{branch["end_angle"]:.1f}'
                        for branch in confirmed_branches
                    )
                )

        if (
            anchor_locally_centered
            and confirmed_branches
            and not branch_roles_assigned
        ):
            branch_roles_assigned = form_initial_junction_shepherd_boundaries(
                observation,
                robots_by_id,
                confirmed_branches,
                branch_states,
            )
            if branch_roles_assigned:
                print("[AllInitialShepherdBoundariesReady]")
        environment.update_communication_system(
            robots,
            environment.build_spatial_grid(robots),
        )
        if branch_roles_assigned:
            frozen_robots = [
                robot
                for robot in swarm_robots
                if getattr(robot, "role_frozen", False)
            ]
            drifted = [
                (robot.robot_id, round(robot.position.distance_to(robot.role_frozen_position), 6))
                for robot in frozen_robots
                if robot.position.distance_to(robot.role_frozen_position) > 1.0e-6
            ]
            role_debug(
                "freeze-audit",
                "[FreezeAudit] "
                f"shepherds={sum(robot.role == 'SHEPHERD' for robot in swarm_robots)} "
                f"markers={sum(robot.role == 'MARKER' for robot in swarm_robots)} "
                f"frozen={len(frozen_robots)} drifted={drifted[:10]}",
            )

        screen.fill(COLORS["background"])

        draw_map(
            screen,
            font,
        )

        draw_robots(
            screen,
            robots,
            color_reference_density,
            anchor,
            anchor_lidar,
            junction_detected,
        )

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
