from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import pygame

WINDOW_SIZE = (640, 420)

# =========================================================
# Map geometry
# =========================================================

# Keep the complete map (geometry, LiDAR ranges, and motion distances) at
# 80% of its previous size while preserving its current screen center.
MAP_SIZE_RATIO = 0.72
BASE_MAP_SCALE = 0.4
MAP_SCALE = BASE_MAP_SCALE * MAP_SIZE_RATIO
REFERENCE_MAP_SCALE = 0.5
SIMULATION_LENGTH_SCALE = (
    MAP_SCALE
    / REFERENCE_MAP_SCALE
)
REFERENCE_ORIGIN = pygame.Vector2(78, 39)
REFERENCE_MAP_CENTER = pygame.Vector2(
    0.5 * (78 + 524),
    0.5 * (39 + 500),
)
MAP_ORIGIN = (
    pygame.Vector2(205, 55)
    + (REFERENCE_MAP_CENTER - REFERENCE_ORIGIN)
    * (BASE_MAP_SCALE - MAP_SCALE)
)


REFERENCE_OUTER_BOUNDARY = (
    (208, 39),
    (524, 39),
    (524, 346),
    (302, 346),
    (302, 500),
    (208, 500),
    (208, 346),
    (-52, 346),
    (-52, 253),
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

# Optional physical fixture. The west corridor reaches a second crossing.
# These vertices are consumed by the simulator's geometry adapters only.
_MULTI_JUNCTION_BOUNDARY = tuple(scale_point(point) for point in (
    *REFERENCE_OUTER_BOUNDARY[:7],
    (-166, 346), (-166, 525), (-260, 525), (-260, 346),
    (-440, 346), (-440, 253), (-260, 253), (-260, 73),
    (-166, 73), (-166, 253), REFERENCE_OUTER_BOUNDARY[-1],
))

OBSTACLE_RECT = pygame.Rect(
    scale_point(REFERENCE_OBSTACLE.topleft),
    (
        round(REFERENCE_OBSTACLE.width * MAP_SCALE),
        round(REFERENCE_OBSTACLE.height * MAP_SCALE),
    ),
)

BASE_POSITION = pygame.Vector2(
    scale_point((255, 500))
)


BASE_CORRIDOR_TOP_LEFT = scale_point((208, 346))
BASE_CORRIDOR_BOTTOM_RIGHT = scale_point((302, 500))

BASE_CORRIDOR_RECT = pygame.Rect(
    BASE_CORRIDOR_TOP_LEFT,
    (
        BASE_CORRIDOR_BOTTOM_RIGHT[0]
        - BASE_CORRIDOR_TOP_LEFT[0],

        BASE_CORRIDOR_BOTTOM_RIGHT[1]
        - BASE_CORRIDOR_TOP_LEFT[1],
    ),
)

# The Base dead end is the bottom edge of the existing outer polygon.
BASE_END_WALL = (BASE_CORRIDOR_RECT.bottomright, BASE_CORRIDOR_RECT.bottomleft)

# The original map ends at the wall. Continue the corridor to the bottom of
# the viewport after removal, with both sides aligned to the existing walls.
BASE_OUTLET_RECT = pygame.Rect(
    BASE_CORRIDOR_RECT.left, BASE_CORRIDOR_RECT.bottom,
    BASE_CORRIDOR_RECT.width, WINDOW_SIZE[1] - BASE_CORRIDOR_RECT.bottom,
)
_OUTLET_BOTTOM_EDGE = (
    (BASE_OUTLET_RECT.right, BASE_OUTLET_RECT.bottom - 1),
    (BASE_OUTLET_RECT.left, BASE_OUTLET_RECT.bottom - 1),
)
_BASE_OUTLET_CORNERS = dict(zip(BASE_END_WALL, _OUTLET_BOTTOM_EDGE))
_OPEN_OUTER_BOUNDARY = tuple(
    _BASE_OUTLET_CORNERS.get(point, point) for point in OUTER_BOUNDARY
)
_OPEN_MULTI_JUNCTION_BOUNDARY = tuple(
    _BASE_OUTLET_CORNERS.get(point, point) for point in _MULTI_JUNCTION_BOUNDARY
)


@dataclass(frozen=True)
class _MultiJunctionLayout:
    layout_id: str
    boundary: tuple
    open_boundary: tuple
    obstacle: pygame.Rect
    wall_segments: tuple
    open_wall_segments: tuple
    obstacle_wall_segments: tuple


_active_multi_junction_layout: ContextVar[_MultiJunctionLayout | None] = ContextVar(
    "multi_junction_layout", default=None)


@contextmanager
def use_multi_junction_geometry(layout_id, boundary, obstacle):
    """Supply physical geometry to the existing multi-junction adapters for one run."""
    boundary = tuple(boundary)
    open_boundary = tuple(_BASE_OUTLET_CORNERS.get(point, point) for point in boundary)
    obstacle = obstacle.copy()
    layout = _MultiJunctionLayout(
        layout_id, boundary, open_boundary, obstacle,
        _outer_wall_segments(boundary),
        _outer_wall_segments(open_boundary, opening=_OUTLET_BOTTOM_EDGE),
        _rect_wall_segments(obstacle),
    )
    token = _active_multi_junction_layout.set(layout)
    try:
        yield
    finally:
        _active_multi_junction_layout.reset(token)


def current_multi_junction_layout_id():
    layout = _active_multi_junction_layout.get()
    return layout.layout_id if layout is not None else None


def current_obstacle_rect(*, multi_junction=False):
    layout = _active_multi_junction_layout.get() if multi_junction else None
    return layout.obstacle if layout is not None else OBSTACLE_RECT


def current_floor_boundary(*, base_end_wall_removed, multi_junction=False):
    if multi_junction:
        layout = _active_multi_junction_layout.get()
        if layout is not None:
            return layout.open_boundary if base_end_wall_removed else layout.boundary
        return _OPEN_MULTI_JUNCTION_BOUNDARY if base_end_wall_removed else _MULTI_JUNCTION_BOUNDARY
    return _OPEN_OUTER_BOUNDARY if base_end_wall_removed else OUTER_BOUNDARY


KNOWN_CORRIDOR_WIDTH = (302.0 - 208.0) * MAP_SCALE
KNOWN_JUNCTION_DEPTH = (346.0 - 253.0) * MAP_SCALE

KNOWN_BASE_CORRIDOR_LENGTH = (
    (500.0 - 346.0)
    * MAP_SCALE
)

ROOT_CENTER_TO_BASE_DISTANCE = (
    0.5 * KNOWN_JUNCTION_DEPTH
    + KNOWN_BASE_CORRIDOR_LENGTH
)


# 사각형 장애물(Rect)을 구성하는 4개의 벽을 각각 선분(segment) 형태로 변환한다.
# 각 벽 선분은 두 끝점 Vector2의 쌍으로 표현되며,
# 이후 LiDAR ray와 벽 사이의 교차점을 계산하여 LiDAR 측정 거리를 구할 때 사용한다.
def _rect_wall_segments(
    rectangle: pygame.Rect,
) -> tuple[tuple[pygame.Vector2, pygame.Vector2], ...]:

    # 사각형의 네 꼭짓점 좌표를 2차원 벡터로 변환
    top_left = pygame.Vector2(rectangle.topleft)
    top_right = pygame.Vector2(rectangle.topright)
    bottom_right = pygame.Vector2(rectangle.bottomright)
    bottom_left = pygame.Vector2(rectangle.bottomleft)

    # 사각형의 네 변을 (시작점, 끝점) 형태의 벽 선분으로 반환
    # 위쪽 → 오른쪽 → 아래쪽 → 왼쪽 벽 순서
    return (
        (top_left, top_right),
        (top_right, bottom_right),
        (bottom_right, bottom_left),
        (bottom_left, top_left),
    )


# LiDAR가 충돌 검사를 수행할 전체 벽 선분 목록을 생성한다.
# OUTER_BOUNDARY의 각 점을 다음 점과 연결하여 외곽 경계의 모든 벽 선분을 만들고,
# 마지막 점은 첫 번째 점과 연결하여 닫힌 경계를 구성한다.
# 여기에 _rect_wall_segments()로 생성한 사각형 장애물의 4개 벽 선분을 추가한다.
# 최종 LIDAR_WALL_SEGMENTS는 LiDAR ray와 벽의 교차점 및 측정 거리를 계산할 때 사용된다.
def _outer_wall_segments(boundary, *, opening=None):
    return tuple(
        (pygame.Vector2(start), pygame.Vector2(end))
        for start, end in zip(boundary, boundary[1:] + boundary[:1])
        if (start, end) != opening
    )


_OBSTACLE_WALL_SEGMENTS = _rect_wall_segments(OBSTACLE_RECT)
_OUTER_WALL_SEGMENTS = _outer_wall_segments(OUTER_BOUNDARY)
_OPEN_OUTER_WALL_SEGMENTS = _outer_wall_segments(_OPEN_OUTER_BOUNDARY, opening=_OUTLET_BOTTOM_EDGE)
_MULTI_OUTER_WALL_SEGMENTS = _outer_wall_segments(_MULTI_JUNCTION_BOUNDARY)
_OPEN_MULTI_OUTER_WALL_SEGMENTS = _outer_wall_segments(_OPEN_MULTI_JUNCTION_BOUNDARY, opening=_OUTLET_BOTTOM_EDGE)
LIDAR_WALL_SEGMENTS = _OUTER_WALL_SEGMENTS + _OBSTACLE_WALL_SEGMENTS
_OPEN_LIDAR_WALL_SEGMENTS = _OPEN_OUTER_WALL_SEGMENTS + _OBSTACLE_WALL_SEGMENTS


def current_outer_wall_segments(*, base_end_wall_removed, multi_junction=False):
    if multi_junction:
        layout = _active_multi_junction_layout.get()
        if layout is not None:
            return layout.open_wall_segments if base_end_wall_removed else layout.wall_segments
        return _OPEN_MULTI_OUTER_WALL_SEGMENTS if base_end_wall_removed else _MULTI_OUTER_WALL_SEGMENTS
    return _OPEN_OUTER_WALL_SEGMENTS if base_end_wall_removed else _OUTER_WALL_SEGMENTS


def current_wall_segments(*, base_end_wall_removed, multi_junction=False):
    if multi_junction:
        layout = _active_multi_junction_layout.get()
        obstacle_walls = layout.obstacle_wall_segments if layout is not None else _OBSTACLE_WALL_SEGMENTS
        return (current_outer_wall_segments(base_end_wall_removed=base_end_wall_removed, multi_junction=True)
                + obstacle_walls)
    return _OPEN_LIDAR_WALL_SEGMENTS if base_end_wall_removed else LIDAR_WALL_SEGMENTS
