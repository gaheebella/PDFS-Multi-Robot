from __future__ import annotations

import math

import pygame

import pygame_simulator.modules.single_junction_sph_dfs_environment as environment

from pygame_simulator.modules.config import (
    DMLST_DRAW_TREE_EDGES,
    DMLST_ROBOT_COLOR,
    LIDAR_MAX_RANGE,
    ROBOT_DRAW_RADIUS,
    WALL_DRAW_WIDTH,
)

from pygame_simulator.modules.map_geometry import (
    OUTER_BOUNDARY,
    OBSTACLE_RECT,
    BASE_POSITION,
)

from pygame_simulator.modules.perception import AnchorLidar
from pygame_simulator.modules.robot_fsm import TreeState


COLORS = {
    "background": (255, 255, 255),
    "panel": (255, 255, 255),
    "floor": (255, 255, 255),
    "wall": (76, 156, 196),
    "text": (226, 232, 240),
    "muted": (125, 139, 156),
    "stage_text": (35, 45, 60),

    "normal_beam": (242, 242, 242),
    "open_beam": (145, 60, 220),
    "group_edge": (255, 184, 76),

    "leader": (255, 225, 55),
    "detected": (255, 83, 92),
    "shepherd": (94, 191, 235),
    "marker": (255, 165, 0),
    "marker_border": (255, 245, 120),
}

DMLST_LEAF_COLOR = (147, 51, 234)
DMLST_INTERNAL_COLOR = (22, 163, 74)
DMLST_UNDECIDED_COLOR = (156, 163, 175)
DMLST_MARKER_ONE_HOP_SEED_COLOR = (6, 182, 212)
DMLST_FORMER_SHEPHERD_SEED_COLOR = (250, 204, 21)
DMLST_TERMINAL_SHEPHERD_SEED_COLOR = (236, 72, 153)
DMLST_CANDIDATE_OUTLINE_COLOR = (59, 130, 246)
DMLST_MEMBER_OUTLINE_COLOR = (255, 255, 255)
DMLST_COMPLETE_OUTLINE_COLOR = (16, 185, 129)
FORMER_INITIAL_SHEPHERD_BODY_COLOR = (0, 0, 128)

WINDOW_SIZE = (640, 420)
MAP_PANEL = pygame.Rect(150, 25, 340, 320)


def _dmlst_display_participant(robot, anchor):
    """DMLST 색상 및 비Root 간선의 대상만 판단하며 Robot 상태는 변경하지 않는다."""
    return (robot is not anchor and robot.robot_id != anchor.robot_id
            and getattr(robot, 'dmlst_active', False) is True
            and robot.role in ('NORMAL', 'SHEPHERD')
            and not getattr(robot, 'role_frozen', False)
            and robot.robot_id != getattr(robot, 'dmlst_root_id', None))


def get_dmlst_robot_color(robot):
    """현재 TreeState만 읽어 표시 색상을 결정한다."""
    state = getattr(robot, "tree_state", None)
    if state == TreeState.LEAF:
        return DMLST_LEAF_COLOR
    if state == TreeState.INTERNAL:
        return DMLST_INTERNAL_COLOR
    return DMLST_UNDECIDED_COLOR


def _is_current_former_initial_shepherd(robot):
    """Return only the retained, current-session Former-Guard display state.

    ``initial_shepherd_seed_valid`` is invalidated when a new Branch session
    opens.  Motion validity is deliberately not part of this presentation
    rule: the retained role history, not a currently fresh direction sample,
    is what the navy body communicates.
    """
    return (robot.role == 'NORMAL'
            and getattr(robot, 'was_initial_shepherd', False)
            and getattr(robot, 'initial_shepherd_seed_valid', False)
            and getattr(robot, 'initial_shepherd_branch_id', None) is not None
            and getattr(robot, 'initial_shepherd_session_id', None) is not None)


def _draw_dmlst_recruitment_annotations(surface, robot, center):
    """Draw diagnostic-only seed/state rings; these never affect control.

    More than one ring is intentional: seed sources may overlap, while the
    body color continues to show the current DMLST TreeState.
    """
    state = getattr(robot, 'dmlst_recruitment_state', None)
    state_text = getattr(state, 'value', state)
    rings = []
    if getattr(robot, 'dmlst_marker_one_hop_seed', False):
        rings.append(DMLST_MARKER_ONE_HOP_SEED_COLOR)
    if getattr(robot, 'dmlst_former_initial_shepherd_seed', False):
        rings.append(DMLST_FORMER_SHEPHERD_SEED_COLOR)
    if getattr(robot, 'dmlst_initial_backtracking_shepherd_seed', False):
        rings.append(DMLST_TERMINAL_SHEPHERD_SEED_COLOR)
    if state_text == 'CANDIDATE':
        rings.append(DMLST_CANDIDATE_OUTLINE_COLOR)
    elif state_text == 'MEMBER':
        rings.append(DMLST_MEMBER_OUTLINE_COLOR)
    if getattr(robot, 'dmlst_recovery_complete', False):
        rings.append(DMLST_COMPLETE_OUTLINE_COLOR)
    for index, color in enumerate(rings):
        pygame.draw.circle(surface, color, center, ROBOT_DRAW_RADIUS + 2 + index * 2, width=1)


def draw_dmlst_confirmed_tree(surface, robots, anchor):
    """현재 승인 기록에 근거한 논리 간선만 그린다. 실제 무선 연결 확인은 아니다."""
    if not DMLST_DRAW_TREE_EDGES:
        return
    by_id = {}
    duplicates = set()
    for robot in robots:
        if robot.robot_id in by_id:
            duplicates.add(robot.robot_id)
        by_id[robot.robot_id] = robot
    for child in robots:
        if not _dmlst_display_participant(child, anchor) or child.robot_id in duplicates:
            continue
        parent_id = getattr(child, 'dmlst_parent_id', None)
        confirmation = getattr(child, 'dmlst_parent_confirmation', None)
        if (parent_id is None or parent_id == child.robot_id or parent_id == anchor.robot_id
                or parent_id in duplicates or getattr(child, 'dmlst_parent_valid', False) is not True
                or confirmation is None):
            continue
        parent = by_id.get(parent_id)
        session = (child.dmlst_session_id, child.dmlst_branch_id, child.dmlst_root_id)
        if (None in session or parent is None or parent is anchor
                or getattr(parent, 'dmlst_active', False) is not True
                or (parent.dmlst_session_id, parent.dmlst_branch_id, parent.dmlst_root_id) != session
                or (confirmation.session_id, confirmation.branch_id, confirmation.root_id,
                    confirmation.child_id, confirmation.parent_id) != (*session, child.robot_id, parent_id)):
            continue
        if parent_id == child.dmlst_root_id:
            if parent.role != 'MARKER':
                continue
        elif not _dmlst_display_participant(parent, anchor):
            continue
        pygame.draw.line(surface, DMLST_ROBOT_COLOR, child.position, parent.position, width=1)


# Map Drawing
# 시뮬레이션의 맵 영역, 외벽, 중앙 장애물과 Base 위치를 화면에 그린다.
# 로봇의 탐색/제어 알고리즘에는 관여하지 않는 시각화 함수이다.
def draw_map(
    surface: pygame.Surface,
    font: pygame.font.Font,
) -> None:

    # 전체 맵이 표시되는 패널 배경 그리기
    pygame.draw.rect(
        surface,
        COLORS["panel"],
        MAP_PANEL,
        border_radius=8,
    )

    # 로봇이 이동할 수 있는 맵 내부 영역 그리기
    pygame.draw.polygon(
        surface,
        COLORS["floor"],
        OUTER_BOUNDARY,
    )

    # 맵의 외곽 벽 그리기
    pygame.draw.polygon(
        surface,
        COLORS["wall"],
        OUTER_BOUNDARY,
        width=WALL_DRAW_WIDTH,
    )

    # 중앙 장애물의 내부 영역 그리기
    pygame.draw.rect(
        surface,
        COLORS["background"],
        OBSTACLE_RECT,
    )

    # 중앙 장애물의 벽 경계 그리기
    pygame.draw.rect(
        surface,
        COLORS["wall"],
        OBSTACLE_RECT,
        width=WALL_DRAW_WIDTH,
    )

    # Base 위치를 표시할 텍스트 생성
    label = font.render(
        "Base",
        True,
        COLORS["text"],
    )

    # Base 좌표를 기준으로 텍스트 위치 설정
    label_rect = label.get_rect(
        midtop=(
            round(BASE_POSITION.x),
            round(BASE_POSITION.y) + 6,
        )
    )

    # 화면에 Base 텍스트 표시
    surface.blit(
        label,
        label_rect,
    )



# Robot / LiDAR Visualization
# LiDAR가 opening으로 판단한 ray와 각 역할별 로봇,
# Anchor의 위치·Junction 검출 상태·이동 방향을 화면에 표시한다.
# 탐색/제어에는 관여하지 않는 시각화 함수이다.
def draw_robots(
    surface: pygame.Surface,
    robots: list[environment.Robot],
    color_reference_density: float,
    anchor: environment.Robot,
    lidar: AnchorLidar,
    junction_detected: bool,
    anchor_yaw_degrees: float,
) -> None:

    # 일반 NORMAL 로봇의 기본 색상과 표시 크기
    robot_color = (220, 225, 230)
    display_radius = ROBOT_DRAW_RADIUS

    # LiDAR가 opening support로 판단한 ray만 4개 간격으로 화면에 표시
    open_ray_stride = 4
    for ray_index, (angle, measured_range, is_open) in enumerate(
        zip(lidar.angles, lidar.ranges, lidar.open_support)
    ):
        # Opening ray가 아니거나 표시 간격에 해당하지 않으면 생략
        if not is_open or ray_index % open_ray_stride != 0:
            continue

        # Anchor-local LiDAR 각도를 화면상의 world 방향으로 변환
        radians = math.radians(anchor_yaw_degrees + angle)

        # 해당 방향으로 LiDAR 최대거리까지 ray 끝점 계산
        endpoint = anchor.position + pygame.Vector2(
            math.cos(radians),
            math.sin(radians),
        ) * LIDAR_MAX_RANGE

        # Opening을 나타내는 LiDAR ray 그리기
        pygame.draw.line(
            surface,
            COLORS["open_beam"],
            anchor.position,
            endpoint,
            width=1,
        )

    # 승인된 현재 Parent만 표시하며 실제 통신 거리·가시성의 증명은 아니다.
    draw_dmlst_confirmed_tree(surface, robots, anchor)

    # Anchor를 제외한 모든 로봇을 역할에 따라 표시
    for robot in robots:
        if robot is anchor:
            continue

        # 로봇의 화면 표시 중심 좌표
        center = (
            round(robot.position.x),
            round(robot.position.y),
        )

        # MARKER: 주황색 본체와 외곽 테두리로 표시
        if robot.role == "MARKER":
            pygame.draw.circle(
                surface,
                COLORS["marker_border"],
                center,
                5,
                width=2,
            )
            pygame.draw.circle(
                surface,
                COLORS["marker"],
                center,
                3,
            )
            _draw_dmlst_recruitment_annotations(surface, robot, center)
            continue

        # NORMAL: 회색 본체와 진한 외곽선으로 표시
        if robot.role == "NORMAL":
            pygame.draw.circle(
                surface,
                (25, 45, 90),
                center,
                3,
            )
            pygame.draw.circle(
                surface,
                (get_dmlst_robot_color(robot) if _dmlst_display_participant(robot, anchor)
                 else (FORMER_INITIAL_SHEPHERD_BODY_COLOR
                       if _is_current_former_initial_shepherd(robot) else robot_color)),
                center,
                ROBOT_DRAW_RADIUS,
            )
            _draw_dmlst_recruitment_annotations(surface, robot, center)
            continue

        # SHEPHERD: NORMAL과 동일한 바깥 크기로 표시
        if robot.role == "SHEPHERD":

            # NORMAL과 동일한 3픽셀 외곽
            pygame.draw.circle(
                surface,
                (25, 45, 90),
                center,
                3,
            )

            # Shepherd 색상으로 내부 표시
            pygame.draw.circle(
                surface,
                get_dmlst_robot_color(robot) if _dmlst_display_participant(robot, anchor) else COLORS["shepherd"],
                center,
                ROBOT_DRAW_RADIUS,
            )

            _draw_dmlst_recruitment_annotations(surface, robot, center)

            continue


        # 그 외 역할의 로봇은 기본 색상으로 표시
        pygame.draw.circle(
            surface,
            robot_color,
            center,
            display_radius,
        )
        _draw_dmlst_recruitment_annotations(surface, robot, center)

    # Anchor를 leader 전용 색상으로 표시
    pygame.draw.circle(
        surface,
        COLORS["leader"],
        (round(anchor.position.x), round(anchor.position.y)),
        3.0,
    )

    # Junction이 검출된 경우 Anchor 주변에 검출 표시 추가
    if junction_detected:
        pygame.draw.circle(
            surface,
            COLORS["detected"],
            (round(anchor.position.x), round(anchor.position.y)),
            6.0,
            width=2,
        )

    # Anchor가 이동 중이면 현재 velocity 방향을 선으로 표시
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



# Control / Anchor State Visualization
# 조작키·실행/통신 상태와 현재 Anchor 상태 머신 단계, 탐색 중인 Branch를 화면에 표시하는 시각화 함수이다.
def draw_controls(
    surface: pygame.Surface,
    font: pygame.font.Font,
    paused: bool,
    show_comm_links: bool,
    anchor_motion_mode: str,
    active_branch_id: str | None,
) -> None:

    # 현재 실행 상태와 Communication 표시 상태
    run_state = "PAUSED" if paused else "RUNNING"
    comm_state = "ON" if show_comm_links else "OFF"

    # 화면 하단에 조작키와 현재 상태 표시
    text = (
        f"SPACE: Pause  |  R: Reset  |  "
        f"C: Communication [{comm_state}]  |  {run_state}"
    )
    rendered = font.render(text, True, COLORS["text"])
    surface.blit(rendered, (18, WINDOW_SIZE[1] - 28))

    # 긴 Anchor 상태 이름을 underscore 기준으로 나누어 여러 줄로 구성
    stage_lines: list[str] = []
    current_line = ""

    for word in anchor_motion_mode.split("_"):
        candidate = word if not current_line else f"{current_line} {word}"

        # 한 줄이 너무 길면 현재 줄을 저장하고 다음 줄 시작
        if current_line and len(candidate) > 16:
            stage_lines.append(current_line)
            current_line = word
        else:
            current_line = candidate

    # 마지막 상태 문자열 추가
    if current_line:
        stage_lines.append(current_line)

    # Anchor 상태를 표시할 왼쪽 패널 영역 생성
    status_rect = pygame.Rect(12, 42, MAP_PANEL.left - 24, 132)

    # 상태 패널의 배경과 테두리 표시
    pygame.draw.rect(surface, COLORS["panel"], status_rect, border_radius=6)
    pygame.draw.rect(surface, COLORS["wall"], status_rect, width=1, border_radius=6)

    # 현재 Anchor stage와 ACTIVE Branch 정보 구성
    status_font = pygame.font.Font(None, 16)
    status_rows = [
        "ANCHOR STAGE",
        *stage_lines,
        f"BRANCH: {active_branch_id or '-'}",
    ]

    # 상태 정보를 패널에 한 줄씩 표시
    for row_index, row in enumerate(status_rows):
        row_color = COLORS["open_beam"] if row_index == 0 else COLORS["stage_text"]
        row_surface = status_font.render(row, True, row_color)
        surface.blit(
            row_surface,
            (status_rect.left + 8, status_rect.top + 8 + row_index * 17),
        )
