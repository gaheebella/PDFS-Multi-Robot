from __future__ import annotations

import math

import pygame

import pygame_simulator.modules.single_junction_sph_dfs_environment as environment

from pygame_simulator.modules.config import (
    ENABLE_CENTRALIZED_BFS_RECOVERY,
    DMLST_DRAW_TREE_EDGES,
    DMLST_ROBOT_COLOR,
    LIDAR_MAX_RANGE,
    ROBOT_DRAW_RADIUS,
    WALL_DRAW_WIDTH,
)

from pygame_simulator.modules.map_geometry import (
    BASE_POSITION,
    WINDOW_SIZE,
    current_floor_boundary,
    current_obstacle_rect,
    current_outer_wall_segments,
)

from pygame_simulator.modules.perception import AnchorLidar
from pygame_simulator.modules.centralized_bfs_recovery import BFSNodeState
from pygame_simulator.modules.robot_fsm import RecoveryNavigationPhase, TreeState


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

BFS_RECOVERY_TARGET_COLOR = (147, 51, 234)
STATIC_BOUNDARY_COLOR = (22, 163, 74)
DMLST_LEAF_COLOR = (147, 51, 234)
DMLST_INTERNAL_COLOR = (22, 163, 74)
DMLST_UNDECIDED_COLOR = (156, 163, 175)
RECOVERY_FILTER_COLOR = (37, 99, 235)
RMM_RECEIVER_COLOR = (13, 148, 136)
FILTER_AND_RECEIVER_COLOR = (239, 68, 68)
ROBOT_OUTLINE_COLOR = (0, 0, 0)
ROBOT_OUTLINE_WIDTH = 1
ROBOT_OUTLINE_OFFSET = 1
MARKER_BODY_RADIUS = 3
MARKER_VISITED_RADIUS = MARKER_BODY_RADIUS + 4
MARKER_VISITED_COLOR = (255, 0, 60)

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


def _current_recovery_state(robot):
    """Return current-session Filter/RMM/target facts for rendering only."""
    filter_session = getattr(robot, 'recovery_filter_session_id', None)
    marked_session = getattr(robot, 'recovery_marking_session_id', None)
    target_session = getattr(robot, 'recovery_target_session_id', None)
    filter_active = bool(getattr(robot, 'recovery_filter_active', False) and filter_session is not None)
    rmm_received = bool(getattr(robot, 'recovery_marked', False) and marked_session is not None)
    fr = filter_active and rmm_received and filter_session == marked_session
    target = bool(getattr(robot, 'recovery_target_member', False)
                  and target_session is not None
                  and (target_session == marked_session or target_session == filter_session))
    return filter_active, rmm_received, fr, target, target_session


def get_robot_body_color(robot, anchor):
    """Choose exactly one body color using the specified Recovery precedence."""
    if robot is anchor:
        return COLORS['leader']
    if getattr(robot, 'global_recovery_session_id', None) is not None:
        return BFS_RECOVERY_TARGET_COLOR
    if robot.role == 'MARKER':
        return COLORS['marker']
    if (robot.role == 'NORMAL' and getattr(anchor, 'global_recovery_session_id', None) is not None
            and not getattr(robot, 'recovery_boundary_static_hold', False)):
        return (220, 225, 230)
    filter_active, rmm_received, fr, target, target_session = _current_recovery_state(robot)
    if ENABLE_CENTRALIZED_BFS_RECOVERY:
        phase = getattr(robot, 'recovery_navigation_phase', None)
        if phase is RecoveryNavigationPhase.RETURNED_TO_NORMAL and robot.role == 'NORMAL':
            return (220, 225, 230)
        current_target = getattr(robot, 'recovery_target_member', False) and target_session is not None
        if (current_target and getattr(robot, 'recovery_boundary_static_hold', False)
                and getattr(robot, 'recovery_boundary_session_id', None) == target_session):
            return STATIC_BOUNDARY_COLOR
        if current_target:
            return BFS_RECOVERY_TARGET_COLOR
    tree_session_matches_target = (
        target and getattr(robot, 'dmlst_active', False)
        and getattr(robot, 'dmlst_session_id', None) == target_session
    )
    if tree_session_matches_target and getattr(robot, 'tree_state', None) in (
            TreeState.LEAF, TreeState.INTERNAL, TreeState.UNDECIDED):
        return get_dmlst_robot_color(robot)
    if target:
        return DMLST_LEAF_COLOR
    if fr:
        return FILTER_AND_RECEIVER_COLOR
    if filter_active:
        return RECOVERY_FILTER_COLOR
    if rmm_received:
        return RMM_RECEIVER_COLOR
    return COLORS['shepherd'] if robot.role == 'SHEPHERD' else (220, 225, 230)


def _draw_tree_link(surface, child, parent, color, multi_link_visible):
    if multi_link_visible is not None:
        if (child.position.distance_to(parent.position) > environment.COMM_RANGE
                or not multi_link_visible(child, parent)):
            return
        color = (0, 0, 0)
    pygame.draw.line(surface, color, child.position, parent.position, width=1)


def draw_dmlst_confirmed_tree(surface, robots, anchor, *, multi_link_visible=None):
    """승인된 간선 중 Multi-Junction에서는 현재 통신 가능한 간선만 그린다."""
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
        _draw_tree_link(surface, child, parent, DMLST_ROBOT_COLOR, multi_link_visible)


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
    base_end_wall_removed = environment.base_end_wall_removed
    multi_junction = environment.multi_junction_map_enabled
    floor_boundary = current_floor_boundary(
        base_end_wall_removed=base_end_wall_removed, multi_junction=multi_junction)
    pygame.draw.polygon(
        surface,
        COLORS["floor"],
        floor_boundary,
    )

    # 맵의 외곽 벽 그리기
    if base_end_wall_removed:
        for start, end in current_outer_wall_segments(base_end_wall_removed=True, multi_junction=multi_junction):
            pygame.draw.line(surface, COLORS["wall"], start, end, width=WALL_DRAW_WIDTH)
    else:
        pygame.draw.polygon(surface, COLORS["wall"], floor_boundary, width=WALL_DRAW_WIDTH)

    # 중앙 장애물의 내부 영역 그리기
    obstacle = current_obstacle_rect(multi_junction=multi_junction)
    pygame.draw.rect(
        surface,
        COLORS["background"],
        obstacle,
    )

    # 중앙 장애물의 벽 경계 그리기
    pygame.draw.rect(
        surface,
        COLORS["wall"],
        obstacle,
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
    *,
    show_dmlst_links=True,
    multi_link_visible=None,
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

    if show_dmlst_links:
        draw_dmlst_confirmed_tree(surface, robots, anchor, multi_link_visible=multi_link_visible)

    # Anchor를 제외한 모든 로봇을 역할에 따라 표시
    for robot in robots:
        if robot is anchor:
            continue

        # 로봇의 화면 표시 중심 좌표
        center = (
            round(robot.position.x),
            round(robot.position.y),
        )

        # Marker의 기존 주황색 3px 본체를 유지하고 outline만 바깥에 둔다.
        if robot.role == "MARKER":
            pygame.draw.circle(
                surface,
                COLORS["marker"],
                center,
                MARKER_BODY_RADIUS,
            )
            pygame.draw.circle(surface, ROBOT_OUTLINE_COLOR, center,
                               MARKER_BODY_RADIUS + ROBOT_OUTLINE_OFFSET,
                               width=ROBOT_OUTLINE_WIDTH)
            continue

        # Recovery/DMLST/role priority is represented by one body color only.
        body_color = get_robot_body_color(robot, anchor)

        # NORMAL: 회색 또는 current Recovery/DMLST body color.
        if robot.role == "NORMAL":
            pygame.draw.circle(
                surface,
                body_color,
                center,
                ROBOT_DRAW_RADIUS,
            )
            pygame.draw.circle(surface, ROBOT_OUTLINE_COLOR, center,
                               ROBOT_DRAW_RADIUS + ROBOT_OUTLINE_OFFSET,
                               width=ROBOT_OUTLINE_WIDTH)
            continue

        # SHEPHERD: NORMAL과 동일한 바깥 크기로 표시
        if robot.role == "SHEPHERD":

            pygame.draw.circle(
                surface,
                body_color,
                center,
                ROBOT_DRAW_RADIUS,
            )
            pygame.draw.circle(surface, ROBOT_OUTLINE_COLOR, center,
                               ROBOT_DRAW_RADIUS + ROBOT_OUTLINE_OFFSET,
                               width=ROBOT_OUTLINE_WIDTH)
            continue


        # 그 외 역할의 로봇은 기본 색상으로 표시
        pygame.draw.circle(
            surface,
            body_color,
            center,
            display_radius,
        )
        pygame.draw.circle(surface, ROBOT_OUTLINE_COLOR, center,
                           display_radius + ROBOT_OUTLINE_OFFSET,
                           width=ROBOT_OUTLINE_WIDTH)

    # Anchor를 leader 전용 색상으로 표시
    pygame.draw.circle(
        surface,
        COLORS["leader"],
        (round(anchor.position.x), round(anchor.position.y)),
        3.0,
    )
    pygame.draw.circle(
        surface,
        ROBOT_OUTLINE_COLOR,
        (round(anchor.position.x), round(anchor.position.y)),
        4.0,
        width=ROBOT_OUTLINE_WIDTH,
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



def draw_visited_marker_rings(
    surface: pygame.Surface,
    robots_by_id: dict[int, environment.Robot],
    branch_states: dict,
) -> None:
    """Draw visit rings after the robots so the outlines stay visible."""
    for branch in branch_states.values():
        if branch.get("marker_state") != "VISITED":
            continue
        marker = robots_by_id.get(branch.get("marker_id"))
        if marker is None or marker.role != "MARKER":
            continue
        pygame.draw.circle(
            surface, MARKER_VISITED_COLOR,
            (round(marker.position.x), round(marker.position.y)),
            MARKER_VISITED_RADIUS, width=2,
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
    branch_states: dict,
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

    # Reuse the left panel's small font and align all Branch rows beneath the Anchor state.
    status_font = pygame.font.Font(None, 16)
    status_rows = [
        "ANCHOR STAGE",
        *stage_lines,
        f"BRANCH: {active_branch_id or '-'}",
    ]
    marker_rows = [
        f"{branch_id}: {branch['marker_state']}"
        for branch_id, branch in sorted(branch_states.items())
        if branch.get("marker_id") is not None and branch.get("marker_state") is not None
    ]
    if marker_rows:
        status_rows.extend(("", "Marker Status", *marker_rows))

    row_height = 17
    status_rect = pygame.Rect(12, 42, MAP_PANEL.left - 24,
                              max(132, len(status_rows) * row_height + 16))
    pygame.draw.rect(surface, COLORS["panel"], status_rect, border_radius=6)
    pygame.draw.rect(surface, COLORS["wall"], status_rect, width=1, border_radius=6)

    # 상태 정보를 패널에 한 줄씩 표시
    for row_index, row in enumerate(status_rows):
        row_color = COLORS["open_beam"] if row_index == 0 else COLORS["stage_text"]
        row_surface = status_font.render(row, True, row_color)
        surface.blit(
            row_surface,
            (status_rect.left + 8, status_rect.top + 8 + row_index * row_height),
        )


def draw_global_recovery_panel(surface, session, progress, base_end_wall_removed, active_branch_sessions):
    """Display the final-return census and the current Anchor-rooted graph."""
    tree = session.runtime.tree.snapshot if session.runtime is not None else None
    arrived = session.target_return.arrived_ids if session.target_return is not None else set()
    anchor_arrived = bool(session.anchor_return and session.anchor_return.complete)
    total_deployment = len(session.deployment_ids)
    returned = len(arrived) + int(anchor_arrived)
    states = tuple(tree.node_state_by_id.values()) if tree else ()
    rows = (
        'Global Recovery',
        f'DFS {progress.explored}/{progress.total}',
        f'Boundaries {progress.initial_boundaries}/{progress.total}',
        f'Base end wall {"removed" if base_end_wall_removed else "intact"}',
        f'Branch sessions {active_branch_sessions}',
        f'Total deployment {total_deployment}',
        f'Inherited Branch targets {len(session.inherited_ids)}',
        f'GRM recruited {len(session.grm_recruited_ids)}',
        f'Total Global targets {len(session.target_ids)}',
        f'Not yet recruited {len(session.not_recruited_ids)}',
        f'Connected {len(tree.connected_ids) - 1 if tree else 0}',
        f'Disconnected {len(tree.disconnected_ids) if tree else 0}',
        f'Internal {states.count(BFSNodeState.INTERNAL)}',
        f'Leaf {states.count(BFSNodeState.LEAF)}',
        f'Base arrived {len(arrived)}',
        f'Remaining robots {total_deployment - returned}',
        f'Former Markers {len(session.marker_ids & arrived)}/{len(session.marker_ids)}',
        f'Anchor {"returned" if anchor_arrived else "en route"}',
        f'Unconfirmed IDs {len(session.unknown_ids)}',
        f'Progress {returned}/{total_deployment} ({returned / total_deployment if total_deployment else 0:.0%})',
    )
    panel = pygame.Rect(MAP_PANEL.right + 8, 42, WINDOW_SIZE[0] - MAP_PANEL.right - 16, 16 * len(rows) + 16)
    pygame.draw.rect(surface, COLORS['panel'], panel, border_radius=6)
    font = pygame.font.Font(None, 16)
    for index, text in enumerate(rows):
        color = COLORS['open_beam'] if index == 0 else COLORS['stage_text']
        surface.blit(font.render(text, True, color), (panel.x + 8, panel.y + 8 + 16 * index))


def draw_global_recovery_links(surface, snapshot, robots_by_id, *, multi_link_visible=None):
    if snapshot is None:
        return
    for child, parent in snapshot.parent_by_id.items():
        if parent is not None:
            _draw_tree_link(surface, robots_by_id[child], robots_by_id[parent],
                            BFS_RECOVERY_TARGET_COLOR, multi_link_visible)
