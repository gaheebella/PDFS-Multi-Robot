from __future__ import annotations

import math

import pygame_simulator.modules.single_junction_sph_dfs_environment as environment

from pygame_simulator.modules.config import (
    MARKER_DETECTION_RANGE,
    MARKER_HALF_ANGLE_DEG,
    MARKER_LINE_OF_SIGHT_MARGIN,
)

from pygame_simulator.modules.map_geometry import (
    KNOWN_CORRIDOR_WIDTH,
)

from pygame_simulator.modules.geometry import (
    normalize_angle,
)

from pygame_simulator.modules.perception import (
    AnchorLidar,
    LocalObservation,
    lidar_range_at_local_angle,
)

from pygame_simulator.modules.initial_shepherd import (
    freeze_role_robot,
)

from pygame_simulator.modules.backtracking_shepherd import (
    release_shepherd_group,
)


# Branch를 탐색하다가 앞에 실제로 접근 가능한 Marker가 보이는지 확인하는 함수 (옆 Branch의 Marker나 벽 너머 Marker를 잘못 인식하지 않도록 걸러냄)
# Anchor 전방에서 실제로 보이는 Marker를 탐색하고, 조건을 만족하는 Marker 중 가장 가까운 Marker ID를 반환한다.
# 현재 Branch 진입 시 통과하는 자기 Branch Marker는 제외하고, 현재 corridor 안·전방 시야각·탐지 거리·LiDAR line-of-sight를 모두 만족하는 Marker만 인정한다.
def detect_visible_marker_ahead(
    observation: LocalObservation,
    robots_by_id: dict[int, environment.Robot],
    lidar: AnchorLidar,
    ignore_marker_id: int | None,
) -> int | None:

    # 조건을 만족하는 Marker 중 가장 가까운 Marker를 찾기 위한 초기값
    nearest_marker_id: int | None = None
    nearest_distance = float("inf")

    # Marker 탐지 거리를 설정하되 LiDAR 최대 측정 거리를 넘지 않도록 제한
    detection_range = min(MARKER_DETECTION_RANGE, observation.lidar_scan.max_range)

    # Anchor-local 관측에 포함된 모든 로봇을 검사
    for robot_id, local_position in zip(observation.robot_ids, observation.relative_positions):

        # 현재 Branch 진입 시 통과하는 자기 Branch Marker는 탐지 대상에서 제외
        if robot_id == ignore_marker_id:
            continue

        robot = robots_by_id[robot_id]

        # MARKER 역할인 로봇만 탐지
        if robot.role != "MARKER":
            continue

        # Anchor 뒤쪽(x<=0)에 있는 Marker는 제외
        if local_position.x <= 0.0:
            continue

        # 현재 진행 중인 corridor 중앙 영역 밖의 Marker는 다른 Branch/Junction Marker로 보고 제외
        if abs(local_position.y) > 0.45 * KNOWN_CORRIDOR_WIDTH:
            continue

        # Anchor와 Marker 사이의 상대 거리 계산 후 탐지 범위를 벗어나면 제외
        distance = local_position.length()
        if distance > detection_range:
            continue

        # Marker가 Anchor 정면에서 어느 각도에 있는지 계산
        angle = math.degrees(math.atan2(local_position.y, local_position.x))

        # Marker가 Anchor의 Marker 탐지 시야각 밖에 있으면 제외
        if abs(angle) > MARKER_HALF_ANGLE_DEG:
            continue

        # Marker 방향의 LiDAR 벽 거리를 확인하여 Marker와 Anchor 사이에 벽이 있는지 검사
        wall_range = lidar_range_at_local_angle(lidar.last_scan, angle)

        # Marker보다 가까운 위치에 벽이 있으면 가려진 Marker이므로 제외
        if distance > wall_range + MARKER_LINE_OF_SIGHT_MARGIN:
            continue

        # 모든 조건을 만족한 Marker 중 Anchor와 가장 가까운 Marker를 저장
        if distance < nearest_distance:
            nearest_distance = distance
            nearest_marker_id = robot_id

    # 실제로 보이는 가장 가까운 Marker ID 반환, 없으면 None
    return nearest_marker_id


# Marker ID를 이용해 해당 Marker가 어느 Branch에 속해 있는지 찾는 함수
def find_branch_id_by_marker(
    marker_id: int,
    branch_states: dict,
) -> str | None:

    # 현재 Junction에 등록된 모든 Branch 상태를 순회
    for branch_id, state in branch_states.items():

        # 해당 Branch가 가지고 있는 marker_id가 찾는 Marker ID와 같으면
        if state.get("marker_id") == marker_id:

            # 그 Marker가 속한 Branch ID 반환
            return branch_id

    # 일치하는 Marker가 없으면 None 반환
    return None


# Branch 탐색이 완료되었을 때 해당 Branch의 상태를 VISITED로 변경하고,
# 그 Branch에 Marker가 존재하면 Marker 상태도 함께 VISITED로 변경한다. (이미 탐색한 곳을 다시 선택하지 않도록 기록)
def mark_branch_visited(
    branch_id: str,
    branch_states: dict,
    reason: str,
) -> None:

    # 탐색이 완료된 Branch의 상태 정보 가져오기
    state = branch_states[branch_id]

    # 해당 Branch 자체를 탐색 완료(VISITED) 상태로 변경
    state["visit_state"] = "VISITED"

    # Branch에 Marker가 존재하면 Marker 역시 탐색 완료 상태로 변경
    if state.get("marker_id") is not None:
        state["marker_state"] = "VISITED"

    # 어떤 Branch가 어떤 이유로 VISITED 처리되었는지 로그 출력
    print("[BranchVisited] " f"branch={branch_id} " f"reason={reason}")


# 현재 Junction에 정의된 DFS 탐색 순서(branch_order)를 따라
# 아직 탐색하지 않은 UNVISITED Branch 중 가장 먼저 나오는 Branch를 선택한다.
# Branch의 실제 LEFT/RIGHT/UP 방향은 사용하지 않고 DFS에 저장된 순서만 사용한다.
def find_next_unvisited_branch(
    branch_order: list[str],
    branch_states: dict,
) -> str | None:

    # DFS에 저장된 Branch 탐색 순서를 앞에서부터 확인
    for branch_id in branch_order:

        # 아직 방문하지 않은 Branch를 발견하면 다음 탐색 Branch로 반환
        if branch_states[branch_id]["visit_state"] == "UNVISITED":
            return branch_id

    # 모든 Branch가 이미 탐색되었다면 더 이상 선택할 Branch가 없음
    return None


# 최종 Base 복귀를 위해 어느 Branch의 Shepherd들을 FINAL_PUSH에 사용할지 선택한다.
# 모든 Branch 탐색이 끝난 뒤 Anchor heading은 처음 Root Junction에서
# Branch geometry를 등록할 때 저장한 junction_reference_yaw_deg로 복원된다.
# 따라서 그 기준에서 center_angle이 0°에 가장 가까운 Branch를 선택하고,
# 이후 해당 Branch의 Initial Shepherd들을 FINAL_PUSH Shepherd로 사용한다.
def find_final_push_branch(branches: list[dict]) -> dict:

    # Junction 기준 정면 0°와 중심각 차이가 가장 작은 Branch 선택
    return min(
        branches,
        key=lambda branch: abs(normalize_angle(branch["center_angle"])),
    )



# Initial Branch Marker Creation
# 모든 Initial Shepherd boundary가 완성된 뒤, 각 Branch마다 가장 안쪽에 있으면서 중심선에 가까운 Shepherd 1대를 Marker로 남긴다.
def create_initial_branch_markers(
    observation: LocalObservation,
    branches: list[dict],
    branch_states: dict,
    robots_by_id: dict[int, environment.Robot],
) -> None:

    # Anchor-relative local 위치를 robot ID별로 저장
    local_position_by_id = {
        robot_id: local_position
        for robot_id, local_position
        in zip(observation.robot_ids, observation.relative_positions)
    }

    # 각 runtime Branch마다 Marker 1대 생성
    for branch in branches:
        branch_id = branch["id"]
        state = branch_states[branch_id]

        # 이미 Marker가 생성된 Branch는 제외
        if state["marker_id"] is not None:
            continue

        # 해당 Branch의 Initial Shepherd 집합 가져오기
        shepherd_ids = set(state["initial_shepherd_ids"])
        if not shepherd_ids:
            raise RuntimeError(f"No Initial Shepherds for {branch_id}")

        # 현재 Anchor observation에서 실제 관측되는 Shepherd만 사용
        shepherd_ids = {
            robot_id for robot_id in shepherd_ids
            if robot_id in local_position_by_id
        }
        if not shepherd_ids:
            raise RuntimeError(f"No observable Initial Shepherds for {branch_id}")

        # Branch-local 진행방향(axis), 폭방향(tangent), 입구 중심 가져오기
        axis = branch["branch_axis"].normalize()
        tangent = branch["entrance_tangent"].normalize()
        entrance_midpoint = branch["entrance_midpoint"]

        # Branch 입구에서 안쪽으로 얼마나 깊이 들어가 있는지 계산
        def branch_depth(robot_id: int) -> float:
            offset = local_position_by_id[robot_id] - entrance_midpoint
            return offset.dot(axis)

        # Branch 중심선에서 좌우로 얼마나 떨어져 있는지 계산
        def lateral_offset(robot_id: int) -> float:
            offset = local_position_by_id[robot_id] - entrance_midpoint
            return abs(offset.dot(tangent))

        # Initial Shepherd 중 가장 깊은 위치 확인
        max_depth = max(branch_depth(robot_id) for robot_id in shepherd_ids)

        # 최심부 로봇 주변 GRID_SPACING 이내의 Shepherd들을 Marker 후보로 선정
        depth_margin = environment.GRID_SPACING
        deepest_candidates = {
            robot_id for robot_id in shepherd_ids
            if branch_depth(robot_id) >= max_depth - depth_margin
        }

        if not deepest_candidates:
            raise RuntimeError(f"No deepest Marker candidates for {branch_id}")

        # 최심부 후보 중 Branch 중심선에 가장 가까운 Shepherd 1대를 Marker로 선택
        marker_id = min(deepest_candidates, key=lateral_offset)
        marker = robots_by_id[marker_id]

        # Debug용 Marker의 depth와 중심선 거리 저장
        marker_depth = branch_depth(marker_id)
        marker_lateral = lateral_offset(marker_id)

        # 선택된 Shepherd를 MARKER로 전환하고 현재 위치에 고정
        freeze_role_robot(marker, "MARKER", branch_id)

        # Marker가 된 로봇은 Initial Shepherd 집합에서 제거
        state["initial_shepherd_ids"].discard(marker_id)

        # 해당 Branch의 Marker로 등록하고 초기 상태를 UNVISITED로 설정
        state["marker_id"] = marker_id
        state["marker_state"] = "UNVISITED"

        # 생성된 Marker 정보 출력
        print(
            "[InitialMarkerCreated] "
            f"branch={branch_id} "
            f"marker_id={marker_id} "
            f"max_depth={max_depth:.3f} "
            f"marker_depth={marker_depth:.3f} "
            f"lateral_offset={marker_lateral:.3f} "
            f"deepest_candidates={len(deepest_candidates)} "
            f"state=UNVISITED"
        )



# Runtime Branch Selection
# DFS가 선택한 UNVISITED Branch를 ACTIVE로 전환하고, 해당 Branch 탐색 시작 명령을 출력한다.
def select_runtime_branch(
    branch_id: str,
    branch_states: dict,
) -> None:

    # 선택하려는 Branch의 현재 상태 가져오기
    state = branch_states[branch_id]

    # UNVISITED Branch가 아니면 다시 선택하지 않음
    if state["visit_state"] != "UNVISITED":
        return

    # 선택된 Branch를 현재 탐색 중인 ACTIVE 상태로 전환
    state["visit_state"] = "ACTIVE"

    # Branch 선택 상태 출력
    print(
        "[BranchSelected] "
        f"branch={branch_id} "
        "state=ACTIVE"
    )

    # Anchor가 해당 Branch 탐색 시작 명령을 전달했음을 출력
    print(
        "[AnchorBroadcast] "
        f"EXPLORE {branch_id}"
    )



# Selected Branch Opening
# 선택된 Branch를 막고 있던 Initial Shepherd들을 NORMAL로 해제하여 입구를 열고, Marker는 그대로 남겨 Branch의 물리적 표시를 유지한다.
def open_selected_branch(
    branch_id: str,
    branch_states: dict,
    robots_by_id: dict[int, environment.Robot],
) -> None:

    # 선택된 Branch의 현재 상태 가져오기
    state = branch_states[branch_id]

    # 해당 Branch 입구를 막고 있는 Initial Shepherd ID 집합
    shepherd_ids = set(state["initial_shepherd_ids"])

    # Branch에 남겨둘 Marker ID
    marker_id = state["marker_id"]

    # Branch 개방 시작 상태 출력
    print(
        "[BranchOpenStart] "
        f"branch={branch_id} "
        f"shepherd_count={len(shepherd_ids)} "
        f"marker_id={marker_id}"
    )

    # Initial Shepherd들에게 역할 해제 명령을 전달했음을 출력
    print(
        "[AnchorBroadcast] "
        f"branch={branch_id} "
        "command=RELEASE_INITIAL_SHEPHERD "
        f"ids={sorted(shepherd_ids)}"
    )

    # Initial Shepherd들을 NORMAL로 되돌려 Branch 입구를 개방
    # Marker는 이미 shepherd_ids에서 제외되어 있으므로 그대로 유지됨
    release_shepherd_group(shepherd_ids, robots_by_id)

    # 해당 Branch가 물리적으로 개방되었음을 상태에 기록
    state["opened"] = True

    # Marker를 유지한 채 Branch 개방 완료
    print(
        "[BranchOpened] "
        f"branch={branch_id} "
        f"marker_retained={marker_id}"
    )