from __future__ import annotations

import math

import pygame

import pygame_simulator.modules.single_junction_sph_dfs_environment as environment

from pygame_simulator.modules.config import (
    BACKTRACK_SHEPHERD_SPACING_RATIO,
    BACKTRACK_PUSH_SPEED_RATIO,
    BACKTRACK_WALL_DETACH_SPEED_RATIO,
    BACKTRACK_CONTACT_ACCEL_RATIO,
    BACKTRACK_FLOW_EVAL_HOPS,
    BACKTRACK_REVERSE_MIN_ROBOTS,
    BACKTRACK_REVERSE_RATIO_THRESHOLD,
    BACKTRACK_REVERSE_SPEED_THRESHOLD,
    ENTRANCE_CAPTURE_MARGIN,
    WALL_CONTACT_RADIUS,
)

from pygame_simulator.modules.map_geometry import (
    KNOWN_BASE_CORRIDOR_LENGTH,
    KNOWN_CORRIDOR_WIDTH,
    ROOT_CENTER_TO_BASE_DISTANCE,
)

from pygame_simulator.modules.geometry import (
    anchor_local_to_world,
    physical_is_walkable,
)

from pygame_simulator.modules.perception import (
    LocalObservation,
    extract_lateral_wall_ranges,
)

from pygame_simulator.modules.utils import role_debug



# Backtracking 과정에서 Anchor 바로 뒤에 있으면서 Anchor와 직접 통신 가능한 NORMAL 로봇들을 찾는 함수
# Backtracking 중 Anchor 주변에서 직접 통신 가능한 NORMAL 로봇을 탐색한다.
# Anchor 자신과 NORMAL이 아닌 로봇은 제외하고, Anchor-local 좌표 기준 진행방향 뒤쪽(x < 0)에 있으면서, Anchor와의 거리가 COMM_RANGE 이내인 로봇만 선택한다.
# 즉, multi-hop이 아니라 Anchor와 직접 1-hop communication 가능한
# 후방 NORMAL 로봇들의 ID를 반환한다.
def get_anchor_nearby_backtracking_normals(
    observation: LocalObservation,
    robots_by_id: dict[int, environment.Robot],
) -> list[int]:

    nearby_ids = []

    for robot_id, local_position in zip(
        observation.robot_ids,
        observation.relative_positions,
    ):
        # Anchor 자신 제외
        if robot_id == observation.lidar_robot_id:
            continue

        robot = robots_by_id[robot_id]

        # Backtracking 대상은 NORMAL 로봇만
        if robot.role != "NORMAL":
            continue

        # Anchor-local x축 기준 Anchor 진행방향 뒤쪽에 있는 로봇만 선택
        if local_position.x >= -environment.ROBOT_RADIUS:
            continue

        # Anchor와 직접 1-hop communication 가능한 거리인지 확인
        if local_position.length() > environment.COMM_RANGE:
            continue

        nearby_ids.append(robot_id)

    return nearby_ids



def find_dynamic_recruitment_candidates(
    observation: LocalObservation,
    robots_by_id: dict[int, environment.Robot],
    active_shepherd_ids: set[int],
) -> list[int]:

    # Anchor 주변 NORMAL 후보 탐색
    nearby_ids = get_anchor_nearby_backtracking_normals(
        observation,
        robots_by_id,
    )

    # Anchor 기준 로봇별 상대 위치
    positions = dict(zip(
        observation.robot_ids,
        observation.relative_positions,
    ))

    candidates = []

    for robot_id in nearby_ids:

        # 기존 Shepherd 제외
        if robot_id in active_shepherd_ids:
            continue

        candidate_pos = positions.get(robot_id)

        if candidate_pos is None:
            continue

        # 기존 Shepherd와 통신 거리 이내인지 확인
        for shepherd_id in active_shepherd_ids:

            shepherd_pos = positions.get(shepherd_id)

            if shepherd_pos is None:
                continue

            distance = (
                candidate_pos - shepherd_pos
            ).length()

            if distance <= environment.COMM_RANGE:
                candidates.append(robot_id)
                break

    return sorted(candidates)




# =========================================================
# Backtracking Shepherd - Seed 선택
#
# VISITED Marker 또는 Dead-end 감지 후 Backtracking Shepherd를 형성하기 위해
# Anchor 바로 뒤쪽에 있는 NORMAL 로봇 중 seed 1대를 선택한다.
#
# 1. Anchor 자신과 NORMAL이 아닌 로봇은 제외
# 2. Anchor-local 좌표에서 Anchor 진행방향 뒤쪽에 있는 로봇만 후보로 사용
# 3. Anchor와 직접 통신 가능한 COMM_RANGE 이내의 로봇만 후보로 사용
# 4. 조건을 만족하는 후보 중 Anchor와 가장 가까운 NORMAL 1대를 seed로 선택
# 5. 선택된 seed는 이후 multi-hop 모집의 기준점이며,
#    collect_backtracking_seed_one_two_hop()에서 seed-relative Hop 0으로 사용된다.
#
# 이후 robot-to-robot COMM_RANGE를 따라
# seed 기준 Hop 1 → Hop 2까지 확장하여
# Backtracking Shepherd cohort를 구성한다.
#
# 흐름:
# Backtracking 시작
# → Anchor 뒤쪽 NORMAL 탐색
# → Anchor와 직접 통신 가능한 후보 추출
# → Anchor와 가장 가까운 NORMAL 1대 선택
# → Backtracking seed
# → seed-relative Hop 0으로 설정
# → Hop 1~2 multi-hop Shepherd 모집
#
# 모든 위치 판단은 Anchor-relative local position을 사용한다.
# =========================================================
def find_backtracking_seed(
    observation: LocalObservation,
    robots_by_id: dict[int, environment.Robot],
) -> int | None:

    candidates: list[tuple[float, int]] = []

    for robot_id, local_position in zip(
        observation.robot_ids,
        observation.relative_positions,
    ):
        # Anchor 자신 제외
        if robot_id == observation.lidar_robot_id:
            continue
        robot = robots_by_id[robot_id]

        # NORMAL만 seed 후보
        if robot.role != "NORMAL":
            continue

        # Anchor 진행방향 기준 뒤쪽 로봇만 선택
        if local_position.x >= -environment.ROBOT_RADIUS:
            continue

        distance = local_position.length()

        # Anchor와 직접 통신 가능한 범위만 선택
        if distance > environment.COMM_RANGE:
            continue

        candidates.append((distance, robot_id))

    if not candidates:
        return None

    # Anchor와 직접 통신 가능한 NORMAL 중 가장 가까운 로봇을
    # Backtracking seed로 선택
    candidates.sort()
    return candidates[0][1]


# =========================================================
# Backtracking Shepherd - Hop 0~2 Multi-hop Cohort 모집
#
# find_backtracking_seed()에서 선택한 NORMAL 1대를 Hop 0 seed로 사용하고,
# Anchor 진행방향 뒤쪽의 NORMAL 로봇들을 대상으로 robot-to-robot COMM_RANGE 기반 Hop 1~2 cohort를 구성한다.
#
# Hop 0 = find_backtracking_seed()에서 선택된 seed 1대
# Hop 1 = Hop 0 seed와 COMM_RANGE 이내에서 직접 통신 가능한 NORMAL
# Hop 2 = Hop 1 로봇과 COMM_RANGE 이내에서 직접 통신 가능하며 Hop 0/1에 포함되지 않은 추가 NORMAL
#
# 최종적으로 Hop 0 ∪ Hop 1 ∪ Hop 2를 Backtracking Shepherd 후보 cohort_ids로 반환한다.
# 모든 공간 판단은 Anchor-relative local position과 robot-to-robot relative distance만 사용한다.
#
# 흐름:
# Hop 0 seed → 뒤쪽 NORMAL 후보 추출 → Hop 1 모집 → Hop 2 모집 → 전체 cohort 반환
# =========================================================
def collect_backtracking_seed_one_two_hop(
    observation: LocalObservation,
    robots_by_id: dict[int, environment.Robot],
    seed_id: int,
) -> tuple[set[int], list[set[int]]]:

    # 각 로봇의 Anchor-relative local 위치를 ID별로 저장
    local_position_by_id = {
        robot_id: local_position
        for robot_id, local_position in zip(observation.robot_ids, observation.relative_positions)
    }

    # find_backtracking_seed()에서 선택된 Hop 0 seed의 local 위치 확인
    seed_position = local_position_by_id.get(seed_id)
    if seed_position is None:
        return set(), [set(), set(), set()]

    # Hop 0 seed는 반드시 NORMAL이어야 함
    seed_robot = robots_by_id[seed_id]
    if seed_robot.role != "NORMAL":
        return set(), [set(), set(), set()]

    # Anchor 뒤쪽에 위치한 NORMAL만 multi-hop 모집 대상으로 사용 (로봇 ID, 로봇의 2차원 상대위치(Anchor 기준 상대좌표))
    eligible: dict[int, pygame.Vector2] = {}

    for robot_id, local_position in local_position_by_id.items():
        if robot_id == observation.lidar_robot_id:  # Anchor 자신 제외
            continue

        robot = robots_by_id[robot_id]
        if robot.role != "NORMAL":  # NORMAL만 모집
            continue

        if local_position.x >= -environment.ROBOT_RADIUS:  # Anchor 진행방향 뒤쪽만 모집
            continue

        eligible[robot_id] = local_position

    # seed가 현재 모집 가능 영역에 없으면 cohort 형성 실패
    if seed_id not in eligible:
        return set(), [set(), set(), set()]

    # Hop 0 = find_backtracking_seed()에서 선택된 NORMAL seed 1대
    seed_layer = {seed_id}

    # Hop 1 = Hop 0 seed와 robot-to-robot COMM_RANGE 이내에서 직접 통신 가능한 NORMAL
    one_hop: set[int] = set()

    for candidate_id, candidate_position in eligible.items():
        if candidate_id == seed_id:
            continue

        # "seed와 candidate 사이 거리가 COMM_RANGE 이하인가?"
        if (candidate_position - seed_position).length() <= environment.COMM_RANGE:
            one_hop.add(candidate_id)


    # seed/Hop1 제외한 나머지 eligible 로봇
    # → 각 Hop1 로봇과 거리 계산
    # → COMM_RANGE 이내면
    # → Hop2

    # Hop 2 = Hop 1과 직접 통신 가능하며 Hop 0/1에 아직 포함되지 않은 추가 NORMAL
    two_hop: set[int] = set()

    # 각 Hop 1 로봇을 통신거리 검사 기준점으로 사용 (source_position 이 hop1 로봇의 상대위치)
    for source_id in one_hop:
        source_position = eligible[source_id]

        # eligible.items()에는 이미 앞 단계에서 걸러진 “Anchor 뒤쪽의 NORMAL 로봇들”이 들어있음
        # Anchor 뒤쪽의 eligible NORMAL 전체를 Hop 2 후보로 다시 검사
        for candidate_id, candidate_position in eligible.items():
            # 이미 seed(hop 0)이거나 hop1에 이미 들어간 로봇은 제외 
            # -> 남는건 Anchor 뒤쪽 NORMAL 중에서 아직 Hop 0도 아니고 Hop 1도 아닌 로봇들
            if candidate_id == seed_id or candidate_id in one_hop:
                continue

            # candidate_position = 현재 검사 중인 Hop 2 후보 로봇의 Anchor-relative 위치
            # source_position = 현재 기준이 되는 Hop 1 로봇의 Anchor-relative 위치  
            relative_position = candidate_position - source_position

            # 현재 Hop 1 로봇과 통신거리 이내인 로봇만 Hop 2에 추가
            if relative_position.length() <= environment.COMM_RANGE:
                two_hop.add(candidate_id)

    # Hop 0~2의 합집합을 최종 Backtracking Shepherd 후보 cohort로 구성
    cohort_ids = seed_layer | one_hop | two_hop

    # 전체 cohort와 Hop별 robot ID 집합을 함께 반환
    return cohort_ids, [seed_layer, one_hop, two_hop]


# =========================================================
# Backtracking Shepherd - Backtracking을 시작하기에 필요한 최소 crowd 수 계산
#
# Backtracking Shepherd cohort를 형성하기 전에 Anchor 주변에 충분한 NORMAL crowd가 모였는지
# 판단하기 위한 최소 robot 수를 corridor_width에 따라 계산한다.
#
# 1. 로봇 직경(2*ROBOT_RADIUS)과 설정된 Shepherd 간격(GRID_SPACING*SPACING_RATIO) 중
#    더 큰 값을 target_spacing으로 사용한다.
# 2. corridor_width / target_spacing으로 통로 폭을 기준으로 필요한 robot 수를 계산한다.
# 3. ceil()로 올림하고 +1하여 full_width_count를 계산한다.
# 4. 최소 2대 이상이 되도록 max(2, full_width_count)를 반환한다.
#
# 주의: 이 값은 실제 통로를 한 줄로 완전히 봉쇄했는지 검사하는 physical coverage 조건이 아니라,
# Backtracking을 시작하기에 Anchor 주변 crowd의 로봇 수가 충분한지 판단하는 최소 개수 기준이다.
# 위치 정보는 사용하지 않고 corridor_width와 robot/formation 크기 파라미터만 사용한다.
# =========================================================
def required_backtracking_crowd_count(corridor_width: float) -> int:

    # Backtracking crowd에서 로봇 사이에 필요한 기준 간격
    target_spacing = max(
        2.0 * environment.ROBOT_RADIUS,
        environment.GRID_SPACING * BACKTRACK_SHEPHERD_SPACING_RATIO,
    )

    # 통로 폭을 기준으로 필요한 최소 crowd robot 수 계산
    full_width_count = math.ceil(corridor_width / target_spacing) + 1

    # 최소 2대 이상을 요구
    return max(2, full_width_count)


# =========================================================
# Backtracking Shepherd - Formation Cohort Selection
#
# Hop 0~2로 모집된 cohort에서 seed를 반드시 포함하고,
# seed와 가까운 순서로 required_count만큼 최종 Backtracking Shepherd를 선택한다.
# =========================================================
def select_backtracking_formation_cohort(
    observation: LocalObservation,
    cohort_ids: set[int],
    seed_id: int,
    required_count: int,
) -> set[int]:

    # 각 로봇의 Anchor-relative local 위치를 ID별로 저장
    local_position_by_id = {
        robot_id: local_position
        for robot_id, local_position
        in zip(observation.robot_ids, observation.relative_positions)
    }

    # seed가 모집된 cohort 또는 현재 observation에 없으면 선택 실패
    if seed_id not in cohort_ids or seed_id not in local_position_by_id:
        return set()

    # Hop 0 seed의 Anchor-relative local 위치
    seed_position = local_position_by_id[seed_id]

    # 전체 Hop 0~2 cohort에서 seed를 제외한 선택 후보 구성
    other_candidates = [
        robot_id
        for robot_id in cohort_ids
        if robot_id != seed_id and robot_id in local_position_by_id
    ]

    # 절대 위치가 아닌 seed와 각 후보 사이의 상대거리 기준으로 가까운 순서 정렬
    other_candidates.sort(
        key=lambda robot_id:
        (local_position_by_id[robot_id] - seed_position).length()
    )

    # Hop 0 seed는 최종 Shepherd formation에 반드시 포함
    selected = {seed_id}

    # required_count를 맞추기 위해 seed 외에 추가로 필요한 로봇 수 계산
    remaining_count = max(0, required_count - 1)

    # seed와 가까운 후보부터 필요한 수만큼 최종 Shepherd로 선택
    selected.update(other_candidates[:remaining_count])

    return selected


# =========================================================
# Backtracking Shepherd - Formation Command Relay
#
# Hop 0 seed에서 시작하여 선택된 Shepherd formation 내부의 COMM_RANGE 연결을 따라
# FORM / PUSH / RELEASE 명령을 multi-hop으로 전달하고, 수신한 로봇에 해당 상태를 적용한다.
# =========================================================
def relay_backtracking_shepherd_command(
    observation: LocalObservation,
    robots_by_id: dict[int, environment.Robot],
    seed_id: int,
    formation_ids: set[int],
    branch_id: str,
    command: str,
    left_wall_range: float | None = None,
    right_wall_range: float | None = None,
) -> set[int]:

    # 각 로봇의 Anchor-relative local 위치를 ID별로 저장
    local_position_by_id = {
        robot_id: local_position
        for robot_id, local_position in zip(observation.robot_ids, observation.relative_positions)
    }

    # Hop 0 seed가 formation 또는 현재 observation에 없으면 relay 실패
    if seed_id not in formation_ids or seed_id not in local_position_by_id:
        return set()

    # Hop 0 seed가 최초 명령 수신자이며, 여기서부터 relay 시작
    # received : 지금까지 명령을 받은 모든 로봇 ID 집합
    # frontier : 현재 hop 에서 명령을 전달할 송신 로봇 ID 집합
    # seed_id : 최초 명령 수신 로봇 ID
    received = {seed_id} # Seed 는 이미 명령을 수신한 최초 수신자이자,
    frontier = {seed_id} # Seed 는 최초 송신자

    # formation 내부에서 robot-to-robot COMM_RANGE를 따라 명령을 multi-hop 전파
    while frontier:
        next_frontier: set[int] = set()

        for source_id in frontier:
            source_position = local_position_by_id.get(source_id)
            if source_position is None:
                continue

            for candidate_id in formation_ids:
                # 이미 명령을 받은 Shepherd는 중복 relay 대상에서 제외
                if candidate_id in received:
                    continue

                # 통신 거리 검사
                candidate_position = local_position_by_id.get(candidate_id)
                if candidate_position is None:
                    continue

                # 현재 송신 Shepherd와 직접 통신 가능하면 다음 relay 수신자로 추가
                if (candidate_position - source_position).length() <= environment.COMM_RANGE:
                    received.add(candidate_id)
                    next_frontier.add(candidate_id)

        # 이번 Hop에서 새로 수신한 Shepherd들이 다음 Hop의 송신자가 됨
        frontier = next_frontier

    # 실제로 relay 명령을 수신한 Shepherd들에게 command 적용
    for robot_id in received:
        robot = robots_by_id[robot_id]

        if command == "FORM":
            # Backtracking Shepherd로 전환하고 formation 형성 단계 시작
            robot.role = "SHEPHERD"
            robot.role_branch = branch_id
            robot.shepherd_mode = "FORM"
            robot.role_frozen = False
            robot.role_frozen_position = None

            # formation 유지에 사용할 좌/우 wall range 저장
            if left_wall_range is not None:
                robot.shepherd_left_wall_range = float(left_wall_range)
            if right_wall_range is not None:
                robot.shepherd_right_wall_range = float(right_wall_range)

            # 기존 NORMAL의 motion state 제거
            robot.velocity.update(0.0, 0.0)
            robot.acceleration.update(0.0, 0.0)
            robot.filtered_acceleration.update(0.0, 0.0)
            robot.commanded_velocity.update(0.0, 0.0)
            robot.observed_velocity.update(0.0, 0.0)

        elif command == "PUSH":
            # formation 완료 후 Junction 방향 Pressure Push 단계로 전환
            robot.shepherd_mode = "PUSH"
            robot.role_frozen = False
            robot.role_frozen_position = None

        elif command == "RELEASE":
            # Backtracking 종료 후 Shepherd 역할을 해제하고 NORMAL로 복귀
            release_robot_to_normal(robot)

    # 명령을 실제로 수신한 formation robot 수와 ID 출력
    print(
        "[ShepherdRelay] "
        f"branch={branch_id} seed={seed_id} command={command} "
        f"received={len(received)}/{len(formation_ids)} "
        f"ids={sorted(received)}"
    )

    # 실제로 relay 명령을 수신한 robot ID 반환
    return received


# =========================================================
# Backtracking Shepherd - Formation Start
#
# Branch 탐색이 정상적으로 끝났을 때, 
# Backtracking에 사용할 Shepherd 로봇 전체에게 FORM 명령이 전달됐는지 확인하고, 
# 모두 받았을 때만 formation 시작을 승인
# =========================================================
def start_backtracking_shepherd_formation(
    observation: LocalObservation,
    formation_ids: set[int],
    robots_by_id: dict[int, environment.Robot],
    seed_id: int,
    branch_id: str,
    event_valid: bool,
) -> bool:

    # VISITED Marker / Dead-end 등 유효한 탐색 종료 이벤트가 아니면 Backtracking 시작 거부
    if not event_valid:
        print(
            "[BacktrackingFormationRejected] "
            "reason=NO_VALID_TERMINAL_EVENT"
        )
        return False

    # Hop 0 seed에서 formation 전체로 FORM 명령을 multi-hop relay
    received_ids = relay_backtracking_shepherd_command(
        observation,
        robots_by_id,
        seed_id,
        formation_ids,
        branch_id,
        command="FORM",
    )

    # 선택된 formation의 모든 로봇이 FORM 명령을 수신했는지 확인
    all_received = (received_ids == formation_ids)

    # 한 대라도 FORM 명령을 받지 못했다면 formation 시작 실패
    if not all_received:
        print(
            "[BacktrackingFormationRelayIncomplete] "
            f"branch={branch_id} "
            f"received={len(received_ids)} "
            f"required={len(formation_ids)}"
        )
        return False

    # formation 전체에 FORM 명령 전달이 완료되었음을 기록
    print(
        "[BacktrackingFormationBroadcast] "
        f"branch={branch_id} "
        f"seed={seed_id} "
        f"count={len(formation_ids)} "
        f"ids={sorted(formation_ids)}"
    )

    return True


# =========================================================
# Backtracking Shepherd - Forward Wall Blocker Check
#
# PUSH 중인 Shepherd가 다음 한 step을 return direction으로 이동할 때
# 벽에 충돌할 로봇을 실제 이동 전에 검사한다.
# =========================================================
def backtracking_forward_wall_blockers(
    shepherd_ids: list[int],
    robots_by_id: dict[int, environment.Robot],
    return_yaw_deg: float,
    dt: float,
) -> set[int]:

    # 현재 SHEPHERD이면서 PUSH mode인 로봇만 검사
    active_ids = [
        robot_id for robot_id in shepherd_ids
        if robots_by_id[robot_id].role == "SHEPHERD"
        and getattr(robots_by_id[robot_id], "shepherd_mode", None) == "PUSH"
    ]

    # PUSH 중인 Shepherd가 없으면 blocker도 없음
    if not active_ids:
        return set()

    # Backtracking PUSH 속도 계산
    push_speed = BACKTRACK_PUSH_SPEED_RATIO * environment.INITIAL_SAFE_MAX_SPEED

    # 다음 dt 동안 return direction으로 이동할 예상 변위 계산
    forward_delta = anchor_local_to_world(
        pygame.Vector2(push_speed * dt, 0.0), return_yaw_deg
    )

    if any(
        not physical_is_walkable(
            robots_by_id[robot_id].position + forward_delta,
            robots_by_id[robot_id].radius,
        )
        for robot_id in active_ids
    ):
        print(
            "[BacktrackHeadingCheck] "
            f"return_yaw={return_yaw_deg:.2f} "
            f"delta=({forward_delta.x:.4f}, {forward_delta.y:.4f})"
        )

    for robot_id in active_ids:
        robot = robots_by_id[robot_id]

        current_ok = physical_is_walkable(
            robot.position,
            robot.radius,
        )

        next_ok = physical_is_walkable(
            robot.position + forward_delta,
            robot.radius,
        )

        if not next_ok:
            next_position = robot.position + forward_delta

            print(
                "[BacktrackForwardCollisionCheck] "
                f"id={robot_id} "
                f"current_ok={current_ok} "
                f"next_ok={next_ok} "
                f"current_pixel=({round(robot.position.x)}, {round(robot.position.y)}) "
                f"next_pixel=({round(next_position.x)}, {round(next_position.y)}) "
                f"current_position={robot.position} "
                f"next_position={next_position}"
            )

    # 예상 다음 위치가 이동 불가능한 Shepherd를 wall blocker로 반환
    # 실제 robot.position은 변경하지 않음
    return {
        robot_id for robot_id in active_ids
        if not physical_is_walkable(
            robots_by_id[robot_id].position + forward_delta,
            robots_by_id[robot_id].radius,
        )
    }


# =========================================================
# Backtracking Shepherd - Wall Detach (벽 회피용 보정 동작 -> Shepherd 대형 전체를 통째로 옆으로 미는 것)
#
# return-direction PUSH가 벽에 막히면 Shepherd formation 전체를
# LEFT 또는 RIGHT로 같은 거리만큼 이동시켜 topology를 유지한 채 벽에서 분리한다.
# detach 방향은 episode 시작 시 한 번 선택하고 PUSH가 가능해질 때까지 유지한다.
# =========================================================
def detach_backtracking_shepherd_group_step(
    observation: LocalObservation,
    shepherd_ids: list[int],
    robots_by_id: dict[int, environment.Robot],
    return_yaw_deg: float,
    dt: float,
    locked_direction: str | None,
) -> tuple[bool, set[int], str]:

    # 현재 SHEPHERD이면서 PUSH mode인 로봇만 detach 대상으로 선택
    active_ids = [
        robot_id for robot_id in shepherd_ids
        if robots_by_id[robot_id].role == "SHEPHERD"
        and getattr(robots_by_id[robot_id], "shepherd_mode", None) == "PUSH"
    ]

    # PUSH Shepherd가 없으면 별도의 detach 없이 완료
    if not active_ids:
        return True, set(), "NONE"

    # 현재 상태에서 바로 return-direction PUSH가 가능한지 검사
    blocked_ids = backtracking_forward_wall_blockers(
        active_ids, robots_by_id, return_yaw_deg, dt
    )

    # 벽에 걸리는 Shepherd가 없으면 detach 완료
    if not blocked_ids:
        return True, set(), locked_direction if locked_direction is not None else "NONE"

    # Shepherd들의 Anchor-relative local 위치 저장
    local_position_by_id = {
        robot_id: local_position
        for robot_id, local_position
        in zip(observation.robot_ids, observation.relative_positions)
    }

    # LiDAR에서 Anchor 기준 좌/우 벽까지의 거리 추출
    left_range, right_range = extract_lateral_wall_ranges(observation.lidar_scan)
    contact_radius = max(WALL_CONTACT_RADIUS, environment.ROBOT_RADIUS)

    # formation 전체가 LEFT/RIGHT로 이동할 수 있는 최소 여유 공간 계산
    # Anchor-local 기준 y<0은 LEFT, y>0은 RIGHT
    left_rooms: list[float] = []
    right_rooms: list[float] = []

    for robot_id in active_ids:
        local_position = local_position_by_id.get(robot_id)
        if local_position is None:
            continue
        
        # 각 Shepherd의 Anchor-relative 위치를 이용하여 계산
        # Anchor 를 기준점으로 삼아서, Anchor 와 벽 사이의 거리 & Anchor 와 Shepherd의 상대위치 정보를 결합해 Shepherd 와 벽 사이의 거리를 추정
        left_room = local_position.y + left_range - contact_radius
        right_room = right_range - local_position.y - contact_radius
        left_rooms.append(left_room)
        right_rooms.append(right_room)

    # formation에서 가장 여유가 적은 로봇을 기준으로 전체 이동 가능 공간 결정
    minimum_left_room = min(left_rooms) if left_rooms else 0.0
    minimum_right_room = min(right_rooms) if right_rooms else 0.0

    # 이미 detach 방향이 정해졌으면 그대로 유지하고, 처음이라면 여유가 큰 방향 선택
    if locked_direction in ("LEFT", "RIGHT"):
        chosen_direction = locked_direction
    else:
        chosen_direction = "LEFT" if minimum_left_room > minimum_right_room else "RIGHT"

    # Anchor-local lateral 이동 방향 부호 결정
    lateral_sign = -1.0 if chosen_direction == "LEFT" else +1.0

    # 이번 dt 동안 lateral 방향으로 이동할 거리 계산
    detach_speed = BACKTRACK_WALL_DETACH_SPEED_RATIO * environment.INITIAL_SAFE_MAX_SPEED
    local_detach_delta = pygame.Vector2(0.0, lateral_sign * detach_speed * dt)
    world_detach_delta = anchor_local_to_world(local_detach_delta, return_yaw_deg)


    print(
        "[BacktrackFormationGeometry] "
        f"count={len(active_ids)} "
        f"left_room={minimum_left_room:.3f} "
        f"right_room={minimum_right_room:.3f} "
        f"positions={[(rid, round(local_position_by_id[rid].x, 2), round(local_position_by_id[rid].y, 2)) for rid in active_ids if rid in local_position_by_id]}"
    )

    # formation 전체가 동일한 lateral delta로 이동 가능한지 미리 검사
    group_can_move = all(
        physical_is_walkable(
            robots_by_id[robot_id].position + world_detach_delta,
            robots_by_id[robot_id].radius,
        )
        for robot_id in active_ids
    )

    # 선택한 방향이 막히면 반대 방향 이동 가능 여부 확인
    if not group_can_move:
        # LEFT/RIGHT 이동을 막는 Shepherd ID 확인
        for direction_name, direction_sign in (
            ("LEFT", -1.0),
            ("RIGHT", 1.0),
        ):
            test_delta = anchor_local_to_world(
                pygame.Vector2(
                    0.0,
                    direction_sign * detach_speed * dt,
                ),
                return_yaw_deg,
            )

            blocked_lateral_ids = [
                robot_id
                for robot_id in active_ids
                if not physical_is_walkable(
                    robots_by_id[robot_id].position + test_delta,
                    robots_by_id[robot_id].radius,
                )
            ]

            print(
                "[BacktrackLateralBlockers] "
                f"direction={direction_name} "
                f"blocked_ids={blocked_lateral_ids}"
            )
            
        opposite_direction = (
            "RIGHT" if chosen_direction == "LEFT" else "LEFT"
        )

        opposite_local_delta = pygame.Vector2(
            0.0, -lateral_sign * detach_speed * dt
        )
        opposite_world_delta = anchor_local_to_world(
            opposite_local_delta, return_yaw_deg
        )

        opposite_can_move = all(
            physical_is_walkable(
                robots_by_id[robot_id].position + opposite_world_delta,
                robots_by_id[robot_id].radius,
            )
            for robot_id in active_ids
        )

        # 기존 방향을 유지하고 이동하지 않음
        return False, blocked_ids, chosen_direction

    # 실제 적용된 lateral 이동량으로 Shepherd 속도 계산
    realized_velocity = world_detach_delta / max(dt, environment.EPSILON)

    # 모든 Shepherd에 동일한 lateral delta를 적용하여 기존 formation topology 유지
    for robot_id in active_ids:
        robot = robots_by_id[robot_id]
        old_position = robot.position.copy()
        robot.previous_position.update(old_position)
        robot.position += world_detach_delta
        robot.velocity.update(realized_velocity)
        robot.observed_velocity.update(realized_velocity)
        robot.commanded_velocity.update(realized_velocity)
        robot.acceleration.update(0.0, 0.0)

    # lateral 이동 후 다시 return-direction PUSH가 가능한지 재검사
    remaining_blocked_ids = backtracking_forward_wall_blockers(
        active_ids, robots_by_id, return_yaw_deg, dt
    )
    detach_ready = len(remaining_blocked_ids) == 0

    # detach 결과 기록
    role_debug(
        "backtrack-wall-detach",
        (
            "[BacktrackWallDetach] "
            f"blocked_ids={sorted(remaining_blocked_ids)} direction={chosen_direction} "
            f"count={len(active_ids)} delta={world_detach_delta.length():.4f} "
            f"ready={detach_ready}"
        ),
    )

    # PUSH 가능 여부, 아직 막힌 Shepherd, 현재 lock된 detach 방향 반환
    return detach_ready, remaining_blocked_ids, chosen_direction


# =========================================================
# Backtracking Shepherd - Physical Pressure Push
#
# Backtracking Shepherd formation 전체를 Junction return direction으로 함께 이동시키고,
# 접촉한 NORMAL에 물리적 PUSH를 전달하여 reverse flow를 유도한다.
# =========================================================
def update_pressure_push(
    observation: LocalObservation,
    shepherd_ids: list[int],
    robots_by_id: dict[int, environment.Robot],
    return_yaw_deg: float,
    dt: float,
) -> dict[int, pygame.Vector2]:

    # Shepherd와 접촉하여 PUSH를 받은 NORMAL별 acceleration 저장
    contact_accelerations: dict[int, pygame.Vector2] = {}

    # Shepherd가 없으면 전달할 contact acceleration도 없음
    if not shepherd_ids:
        return contact_accelerations

    # 현재 실제 SHEPHERD이면서 PUSH mode인 로봇만 Pressure Push에 사용
    active_ids = [
        robot_id for robot_id in shepherd_ids
        if robots_by_id[robot_id].role == "SHEPHERD"
        and getattr(robots_by_id[robot_id], "shepherd_mode", None) == "PUSH"
    ]

    if not active_ids:
        return contact_accelerations

    # Anchor가 지정한 Junction return direction의 PUSH 속도와 이번 step의 목표 이동량 계산
    push_speed = BACKTRACK_PUSH_SPEED_RATIO * environment.INITIAL_SAFE_MAX_SPEED
    desired_world_velocity = anchor_local_to_world(
        pygame.Vector2(push_speed, 0.0), return_yaw_deg
    )
    desired_delta = desired_world_velocity * dt

    # 이동 속도가 사실상 0이면 PUSH하지 않음
    if desired_world_velocity.length_squared() <= environment.EPSILON:
        return contact_accelerations

    # NORMAL을 어느 방향으로 밀어야 하는지 판단하기 위한 Junction return 단위 방향
    return_direction = desired_world_velocity.normalize()
    active_set = set(active_ids)

    # 접촉한 NORMAL에 Shepherd의 물리적 PUSH acceleration을 누적
    def add_normal_contact(
        shepherd: environment.Robot,
        other_id: int,
        other: environment.Robot,
    ) -> None:

        # NORMAL swarm robot에만 PUSH 전달
        if other.role != "NORMAL":
            return

        # Shepherd → NORMAL 방향 계산
        contact_direction = other.position - shepherd.position
        if contact_direction.length_squared() <= environment.EPSILON:
            contact_direction = return_direction.copy()
        else:
            contact_direction = contact_direction.normalize()

        # Shepherd의 Junction return 방향 앞쪽에 있는 NORMAL만 밀어냄
        if contact_direction.dot(return_direction) <= 0.0:
            return

        # 접촉 방향으로 물리적 PUSH acceleration 생성
        contact_acceleration = (
            contact_direction
            * (BACKTRACK_CONTACT_ACCEL_RATIO * environment.MAX_ACCELERATION)
        )

        # 여러 Shepherd가 같은 NORMAL을 밀 수 있으므로 contact acceleration 누적
        contact_accelerations[other_id] = (
            contact_accelerations.get(other_id, pygame.Vector2())
            + contact_acceleration
        )

    # Shepherd formation 전체가 같은 delta로 이동할 때 벽을 통과하지 않는지 검사
    def wall_safe(fraction: float) -> bool:
        delta = desired_delta * fraction
        return all(
            physical_is_walkable(
                robots_by_id[robot_id].position + delta,
                robots_by_id[robot_id].radius,
            )
            for robot_id in active_ids
        )

    # 기본적으로 목표 displacement 전체를 이동
    safe_fraction = 1.0

    # 전체 이동 시 벽에 걸리면 이분 탐색으로 formation 전체가 이동 가능한 최대 비율 계산
    if not wall_safe(1.0):
        low, high = 0.0, 1.0
        for _ in range(14):
            middle = 0.5 * (low + high)
            if wall_safe(middle):
                low = middle
            else:
                high = middle
        safe_fraction = low

    # Shepherd와 다른 physical robot 사이의 충돌을 검사할 목표 movement
    movement = desired_delta
    movement_sq = movement.length_squared()

    if movement_sq > environment.EPSILON:
        for shepherd_id in active_ids:
            shepherd = robots_by_id[shepherd_id]

            for other_id, other in robots_by_id.items():

                # 같은 Backtracking Shepherd formation 내부 로봇끼리는 충돌 검사에서 제외
                if other_id in active_set:
                    continue

                # 현재 Shepherd와 다른 로봇 사이의 상대 위치 및 최소 접촉 거리 계산
                relative_start = shepherd.position - other.position
                minimum_distance = shepherd.radius + other.radius
                c = relative_start.length_squared() - minimum_distance**2

                # 이미 두 로봇이 접촉 또는 약간 overlap된 상태
                if c <= 0.0:
                    moving_into_robot = relative_start.dot(movement) < 0.0

                    # 상대 로봇 쪽으로 더 이동하려 하면 관통을 막고 NORMAL에는 PUSH 전달
                    if moving_into_robot:
                        safe_fraction = 0.0
                        add_normal_contact(shepherd, other_id, other)
                    continue

                # 현재는 떨어져 있지만 이번 movement 중 충돌할지 연속적으로 계산
                a = movement_sq
                b = 2.0 * relative_start.dot(movement)
                discriminant = b * b - 4.0 * a * c

                # 충돌 궤적이 아니면 다음 로봇 검사
                if discriminant < 0.0:
                    continue

                # 현재 step에서 충돌이 발생하는 이동 비율 계산
                hit_fraction = (
                    -b - math.sqrt(discriminant)
                ) / (2.0 * a)

                # 이번 이동 범위 안에서 충돌한다면 충돌 직전까지만 이동하도록 제한
                if 0.0 <= hit_fraction <= safe_fraction:
                    safe_fraction = max(0.0, hit_fraction - 1.0e-4)

                    # 충돌 대상이 NORMAL이면 실제 physical contact acceleration 전달
                    add_normal_contact(shepherd, other_id, other)

    # 벽/로봇 충돌을 고려한 formation 전체의 실제 이동량과 속도 계산
    actual_delta = desired_delta * safe_fraction
    actual_velocity = actual_delta / max(dt, environment.EPSILON)

    # 모든 Shepherd에 동일한 delta를 적용하여 capture 당시 formation topology 유지
    for robot_id in active_ids:
        robot = robots_by_id[robot_id]
        old_position = robot.position.copy()
        robot.previous_position.update(old_position)
        robot.position += actual_delta
        robot.velocity.update(actual_velocity)
        robot.observed_velocity.update(actual_velocity)

        # 실제 이동이 막혀도 motor command 자체는 계속 Junction return direction을 요구
        robot.commanded_velocity.update(desired_world_velocity)

        # Shepherd는 SPH acceleration이 아니라 별도의 rigid PUSH controller로 이동
        robot.acceleration.update(0.0, 0.0)

    # 실제 Pressure Push 결과 출력
    role_debug(
        "physical-pressure-push",
        (
            "[PhysicalPressurePush] "
            f"count={len(active_ids)} requested={desired_delta.length():.4f} "
            f"actual={actual_delta.length():.4f} safe_fraction={safe_fraction:.4f} "
            f"contact_normals={len(contact_accelerations)} topology_locked=True"
        ),
    )

    # 접촉으로 물리적 PUSH를 받은 NORMAL별 acceleration 반환
    return contact_accelerations


# [Final Base Push] 단계
# 전체 탐색 종료 후 final Shepherd들을 Base 방향으로 이동시켜
# 남아 있는 swarm을 최종적으로 Base 쪽으로 밀어낸다.
def update_final_base_push(
    final_push_ids: set[int],
    robots_by_id: dict[int, environment.Robot],
    reference_yaw_deg: float,
    dt: float,
) -> None:

    # Final Push 이동 속도 설정
    push_speed = 0.35 * environment.INITIAL_SAFE_MAX_SPEED

    # Junction 기준 진행방향의 반대(-x), 즉 Base 방향의 local velocity 생성
    local_command = pygame.Vector2(-push_speed, 0.0)

    # Base 방향 local velocity를 world 좌표계의 velocity로 변환
    world_velocity = anchor_local_to_world(local_command, reference_yaw_deg)

    # Final Push에 선택된 Shepherd들을 Base 방향으로 이동
    for robot_id in final_push_ids:
        robot = robots_by_id[robot_id]

        # 현재 SHEPHERD 역할인 로봇만 Final Push 수행
        if robot.role != "SHEPHERD":
            continue

        # 이번 dt 동안 이동했을 때의 다음 위치 계산
        next_position = robot.position + world_velocity * dt

        # 다음 위치가 벽과 충돌하지 않을 때만 실제 이동
        if physical_is_walkable(next_position, robot.radius):
            robot.previous_position.update(robot.position)
            robot.position.update(next_position)
            robot.velocity.update(world_velocity)

        # 벽에 막히면 해당 Shepherd 정지
        else:
            robot.velocity.update(0.0, 0.0)


# Backtracking - Reverse Flow Evaluation
# Shepherd의 물리적 Pressure Push로 인해 앞쪽 NORMAL swarm에
# 실제 Junction 방향 reverse flow가 형성되었는지 observed velocity로 판정한다.
# NORMAL에 별도의 backtracking/goal motion을 부여하지 않는다.
def evaluate_normal_reverse_flow(
    observation: LocalObservation,
    robots_by_id: dict[int, environment.Robot],
    chain_order: list[int],
    corridor_width: float,
) -> tuple[bool, int, int, float, float]:

    # 각 로봇의 Anchor-relative local 위치와 실제 관측 속도를 ID별로 저장
    local_position_by_id = {
        robot_id: local_position
        for robot_id, local_position
        in zip(observation.robot_ids, observation.relative_positions)
    }
    local_velocity_by_id = {
        robot_id: local_velocity
        for robot_id, local_velocity
        in zip(observation.robot_ids, observation.velocities)
    }

    # Shepherd formation의 local x값을 모아 중앙값을 현재 Shepherd 위치 기준으로 사용
    shepherd_x_values = sorted(
        local_position_by_id[robot_id].x
        for robot_id in chain_order
        if robot_id in local_position_by_id
    )

    # 관측 가능한 Shepherd가 없으면 reverse flow 판정 불가
    if not shepherd_x_values:
        return False, 0, 0, 0.0, 0.0

    shepherd_x = shepherd_x_values[len(shepherd_x_values) // 2]

    # Shepherd 앞쪽에서 reverse flow를 검사할 범위를 COMM_RANGE 기반으로 설정
    evaluation_depth = BACKTRACK_FLOW_EVAL_HOPS * environment.COMM_RANGE
    half_width = 0.5 * corridor_width + environment.GRID_SPACING

    eligible_ids: list[int] = []
    reverse_speeds: list[float] = []

    # Shepherd 앞쪽의 NORMAL들만 대상으로 실제 observed velocity 검사
    for robot_id, local_position in local_position_by_id.items():
        robot = robots_by_id[robot_id]

        # NORMAL만 평가
        if robot.role != "NORMAL":
            continue

        # Shepherd보다 Dead-end 쪽에 있는 로봇은 제외
        if local_position.x < shepherd_x - environment.GRID_SPACING:
            continue

        # Shepherd 앞쪽이라도 평가 범위보다 너무 멀리 있는 로봇은 제외
        if local_position.x > shepherd_x + evaluation_depth:
            continue

        # 현재 corridor 폭 밖의 로봇은 제외
        if abs(local_position.y) > half_width:
            continue

        # 해당 NORMAL의 실제 Anchor-local observed velocity 확인
        local_velocity = local_velocity_by_id.get(robot_id)
        if local_velocity is None:
            continue

        eligible_ids.append(robot_id)

        # Backtracking 중 +x가 Junction 복귀 방향이므로 x속도를 return speed로 사용
        return_speed = local_velocity.x

        # 일정 속도 이상 Junction 방향으로 움직이면 reverse-flow robot으로 인정
        if return_speed >= BACKTRACK_REVERSE_SPEED_THRESHOLD:
            reverse_speeds.append(return_speed)

    # 평가 대상 NORMAL 수와 실제 Junction 방향으로 움직이는 NORMAL 수 계산
    eligible_count = len(eligible_ids)
    reverse_count = len(reverse_speeds)

    # 평가할 NORMAL이 없으면 reverse flow가 형성되지 않은 것으로 판정
    if eligible_count == 0:
        return False, 0, 0, 0.0, 0.0

    # 평가 대상 중 실제 reverse flow를 보이는 NORMAL의 비율 계산
    reverse_ratio = reverse_count / eligible_count

    # Junction 방향으로 움직이는 NORMAL들의 평균 복귀 속도 계산
    mean_reverse_speed = (
        sum(reverse_speeds) / len(reverse_speeds)
        if reverse_speeds else 0.0
    )

    # 최소 로봇 수와 reverse-flow 비율을 모두 만족하면 Flow Backtracking 시작 가능
    ready = (
        eligible_count >= BACKTRACK_REVERSE_MIN_ROBOTS
        and reverse_ratio >= BACKTRACK_REVERSE_RATIO_THRESHOLD
    )

    # 판정 결과와 진단값 반환
    return ready, eligible_count, reverse_count, reverse_ratio, mean_reverse_speed


# Backtracking Shepherd - Prepare Pressure Push
# 이미 형성이 끝난 Backtracking Shepherd 전체에게 PUSH 명령을 relay하고, 
# 모두 PUSH 명령을 받은 경우에만 Pressure Push를 시작하도록 허용하는 함수
def prepare_backtracking_shepherd_push(
    observation: LocalObservation,
    chain_order: list[int],
    robots_by_id: dict[int, environment.Robot],
    seed_id: int,
    active_branch_id: str,
) -> bool:

    # 현재 Backtracking Shepherd formation 전체 ID 구성
    formation_ids = set(chain_order)

    # Hop 0 seed에서 formation 전체로 PUSH 명령을 multi-hop relay
    received_ids = relay_backtracking_shepherd_command(
        observation,
        robots_by_id,
        seed_id,
        formation_ids,
        active_branch_id,
        command="PUSH",
    )

    # formation의 모든 Shepherd가 PUSH 명령을 받았는지 확인
    all_received = (received_ids == formation_ids)

    # 한 대라도 PUSH 명령을 받지 못했다면 Pressure Push 시작 보류
    if not all_received:
        print(
            "[BacktrackingPushRelayIncomplete] "
            f"branch={active_branch_id} "
            f"received={len(received_ids)} "
            f"required={len(formation_ids)}"
        )
        return False

    # formation 전체가 PUSH mode로 전환되어 실제 물리적 밀기 준비 완료
    print(
        "[BacktrackingShepherdReadyForPush] "
        f"branch={active_branch_id} "
        f"seed={seed_id} "
        f"count={len(chain_order)}"
    )

    return True


# Shepherd - Release to Normal
# 역할을 마친 Shepherd를 NORMAL로 복귀시키고,
# 기존 Shepherd 역할 및 motion state를 모두 초기화한다.
def release_robot_to_normal(
    robot: environment.Robot,
) -> None:

    # Shepherd 역할을 해제하고 일반 swarm robot으로 복귀
    robot.role = "NORMAL"
    robot.role_branch = None

    # 역할에 의해 고정된 상태가 있다면 해제
    robot.role_frozen = False
    robot.role_frozen_position = None

    # FORM/PUSH 등 Shepherd 전용 동작 mode 제거
    robot.shepherd_mode = None

    # 이전 Shepherd 동작이 NORMAL 움직임에 남지 않도록 motion state 초기화
    robot.velocity.update(0.0, 0.0)
    robot.acceleration.update(0.0, 0.0)
    robot.filtered_acceleration.update(0.0, 0.0)
    robot.commanded_velocity.update(0.0, 0.0)
    robot.observed_velocity.update(0.0, 0.0)


# Shepherd Group - Release to Normal
# 지정된 Shepherd 그룹 전체를 NORMAL로 복귀시키고,
# Shepherd 동작을 제거하여 이후 다시 SPH에 따라 움직이도록 한다.
def release_shepherd_group(
    robot_ids: set[int],
    robots_by_id: dict[int, environment.Robot],
) -> None:

    # 지정된 그룹의 모든 로봇을 순회
    for robot_id in robot_ids:
        robot = robots_by_id[robot_id]

        # 현재 SHEPHERD인 로봇만 release
        if robot.role != "SHEPHERD":
            continue

        # SHEPHERD → NORMAL로 복귀하고 Branch 및 고정 상태 제거
        robot.role = "NORMAL"
        robot.role_branch = None
        robot.role_frozen = False
        robot.role_frozen_position = None

        # Shepherd의 기존 움직임이 남지 않도록 motion state 초기화
        # 별도의 복귀 방향은 주지 않으며 이후 움직임은 다시 SPH가 결정
        robot.velocity.update(0.0, 0.0)
        robot.acceleration.update(0.0, 0.0)
        robot.filtered_acceleration.update(0.0, 0.0)
        robot.commanded_velocity.update(0.0, 0.0)
        robot.observed_velocity.update(0.0, 0.0)


# Branch Swarm Return Completion 확인
# 현재 Branch 내부에 Backtracking Shepherd가 남아 있는지 검사하여, 해당 Branch의 물리적 Backtracking 완료 여부를 판정한다.
# NORMAL 잔류 로봇 수도 함께 수집해 진단값으로 반환한다.
def branch_swarm_return_complete(
    observation: LocalObservation,
    branch: dict,
    robots_by_id: dict[int, environment.Robot],
    backtrack_ids: set[int],
) -> tuple[bool, list[int], list[int]]:

    # Branch 안쪽으로 향하는 진행축과 입구를 가로지르는 횡방향 축
    axis = branch["branch_axis"].normalize()
    tangent = branch["entrance_tangent"].normalize()

    # Branch entrance의 중심과 실제 입구 폭
    entrance_midpoint = branch["entrance_midpoint"]
    entrance_width = (branch["entrance_b"] - branch["entrance_a"]).length()
    half_width = 0.5 * entrance_width

    # 로봇 반경과 오차를 고려해 Branch 내부 판정 범위에 margin 추가
    depth_margin = environment.ROBOT_RADIUS + ENTRANCE_CAPTURE_MARGIN
    lateral_margin = environment.ROBOT_RADIUS + ENTRANCE_CAPTURE_MARGIN

    remaining_normals: list[int] = []
    remaining_backtrack: list[int] = []

    # Anchor-local 관측 위치를 이용해 아직 Branch 내부에 있는 로봇 검사
    for robot_id, local_position in zip(
        observation.robot_ids,
        observation.relative_positions,
    ):
        # LiDAR Anchor 자신은 검사 대상에서 제외
        if robot_id == observation.lidar_robot_id:
            continue

        robot = robots_by_id[robot_id]

        # Branch entrance 중심을 기준으로 한 상대 위치
        offset = local_position - entrance_midpoint

        # Branch 안쪽 방향 거리와 입구 횡방향 거리 계산
        depth = offset.dot(axis)
        lateral = offset.dot(tangent)

        # 현재 로봇이 해당 Branch corridor 폭 안에 있는지 검사
        inside_branch_width = abs(lateral) <= half_width + lateral_margin
        if not inside_branch_width:
            continue

        # entrance를 지나 아직 Branch 안쪽에 남아 있는지 검사
        still_inside_branch = depth > depth_margin
        if not still_inside_branch:
            continue

        # Branch 내부에 남아 있는 NORMAL 기록
        if robot.role == "NORMAL":
            remaining_normals.append(robot_id)

        # Branch 내부에 남아 있는 Backtracking Shepherd 기록
        if robot_id in backtrack_ids:
            remaining_backtrack.append(robot_id)

    # Backtracking Shepherd가 모두 Branch를 빠져나오면 물리적 복귀 완료
    complete = len(remaining_backtrack) == 0

    return complete, remaining_normals, remaining_backtrack


# Swarm - Final Base Return Completion Check
# Root center 기준 Anchor-local 좌표에서 모든 swarm robot이 Base corridor의 최종 회수 영역까지 복귀했는지 판정한다.
def swarm_base_return_complete(
    observation: LocalObservation,
) -> bool:

    # Root center에서 Base 최종 회수 영역까지 필요한 -x 방향 복귀 깊이 계산
    base_return_depth = (
        ROOT_CENTER_TO_BASE_DISTANCE
        - 0.5 * KNOWN_BASE_CORRIDOR_LENGTH
    )

    # Base corridor 폭에 로봇 반경을 더해 허용 가능한 횡방향 범위 설정
    base_lateral_limit = (
        0.5 * KNOWN_CORRIDOR_WIDTH
        + environment.ROBOT_RADIUS
    )

    # 관측된 모든 swarm robot의 Anchor-local 위치 검사
    for robot_id, local_position in zip(
        observation.robot_ids,
        observation.relative_positions,
    ):

        # Root center에 있는 LiDAR Anchor는 swarm 복귀 검사에서 제외
        if robot_id == observation.lidar_robot_id:
            continue

        # 아직 Base 방향으로 충분히 복귀하지 않았거나
        # Base corridor 폭을 벗어난 로봇이 한 대라도 있으면 미완료
        if (
            local_position.x > -base_return_depth
            or abs(local_position.y) > base_lateral_limit
        ):
            return False

    # Anchor를 제외한 모든 swarm robot이 Base 회수 영역에 들어오면 최종 복귀 완료
    return True


