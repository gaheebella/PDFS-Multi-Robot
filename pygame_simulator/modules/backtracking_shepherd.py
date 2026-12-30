# 이 모듈에는 개별 분산 Hop 계산, 역할 해제 공통 기능과 기존 Shepherd
# 모집·명령·물리 Push·복귀 판정 코드가 함께 있다. [CURRENT]는 확인된 현재
# 분산 경로, [SHARED]는 다른 단계에서도 재사용되는 기능을 뜻한다.
# [UNVERIFIED]는 기존 방식의 호출 분기가 남아 있으나 현 실행에서의 도달성을
# 확정하지 못했거나 호출자를 찾지 못한 경우다. [LEGACY]는 현재 실행 경로에서
# 제외된 것이 확인된 이전 구현에만 사용한다. 실험의 미실행은 그 증거가 아니다.
#
# 현재 분산 경로: final_pdfs의 동기식 통신 round → Robot.update_communication()
# → update_distributed_hop() → compute_individual_anchor_hop(). 이어서 Robot이
# 이웃 메시지로 상대 자세를 추정하고 모집 정보를 구성해 robot_fsm에 전달한다.
# Following Parent는 following_control이 관측 및 Hop으로 별도 선택한다.
# 과거 방식의 Anchor 중심 관측·BFS, FORM/PUSH 명령 relay와는 다른 경로다.
# release 함수들은 분산 FSM의 동적 역할 변경과는 별개로 Branch 개방 및
# 최종 복귀 등의 단계에서도 사용된다. 나머지 Main Loop의 기존 motion mode
# 호출 분기는 존재하므로 그 분기의 도달 여부를 별도로 확인해야 한다.
# 의존성: environment의 로봇·물리, config의 임계값, geometry 좌표 변환,
# perception 관측, swarm_control의 SPH/이동을 사용한다.

from __future__ import annotations

import math

import pygame




import pygame_simulator.modules.single_junction_sph_dfs_environment as environment

from pygame_simulator.modules.config import BACKTRACK_FIXED_HOPS

from pygame_simulator.modules.config import (
    ENABLE_SIMULATION_VERBOSE_LOG,
    BACKTRACK_SHEPHERD_SPACING_RATIO,
    BACKTRACK_PUSH_SPEED_RATIO,
    SHEPHERD_SPH_SUPPORT_RADIUS_RATIO,
    SHEPHERD_SPH_EQUILIBRIUM_NEIGHBORS,
    SHEPHERD_SPH_GAIN,
    SHEPHERD_SPH_DAMPING,
    SHEPHERD_SPH_MAX_CORRECTION_RATIO,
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

from pygame_simulator.modules.swarm_control import (
    compute_sph_only_forces,
    move_sph_by_axes,
)

from pygame_simulator.modules.utils import role_debug, simulation_event



# Backtracking 과정에서 Anchor 바로 뒤에 있으면서 Anchor와 직접 통신 가능한 NORMAL 로봇들을 찾는 함수
# Backtracking 중 Anchor 주변에서 직접 통신 가능한 NORMAL 로봇을 탐색한다.
# Anchor 자신과 NORMAL이 아닌 로봇은 제외하고, Anchor-local 좌표 기준 진행방향 뒤쪽(x < 0)에 있으면서, Anchor와의 거리가 COMM_RANGE 이내인 로봇만 선택한다.
# 즉, multi-hop이 아니라 Anchor와 직접 1-hop communication 가능한
# 후방 NORMAL 로봇들의 ID를 반환한다.
# [UNVERIFIED] 기존 직접 통신 후방 후보 탐색. observation과 ID별 Robot을
# 받아 조건에 맞는 NORMAL ID 목록 반환; find_dynamic_recruitment_candidates가
# 호출하지만 그 호출자의 현재 경로는 확인되지 않았다.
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
# [UNVERIFIED] 기존 seed 기반 모집: 후방(x < -반경), 직접 통신 범위 NORMAL 중
# (거리, ID) 최솟값을 선택해 ID 또는 None 반환. 저장소 내 호출 지점 미확인.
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
# [UNVERIFIED] seed ID를 Hop 0으로 하는 기존 후방 NORMAL 2-hop 모집. 관측과
# Robot 사전에서 통신거리 BFS 유사 확장 후 (전체 ID, 층별 집합)을 반환한다.
# 현재 Anchor-rooted 개별 분산 Hop 경로의 호출 지점은 확인되지 않았다.
def collect_backtracking_seed_one_two_hop(
    observation: LocalObservation,
    robots_by_id: dict[int, environment.Robot],
    seed_id: int | None,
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
# [UNVERIFIED] 기존 adaptive 모집의 기준 수: max(2, ceil(폭/간격)+1),
# 간격=max(직경, 설정 간격). collect_backtracking_anchor_adaptive_hop이 호출한다.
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
# [UNVERIFIED] 기존 seed cohort에서 seed와 가까운 순서로 최대 required_count
# ID를 반환한다. 입력은 관측·후보·seed·개수이며 저장소 내 호출 지점 미확인.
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




# [UNVERIFIED] 기존 heading/명령 relay의 공통 보조: 도 단위 각도를
# [-180,180)으로 반환. 기존 분기 호출은 있으나 현재 도달성은 미확인.
def wrap_heading_deg(angle_deg: float) -> float:
    return (angle_deg + 180.0) % 360.0 - 180.0


# [UNVERIFIED] 목표 heading - 현재 heading을 정규화해 회전각(도)을 반환한다.
# final_pdfs의 기존 heading alignment 세션에서 호출한다.
def calculate_shepherd_turn_deg(
    target_heading_deg: float,
    current_heading_deg: float,
) -> float:
    return wrap_heading_deg(
        target_heading_deg - current_heading_deg
    )





# [UNVERIFIED] 기존 heading alignment: 관측 위치와 COMM_RANGE로 Anchor-rooted
# BFS 도달성을 모사해 target SHEPHERD의 heading 보고 dict를 반환한다.
# final_pdfs alignment 및 motion report에서 호출; 패킷 지연은 모사하지 않는다.
def relay_shepherd_heading_reports(
    observation: LocalObservation,
    robots_by_id: dict[int, environment.Robot],
    target_ids: set[int],
    timestamp: float,
    completed_only: bool = False,
) -> dict[int, dict]:
    """Simulated multi-hop reporting over the current Anchor-rooted comm graph.

    Reports are read from the individual robot's idealized local heading
    sensor; only currently connected robots may deliver one. No packet delay.
    """
    positions = {
        rid: pos for rid, pos in zip(observation.robot_ids, observation.relative_positions)
        if rid != observation.lidar_robot_id and rid in robots_by_id
    }
    reachable = {rid for rid, pos in positions.items()
                 if pos.length() <= environment.COMM_RANGE}
    frontier = set(reachable)
    while frontier:
        next_frontier = set()
        for sid in frontier:
            for rid, pos in positions.items():
                if rid not in reachable and (pos - positions[sid]).length() <= environment.COMM_RANGE:
                    reachable.add(rid)
                    next_frontier.add(rid)
        frontier = next_frontier
    reports = {}
    for rid in target_ids & reachable:
        robot = robots_by_id[rid]
        if robot.role != "SHEPHERD":
            continue
        report = environment.create_shepherd_heading_report(robot, timestamp, completed_only)
        if report is not None:
            reports[rid] = report
    return reports


# [UNVERIFIED] 기존 recovery가 호출하는 모의 telemetry. 도달 가능한 대상의
# heading 보고를 필터로 상태·속도·밀도 등의 ID별 dict를 반환한다.
def relay_shepherd_motion_reports(
    observation: LocalObservation,
    robots_by_id: dict[int, environment.Robot],
    target_ids: set[int],
    timestamp: float,
) -> dict[int, dict]:
    """Simulated robot telemetry with the same Anchor-rooted multi-hop reachability.

    No packet loss, latency, measurement noise or authentication is modeled.
    """
    reachable_reports = relay_shepherd_heading_reports(
        observation, robots_by_id, target_ids, timestamp,
        completed_only=False,
    )
    result = {}
    for rid in reachable_reports:
        robot = robots_by_id[rid]
        result[rid] = {
            "robot_id": rid,
            "timestamp": timestamp,
            "control_state": robot.shepherd_control_state,
            "commanded_speed": robot.commanded_velocity.length(),
            "observed_speed": robot.observed_velocity.length(),
            "wall_blocked": bool(robot.shepherd_wall_blocked),
            "local_density": float(robot.shepherd_local_density),
            "recovery_duration": float(robot.shepherd_recovery_duration),
        }
    return result


# =========================================================
# Backtracking Shepherd - Formation Command Relay
#
# Hop 0 seed에서 시작하여 선택된 Shepherd formation 내부의 COMM_RANGE 연결을 따라
# FORM / PUSH / RELEASE 명령을 multi-hop으로 전달하고, 수신한 로봇에 해당 상태를 적용한다.
# =========================================================
# [UNVERIFIED] 기존 FORM/PUSH/RELEASE 및 heading 등 명령 relay. 관측 위치로
# Anchor-rooted 통신 BFS 후 formation 대상에 명령을 적용하고 수신 ID 집합을
# 반환한다. final_pdfs의 기존 motion mode 및 formation/dynamic 함수에서 호출.
# 현재 분산 FSM의 공통 Anchor/Neighbor broadcast와는 별도 구현이다.
def relay_backtracking_shepherd_command(
    observation: LocalObservation,
    robots_by_id: dict[int, environment.Robot],
    seed_id: int | None,
    formation_ids: set[int],
    branch_id: str,
    command: str,
    left_wall_range: float | None = None,
    right_wall_range: float | None = None,
    turn_yaw_by_id: dict[int, float] | None = None,
    target_ids: set[int] | None = None,
    command_seq: int | None = None,
) -> set[int]:

    # 관측된 통신 참여 로봇의 Anchor 기준 상대 위치
    local_position_by_id = {
        robot_id: local_position
        for robot_id, local_position in zip(
            observation.robot_ids,
            observation.relative_positions,
        )
        if (
            robot_id != observation.lidar_robot_id
            and robot_id in robots_by_id
        )
    }

    # Anchor와 직접 통신할 수 있는 1-Hop 로봇
    reachable_ids = {
        rid
        for rid, pos in local_position_by_id.items()
        if pos.length() <= environment.COMM_RANGE
    }

    frontier = set(reachable_ids)

    # NORMAL / SHEPHERD 구분 없이 전체 통신망으로 BFS
    while frontier:
        next_frontier = set()

        for source_id in frontier:
            source_pos = local_position_by_id[source_id]

            for candidate_id, candidate_pos in local_position_by_id.items():

                # 이미 명령을 수신한 로봇 제외
                if candidate_id in reachable_ids:
                    continue

                # 두 로봇이 직접 통신 가능한 경우
                if (
                    candidate_pos - source_pos
                ).length() <= environment.COMM_RANGE:

                    reachable_ids.add(candidate_id)
                    next_frontier.add(candidate_id)

        frontier = next_frontier

    # 기존 함수의 반환 계약 유지:
    # 전체 중계망이 아니라 formation 대상 중 수신한 ID 반환
    received = reachable_ids & formation_ids


    # 그룹 전체 모드 전환에는 기존 전원 수신 검사 유지
    if command in ("SET_RIGID", "SET_FLEXIBLE") and (
        received != formation_ids
        or any(
            robots_by_id[rid].role != "SHEPHERD"
            or robots_by_id[rid].role_branch != branch_id
            or getattr(
                robots_by_id[rid], "shepherd_mode", None
            ) != "PUSH"
            for rid in formation_ids
        )
    ):
        if ENABLE_SIMULATION_VERBOSE_LOG:
            print(
                "[ShepherdMotionCommandPending] "
                f"branch={branch_id} command={command} "
                f"missing={sorted(formation_ids - received)}"
            )
        return received

    # 개별 방향 명령은 수신한 유효한 Shepherd에게만 적용
    if command == "SET_TURN_DIRECTIONS":
        received = {
            rid for rid in received
            if (
                robots_by_id[rid].role == "SHEPHERD"
                and robots_by_id[rid].role_branch == branch_id
                and getattr(
                    robots_by_id[rid], "shepherd_mode", None
                ) == "PUSH"
            )
        }
    
    # Anchor가 전달한 Shepherd별 방향 명령 검증
    # RIGID/FLEXIBLE 이동 모드는 검사하지 않음
    if command == "SET_TURN_DIRECTIONS" and (
        turn_yaw_by_id is None
        or set(turn_yaw_by_id) != (set(formation_ids) if target_ids is None else set(target_ids))
        or not (set(formation_ids) if target_ids is None else set(target_ids)) <= formation_ids
        or any(not math.isfinite(yaw) for yaw in turn_yaw_by_id.values())
    ):
        if ENABLE_SIMULATION_VERBOSE_LOG:
            print(
                "[ShepherdTurnCommandPending] "
                f"branch={branch_id} "
                "reason=INVALID_DIRECTION_PAYLOAD"
            )
        return set()

    if command == "ALIGN_HEADING":
        requested_ids = (
            set(formation_ids)
            if target_ids is None
            else set(target_ids)
        )

        if (
            not requested_ids
            or not requested_ids <= formation_ids
            or turn_yaw_by_id is None
            or set(turn_yaw_by_id) != requested_ids
            or not requested_ids <= received
            or any(
                not math.isfinite(angle)
                for angle in turn_yaw_by_id.values()
            )
        ):
            if ENABLE_SIMULATION_VERBOSE_LOG:
                print(
                    "[HeadingAlignRejected] "
                    "invalid payload or unreachable target"
                )
            return set()
    
    # 실제로 명령을 실행할 로봇 선택
    # target_ids=None이면 기존 방식대로 수신 로봇 전체에 적용
    if target_ids is None:
        apply_ids = set(received)
    else:
        apply_ids = received & target_ids



    # 명령을 수신한 로봇 중 실제 대상에게만 적용
    for robot_id in apply_ids:
        robot = robots_by_id[robot_id]

        if command == "FORM":
            # Backtracking Shepherd로 전환하고 formation 형성 단계 시작
            robot.role = "SHEPHERD"
            robot.role_branch = branch_id
            robot.shepherd_mode = "FORM"
            robot.shepherd_motion_mode = None
            robot.shepherd_turn_yaw_deg = None

            # 개별 제어 상태 초기화
            robot.shepherd_control_state = "FORM"

            # Heading synchronization 초기화
            robot.shepherd_heading_ready = False
            robot.shepherd_target_heading_deg = None
            robot.shepherd_turn_command_deg = None
            robot.shepherd_heading_report_time = None
            robot.heading_turn_target_deg = None
            robot.shepherd_turn_finished = False
            robot.shepherd_heading_report_seq = -1

            # Corner 상태 초기화
            robot.shepherd_corner_arrived = False

            # Local SPH Recovery 초기화
            robot.shepherd_recovery_active = False
            robot.shepherd_recovery_duration = 0.0

            # Shepherd 전용 SPH Pressure 상태
            robot.shepherd_pressure_active = False

            # 과밀 + 정체 상태가 지속된 시간
            robot.shepherd_jam_duration = 0.0

            # 현재 Shepherd-only 밀도
            robot.shepherd_local_density = 0.0

            # 직전 이동에서 전방 벽에 막혔는지
            robot.shepherd_wall_blocked = False

            # 디버깅용 Pressure 가속도
            robot.shepherd_pressure_acceleration = pygame.Vector2()
            robot.shepherd_spacing_velocity = pygame.Vector2()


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
            if (
                robot.role != "SHEPHERD"
                or robot.role_branch != branch_id
                or not robot.shepherd_heading_ready
            ):
                continue

            robot.shepherd_mode = "PUSH"
            robot.shepherd_control_state = "PUSH"
            robot.shepherd_motion_mode = None

            robot.role_frozen = False
            robot.role_frozen_position = None


        elif command == "ALIGN_HEADING":
            if (
                robot.role != "SHEPHERD"
                or robot.role_branch != branch_id
            ):
                continue

            if command_seq is None:
                continue

            # 이미 처리한 명령은 다시 실행하지 않음
            if command_seq <= robot.heading_command_seq:
                continue

            turn_deg = float(turn_yaw_by_id[robot_id])

            robot.heading_command_seq = command_seq
            robot.shepherd_turn_command_deg = turn_deg

            robot.heading_turn_target_deg = wrap_heading_deg(
                robot.heading_deg + turn_deg
            )

            robot.shepherd_heading_ready = False
            robot.shepherd_control_state = "ALIGNING"
            robot.shepherd_turn_finished = False
            robot.shepherd_heading_report_seq = -1
            robot.shepherd_heading_report_time = None

            robot.velocity.update(0.0, 0.0)
            robot.acceleration.update(0.0, 0.0)
            robot.commanded_velocity.update(0.0, 0.0)
        
        elif command == "CORNER_HOLD":
            if (
                robot.role == "SHEPHERD"
                and robot.role_branch == branch_id
                and robot.shepherd_mode == "PUSH"
                and robot.shepherd_control_state in ("PUSH", "CORNER_HOLD")
            ):
                robot.shepherd_control_state = "CORNER_HOLD"

                robot.velocity.update(0.0, 0.0)
                robot.acceleration.update(0.0, 0.0)
                robot.commanded_velocity.update(0.0, 0.0)
                robot.observed_velocity.update(0.0, 0.0)

                robot.shepherd_spacing_velocity.update(0.0, 0.0)
                robot.shepherd_pressure_active = False
        
        elif command == "RESUME_PUSH":
            if (
                robot.role == "SHEPHERD"
                and robot.role_branch == branch_id
                and robot.shepherd_heading_ready
            ):
                robot.shepherd_control_state = "PUSH"
                robot.shepherd_mode = "PUSH"

                robot.shepherd_corner_arrived = False
                robot.shepherd_recovery_active = False
                robot.shepherd_pressure_active = False
                robot.shepherd_spacing_velocity.update(0.0, 0.0)

        elif command == "LOCAL_SPH_RECOVERY":
            if (
                robot.role == "SHEPHERD"
                and robot.role_branch == branch_id
                and robot.shepherd_mode == "PUSH"
                and robot.shepherd_control_state == "PUSH"
            ):
                robot.shepherd_control_state = "LOCAL_SPH_RECOVERY"
                robot.shepherd_recovery_active = True
                robot.shepherd_recovery_duration = 0.0

                robot.shepherd_spacing_velocity.update(0.0, 0.0)

        elif command == "SET_FLEXIBLE":
            if (robot.role == "SHEPHERD"
                    and robot.role_branch == branch_id
                    and robot.shepherd_mode == "PUSH"):
                robot.shepherd_motion_mode = "FLEXIBLE"

        elif command == "SET_TURN_DIRECTIONS":
            # Anchor-selected heading; robot does not autonomously choose old/new segment.
            robot.shepherd_turn_yaw_deg = float(turn_yaw_by_id[robot_id])

        elif command == "SET_RIGID":
            if (robot.role == "SHEPHERD"
                    and robot.role_branch == branch_id
                    and robot.shepherd_mode == "PUSH"):
                # 이 시점의 실제 로봇 위치를 유지한다. 기존 대형 복원은 하지 않는다.
                robot.shepherd_motion_mode = "RIGID"
                robot.shepherd_turn_yaw_deg = None

        elif command == "RELEASE":
            # Backtracking 종료 후 Shepherd 역할을 해제하고 NORMAL로 복귀
            release_robot_to_normal(robot)

    # 명령을 실제로 수신한 formation robot 수와 ID 출력
    if ENABLE_SIMULATION_VERBOSE_LOG:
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
# [UNVERIFIED] 기존 formation 시작: 유효 종료 이벤트를 요구하고 FORM relay가
# formation 전원에게 도달하면 True. final_pdfs BACKTRACK_WAIT_SHEPHERD에서 호출.
def start_backtracking_shepherd_formation(
    observation: LocalObservation,
    formation_ids: set[int],
    robots_by_id: dict[int, environment.Robot],
    seed_id: int | None,
    branch_id: str,
    event_valid: bool,
) -> bool:

    # VISITED Marker / Dead-end 등 유효한 탐색 종료 이벤트가 아니면 Backtracking 시작 거부
    if not event_valid:
        simulation_event(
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
        if ENABLE_SIMULATION_VERBOSE_LOG:
            print(
                "[BacktrackingFormationRelayIncomplete] "
                f"branch={branch_id} "
                f"received={len(received_ids)} "
                f"required={len(formation_ids)}"
            )
        return False

    # formation 전체에 FORM 명령 전달이 완료되었음을 기록
    if ENABLE_SIMULATION_VERBOSE_LOG:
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
# [UNVERIFIED] 기존 PUSH의 벽 검사: 속도×dt를 return yaw로 변환한 다음 위치가
# walkable이 아닌 PUSH Shepherd ID 집합을 반환한다. detach 및 기존 mode가 호출.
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
# [UNVERIFIED] 기존 rigid wall detach: forward blocker 및 LiDAR 양옆 여유를
# 사용해 잠근 횡방향으로 그룹을 이동하고 (완료, 차단 ID, 방향)을 반환한다.
# final_pdfs 기존 detach 단계에서 호출하며 개별 분산 Following은 사용하지 않는다.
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

    # formation 전체가 동일한 lateral delta로 이동 가능한지 미리 검사
    group_can_move = all(
        physical_is_walkable(
            robots_by_id[robot_id].position + world_detach_delta,
            robots_by_id[robot_id].radius,
        )
        for robot_id in active_ids
    )

    # 한 대라도 이동할 수 없다면 현재 방향을 유지한 채 detach 실패 반환
    if not group_can_move:
        if ENABLE_SIMULATION_VERBOSE_LOG:
            role_debug(
                "backtrack-detach-no-room",
                (
                    "[BacktrackDetachNoRoom] "
                    f"direction={chosen_direction} blocked_ids={sorted(blocked_ids)} "
                    f"left_room={minimum_left_room:.3f} right_room={minimum_right_room:.3f}"
                ),
            )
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
    if ENABLE_SIMULATION_VERBOSE_LOG:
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
# [UNVERIFIED] 기존 RIGID PUSH: 대상·복귀 yaw·dt로 그룹 이동과 NORMAL 접촉
# 가속도를 계산해 ID별 벡터 dict를 반환한다. 저장소 Python 호출 지점 미확인.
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

    # RIGID 명령을 받은 PUSH Shepherd만 강체 이동
    active_ids = [
        robot_id for robot_id in shepherd_ids
        if robots_by_id[robot_id].role == "SHEPHERD"
        and getattr(robots_by_id[robot_id], "shepherd_mode", None) == "PUSH"
        and getattr(robots_by_id[robot_id], "shepherd_motion_mode", None) == "RIGID"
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
    if ENABLE_SIMULATION_VERBOSE_LOG:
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


# [UNVERIFIED] 기존 개별 PUSH 보조: Shepherd ID와 Robot 사전으로 반경 h 내
# spiky kernel 기여를 합산한 ID별 밀도 dict를 반환한다. update_individual이 호출.
def compute_shepherd_local_densities(
    shepherd_ids,
    robots_by_id,
):
    h = shepherd_sph_h()
    densities = {}

    for rid in shepherd_ids:
        robot_i = robots_by_id[rid]

        # 현재 Shepherd 자신의 밀도 기여
        rho = environment.spiky_kernel(0.0, h)

        for other_id in shepherd_ids:
            if other_id == rid:
                continue

            robot_j = robots_by_id[other_id]

            # Shepherd 간 상대 거리
            distance = (
                robot_i.position - robot_j.position
            ).length()

            if distance <= h:
                rho += environment.spiky_kernel(
                    distance, h
                )

        densities[rid] = rho

    return densities



# =========================================================
# Shepherd SPH: 동일한 상호작용 반경을 밀도/압력 계산에 사용
# NORMAL의 smoothing length는 변경하지 않음
# =========================================================
# [UNVERIFIED] 기존 Shepherd SPH 지지 반경: min(일반 smoothing length,
# 설정 비율×max(직경, 대형 간격)). 밀도·압력·개별 PUSH 계산에서 사용한다.
def shepherd_sph_h() -> float:
    spacing = max(
        2.0 * environment.ROBOT_RADIUS,
        environment.GRID_SPACING * BACKTRACK_SHEPHERD_SPACING_RATIO,
    )
    return min(
        environment.SMOOTHING_LENGTH,
        SHEPHERD_SPH_SUPPORT_RADIUS_RATIO * spacing,
    )


# =========================================================
# 기존 Shepherd 전용 압력 계산 (공통 SPH 재사용 이후 호출되지 않음)
# =========================================================
# [UNVERIFIED] 이전 Shepherd 전용 압력 가속도 계산. ID·밀도·기준 밀도에서
# 압력과 이웃 간 힘을 계산한다. 저장소 Python 호출 지점은 확인되지 않았다.
def compute_shepherd_pressure_accelerations(
    shepherd_ids,
    robots_by_id,
    densities,
    reference_density,
):
    h = shepherd_sph_h()
    pressures = {}

    # 1. Shepherd별 Pressure 계산
    for rid in shepherd_ids:
        rho = densities[rid]

        ratio = rho / max(
            reference_density,
            environment.EPSILON,
        )

        pressure = (
            environment.PRESSURE_GAIN
            * rho
            * (
                ratio ** environment.STIFFNESS_EXPONENT
                - 1.0
            )
        )

        # 양압(분산)과 음압(결집)을 모두 허용
        pressures[rid] = pressure

    accelerations = {}

    # 2. Shepherd별 Pressure 가속도 계산
    for rid in shepherd_ids:
        robot_i = robots_by_id[rid]
        pressure_acc = pygame.Vector2()

        # 주변 Shepherd와의 Pressure 계산
        for other_id in shepherd_ids:
            if other_id == rid:
                continue

            robot_j = robots_by_id[other_id]

            r_ij = (
                robot_i.position - robot_j.position
            )

            distance_sq = r_ij.length_squared()

            if (
                distance_sq <= environment.EPSILON
                or distance_sq > h * h
            ):
                continue

            gradient = environment.spiky_gradient(
                r_ij, h
            )

            rho_i = max(
                densities[rid],
                environment.EPSILON,
            )

            rho_j = max(
                densities[other_id],
                environment.EPSILON,
            )

            coefficient = (
                pressures[rid] / (rho_i ** 2)
                + pressures[other_id] / (rho_j ** 2)
            )

            pressure_acc += (
                -coefficient * gradient
            )

        # Pressure 가속도 크기 제한
        accelerations[rid] = environment.limit_vector(
            pressure_acc,
            environment.SPH_PRESSURE_FORCE_LIMIT,
        )

    return accelerations





# [UNVERIFIED] 기존 개별 PUSH: 대상 ID, Robot 사전, 복귀 yaw, dt로 밀도와
# 간격 보정을 계산하고 벽/로봇 검사 하에 움직인다. 접촉 가속도 dict, 이동 수,
# 차단 수를 반환한다. final_pdfs의 기존 PUSH·복귀 mode에 호출이 남아 있다.
def update_individual_shepherd_push(
    shepherd_ids: list[int],
    robots_by_id: dict[int, environment.Robot],
    return_yaw_deg: float,
    dt: float,
) -> tuple[dict[int, pygame.Vector2], int, int]:
    """Push along Anchor heading while continuously regulating Shepherd density.

    Signed SPH pressure disperses dense Shepherds and attracts sparse neighbors.
    Wall and robot collision checks limit actual movement.
    """
    contacts: dict[int, pygame.Vector2] = {}
    active_ids = [
        rid for rid in shepherd_ids
        if rid in robots_by_id
        and robots_by_id[rid].role == "SHEPHERD"
        and getattr(robots_by_id[rid], "shepherd_mode", None) == "PUSH"
    ]

    push_ids = [
        rid for rid in active_ids
        if getattr(
            robots_by_id[rid],
            "shepherd_control_state",
            "PUSH",
        ) == "PUSH"
    ]

    hold_ids = [
        rid for rid in active_ids
        if getattr(
            robots_by_id[rid],
            "shepherd_control_state",
            "PUSH",
        ) == "CORNER_HOLD"
    ]

    recovery_ids = [
        rid for rid in active_ids
        if getattr(
            robots_by_id[rid],
            "shepherd_control_state",
            "PUSH",
        ) == "LOCAL_SPH_RECOVERY"
    ]

    speed = BACKTRACK_PUSH_SPEED_RATIO * environment.INITIAL_SAFE_MAX_SPEED
    if speed <= environment.EPSILON or dt <= 0.0:
        return contacts, 0, len(active_ids)

    # =====================================================
    # Shepherd 전용 SPH Pressure 계산
    # 모든 Shepherd가 이동하기 전에 한 번 계산
    # =====================================================

    # 1. Shepherd 간 현재 밀도 계산
    densities = compute_shepherd_local_densities(
        active_ids,
        robots_by_id,
    )

    # 2. Shepherd 목표 간격에 따른 기준 밀도
    target_spacing = max(
        2.0 * environment.ROBOT_RADIUS,
        environment.GRID_SPACING
        * BACKTRACK_SHEPHERD_SPACING_RATIO,
    )

    # 소규모 Shepherd cohort에 맞는 목표 밀도.
    # 기존 무한 2D 격자 기준값은 소수 로봇의 실제 밀도보다 과도하게 큼.
    h = shepherd_sph_h()
    expected_neighbors = min(
        SHEPHERD_SPH_EQUILIBRIUM_NEIGHBORS,
        max(0, len(active_ids) - 1),
    )
    reference_density = (
        environment.spiky_kernel(0.0, h)
        + expected_neighbors * environment.spiky_kernel(target_spacing, h)
    )
    reference_density = max(reference_density, environment.EPSILON)

    # 모든 Shepherd의 밀도는 계산하되,
    # SPH 이동은 Anchor가 Recovery를 승인한 로봇에만 적용한다.
    for rid in active_ids:
        robot = robots_by_id[rid]

        robot.shepherd_local_density = densities[rid]

        robot.shepherd_pressure_active = (
            robot.shepherd_control_state
            == "LOCAL_SPH_RECOVERY"
        )

        # jam_duration은 여기서 초기화하지 않는다.
        # 실제 정체 판정 로직에서 누적/초기화한다.

    # NORMAL과 동일한 SPH 압력식 + pressure/viscosity force 함수를 재사용.
    # 단, Shepherd끼리만 계산하고 기존 Shepherd 목표 밀도와 h는 유지한다.
    active_shepherds = [robots_by_id[rid] for rid in active_ids]
    for rid in active_ids:
        robots_by_id[rid].density = densities[rid]
    environment.compute_pressures(active_shepherds, reference_density)
    shepherd_grid = environment.build_physics_grid(active_shepherds)
    compute_sph_only_forces(
        active_shepherds,
        shepherd_grid,
        reference_density,
        smoothing_length=h,
    )
    pressure_accelerations = {
        rid: robots_by_id[rid].acceleration.copy()
        for rid in active_ids
    }

    moved = 0
    blocked = 0
    block_causes = {"NO_HEADING": 0, "WALL": 0,
                    "SHEPHERD": 0, "NORMAL": 0, "OTHER": 0}
    blocked_samples = []

    def safe_step(robot, requested_delta, stage, push_direction=None):
        """Collision-limited single stage, returning (actual_delta, fraction, causes).

        Only the PUSH stage transfers contact acceleration to NORMAL robots.
        An already touching robot blocks further penetration, not separation.
        """
        origin = robot.position.copy()
        delta_sq = requested_delta.length_squared()
        if delta_sq <= 1e-18:
            return pygame.Vector2(), 1.0, set()

        fraction = 1.0
        causes = set()

        # Wall: move only as far as the endpoint remains walkable.
        if not physical_is_walkable(origin + requested_delta, robot.radius):
            causes.add("WALL")
            low, high = 0.0, 1.0
            for _ in range(14):
                mid = (low + high) * 0.5
                if physical_is_walkable(origin + requested_delta * mid, robot.radius):
                    low = mid
                else:
                    high = mid
            fraction = min(fraction, low)

        for other_id, other in robots_by_id.items():
            if other_id == robot.robot_id:
                continue
            offset = origin - other.position
            min_distance = robot.radius + other.radius
            c = offset.length_squared() - min_distance ** 2
            approach = offset.dot(requested_delta)

            if c <= 0.0:
                # When already touching/overlapping, permit only a separating move.
                hit_fraction = 0.0 if approach < -1e-12 else None
            elif approach < 0.0:
                discriminant = 4.0 * (approach * approach - delta_sq * c)
                if discriminant < 0.0:
                    hit_fraction = None
                else:
                    hit_fraction = (
                        -approach - 0.5 * math.sqrt(discriminant)
                    ) / delta_sq
                    if not (0.0 <= hit_fraction <= 1.0):
                        hit_fraction = None
            else:
                hit_fraction = None

            if hit_fraction is None or hit_fraction > fraction:
                continue

            causes.add(other.role if other.role in ("NORMAL", "SHEPHERD") else "OTHER")
            if stage == "PUSH" and other.role == "NORMAL" and push_direction is not None:
                contact_direction = other.position - origin
                if contact_direction.length_squared() > environment.EPSILON:
                    contact_direction = contact_direction.normalize()
                else:
                    contact_direction = push_direction.copy()
                if contact_direction.dot(push_direction) > 0.0:
                    contact_force = (
                        contact_direction
                        * (BACKTRACK_CONTACT_ACCEL_RATIO * environment.MAX_ACCELERATION)
                    )
                    contacts[other_id] = (
                        contacts.get(other_id, pygame.Vector2()) + contact_force
                    )
            fraction = min(fraction, max(0.0, hit_fraction - 1e-4))

        actual_delta = requested_delta * fraction
        robot.position.update(origin + actual_delta)
        return actual_delta, fraction, causes

    for rid in active_ids:
        robot = robots_by_id[rid]
        old = robot.position.copy()
        robot.previous_position.update(old)


        # ---------------------------------------------
        # Shepherd 개별 이동 상태
        # ---------------------------------------------
        control_state = getattr(
            robot,
            "shepherd_control_state",
            None,
        )

        if control_state in (
            "CORNER_HOLD",
            "ALIGNING",
            "FAULT",
        ):
            # 이 상태에서는 병진 이동하지 않는다.
            robot.velocity.update(0.0, 0.0)
            robot.observed_velocity.update(0.0, 0.0)
            robot.commanded_velocity.update(0.0, 0.0)
            robot.acceleration.update(0.0, 0.0)

            robot.shepherd_spacing_velocity.update(0.0, 0.0)
            robot.shepherd_pressure_active = False

            # 이 로봇의 SPH 및 PUSH 이동을 모두 건너뛴다.
            continue

        if control_state not in (
            "PUSH",
            "LOCAL_SPH_RECOVERY",
        ):
            # 미정렬 또는 미승인 상태라면 이동하지 않는다.
            robot.velocity.update(0.0, 0.0)
            robot.observed_velocity.update(0.0, 0.0)
            robot.commanded_velocity.update(0.0, 0.0)
            robot.acceleration.update(0.0, 0.0)
            continue

        # Anchor가 개별 방향을 설정한 경우 우선 사용.
        # 그 외에는 Anchor의 공통 복귀 방향(기존 함수 인수)을 사용.
        commanded_yaw = getattr(robot, "shepherd_turn_yaw_deg", None)
        if commanded_yaw is None:
            commanded_yaw = return_yaw_deg

        if commanded_yaw is None or not math.isfinite(commanded_yaw):
            blocked += 1
            if ENABLE_SIMULATION_VERBOSE_LOG:
                block_causes["NO_HEADING"] += 1
                if len(blocked_samples) < 5:
                    blocked_samples.append((rid, "NO_HEADING"))
            robot.velocity.update(0.0, 0.0)
            robot.observed_velocity.update(0.0, 0.0)
            robot.commanded_velocity.update(0.0, 0.0)

            robot.shepherd_wall_blocked = False
            robot.shepherd_jam_duration = 0.0
            robot.shepherd_pressure_active = False
            robot.shepherd_pressure_acceleration = pygame.Vector2()
            robot.shepherd_spacing_velocity = pygame.Vector2()
            robot.acceleration.update(0.0, 0.0)
            continue

        direction = anchor_local_to_world(
            pygame.Vector2(1.0, 0.0),
            commanded_yaw,
        ).normalize()

        # Anchor가 지시한 원래 Push 속도
        push_velocity = direction * speed

        # Pressure 적용 전, 원래 Push 방향의 벽 막힘 검사
        robot.shepherd_wall_blocked = (
            not physical_is_walkable(
                old + push_velocity * dt,
                robot.radius,
            )
        )

        pressure_acc = pressure_accelerations.get(
            rid, pygame.Vector2()
        )

        spacing_velocity = pygame.Vector2()
        spacing_delta = pygame.Vector2()
        spacing_causes = set()
        spacing_fraction = 1.0

        blocked_axes = {
            "x": False,
            "y": False,
        }

        if control_state == "LOCAL_SPH_RECOVERY":
            robot.shepherd_recovery_duration += dt
            spacing_velocity = getattr(
                robot,
                "shepherd_spacing_velocity",
                pygame.Vector2(),
            ).copy()

            spacing_velocity *= max(
                0.0,
                1.0 - SHEPHERD_SPH_DAMPING * dt,
            )

            spacing_velocity += (
                SHEPHERD_SPH_GAIN * pressure_acc * dt
            )

            spacing_velocity = environment.limit_vector(
                spacing_velocity,
                SHEPHERD_SPH_MAX_CORRECTION_RATIO
                * environment.INITIAL_SAFE_MAX_SPEED,
            )

            spacing_request = spacing_velocity * dt

            spacing_delta, blocked_axes, spacing_causes = (
                move_sph_by_axes(
                    robot,
                    spacing_request,
                    collision_step=lambda target, delta:
                        safe_step(target, delta, "SPH"),
                )
            )

            if spacing_request.length_squared() > 1e-18:
                spacing_fraction = min(
                    1.0,
                    spacing_delta.length()
                    / spacing_request.length(),
                )

        robot.shepherd_spacing_velocity = spacing_velocity


        

        # Stage 2: retain Anchor's commanded Backtracking direction.
        # Limit this stage by the remaining speed budget for this substep.
        speed_budget = max(
            0.0,
            environment.INITIAL_SAFE_MAX_SPEED * dt - spacing_delta.length(),
        )
        # Recovery 중에는 Push를 중단하고 SPH 완화만 수행
        if control_state == "PUSH":
            push_request = push_velocity * dt

            if push_request.length() > speed_budget > 0.0:
                push_request.scale_to_length(speed_budget)

            elif speed_budget <= 0.0:
                push_request = pygame.Vector2()

        else:
            push_request = pygame.Vector2()
        

        push_delta, push_fraction, push_causes = safe_step(
            robot, push_request, "PUSH", direction
        )
        actual_delta = spacing_delta + push_delta
        actual_velocity = actual_delta / dt
        reasons = spacing_causes | push_causes

        robot.velocity.update(actual_velocity)
        robot.observed_velocity.update(actual_velocity)
        robot.commanded_velocity.update(
            push_velocity
            if control_state == "PUSH"
            else spacing_velocity
        )
        robot.shepherd_pressure_acceleration = pressure_acc.copy()

        if densities[rid] > reference_density and (
            spacing_fraction < 0.999 or push_fraction < 0.999
        ):
            if ENABLE_SIMULATION_VERBOSE_LOG:
                print(
                    "[SPHSplitDebug] "
                    f"id={rid} ratio={densities[rid] / reference_density:.2f} "
                    f"sph={spacing_velocity.length():.3f} "
                    f"spacing_fraction={spacing_fraction:.3f} "
                    f"wall_x={blocked_axes['x']} wall_y={blocked_axes['y']} "
                    f"push_fraction={push_fraction:.3f} "
                    f"actual={actual_velocity.length():.3f} "
                    f"reasons={sorted(reasons)}"
                )

        # Shepherd는 별도 이동 제어를 사용하므로
        # 일반 SPH 가속도는 초기화
        robot.acceleration.update(0.0, 0.0)

        if actual_delta.length_squared() > 1e-12:
            moved += 1
        else:
            blocked += 1
            if ENABLE_SIMULATION_VERBOSE_LOG:
                for reason in reasons or {"OTHER"}:
                    block_causes[reason] += 1
                if len(blocked_samples) < 5:
                    blocked_samples.append((rid, ",".join(sorted(reasons)) or "UNKNOWN"))


    if ENABLE_SIMULATION_VERBOSE_LOG:
        role_debug(
            "flexible-corner-push",
            f"[FlexibleCornerPush] moved={moved} blocked={blocked} "
            f"total={len(active_ids)} return_yaw={return_yaw_deg:.2f}",
        )
    if blocked == len(active_ids) and active_ids:
        if ENABLE_SIMULATION_VERBOSE_LOG:
            role_debug(
                "flexible-corner-block-causes",
                f"[FlexibleCornerBlockCauses] causes={block_causes} samples={blocked_samples}",
            )
    return contacts, moved, blocked


# [UNVERIFIED] FINAL_BASE_PUSH 분기에서 호출: 대상 SHEPHERD를 기준 yaw의
# local -x로 0.35×안전 최대속도만큼 이동시키며 다음 위치 벽 검사를 한다.
# 반환값은 없다. 현재 실험 미실행이 향후 Base 복귀 경로의 삭제 근거는 아니다.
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
# [UNVERIFIED] 기존 PRESSURE_PUSH의 흐름 평가: 관측 속도와 Shepherd 위치,
# 통로 폭으로 NORMAL 역류 비율·속도를 측정해 완료 여부와 통계를 반환한다.
# 별도의 목표 힘을 NORMAL에 부여하지 않는다. Main Loop의 해당 분기에서 호출.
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
# [UNVERIFIED] 기존 PUSH 준비: chain 전체에 PUSH relay 후 역할·mode·제어
# 상태까지 확인하여 bool 반환. 저장소 Python 호출 지점은 확인되지 않았다.
def prepare_backtracking_shepherd_push(
    observation: LocalObservation,
    chain_order: list[int],
    robots_by_id: dict[int, environment.Robot],
    seed_id,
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

    all_received = (
        received_ids == formation_ids
        and all(
            robots_by_id[rid].role == "SHEPHERD"
            and robots_by_id[rid].shepherd_mode == "PUSH"
            and robots_by_id[rid].shepherd_control_state == "PUSH"
            for rid in formation_ids
        )
    )

    # 한 대라도 PUSH 명령을 받지 못했다면 Pressure Push 시작 보류
    if not all_received:
        if ENABLE_SIMULATION_VERBOSE_LOG:
            print(
                "[BacktrackingPushRelayIncomplete] "
                f"branch={active_branch_id} "
                f"received={len(received_ids)} "
                f"required={len(formation_ids)}"
            )
        return False

    # formation 전체가 PUSH mode로 전환되어 실제 물리적 밀기 준비 완료
    simulation_event(
        "[BacktrackingShepherdReadyForPush] "
        f"branch={active_branch_id} "
        f"seed={seed_id} "
        f"count={len(chain_order)}"
    )

    return True


# Shepherd - Release to Normal
# 역할을 마친 Shepherd를 NORMAL로 복귀시키고,
# 기존 Shepherd 역할 및 motion state를 모두 초기화한다.
# [SHARED] Robot을 NORMAL로 전환하고 기존 Shepherd·고정·운동 상태를 초기화;
# 반환값은 None이다. release_shepherd_group, 기존 명령/timeout, corridor trim,
# final_pdfs의 최종 Marker/Shepherd 해제에서 호출한다. FSM의 동적 해제는
# Robot.update_state()에서 역할을 바꾸고 Parent를 지우며 이 함수를 호출하지
# 않으므로 여기의 전체 상태·속도 초기화와 동일하지 않다.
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
    robot.shepherd_motion_mode = None
    robot.shepherd_turn_yaw_deg = None

    robot.shepherd_control_state = None
    robot.shepherd_heading_ready = False
    robot.shepherd_target_heading_deg = None
    robot.shepherd_turn_command_deg = None
    robot.heading_turn_target_deg = None
    robot.heading_command_seq = -1  
    robot.shepherd_heading_report_time = None
    robot.shepherd_turn_finished = False
    robot.shepherd_heading_report_seq = -1

    robot.shepherd_corner_arrived = False
    robot.shepherd_recovery_active = False
    robot.shepherd_recovery_duration = 0.0

    # Shepherd Pressure 상태 초기화
    robot.shepherd_pressure_active = False
    robot.shepherd_jam_duration = 0.0
    robot.shepherd_local_density = 0.0
    robot.shepherd_wall_blocked = False
    robot.shepherd_pressure_acceleration = pygame.Vector2()
    robot.shepherd_spacing_velocity = pygame.Vector2()

    # 이전 Shepherd 동작이 NORMAL 움직임에 남지 않도록 motion state 초기화
    robot.velocity.update(0.0, 0.0)
    robot.acceleration.update(0.0, 0.0)
    robot.filtered_acceleration.update(0.0, 0.0)
    robot.commanded_velocity.update(0.0, 0.0)
    robot.observed_velocity.update(0.0, 0.0)


# Shepherd Group - Release to Normal
# 지정된 Shepherd 그룹 전체를 NORMAL로 복귀시키고,
# Shepherd 동작을 제거하여 이후 다시 SPH에 따라 움직이도록 한다.
# [SHARED] ID 집합과 Robot 사전에서 실제 SHEPHERD인 대상만 개별 해제한다.
# dfs_logic.open_selected_branch() 및 final_pdfs의 FINALIZE_BRANCH_RETURN에서
# 호출한다. 개별 FSM의 매 갱신 동적 해제와 달리 지정 집합에 일괄 적용한다.
def release_shepherd_group(
    robot_ids: set[int],
    robots_by_id: dict[int, environment.Robot],
) -> None:
    for robot_id in robot_ids:
        robot = robots_by_id.get(robot_id)
        if robot is not None and robot.role == "SHEPHERD":
            release_robot_to_normal(robot)


# [UNVERIFIED] Branch 입구 기준 축·횡축 투영으로 내부 잔류 NORMAL과 지정
# Backtracking ID를 계산해 (완료, NORMAL 목록, 대상 목록)을 반환한다. 완료는
# 대상 목록이 비었는지만 검사한다. WAIT_SWARM_RETURN 및 side merge에서 호출;
# 실험 미실행은 Junction 복귀 단계가 불필요하다는 뜻이 아니다.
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
# [UNVERIFIED] 관측 로봇이 Base 깊이·통로 폭 조건을 모두 만족하는지 bool로
# 반환한다. FINAL_BASE_PUSH에 호출이 남아 있으며 향후 Base 복귀에서 쓰일 수
# 있으나 현재 실행 도달성은 확인되지 않았다.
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


# [UNVERIFIED] 기존 Anchor-rooted 모집: 후방 NORMAL의 직접 연결 밀도와 통로
# 폭 기준 인원으로 k를 FIXED/INVERSE/PROPORTIONAL 정책에 따라 선택하고
# COMM_RANGE BFS를 수행한다. (ID 집합, 층, k, 밀도)를 반환한다. final_pdfs의
# BACKTRACK_WAIT_SHEPHERD 호출은 남아 있으나 현재 분산 Hop 경로는 아니다.
def collect_backtracking_anchor_adaptive_hop(
    observation: LocalObservation,
    robots_by_id: dict[int, environment.Robot],
    corridor_width: float,
    policy: str = "INVERSE",
    fixed_k: int = 2,
    max_k: int = 3,
) -> tuple[set[int], list[set[int]], int, float]:
    """Anchor Root(Hop 0)에서 후방 NORMAL을 Adaptive k-Hop BFS로 모집.

    밀도 임계값은 잠정 실험 가설: 직접 통신 가능한 NORMAL 수가
    통로 폭에서 유도한 required_count 미만/2배 이상인지 비교.
    반환: (cohort_ids, [빈 Hop0, Hop1, ...], selected_k, density).
    """
    if max_k < 1:
        raise ValueError("max_k must be >= 1")
    positions = dict(zip(observation.robot_ids, observation.relative_positions))
    eligible = {
        rid: pos for rid, pos in positions.items()
        if rid != observation.lidar_robot_id
        and rid in robots_by_id
        and robots_by_id[rid].role == "NORMAL"
        and pos.x < -environment.ROBOT_RADIUS
    }
    direct = {
        rid for rid, pos in eligible.items()
        if pos.length() <= environment.COMM_RANGE
    }
    # Anchor 뒤쪽 반원 영역 기준 관측 밀도: 시험용 단순 근사.
    area = 0.5 * math.pi * environment.COMM_RANGE ** 2
    density = len(direct) / area if area > 0 else 0.0
    required_count = required_backtracking_crowd_count(corridor_width)
    low_density = required_count / area if area > 0 else 0.0
    high_density = 2 * required_count / area if area > 0 else 0.0
    if policy == "FIXED":
        selected_k = fixed_k
    elif policy == "INVERSE":
        selected_k = 3 if density < low_density else (1 if density >= high_density else 2)
    elif policy == "PROPORTIONAL":
        selected_k = 1 if density < low_density else (3 if density >= high_density else 2)
    else:
        raise ValueError(f"Unknown Adaptive Hop policy: {policy}")
    selected_k = min(max(1, selected_k), max_k)

    # Layer 0은 Anchor 자체이므로 NORMAL ID가 없다.
    layers: list[set[int]] = [set()]
    visited = set()
    frontier = set(direct)
    for depth in range(1, selected_k + 1):
        layer = frontier - visited
        layers.append(layer)
        visited.update(layer)
        frontier = {
            rid for rid, pos in eligible.items()
            if rid not in visited and any(
                (pos - eligible[src]).length() <= environment.COMM_RANGE
                for src in layer
            )
        }

    if ENABLE_SIMULATION_VERBOSE_LOG:
        print(
            "[AnchorAdaptiveHop] "
            f"policy={policy} density={density:.6f} "
            f"low_threshold={low_density:.6f} high_threshold={high_density:.6f} "
            f"required_count={required_count} selected_k={selected_k} "
            f"hop_counts={[len(layer) for layer in layers]} total={len(visited)}"
        )
    return visited, layers, selected_k, density




# [UNVERIFIED] 기존 중앙집중식 관측 그래프 BFS: Anchor 직접 연결을 1로 하고
# 거리 <= COMM_RANGE인 관측 로봇 전체로 확장해 ID별 최소 Hop dict를 반환한다.
# 기존 dynamic 역할 전환과 Main Loop에 호출이 있다. 개별 메시지 계산과 다르다.
def compute_runtime_anchor_hops(
    observation: LocalObservation,
    robots_by_id: dict[int, environment.Robot],
    active_branch_id: str,
) -> dict[int, int]:
    """Anchor 기준 전체 통신 그래프에서 최소 Hop 수를 계산한다.

    관측된 모든 통신 참여 로봇을 역할과 관계없이 포함한다.
    로봇의 역할과 위치는 변경하지 않는다.
    """

    # 1. 현재 Anchor 기준 상대 위치를 ID별로 저장
    positions = dict(zip(
        observation.robot_ids,
        observation.relative_positions,
    ))

    # 2. BFS에 참여할 로봇 선택
    eligible = {}

    for rid, pos in positions.items():

        # Anchor 자신 또는 존재하지 않는 로봇 제외
        if rid == observation.lidar_robot_id or rid not in robots_by_id:
            continue

        # robot = robots_by_id[rid]

        # Anchor를 제외한 관측 가능한 로봇은 역할과 관계없이
        # 통신 중계 그래프에 참여할 수 있다.
        eligible[rid] = pos

    # 3. Anchor와 직접 통신 가능한 로봇을 Hop 1로 설정
    hops = {}

    frontier = [
        rid for rid, pos in eligible.items()
        if pos.length() <= environment.COMM_RANGE
    ]

    for rid in frontier:
        hops[rid] = 1

    # 4. BFS를 이용하여 Hop 2, 3, ... 계산
    depth = 1

    while frontier:
        next_frontier = []

        for source_id in frontier:
            source_pos = eligible[source_id]

            for rid, pos in eligible.items():

                # 이미 최소 Hop을 계산한 로봇 제외
                if rid in hops:
                    continue

                # 로봇 간 통신 가능 여부 검사
                if (
                    pos - source_pos
                ).length() <= environment.COMM_RANGE:

                    hops[rid] = depth + 1
                    next_frontier.append(rid)

        frontier = next_frontier
        depth += 1

    # 5. 현재 Anchor 기준 로봇별 최소 Hop 반환
    return hops

# =========================================================
# Local Anchor Hop Calculation
# =========================================================

# [UNVERIFIED] Anchor 관측 이웃 전체를 한 곳에서 거리 BFS한다. 입력은 Anchor
# 관측과 comm_range, 반환은 Anchor=0을 포함한 ID별 Hop dict. 호출 지점 미확인.
def compute_local_anchor_hops(
    observation,
    comm_range,
):

    # Anchor 관측 범위 내 로봇의 상대 위치
    positions = {
        neighbor.robot_id: neighbor.relative_position
        for neighbor in observation.neighbors
    }

    # Anchor 자신은 Hop 0
    hops = {
        observation.anchor_id: 0
    }

    # Anchor Local Coordinate의 원점
    positions[observation.anchor_id] = (
        pygame.Vector2(0, 0)
    )

    # BFS 시작
    frontier = [observation.anchor_id]

    while frontier:

        next_frontier = []

        for source_id in frontier:

            source_position = positions[source_id]

            for robot_id, position in positions.items():

                # 이미 방문한 로봇 제외
                if robot_id in hops:
                    continue

                # 두 로봇 사이의 상대 거리
                distance = (
                    position - source_position
                ).length()


                # 통신 가능 범위 확인
                if distance > comm_range:
                    continue

                # 이전 로봇의 Hop + 1
                hops[robot_id] = (
                    hops[source_id] + 1
                )

                next_frontier.append(robot_id)

        frontier = next_frontier

    return hops


# =========================================================
# Distributed Individual Anchor Hop Calculation
# =========================================================

# [CURRENT] Robot.update_distributed_hop()이 현재 session/sequence와 timeout을
# 통과한 이웃 메시지를 전달한다. 반환 (자신의 Hop, Hop Parent ID 또는 None).
# Anchor 자체는 논리적 root Hop 0이며 이 함수가 Anchor의 상태를 설정하지는
# 않는다. 직접 통신 연결이면 관측 가시성과 무관하게 (1, None)을 반환한다.
# 그렇지 않으면 유한하고 1 이상인 정수 Hop의 이웃만 후보로 삼는다. 메시지
# 시간·세션 검사는 호출 측 책임이다. 최소 (hop, sender_id)를 택해 그 이웃을
# Hop Parent로 저장하고 자신은 hop+1; 후보가 없으면 (inf, None)으로 연결 없음.
# 예: 이웃 Hop이 2, 3이면 자신의 Hop은 3이다. 같은 최소 Hop이면 작은 ID 우선.
# Hop Parent는 통신 경로용이며 Following Parent는 감지 이웃과 이전 Parent 유지
# 조건으로 별도 선택된다. Hop과 이웃 pose는 Robot의 상대 자세 합성 및 FSM
# 모집/해제에 전달되고, 이웃 Hop은 Following Parent 선택에도 사용된다.
def compute_individual_anchor_hop(
    valid_neighbor_messages,
    anchor_directly_connected=False,
):
    """Compute one robot's Anchor hop from local, valid neighbor messages.

    Direct sensing and direct communication are deliberately distinct: only a
    direct communication link makes a robot one hop from the Anchor. Otherwise
    the robot selects the lowest-hop valid neighbor, with sender ID as a stable
    tie-breaker. Message validity, session matching, and timeout handling are
    performed by the communication layer before this function is called.
    """

    if anchor_directly_connected:
        return 1, None

    candidates = [
        message
        for message in valid_neighbor_messages
        if (
            math.isfinite(message.hop)
            and 1 <= message.hop
            and message.hop == int(message.hop)
        )
    ]

    if not candidates:
        return float("inf"), None

    parent = min(
        candidates,
        key=lambda message: (
            message.hop,
            message.sender_id,
        ),
    )

    return parent.hop + 1, parent.sender_id



# [UNVERIFIED] 기존 중앙집중식 dynamic 판단: Anchor 관측의 BFS Hop과 역할을
# 기준으로 모집·해제·유지 ID 집합을 계산한다. 역할은 직접 바꾸지 않는다.
# apply_dynamic_shepherd_role_switching이 호출; 현재 개별 FSM과 별도이다.
def compute_dynamic_shepherd_role_changes(
    observation: LocalObservation,
    robots_by_id: dict[int, environment.Robot],
    active_branch_id: str,
    max_hops: int = BACKTRACK_FIXED_HOPS,
) -> tuple[set[int], set[int], set[int]]:
    """현재 Hop 수를 기준으로 Shepherd 역할 전환 대상을 계산한다.

    Returns:
        to_recruit: NORMAL -> SHEPHERD 후보
        to_release: SHEPHERD -> NORMAL 해제 후보
        to_keep: SHEPHERD 역할 유지 대상

    주의:
        실제 robot.role은 변경하지 않는다.
        해제 후보에 포함되더라도 명령 전달 가능성은 별도 확인한다.
    """

    if max_hops < 1:
        raise ValueError("max_hops must be >= 1")

    # 1. 현재 Anchor 기준 최소 Hop 수 계산
    hops = compute_runtime_anchor_hops(
        observation=observation,
        robots_by_id=robots_by_id,
        active_branch_id=active_branch_id,
    )

    # 2. 역할 전환 결과를 저장할 집합
    to_recruit: set[int] = set()
    to_release: set[int] = set()
    to_keep: set[int] = set()

    # 로봇별 Anchor 기준 상대 위치
    positions = dict(zip(
        observation.robot_ids,
        observation.relative_positions,
    ))

    # 3. 현재 관측 로봇 + 기존 Backtracking Shepherd 전체 검사
    # 관측 누락된 기존 Shepherd는 hops.get(rid) == None 으로 해제 대상이 된다.
    current_branch_shepherds = {
        rid for rid, robot in robots_by_id.items()
        if robot.role == "SHEPHERD"
        and robot.role_branch == active_branch_id
    }
    candidate_ids = set(observation.robot_ids) | current_branch_shepherds

    for rid in candidate_ids:

        # Anchor 자신 또는 존재하지 않는 로봇 제외
        if rid == observation.lidar_robot_id:
            continue

        robot = robots_by_id.get(rid)
        if robot is None:
            continue

        hop = hops.get(rid)

        # 4. 현재 Branch의 기존 SHEPHERD
        if (
            robot.role == "SHEPHERD"
            and robot.role_branch == active_branch_id
        ):
            if hop is not None and hop <= max_hops:
                to_keep.add(rid)
            else:
                to_release.add(rid)

        # 5. Anchor 후방의 NORMAL만 신규 Shepherd 후보로 선정
        # NORMAL: Anchor 기준 최대 Hop 이내면 Shepherd 모집
        elif robot.role == "NORMAL":
            if hop is not None and hop <= max_hops:
                to_recruit.add(rid)

        # MARKER 및 다른 Branch의 SHEPHERD는 변경하지 않음

    return to_recruit, to_release, to_keep




# [UNVERIFIED] 기존 중앙 판단의 결과를 FORM/RELEASE relay와 0.5초 lease
# timeout에 적용하고 모집·해제 등 집합을 dict로 반환한다. Main Loop는
# distributed_backtracking_phase가 None인 조건에서만 이 함수를 호출한다.
def apply_dynamic_shepherd_role_switching(
    observation: LocalObservation,
    robots_by_id: dict[int, environment.Robot],
    active_branch_id: str,
    max_hops: int = BACKTRACK_FIXED_HOPS,
) -> dict:

    # 1. 현재 Hop 기준 모집, 해제, 유지 대상 계산
    to_recruit, to_release, to_keep = (
        compute_dynamic_shepherd_role_changes(
            observation=observation,
            robots_by_id=robots_by_id,
            active_branch_id=active_branch_id,
            max_hops=max_hops,
        )
    )

    # Anchor 메시지 도달 가능 여부를 물리 로봇의 로컬 lease로 모델링
    # 직접 명령 없는 끊김 상황에서 마지막 수신 이후 자동 NORMAL 복귀.
    # 이는 즉시 전역명령이 아니라 분산 로봇에서 구현 가능한 타임아웃 규칙.
    reachable_hops = compute_runtime_anchor_hops(
        observation, robots_by_id, active_branch_id
    )


    # 현재 통신 그래프의 Hop 분포 확인
    hop_counts = {}

    for hop in reachable_hops.values():
        hop_counts[hop] = hop_counts.get(hop, 0) + 1

    current_ids = {
        rid
        for rid, robot in robots_by_id.items()
        if (
            robot.role == "SHEPHERD"
            and robot.role_branch == active_branch_id
        )
    }

    # 현재 Shepherd 중 Anchor에서 도달 가능한 로봇
    connected_ids = current_ids & set(reachable_hops)

    # 현재 Shepherd 중 통신 연결이 없는 로봇
    disconnected_ids = current_ids - set(reachable_hops)

    if ENABLE_SIMULATION_VERBOSE_LOG:
        print(
            "[DynamicHopDebug] "
            f"time={observation.timestamp:.3f} "
            f"max_hops={max_hops} "
            f"hop_counts={dict(sorted(hop_counts.items()))} "
            f"shepherds={len(current_ids)} "
            f"connected={len(connected_ids)} "
            f"disconnected={sorted(disconnected_ids)} "
            f"hop_138={reachable_hops.get(138)} "
            f"hop_192={reachable_hops.get(192)}"
        )


    now = environment.simulation_time
    timeout_s = 0.5  # 실험용 통신 lease. 실제 환경에서는 조정/검증 필요
    for rid, robot in robots_by_id.items():
        if robot.role == "SHEPHERD" and robot.role_branch == active_branch_id:
            if rid in reachable_hops:
                robot.last_anchor_role_message_time = now
            elif not hasattr(robot, "last_anchor_role_message_time"):
                robot.last_anchor_role_message_time = now

    # 2. 현재 Branch의 기존 Shepherd 전체 확인
    current_shepherds = {
        rid for rid, robot in robots_by_id.items()
        if robot.role == "SHEPHERD"
        and robot.role_branch == active_branch_id
    }

    # 3. FORM/RELEASE 명령 수신 확인 대상
    # 실제 명령 중계는 전체 연결 통신망을 통해 수행
    # 역할 변경은 target_ids에 지정된 로봇에만 적용
    command_ids = current_shepherds | to_recruit | to_release

    # 4. 새 NORMAL에게 FORM 명령 전달
    received_form = set()

    if to_recruit:
        received = relay_backtracking_shepherd_command(
            observation=observation,
            robots_by_id=robots_by_id,
            seed_id=None,
            formation_ids=command_ids,
            branch_id=active_branch_id,
            command="FORM",
            target_ids=to_recruit,
        )

        received_form = received & to_recruit

    # 5. 해제 대상 Shepherd에게 RELEASE 전달
    received_release = set()

    if to_release:
        received = relay_backtracking_shepherd_command(
            observation=observation,
            robots_by_id=robots_by_id,
            seed_id=None,
            formation_ids=command_ids,
            branch_id=active_branch_id,
            command="RELEASE",
            target_ids=to_release,
        )

        received_release = received & to_release

    # 6. 통신 단절 시 로봇 로컬 timeout에 따른 역할 해제
    # 연결된 5-Hop 이상은 위 RELEASE 명령으로 즉시 해제된다.
    pending_release = to_release - received_release
    expired_release = set()
    for rid in pending_release:
        robot = robots_by_id[rid]
        last = getattr(robot, "last_anchor_role_message_time", now)
        if now - last >= timeout_s:
            release_robot_to_normal(robot)
            expired_release.add(rid)
    pending_release.difference_update(expired_release)

    # 7. 현재 관측된 활성 Shepherd 구성원 갱신
    active_shepherds = {
        rid for rid, robot in robots_by_id.items()
        if robot.role == "SHEPHERD"
        and robot.role_branch == active_branch_id
    }

    return {
        "recruited": received_form,
        "released": received_release | expired_release,
        "timeout_released": expired_release,
        "kept": to_keep,
        "pending_release": pending_release,
        "active_shepherds": active_shepherds,
    }




# [UNVERIFIED] 기존 collective 방향: 대상별 최소 15개 이동 이력을 합산·정규화,
# 합의도=합 벡터 길이/유효 수가 0.5 이상이면 반대 단위벡터와 합의도를 반환.
# 기존 Main Loop 분기에서 호출하며 관측 부족/낮은 합의는 None을 반환한다.
def compute_collective_return_direction(
    
    captured_ids,
    motion_snapshot,
):
    direction_sum = pygame.Vector2()
    valid_count = 0

    for rid in captured_ids:
        history = motion_snapshot.get(rid, ())

        if len(history) < 15:
            continue

        total = sum(history, pygame.Vector2())

        if total.length() < 1e-4:
            continue

        direction_sum += total.normalize()
        valid_count += 1

    if valid_count == 0:
        return None, 0.0

    agreement = direction_sum.length() / valid_count

    if agreement < 0.5:
        return None, agreement

    return -direction_sum.normalize(), agreement



# [UNVERIFIED] 평균 복귀 방향과 통로 축의 내적으로 축의 부호를 선택한다.
# 입력 부재·축 길이 부족 또는 |내적| < min_alignment면 None; 기존 분기에서 호출.
def select_corridor_return_direction(
    average_return_direction,
    corridor_axis,
    min_alignment=0.2,
):
    if average_return_direction is None:
        return None

    if corridor_axis is None or corridor_axis.length() < 1e-6:
        return None

    # 통로 축 정규화
    axis = corridor_axis.normalize()

    # 이동 이력으로 추정한 복귀 방향
    movement = average_return_direction.normalize()

    # 두 방향 중 어느 쪽인지 판단
    alignment = movement.dot(axis)

    # 이동 방향과 통로 축이 거의 직각이면 판단 보류
    if abs(alignment) < min_alignment:
        return None

    if alignment > 0:
        return axis

    return -axis


# [UNVERIFIED] 기존 직접 후방 NORMAL 중 활성 Shepherd와 COMM_RANGE 이내인
# ID를 정렬해 반환한다. 저장소 Python 호출 지점 미확인; 개별 FSM과 별도이다.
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



# ============================================================
# 모든 로봇의 공통 물리적 비관통 이동 승인
# 모터/SPH가 제안한 이동량을 계산한 뒤, 실제 적용 전에 충돌 검사
# 역할에 따른 물리 크기 차별 없음: robot.radius만 사용
# ============================================================
# [UNVERIFIED] 제안 위치를 시작 위치로 되돌린 뒤 작은 단계로 벽·원판 충돌을
# 검사하고 이동/연쇄 밀기를 확정한다. 실패 시 rollback 및 부분 이동을 시도한다.
# (정체 수, 잔여 겹침 수, 최대 깊이)를 반환하며 초기 겹침을 고치지는 않는다.
# 저장소 Python 호출 지점은 확인되지 않아 현재 물리 경로에 적용된다고 단정할 수 없다.
def commit_nonpenetrating_robot_motion(
    robots: list,
    anchor,
    start_positions: dict[int, pygame.Vector2],
    dt: float,
) -> tuple[int, int, float]:
    """Apply controller-proposed motion subject to shared disk nonpenetration.

    Controllers in this simulator set position directly. Those positions are
    treated as *proposals*: this function restores the start of the physics
    step, then commits small collision-checked physical movements.

    A touching robot may be pushed along the same displacement if it and its
    neighbours have room. Neither agent type can pass through another disk.
    Fixed markers / frozen agents cannot be pushed; Anchor is controlled only
    by its own motion proposal and cannot be pushed by Shepherds.

    This preserves initial non-overlap; it does not fix existing overlaps.
    """
    if dt <= 0:
        return 0, 0, 0.0

    agents = list(robots)
    if not any(robot is anchor for robot in agents):
        agents.append(anchor)

    by_identity = {id(robot): robot for robot in agents}
    original = {
        id(robot): start_positions.get(robot.robot_id, robot.position).copy()
        for robot in agents
    }
    proposed = {id(robot): robot.position.copy() for robot in agents}
    fixed = {
        id(robot) for robot in agents
        if robot is not anchor
        and (robot.role == "MARKER" or getattr(robot, "role_frozen", False))
    }

    initial_overlaps = sum(
        (a.position - b.position).length() < a.radius + b.radius - 1e-5
        for i, a in enumerate(agents)
        for b in agents[i+1:]
    )
    # Check the *original* positions, not the proposed ones.
    initial_overlaps = sum(
        (original[id(a)] - original[id(b)]).length() < a.radius + b.radius - 1e-5
        for i, a in enumerate(agents)
        for b in agents[i+1:]
    )

    desired = {}
    for robot in agents:
        key = id(robot)
        desired[key] = (
            pygame.Vector2() if key in fixed
            else proposed[key] - original[key]
        )
        robot.position.update(original[key])

    smallest_radius = min(float(robot.radius) for robot in agents)
    longest = max((delta.length() for delta in desired.values()), default=0.0)
    step_size = max(0.25 * smallest_radius, 1e-4)
    microsteps_required = max(1, math.ceil(longest / step_size))
    microsteps = min(microsteps_required, 128)
    if microsteps_required > 128:
        # Never skip collision checks by taking overlarge steps.
        factor = 128 / microsteps_required
        for key in desired:
            desired[key] *= factor
        if ENABLE_SIMULATION_VERBOSE_LOG:
            print(f"[PhysicalStepLimited] required={microsteps_required} applied=128")

    # A successful push chain is transactional: on failure roll back everyone.
    def attempt(robot, step, visiting, changed):
        key = id(robot)
        if key in visiting or key in fixed:
            return False
        visiting.add(key)
        candidate = robot.position + step
        if not physical_is_walkable(candidate, robot.radius):
            visiting.remove(key)
            return False

        # Checking every actual robot, regardless of its assigned role.
        for other in agents:
            if other is robot:
                continue
            min_dist = robot.radius + other.radius
            if (candidate - other.position).length_squared() >= (min_dist - 1e-6)**2:
                continue
            if (
                    id(other) in fixed
                    or id(other) in visiting
                ):
                    visiting.remove(key)
                    return False
            if not attempt(other, step, visiting, changed):
                visiting.remove(key)
                return False

        # A previously moved blocker may not have been able to clear enough.
        if any(
            other is not robot and
            (candidate - other.position).length_squared() <
            (robot.radius + other.radius - 1e-6)**2
            for other in agents
        ):
            visiting.remove(key)
            return False
        changed.setdefault(key, robot.position.copy())
        robot.position.update(candidate)
        visiting.remove(key)
        return True

    def rollback(changed):
        for key, prior in changed.items():
            by_identity[key].position.update(prior)

    # Anchor moves only under its own proposal, then Shepherd may push other
    # movable disks; NORMAL uses its SPH-proposed displacement.
    ordered = sorted(
        (robot for robot in agents if id(robot) not in fixed),
        key=lambda r: (0 if r is anchor else 1 if r.role == "SHEPHERD" else 2,
                       r.robot_id),
    )
    stalled = 0
    for _ in range(microsteps):
        for robot in ordered:
            step = desired[id(robot)] / microsteps
            if step.length_squared() < 1e-16:
                continue
            changed = {}
            if attempt(robot, step, set(), changed):
                continue
            rollback(changed)

            # Move as far as possible without reaching a collision.
            low, high = 0.0, 1.0
            for _trial in range(12):
                mid = (low + high) * 0.5
                changed = {}
                ok = attempt(robot, step * mid, set(), changed)
                rollback(changed)
                if ok:
                    low = mid
                else:
                    high = mid
            if low > 1e-4:
                changed = {}
                if not attempt(robot, step * low, set(), changed):
                    rollback(changed)
                    stalled += 1
            else:
                stalled += 1

    remaining = 0
    max_depth = 0.0
    for i, robot in enumerate(agents):
        for other in agents[i+1:]:
            depth = robot.radius + other.radius - (
                robot.position - other.position
            ).length()
            if depth > 1e-5:
                remaining += 1
                max_depth = max(max_depth, depth)

    for robot in agents:
        key = id(robot)
        if key in fixed:
            continue
        velocity = (robot.position - original[key]) / dt
        robot.previous_position.update(original[key])
        robot.velocity.update(velocity)
        robot.observed_velocity.update(velocity)

    if initial_overlaps:
        role_debug("physical-initial-overlap", f"[PhysicalInitialOverlap] pairs={initial_overlaps}")
    return stalled, remaining, max_depth
