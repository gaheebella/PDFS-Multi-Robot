from __future__ import annotations

import math

import pygame

import pygame_simulator.modules.single_junction_sph_dfs_environment as environment

from pygame_simulator.modules.config import (
    ENTRANCE_CAPTURE_MARGIN,
    ENTRANCE_DEPTH_CAPTURE_MARGIN,
    INITIAL_SHEPHERD_HOPS,
    WALL_CONTACT_RADIUS,
)

from pygame_simulator.modules.perception import (
    LocalObservation,
    lidar_range_at_local_angle,
)

from pygame_simulator.modules.utils import role_debug


# 로봇이 특정 Branch 입구 영역에 들어왔는지 판단하여 Initial Shepherd 후보로 선택한다.
# Branch 입구 폭 안에 있으면서 입구보다 너무 뒤쪽에 있지 않으면 True를 반환한다.
# 한 번 입구를 지나 Branch 안쪽으로 깊게 들어간 로봇도 계속 후보로 인정한다.
# ① 입구 폭 안에 있는가(lateral) → ② 입구에 도달했거나 안쪽으로 들어갔는가(depth) → 둘 다 만족하면 Initial Shepherd 후보
def robot_is_at_branch_entrance(local_position: pygame.Vector2, branch: dict) -> bool:

    # Branch 입구의 중심점
    entrance_midpoint = branch["entrance_midpoint"]

    # Branch 안쪽으로 향하는 진행 방향
    axis = branch["branch_axis"].normalize()

    # Branch 입구를 가로지르는 좌우 방향
    tangent = branch["entrance_tangent"].normalize()

    # Branch 입구의 실제 폭과 절반 폭
    entrance_width = (branch["entrance_b"] - branch["entrance_a"]).length()
    half_width = 0.5 * entrance_width

    radius = environment.ROBOT_RADIUS

    # 입구 중심을 기준으로 현재 로봇이 어디에 있는지 나타내는 상대 벡터
    offset = local_position - entrance_midpoint

    # 로봇이 입구에서 Branch 안쪽 방향으로 얼마나 들어갔는지
    depth = offset.dot(axis)

    # 로봇이 입구 중심에서 좌우로 얼마나 벗어나 있는지
    lateral = offset.dot(tangent)

    # 로봇이 Branch 입구 폭 안에 들어와 있는지 검사
    inside_width = abs(lateral) <= half_width + radius + ENTRANCE_CAPTURE_MARGIN

    if not inside_width:
        return False

    # 입구보다 너무 뒤쪽에 있는 로봇은 제외한다.
    # 허용 경계를 통과한 이후에는 Branch 안쪽으로 아무리 깊게 들어가도 후보로 유지한다.
    return depth >= -(radius + ENTRANCE_DEPTH_CAPTURE_MARGIN)


# Anchor에서 로봇 방향으로 LiDAR를 쐈을 때, 벽을 만나기 전에 로봇이 있는가?”를 검사
# 특정 로봇과 Anchor 사이에 벽이 없는지 확인하여 직접 LOS(Line of Sight)가 확보되는지 판단한다.
# 로봇의 Anchor-relative 위치와 해당 방향의 LiDAR wall range만 사용하며 절대좌표는 사용하지 않는다.
def robot_has_direct_anchor_los(robot_id: int, observation: LocalObservation) -> bool:

    # observation에서 해당 robot의 Anchor-relative local 위치를 찾는다.
    local_position = next(
        (position for rid, position in zip(observation.robot_ids, observation.relative_positions) if rid == robot_id),
        None,
    )

    # 해당 로봇의 local 위치 정보가 없으면 LOS를 판단할 수 없음
    if local_position is None:
        return False

    # Anchor에서 로봇까지의 직선거리
    distance = local_position.length()

    if distance <= environment.EPSILON:
        return False

    # Anchor에서 봤을 때 로봇이 위치한 방향(bearing)을 각도로 계산
    bearing_deg = math.degrees(math.atan2(local_position.y, local_position.x))

    # 로봇이 있는 방향으로 Anchor LiDAR를 봤을 때 가장 가까운 벽까지의 거리
    wall_range = lidar_range_at_local_angle(observation.lidar_scan, bearing_deg)

    # Anchor→robot 거리보다 Anchor→wall 거리가 더 길면 로봇보다 앞에 벽이 없으므로 직접 LOS 확보
    # 반대로 wall이 robot보다 먼저 나타나면 벽에 가려져 있으므로 LOS가 차단된 것으로 판단
    visible = distance <= wall_range + environment.ROBOT_RADIUS

    return visible


# Anchor가 Junction을 확인한 뒤 JUNCTION_CONFIRMED 메시지를 broadcast했을 때, 그 메시지를 Anchor로부터 직접 받을 수 있는 NORMAL 로봇들을 찾는 함수
# Anchor가 Junction 확인 메시지(JUNCTION_CONFIRMED)를 broadcast했을 때,
# Anchor의 직접 통신거리(COMM_RANGE) 안에 있는 NORMAL 로봇들의 ID를 반환한다.
# 여기서는 통신거리만 검사하며, 실제 Shepherd 선정 시 필요한 LOS는 이후 별도로 검사한다.
def update_junction_broadcast_receivers(
    observation: LocalObservation,
    robots_by_id: dict[int, environment.Robot],
) -> set[int]:

    # Junction broadcast를 직접 수신한 로봇 ID를 저장
    received_ids: set[int] = set()

    # Anchor-relative 관측에 포함된 모든 로봇을 검사
    for robot_id, local_position in zip(
        observation.robot_ids,
        observation.relative_positions,
    ):

        # LiDAR Anchor 자신은 broadcast 수신 대상에서 제외
        if robot_id == observation.lidar_robot_id:
            continue

        robot = robots_by_id[robot_id]

        # 현재 NORMAL 역할인 로봇만 수신 후보로 사용
        if robot.role != "NORMAL":
            continue

        # Anchor와 로봇 사이의 상대거리가 직접 통신거리보다 크면 수신 불가
        if local_position.length() > environment.COMM_RANGE:
            continue

        # NORMAL이면서 Anchor의 직접 통신거리 안에 있으면 broadcast 수신 로봇으로 등록
        received_ids.add(robot_id)

    # JUNCTION_CONFIRMED를 Anchor로부터 직접 수신할 수 있는 NORMAL 로봇 ID 반환
    return received_ids



# [Initial Shepherd 부분_1]
# "어떤 로봇들을 multi-hop으로 모집할 것인가?" -> INITIAL_SHEPHERD_HOPS에 설정된 값만큼 확장
# 각 Branch에서 가장 안쪽까지 진입한 후보 로봇 1대를 Hop 0 seed로 선택하고,
# 그 로봇을 시작점으로 robot-to-robot COMM_RANGE 연결을 따라
# Hop 1 → Hop 2 → ... → INITIAL_SHEPHERD_HOPS까지 통신 영역을 확장한다.
# 이렇게 연결된 로봇들을 해당 Branch의 Initial Shepherd 모집 영역으로 반환한다.
# 모든 계산은 Anchor-relative local position을 사용하며 절대좌표는 사용하지 않는다.
def collect_initial_shepherd_hop_region(
    observation: LocalObservation,
    branch: dict,
    candidate_ids: set[int],
) -> tuple[set[int], list[set[int]]]:

    # observation에서 각 로봇의 Anchor-relative local 위치를 ID별로 저장
    local_position_by_id = {
        robot_id: local_position
        for robot_id, local_position
        in zip(observation.robot_ids, observation.relative_positions)
    }

    # Branch 입구 중심, Branch 진행 방향(axis), 입구 가로 방향(tangent)
    entrance_midpoint = branch["entrance_midpoint"]
    axis = branch["branch_axis"].normalize()
    tangent = branch["entrance_tangent"].normalize()

    # =================================================
    # 1. 각 후보 로봇의 Branch-local depth / lateral 계산
    # =================================================

    depth_by_id: dict[int, float] = {}
    lateral_by_id: dict[int, float] = {}

    for robot_id in candidate_ids:
        position = local_position_by_id.get(robot_id)

        if position is None:
            continue

        offset = position - entrance_midpoint

        # Branch 입구에서 안쪽으로 얼마나 깊이 들어갔는지
        depth_by_id[robot_id] = offset.dot(axis)

        # Branch centerline에서 좌우로 얼마나 떨어져 있는지
        lateral_by_id[robot_id] = offset.dot(tangent)

    # 사용할 수 있는 후보 로봇이 없으면 빈 Hop region 반환
    if not depth_by_id:
        return set(), [set()]

    # =================================================
    # 2. Hop 0 seed 선택
    # =================================================

    # Branch 안쪽으로 가장 깊이 들어간 로봇을 Hop 0 seed로 선택한다.
    # depth가 같으면 Branch centerline에 더 가까운 로봇을 우선한다.
    seed_id = max(
        depth_by_id,
        key=lambda robot_id: (
            depth_by_id[robot_id],
            -abs(lateral_by_id[robot_id]),
        ),
    )

    # Hop 0에는 seed robot 한 대만 존재
    layers: list[set[int]] = [{seed_id}]
    visited = {seed_id}

    # =================================================
    # 3. Hop 1 → Hop 2 → ... 통신 graph 확장
    # =================================================

    # 이전 Hop의 로봇들과 COMM_RANGE 이내에 있는 새로운 후보 로봇들을
    # 다음 Hop으로 추가하여 robot-to-robot communication chain을 확장한다.
    for _hop in range(1, INITIAL_SHEPHERD_HOPS + 1):

        previous_layer = layers[-1]
        next_layer: set[int] = set()

        for source_id in previous_layer:
            source_position = local_position_by_id[source_id]

            for candidate_id in candidate_ids:

                # 이미 이전 Hop에서 포함된 로봇은 중복 추가하지 않음
                if candidate_id in visited:
                    continue

                candidate_position = local_position_by_id.get(candidate_id)

                if candidate_position is None:
                    continue

                # source robot과 직접 통신할 수 없는 후보는 현재 Hop에서 제외
                if source_position.distance_to(candidate_position) > environment.COMM_RANGE:
                    continue

                # COMM_RANGE 이내이면 다음 Hop의 통신 연결 로봇으로 추가
                next_layer.add(candidate_id)

        layers.append(next_layer)
        visited.update(next_layer)

        # 더 이상 연결되는 새로운 로봇이 없으면 Hop 확장을 조기 종료
        if not next_layer:
            break

    # Hop 0부터 마지막 Hop까지 포함된 모든 로봇 ID를 하나의 집합으로 통합
    hop_region_ids = set().union(*layers)

    # 전체 multi-hop 영역과 Hop별 로봇 집합을 함께 반환
    return hop_region_ids, layers


# [Initial Shepherd 부분_2]
# Multi-hop으로 형성된 특정 Hop layer의 로봇들이 Branch 입구 전체 폭을 충분히 덮고 있는지 검사한다.
# 해당 layer 로봇들의 lateral coverage를 합친 뒤 가장 큰 빈틈(max_gap)을 계산하고,
# 그 빈틈이 로봇 직경 이하이면 해당 Hop layer가 입구를 충분히 덮었다고 판단한다.
def shepherd_hop_layer_is_fully_covered(
    observation: LocalObservation,
    branch: dict,
    layer_ids: set[int],
) -> tuple[bool, float]:

    # 해당 Hop layer에 로봇이 없으면 coverage 실패
    if not layer_ids:
        return False, float("inf")

    # 각 로봇의 Anchor-relative local 위치를 ID별로 저장
    local_position_by_id = {
        robot_id: local_position
        for robot_id, local_position
        in zip(observation.robot_ids, observation.relative_positions)
    }

    # Branch 입구 중심, 입구 가로 방향, 실제 입구 폭
    entrance_midpoint = branch["entrance_midpoint"]
    tangent = branch["entrance_tangent"].normalize()
    entrance_width = (branch["entrance_b"] - branch["entrance_a"]).length()
    half_width = 0.5 * entrance_width

    # 로봇 한 대가 입구 가로 방향에서 덮는 것으로 인정할 반경
    coverage_half_span = max(
        environment.ROBOT_RADIUS,
        WALL_CONTACT_RADIUS,
    )

    intervals = []

    # 현재 Hop layer에 속한 로봇들만 검사
    for robot_id in layer_ids:

        position = local_position_by_id.get(robot_id)

        if position is None:
            continue

        # 입구 중심 기준으로 로봇의 좌우 위치를 계산
        lateral = (position - entrance_midpoint).dot(tangent)

        # midpoint 기준 좌표를 입구 시작점 0 ~ entrance_width 범위로 변환
        center = lateral + half_width

        # 해당 로봇이 입구 폭에서 덮는 구간 계산
        left = max(0.0, center - coverage_half_span)
        right = min(entrance_width, center + coverage_half_span)

        if right >= left:
            intervals.append((left, right))

    # 해당 Hop layer가 입구를 덮는 구간이 하나도 없으면 실패
    if not intervals:
        return False, entrance_width

    intervals.sort()

    covered_until = 0.0
    max_gap = 0.0

    # 각 로봇의 coverage를 연결하면서 입구에 남아 있는 가장 큰 빈틈 계산
    for left, right in intervals:
        if left > covered_until:
            max_gap = max(max_gap, left - covered_until)

        covered_until = max(covered_until, right)

    # 마지막 coverage 이후 입구 끝까지 남은 빈틈도 검사
    if covered_until < entrance_width:
        max_gap = max(max_gap, entrance_width - covered_until)

    # 최대 빈틈이 로봇 직경 이하이면 해당 Hop layer가 입구 폭을 충분히 덮은 것으로 인정
    gap_tolerance = 2.0 * environment.ROBOT_RADIUS
    covered = max_gap <= gap_tolerance

    # 해당 Hop layer의 coverage 성공 여부와 가장 큰 빈틈 반환
    return covered, max_gap



# =========================================================
# Initial Shepherd Formation - 함수 관계 및 전체 알고리즘
#
# 1. form_initial_junction_shepherd_boundaries()
#    → Initial Shepherd 형성 전체 과정을 관리하는 상위 함수
#    → 각 Branch entrance로 자연스럽게 유입된 NORMAL 로봇들을 candidate_ids로 수집
#
# 2. collect_initial_shepherd_hop_region()
#    → candidate 중 Branch 안쪽으로 가장 깊이 진입한 1대를 Hop 0 seed로 선택
#    → robot-to-robot COMM_RANGE 연결을 따라 Hop 1 → Hop 2 → ... → 설정된 최대 Hop까지 확장
#    → 각 Hop에는 여러 로봇이 포함될 수 있으며, 모든 Hop의 합집합을 hop_region_ids로 반환
#    → 최대 Hop 수는 고정되며, 입구가 안 막혔다고 Hop 4, Hop 5로 계속 증가하지 않음
#
# 3. shepherd_hop_layer_is_fully_covered()
#    → 현재 구현에서는 개별 Hop 하나가 아니라 hop_region_ids 전체를 입력받음
#    → 전체 multi-hop cohort의 lateral coverage를 계산하여 Branch 입구의 최대 빈틈(max_gap)을 검사
#    → 입구가 충분히 막혔으면 cohort_covered=True
#
# 4. 아직 입구가 막히지 않은 경우
#    → Initial Shepherd를 확정하지 않고 다음 frame까지 기다림
#    → 그동안 새로운 NORMAL 로봇이 Branch entrance로 유입될 수 있음
#    → 다음 frame에서 candidate와 Hop 0~최대 Hop cohort를 다시 구성하여 coverage 재검사
#    → 즉 Hop 수를 늘리는 것이 아니라, 같은 Hop 범위 안에 포함되는 로봇 수가 증가할 수 있음
#
# 5. 입구가 충분히 막힌 경우
#    → hop_region_ids 전체를 Initial Shepherd로 확정
#    → NORMAL → SHEPHERD 역할 변경
#    → 현재 위치에서 freeze
#    → state["initial_sealed"] = True
#
# 전체 흐름:
# Branch entrance로 NORMAL 유입
# → candidate_ids 수집
# → Hop 0 seed 선정
# → COMM_RANGE 기반 multi-hop cohort 구성
# → hop_region_ids의 physical coverage 검사
# → 미봉쇄: 다음 frame에서 로봇 유입을 기다린 뒤 다시 검사
# → 봉쇄: hop_region_ids 전체를 Initial Shepherd로 확정 및 freeze
#
# 핵심:
# Hop = Initial Shepherd 후보를 구성하는 robot-to-robot 통신 범위
# Coverage = 그 후보들이 실제 Branch 입구를 물리적으로 막았는지 확인하는 조건
# Hop 수는 고정되지만 각 Hop에 포함되는 로봇 수는 여러 대이며,
# 입구가 물리적으로 봉쇄될 때까지 새로운 로봇의 유입과 coverage 검사를 반복한다.
# =========================================================
def form_initial_junction_shepherd_boundaries(
    observation: LocalObservation,
    robots_by_id: dict[int, environment.Robot],
    branches: list[dict],
    branch_states: dict,
    junction_message_received_ids: set[int],
) -> bool:

    # 각 로봇의 Anchor-relative local 위치를 ID별로 저장
    local_position_by_id = {
        robot_id: local_position
        for robot_id, local_position in zip(observation.robot_ids, observation.relative_positions)
    }

    # 각 Branch의 Initial Shepherd boundary를 독립적으로 형성
    for branch in branches:
        branch_id = branch["id"]
        state = branch_states[branch_id]

        # 이미 Initial Shepherd wall이 완성된 Branch는 다시 처리하지 않는다.
        if state["initial_sealed"]:
            continue

        # =================================================
        # 1. Branch entrance에 진입한 NORMAL 후보 수집
        # =================================================
        current_ids: set[int] = set()

        for robot_id, local_position in zip(observation.robot_ids, observation.relative_positions):

            # Anchor 자신은 후보에서 제외
            if robot_id == observation.lidar_robot_id:
                continue

            robot = robots_by_id[robot_id]

            # Initial Shepherd 형성 전에는 NORMAL 로봇만 후보로 사용
            if robot.role != "NORMAL":
                continue

            # Branch-local 위치 및 통신/LOS 상태 확인
            entrance_midpoint = branch["entrance_midpoint"]
            axis = branch["branch_axis"].normalize()
            tangent = branch["entrance_tangent"].normalize()

            offset = local_position - entrance_midpoint
            depth = offset.dot(axis)          # Branch 안쪽으로 진입한 깊이
            lateral = offset.dot(tangent)     # Branch centerline 기준 좌우 위치

            entrance_width = (branch["entrance_b"] - branch["entrance_a"]).length()
            half_width = 0.5 * entrance_width

            # print(
            #     "[InitialShepherdCandidateDebug] "
            #     f"id={robot_id} branch={branch_id} "
            #     f"depth={depth:.2f} lateral={lateral:.2f} "
            #     f"limit={half_width + environment.ROBOT_RADIUS + ENTRANCE_CAPTURE_MARGIN:.2f} "
            #     f"received={robot_id in junction_message_received_ids} "
            #     f"los={robot_has_direct_anchor_los(robot_id, observation)}"
            # )

            # 실제 Branch entrance 영역에 진입한 로봇만 후보로 인정
            if not robot_is_at_branch_entrance(local_position, branch):
                continue

            current_ids.add(robot_id)

        # 현재 Branch entrance에 존재하는 NORMAL 로봇들을 multi-hop 모집 후보로 사용
        candidate_ids = set(current_ids)

        candidate_positions = [
            local_position_by_id[robot_id]
            for robot_id in candidate_ids
            if robot_id in local_position_by_id
        ]

        # =================================================
        # 2. Multi-hop Initial Shepherd cohort 구성
        #
        # 가장 깊이 진입한 로봇 = Hop 0
        # → COMM_RANGE를 따라 Hop 1 → Hop 2 → ... 확장
        # hop_layers = Hop별 로봇 집합
        # hop_region_ids = 모든 Hop을 합친 전체 cohort
        # =================================================
        hop_region_ids, hop_layers = collect_initial_shepherd_hop_region(
            observation, branch, candidate_ids
        )

        # Hop 0을 포함하므로 필요한 전체 layer 수 = 최대 Hop 수 + 1
        required_layer_count = INITIAL_SHEPHERD_HOPS + 1

        # 설정된 Hop까지 모든 layer가 실제로 존재하는지 확인
        required_hop_ready = (
            len(hop_layers) >= required_layer_count
            and all(len(hop_layers[hop_index]) > 0 for hop_index in range(required_layer_count))
        )

        # DEBUG용 Hop별 로봇 수
        hop_counts = [len(layer) for layer in hop_layers]

        # =================================================
        # 3. Multi-hop cohort의 최종 물리적 봉쇄 확인
        #
        # 통신상 연결만으로는 입구 봉쇄를 보장할 수 없으므로,
        # 전체 cohort의 lateral coverage를 이용해 Branch 입구의 최대 빈틈(max_gap)을 검사한다.
        # =================================================
        cohort_covered, max_gap = shepherd_hop_layer_is_fully_covered(
            observation, branch, hop_region_ids
        )

        # 현재 구현의 최종 봉쇄 조건은 전체 cohort의 physical coverage
        sealed = cohort_covered

        role_debug(
            f"initial-shepherd-{branch_id}",
            (
                "[InitialShepherdCoverage] "
                f"branch={branch_id} candidate_count={len(candidate_ids)} "
                f"hop_counts={hop_counts} cohort_count={len(hop_region_ids)} "
                f"cohort_covered={cohort_covered} max_gap={max_gap:.3f} sealed={sealed}"
            ),
        )

        # 아직 입구가 충분히 봉쇄되지 않았으면 다음 frame에서 다시 검사
        if not sealed:
            continue

        # =================================================
        # 4. Initial Shepherd 확정
        #
        # Physical coverage가 만족된 순간 전체 multi-hop cohort를
        # Initial Shepherd로 확정하고 현재 위치에서 freeze한다.
        # =================================================
        frozen_ids = set(hop_region_ids)

        # NORMAL → SHEPHERD 역할 변경
        for robot_id in frozen_ids:
            robot = robots_by_id[robot_id]

            if robot.role != "NORMAL":
                raise RuntimeError(
                    "Initial Shepherd cohort contains "
                    f"non-NORMAL robot: id={robot_id} role={robot.role}"
                )

            assign_initial_shepherd_role(robot, branch_id)

        # 확정된 Initial Shepherd들을 현재 위치에 고정
        for robot_id in frozen_ids:
            robot = robots_by_id[robot_id]
            freeze_role_robot(robot, "SHEPHERD", branch_id)

        # 해당 Branch의 Initial Shepherd ID와 봉쇄 완료 상태 저장
        state["initial_shepherd_ids"] = set(frozen_ids)
        state["initial_sealed"] = True

        print(
            "[InitialShepherdBoundaryLocked] "
            f"branch={branch_id} count={len(frozen_ids)} "
            f"hop_counts={hop_counts} max_gap={max_gap:.3f} "
            f"ids={sorted(frozen_ids)}"
        )

    # 모든 Branch의 Initial Shepherd boundary가 완성되어야 True
    return all(
        branch_states[branch["id"]]["initial_sealed"]
        for branch in branches
    )



# Initial Shepherd Role Assignment
# “이 로봇은 이제 이 Branch의 Initial Shepherd야”라고 역할만 바꾸는 함수 (SHEPHERD 역할만 주고 계속 SPH로 움직이게 하는 것)
# Junction 입구 형성 중 선택된 로봇을 임시 SHEPHERD로 전환한다.
# 아직 입구가 완성되지 않았으므로 고정하지 않고 SPH에 따라 계속 이동한다.
def assign_initial_shepherd_role(
    robot: environment.Robot,
    branch_id: str,
) -> None:

    # 해당 로봇을 Initial Shepherd로 전환
    robot.role = "SHEPHERD"

    # 이 Shepherd가 담당하는 Branch 저장
    robot.role_branch = branch_id

    # 아직 입구 형성 중이므로 위치를 고정하지 않음
    robot.role_frozen = False
    robot.role_frozen_position = None



# Role Robot Freeze
# “이 로봇에게 역할을 부여한 다음, 지금 서 있는 바로 그 자리에 고정해라”
# 로봇에 지정된 역할과 Branch를 부여하고, 현재 물리적 위치에서 완전히 정지·고정한다.
def freeze_role_robot(
    robot: environment.Robot,
    role: str,
    branch_id: str,
) -> None:

    # 지정된 역할과 담당 Branch 부여
    robot.role = role
    robot.role_branch = branch_id

    # 현재 위치를 역할 수행 위치로 고정
    robot.role_frozen = True
    robot.role_frozen_position = robot.position.copy()
    robot.previous_position.update(robot.position)

    # 기존 움직임이 남지 않도록 모든 motion state 초기화
    robot.velocity.update(0.0, 0.0)
    robot.acceleration.update(0.0, 0.0)
    robot.filtered_acceleration.update(0.0, 0.0)
    robot.commanded_velocity.update(0.0, 0.0)
    robot.observed_velocity.update(0.0, 0.0)