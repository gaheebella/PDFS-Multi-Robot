# [CURRENT] Junction 중심에 등록된 Branch별 입구에 자연 유입된 NORMAL을
# 선정하고 현재 위치에서 고정해 초기 Shepherd 경계를 형성한다. Physical DFS가
# 선택하지 않은 입구에 군집이 유입되는 것을 억제하려는 방식이다. 선정 지표는
# 투영된 빈틈에 대한 근사이며 모든 실제 로봇의 비관통·봉쇄를 보장하지 않는다.
#
# Main Loop 순서: Junction 검출·정지 확인 → 중심 추정 및 Branch 등록 → 각
# substep SPH 이동 후 local 관측 → form_initial_junction_shepherd_boundaries().
# Branch 목록 순서대로 미봉쇄 입구를 검사하고, 모든 Branch가 봉쇄되면 각
# 그룹에서 Marker 1대를 선택해 UNVISITED 표시로 고정한다. 이후 Branch 역순으로
# DFS 순서를 정하고 선택 Branch의 Shepherd만 NORMAL로 해제하며 Marker를 남긴다.
# BFS 재봉쇄는 별도의 Junction-local 슬롯 정착 조건을 만족한 기존 Recovery
# cohort를 이 함수에 전달하여 기존 입구 커버리지 및 역할 고정을 재사용한다.
#
# Branch의 entrance_a/b, midpoint, branch_axis, entrance_tangent는 perception의
# register_outgoing_branches()에서 Anchor-local로 생성된다. center각 θ에서
# axis=(cosθ,sinθ), tangent=(-sinθ,cosθ), midpoint=axis×(Junction 깊이/2),
# 끝점=midpoint±tangent×(기준 통로 폭/2). 거리 단위는 시뮬레이터 거리다.
# 실제 입구 관측 mouth 끝점과 등록 시 기준 폭으로 만든 entrance 끝점은 구별한다.
# 초기 형성 경로는 목표 슬롯 없이 현재 관측에서 후보를 선별한다. 중앙에서
# 후보를 선별해 Robot 객체를 직접 변경하며, 개별 slot 선택이나 고정 크기 메시지로
# 역할 명령을 전달하는 구현은 없다. broadcast 수신 ID 인자는 현재 판정에 미사용이다.
#
# 초기 Guard는 role=SHEPHERD, role_branch 및 role_frozen으로 Branch에 고정된다.
# 분산 Backtracking Shepherd는 role 문자열은 같지만 별도 Robot FSM의 mode/phase,
# Hop·상대 자세 조건으로 모집하며 고정 Guard는 분산 참여 목록에서 제외된다.
# Marker는 이후 Branch 표시 역할이며 초기 Guard 중 선택되어 같은 위치에 고정된다.
# [SHARED] freeze 함수는 Marker 생성에도 재사용된다. [UNVERIFIED]는 호출이
# 확인되지 않은 보조 경로이며 Coverage 미실행만으로 Legacy를 뜻하지 않는다.

from __future__ import annotations

import math
from collections.abc import Callable, Collection
from dataclasses import dataclass
from functools import cache
from types import SimpleNamespace

import pygame

import pygame_simulator.modules.single_junction_sph_dfs_environment as environment

from pygame_simulator.modules.config import (
    ENABLE_SIMULATION_VERBOSE_LOG,
    ENABLE_PROGRESSIVE_INITIAL_SHEPHERD_FORMATION,
    ENTRANCE_CAPTURE_MARGIN,
    ENTRANCE_DEPTH_CAPTURE_MARGIN,
    INITIAL_SHEPHERD_EDGE_GAP_FACTOR,
    INITIAL_SHEPHERD_HOPS,
    INITIAL_SHEPHERD_INTERNAL_GAP_FACTOR,
    WALL_CONTACT_RADIUS,
)

from pygame_simulator.modules.perception import (
    LocalObservation,
    lidar_range_at_local_angle,
)

from pygame_simulator.modules.utils import role_debug, simulation_event


def branch_entrance_capture_limits(branch: dict) -> tuple[float, float]:
    """Return the lateral half-extent and minimum recruitment depth."""
    half_width = 0.5 * branch["entrance_a"].distance_to(branch["entrance_b"])
    radius = environment.ROBOT_RADIUS
    return (
        half_width + radius + ENTRANCE_CAPTURE_MARGIN,
        -(radius + ENTRANCE_DEPTH_CAPTURE_MARGIN),
    )


def robot_is_at_branch_entrance(local_position: pygame.Vector2, branch: dict) -> bool:

    # Branch 입구의 중심점
    entrance_midpoint = branch["entrance_midpoint"]

    # Branch 안쪽으로 향하는 진행 방향
    axis = branch["branch_axis"].normalize()

    # Branch 입구를 가로지르는 좌우 방향
    tangent = branch["entrance_tangent"].normalize()

    # 입구 중심을 기준으로 현재 로봇이 어디에 있는지 나타내는 상대 벡터
    offset = local_position - entrance_midpoint

    # 로봇이 입구에서 Branch 안쪽 방향으로 얼마나 들어갔는지
    depth = offset.dot(axis)

    # 로봇이 입구 중심에서 좌우로 얼마나 벗어나 있는지
    lateral = offset.dot(tangent)

    lateral_limit, min_depth = branch_entrance_capture_limits(branch)
    return abs(lateral) <= lateral_limit and depth >= min_depth


def _valid_local_position(position: pygame.Vector2 | None) -> bool:
    return position is not None and math.isfinite(position.x) and math.isfinite(position.y)


# Anchor에서 로봇 방향으로 LiDAR를 쐈을 때, 벽을 만나기 전에 로봇이 있는가?”를 검사
# 특정 로봇과 Anchor 사이에 벽이 없는지 확인하여 직접 LOS(Line of Sight)가 확보되는지 판단한다.
# 로봇의 Anchor-relative 위치와 해당 방향의 LiDAR wall range만 사용하며 절대좌표는 사용하지 않는다.
# [UNVERIFIED] 관측의 local 상대 위치로 bearing을 구해 가장 가까운 LiDAR ray
# 벽 거리와 비교하고 distance<=wall_range+반경이면 True다. 이 파일의 현재 후보
# 필터에서는 호출하지 않으며 저장소 Python 호출자와 Coverage 본문 실행은 미확인.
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
# [CURRENT] Main Loop가 Junction 확인 후 호출. 관측 목록 중 NORMAL이고 Anchor
# 중심 거리 <=COMM_RANGE인 ID 집합을 계산한다. 실제 패킷 송수신·LOS 검사가
# 아니라 중앙에서 수신 가능성을 모사하며, 이 결과는 현재 formation 조건에 쓰이지 않는다.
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



# Formation이 현재 후보 ID와 Anchor-local 관측·Branch를 전달한다.
# Batch에서는 가장 깊은 depth를 Hop 0으로 고르고, Progressive에서는 고정 ID를 받는다.
# 이후 각 층의 후보와 거리<=COMM_RANGE인 미방문 후보를 최대 INITIAL_SHEPHERD_HOPS
# 층까지 확장한다. 반환은 (전체 ID 집합, 층별 집합); 후보가 없으면 빈 집합이다.
# 이는 중앙집중식 거리 그래프이며 Anchor Hop 0 기반 distributed broadcast와 다르다.
def collect_initial_shepherd_hop_region(
    observation: LocalObservation,
    branch: dict,
    candidate_ids: set[int],
    *,
    seed_id: int | None = None,
    link_visible: Callable[[int, int], bool] | None = None,
) -> tuple[set[int], list[set[int]]]:

    # observation에서 각 로봇의 Anchor-relative local 위치를 ID별로 저장
    local_position_by_id = {
        robot_id: local_position
        for robot_id, local_position
        in zip(observation.robot_ids, observation.relative_positions)
    }

    max_hops = INITIAL_SHEPHERD_HOPS
    if seed_id is None:
        midpoint = branch["entrance_midpoint"]
        axis = branch["branch_axis"].normalize()
        tangent = branch["entrance_tangent"].normalize()
        offsets = {
            rid: position - midpoint for rid in candidate_ids
            if (position := local_position_by_id.get(rid)) is not None
        }
        if not offsets:
            return set(), [set()]
        seed_id = max(offsets, key=lambda rid: (offsets[rid].dot(axis), -abs(offsets[rid].dot(tangent))))
    else:
        candidate_ids = {rid for rid in candidate_ids if _valid_local_position(local_position_by_id.get(rid))}
        if seed_id not in candidate_ids:
            return set(), [set()]
        max_hops = min(max_hops, 3)

    # Hop 0에는 seed robot 한 대만 존재
    layers: list[set[int]] = [{seed_id}]
    visited = {seed_id}

    # =================================================
    # 3. Hop 1 → Hop 2 → ... 통신 graph 확장
    # =================================================

    # 이전 Hop의 로봇들과 COMM_RANGE 이내에 있는 새로운 후보 로봇들을
    # 다음 Hop으로 추가하여 robot-to-robot communication chain을 확장한다.
    for _ in range(max_hops):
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
                if not _initial_shepherd_link(
                    source_id, candidate_id, source_position, candidate_position, link_visible,
                ):
                    continue

                # COMM_RANGE 이내이면 다음 Hop의 통신 연결 로봇으로 추가
                next_layer.add(candidate_id)

        layers.append(next_layer)
        visited.update(next_layer)
        if not next_layer:
            break

    # 전체 multi-hop 영역과 Hop별 로봇 집합을 함께 반환
    return visited, layers


def _initial_shepherd_link(first_id, second_id, first_position, second_position, link_visible):
    if first_position.distance_to(second_position) > environment.COMM_RANGE:
        return False
    return link_visible is None or link_visible(first_id, second_id)


# [Initial Shepherd 부분_2]
# Multi-hop으로 형성된 특정 Hop layer의 로봇들이 Branch 입구 전체 폭을 충분히 덮고 있는지 검사한다.
# 해당 layer 로봇들의 lateral coverage를 합친 뒤 양 끝과 내부 빈틈을 계산한다.
# [CURRENT] formation은 단일 층이 아니라 전체 cohort를 전달한다. 각 local 위치를
# tangent에 투영한 중심 c=(p-midpoint)·tangent+폭/2에 대해 [c-r,c+r]을
# [0,폭]으로 자른다. r=max(ROBOT_RADIUS,WALL_CONTACT_RADIUS). 정렬한 구간의
# 기본 판정은 양 끝과 내부 모두 직경 이하를 요구한다. 초기 형성만 양 끝 허용값을 완화한다.
# 빈 집합은 (False,inf), 유효 구간이 없으면 (False,폭). gap은 거리 단위다.
# 서로 다른 depth의 로봇도 같은 선에 투영하므로 실제 2차원 봉쇄를 보장하지 않는다.
def shepherd_hop_layer_is_fully_covered(
    observation: LocalObservation,
    branch: dict,
    layer_ids: set[int],
) -> tuple[bool, float]:
    """Return the original uniform-diameter result for shared callers."""
    coverage = _evaluate_shepherd_coverage(observation, branch, layer_ids)
    return coverage.covered, coverage.max_gap


@dataclass(frozen=True)
class _ShepherdCoverage:
    left_edge_gap: float
    right_edge_gap: float
    max_internal_gap: float
    max_gap: float
    edge_gap_tolerance: float
    internal_gap_tolerance: float
    has_intervals: bool = True
    unmet_gaps: tuple[tuple[float, float], ...] = ()

    @property
    def left_edge_covered(self):
        return self.has_intervals and self.left_edge_gap <= self.edge_gap_tolerance

    @property
    def right_edge_covered(self):
        return self.has_intervals and self.right_edge_gap <= self.edge_gap_tolerance

    @property
    def internal_covered(self):
        return self.has_intervals and self.max_internal_gap <= self.internal_gap_tolerance

    @property
    def covered(self):
        return self.left_edge_covered and self.right_edge_covered and self.internal_covered

    @property
    def failure_reason(self):
        if not self.has_intervals:
            return "NO_VALID_COVERAGE_INTERVALS"
        failed = [reason for covered, reason in (
            (self.left_edge_covered, "LEFT_EDGE_GAP"),
            (self.right_edge_covered, "RIGHT_EDGE_GAP"),
            (self.internal_covered, "INTERNAL_GAP"),
        ) if not covered]
        if len(failed) > 1:
            return "MULTIPLE_GAPS"
        return failed[0] if failed else "NONE"


def _shepherd_coverage_interval(lateral: float, width: float) -> tuple[float, float]:
    half_span = max(environment.ROBOT_RADIUS, WALL_CONTACT_RADIUS)
    center = lateral + 0.5 * width
    return max(0.0, center - half_span), min(width, center + half_span)


def _evaluate_shepherd_coverage(
    observation: LocalObservation,
    branch: dict,
    layer_ids: set[int],
    *,
    initial_formation: bool = False,
) -> _ShepherdCoverage:
    robot_diameter = 2.0 * environment.ROBOT_RADIUS
    edge_gap_tolerance = robot_diameter * (INITIAL_SHEPHERD_EDGE_GAP_FACTOR if initial_formation else 1.0)
    internal_gap_tolerance = robot_diameter * (
        INITIAL_SHEPHERD_INTERNAL_GAP_FACTOR if initial_formation else 1.0)
    missing_gap = float("inf")
    if not layer_ids:
        return _ShepherdCoverage(
            missing_gap, missing_gap, missing_gap, missing_gap,
            edge_gap_tolerance, internal_gap_tolerance, has_intervals=False,
        )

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

    intervals = []

    # 현재 Hop layer에 속한 로봇들만 검사
    for robot_id in layer_ids:

        position = local_position_by_id.get(robot_id)

        if position is None:
            continue

        # 입구 중심 기준으로 로봇의 좌우 위치를 계산
        lateral = (position - entrance_midpoint).dot(tangent)

        left, right = _shepherd_coverage_interval(lateral, entrance_width)

        if right >= left:
            intervals.append((left, right))

    # 해당 Hop layer가 입구를 덮는 구간이 하나도 없으면 실패
    if not intervals:
        return _ShepherdCoverage(
            missing_gap, missing_gap, missing_gap, entrance_width,
            edge_gap_tolerance, internal_gap_tolerance, has_intervals=False,
            unmet_gaps=((0.0, entrance_width),),
        )

    intervals.sort()

    left_edge_gap, covered_until = intervals[0]
    max_internal_gap = 0.0
    unmet_gaps = []
    if left_edge_gap > edge_gap_tolerance:
        unmet_gaps.append((0.0, left_edge_gap))

    # Overlapping intervals extend the merged end without adding an internal gap.
    for left, right in intervals[1:]:
        if left > covered_until:
            gap = left - covered_until
            max_internal_gap = max(max_internal_gap, gap)
            if gap > internal_gap_tolerance:
                unmet_gaps.append((covered_until, left))
        covered_until = max(covered_until, right)

    right_edge_gap = entrance_width - covered_until
    if right_edge_gap > edge_gap_tolerance:
        unmet_gaps.append((covered_until, entrance_width))
    return _ShepherdCoverage(
        left_edge_gap, right_edge_gap, max_internal_gap,
        max(left_edge_gap, right_edge_gap, max_internal_gap),
        edge_gap_tolerance, internal_gap_tolerance,
        unmet_gaps=tuple(unmet_gaps),
    )


def _freeze_initial_shepherd_cohort(cohort_ids, robots_by_id, branch_id):
    for rid in cohort_ids:
        robot = robots_by_id[rid]
        if robot.role != "NORMAL":
            raise RuntimeError(f"Initial Shepherd cohort contains non-NORMAL robot: id={rid} role={robot.role}")
    for rid in cohort_ids:
        robot = robots_by_id[rid]
        assign_initial_shepherd_role(robot, branch_id)
        freeze_role_robot(robot, "SHEPHERD", branch_id)


def _shepherd_gap_details(coverage):
    return (
        f"left_edge_gap={coverage.left_edge_gap:.3f} right_edge_gap={coverage.right_edge_gap:.3f} "
        f"max_internal_gap={coverage.max_internal_gap:.3f} max_gap={coverage.max_gap:.3f} "
        f"edge_gap_tolerance={coverage.edge_gap_tolerance:.3f} "
        f"internal_gap_tolerance={coverage.internal_gap_tolerance:.3f}"
    )


def _complete_progressive_initial_shepherd_formation(branch_id, state, cohort, layers, coverage):
    state["initial_shepherd_ids"] = set(cohort)
    state["initial_sealed"] = True
    state["opened"] = False
    state["initial_formation_phase"] = "FORMATION_COMPLETE"
    hop_counts = [len(layer) for layer in layers]
    gap_details = _shepherd_gap_details(coverage)
    simulation_event(
        "[InitialShepherdBoundaryLocked] "
        f"branch={branch_id} count={len(cohort)} hop_counts={hop_counts} {gap_details} ids={sorted(cohort)}"
    )
    seed_depth, seed_lateral = state["initial_seed_local_pose"]
    started_at = state["initial_formation_started_at"]
    completed_at = environment.simulation_time
    simulation_event(
        "[InitialShepherdFormationCompleted] "
        f"branch_id={branch_id} seed_id={state['initial_seed_id']} "
        f"initial_cohort_count={len(state['initial_seed_cohort_ids'])} "
        f"additional_cohort_count={len(state['progressive_shepherd_ids'])} final_cohort_count={len(cohort)} "
        f"max_hop={max(hop for hop, layer in enumerate(layers) if layer)} {gap_details} "
        f"seed_depth_at_selection={seed_depth:.3f} seed_lateral_at_selection={seed_lateral:.3f} "
        f"seed_selected_at={state['initial_seed_selected_at']:.6f} "
        f"max_recruitment_depth={state['initial_max_recruitment_depth']:.3f} "
        f"frozen_at={state['initial_cohort_frozen_at']:.6f} started_at={started_at:.6f} "
        f"completed_at={completed_at:.6f} formation_duration={completed_at - started_at:.6f}"
    )


def _advance_progressive_initial_shepherd_formation(
    observation, robots_by_id, branch, state, local_positions, candidate_ids,
    eligible_ids, link_visible,
):
    """Advance one Branch and return any live cohort reserved for this round."""
    branch_id = branch["id"]
    seed_id = state.get("initial_seed_id")
    debug_key = f"initial-shepherd-progress-{branch_id}"
    midpoint = branch["entrance_midpoint"]
    axis = branch["branch_axis"].normalize()
    tangent = branch["entrance_tangent"].normalize()
    depths = {rid: (local_positions[rid] - midpoint).dot(axis) for rid in candidate_ids}
    if seed_id is None:
        inward_ids = [rid for rid in candidate_ids if depths[rid] > 0.0]
        if not inward_ids:
            role_debug(debug_key, f"[InitialShepherdRecruitmentDeferred] branch_id={branch_id} reason=NO_INSIDE_SEED")
            return set()
        seed_id = min(inward_ids, key=lambda rid: (depths[rid], rid))
        selected_at = environment.simulation_time
        lateral = (local_positions[seed_id] - midpoint).dot(tangent)
        state["initial_seed_id"] = seed_id
        state["initial_seed_selected_at"] = selected_at
        state["initial_seed_local_pose"] = (depths[seed_id], lateral)
        state["initial_formation_phase"] = "INITIAL_RECRUITMENT"
        simulation_event(
            "[InitialShepherdSeedSelected] "
            f"branch_id={branch_id} seed_id={seed_id} seed_depth={depths[seed_id]:.3f} "
            f"seed_lateral={lateral:.3f} selected_at={selected_at:.6f} seed_frozen=False"
        )

    frozen_phase = state["initial_formation_phase"] == "PROGRESSIVE_RECRUITMENT"
    seed_position = local_positions.get(seed_id)
    if seed_position is None:
        seed_failure = "SEED_OBSERVATION_UNAVAILABLE"
    elif not robot_is_at_branch_entrance(seed_position, branch):
        seed_failure = "SEED_OUTSIDE_RECRUITMENT_AREA"
    elif seed_id not in (eligible_ids if frozen_phase else candidate_ids):
        seed_failure = "SEED_INELIGIBLE"
    else:
        seed_failure = None
    if seed_failure:
        role_debug(
            debug_key,
            f"[InitialShepherdRecruitmentDeferred] branch_id={branch_id} seed_id={seed_id} reason={seed_failure}",
        )
        return set()

    if not frozen_phase:
        cohort, layers = collect_initial_shepherd_hop_region(
            observation, branch, candidate_ids, seed_id=seed_id, link_visible=link_visible,
        )
        hop_counts = [len(layer) for layer in layers]
        hop_by_id = {rid: hop for hop, layer in enumerate(layers) for rid in layer}
        coverage = _evaluate_shepherd_coverage(observation, branch, cohort, initial_formation=True)
        max_depth = max(depths[rid] for rid in cohort)
        previous_depth = state.get("initial_max_recruitment_depth")
        state["initial_max_recruitment_depth"] = max_depth if previous_depth is None else max(previous_depth, max_depth)
        if ENABLE_SIMULATION_VERBOSE_LOG:
            role_debug(
                debug_key,
                "[InitialShepherdInitialRecruitment] "
                f"branch_id={branch_id} seed_id={seed_id} candidate_count={len(candidate_ids)} "
                f"hop_counts={hop_counts} max_hop={max(hop_by_id.values())} "
                f"{_shepherd_gap_details(coverage)} cohort_covered={coverage.covered}",
            )
        if coverage.covered:
            freeze_reason = "COVERAGE_COMPLETE"
        elif len(layers) > 3 and layers[3]:
            freeze_reason = "HOP3_FORMED_COVERAGE_INCOMPLETE"
        else:
            return cohort

        _freeze_initial_shepherd_cohort(cohort, robots_by_id, branch_id)
        frozen_at = environment.simulation_time
        state["initial_seed_cohort_ids"] = cohort
        state["initial_seed_hop_by_id"] = hop_by_id
        state["initial_seed_hop_counts"] = hop_counts
        state["initial_cohort_frozen_at"] = frozen_at
        state["progressive_shepherd_ids"] = set()
        state["progressive_shepherd_hop_by_id"] = {}
        simulation_event(
            "[InitialShepherdSeedCohortFrozen] "
            f"branch_id={branch_id} seed_id={seed_id} freeze_reason={freeze_reason} "
            f"hop_counts={hop_counts} initial_cohort_count={len(cohort)} frozen_at={frozen_at:.6f} "
            f"{_shepherd_gap_details(coverage)}"
        )
        if coverage.covered:
            _complete_progressive_initial_shepherd_formation(branch_id, state, cohort, layers, coverage)
        else:
            state["initial_formation_phase"] = "PROGRESSIVE_RECRUITMENT"
        return set()

    _recruit_progressive_initial_shepherds(
        observation, robots_by_id, branch, state, local_positions, depths,
        eligible_ids, link_visible, debug_key,
    )
    return set()


def _recruit_progressive_initial_shepherds(
    observation, robots_by_id, branch, state, local_positions, candidate_depths,
    eligible_ids, link_visible, debug_key,
):
    branch_id = branch["id"]
    seed_id = state["initial_seed_id"]
    additional_ids = state["progressive_shepherd_ids"]
    cohort = state["initial_seed_cohort_ids"] | additional_ids
    invalid_ids = {
        rid for rid in cohort
        if rid not in eligible_ids or robots_by_id[rid].role != "SHEPHERD"
        or not getattr(robots_by_id[rid], "role_frozen", False)
        or getattr(robots_by_id[rid], "role_branch", None) != branch_id
    }
    if invalid_ids:
        role_debug(
            debug_key,
            f"[InitialShepherdRecruitmentDeferred] branch_id={branch_id} seed_id={seed_id} "
            f"reason=FROZEN_COHORT_MEMBER_UNAVAILABLE ids={sorted(invalid_ids)}",
        )
        return

    width = (branch["entrance_b"] - branch["entrance_a"]).length()
    tangent = branch["entrance_tangent"].normalize()
    midpoint = branch["entrance_midpoint"]
    coverage = _evaluate_shepherd_coverage(observation, branch, cohort, initial_formation=True)
    max_hops = min(INITIAL_SHEPHERD_HOPS, 3)
    while True:
        connected, layers = collect_initial_shepherd_hop_region(
            observation, branch, cohort, seed_id=seed_id, link_visible=link_visible,
        )
        if connected != cohort:
            role_debug(
                debug_key,
                f"[InitialShepherdRecruitmentDeferred] branch_id={branch_id} seed_id={seed_id} "
                f"reason=FROZEN_COHORT_NOT_CONNECTED ids={sorted(cohort - connected)}",
            )
            return
        if coverage.covered:
            _complete_progressive_initial_shepherd_formation(branch_id, state, cohort, layers, coverage)
            return

        best_id = None
        best_hop = None
        best_improvement = 0.0
        has_hop_candidate = False
        for rid in sorted(candidate_depths.keys() - cohort):
            position = local_positions[rid]
            neighbor_hop = next((
                hop for hop, layer in enumerate(layers[:max_hops])
                if any(_initial_shepherd_link(
                    neighbor, rid, local_positions[neighbor], position, link_visible,
                ) for neighbor in layer)
            ), None)
            if neighbor_hop is None:
                continue
            has_hop_candidate = True
            left, right = _shepherd_coverage_interval((position - midpoint).dot(tangent), width)
            # Count only the part of each unmet gap that this robot would cover.
            improvement = sum(max(0.0, min(right, end) - max(left, start)) for start, end in coverage.unmet_gaps)
            if improvement > best_improvement:
                best_id, best_hop, best_improvement = rid, neighbor_hop + 1, improvement

        if best_id is None:
            reason = "NO_COVERAGE_IMPROVEMENT" if has_hop_candidate else "NO_ELIGIBLE_HOP_LINK"
            role_debug(
                debug_key,
                f"[InitialShepherdRecruitmentDeferred] branch_id={branch_id} seed_id={seed_id} "
                f"reason={reason} coverage_failure={coverage.failure_reason}",
            )
            return

        _freeze_initial_shepherd_cohort({best_id}, robots_by_id, branch_id)
        additional_ids.add(best_id)
        state["progressive_shepherd_hop_by_id"][best_id] = best_hop
        state["initial_max_recruitment_depth"] = max(
            state["initial_max_recruitment_depth"], candidate_depths[best_id],
        )
        cohort.add(best_id)
        previous_coverage = coverage
        coverage = _evaluate_shepherd_coverage(observation, branch, cohort, initial_formation=True)
        simulation_event(
            "[InitialShepherdProgressiveRecruitment] "
            f"branch_id={branch_id} seed_id={seed_id} added_robot_id={best_id} added_robot_hop={best_hop} "
            f"additional_cohort_count={len(additional_ids)} total_cohort_count={len(cohort)} "
            f"coverage_before=({_shepherd_gap_details(previous_coverage)}) "
            f"coverage_after=({_shepherd_gap_details(coverage)})"
        )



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
#    → 전체 multi-hop cohort의 lateral coverage를 계산하여 양 끝과 내부 빈틈을 검사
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
# [CURRENT] Main Loop 초기 formation에서 SPH 이동 후 호출한다. 관측·Robot 사전·
# Branch 목록·상태·수신 ID 집합을 입력받아 각 미봉쇄 Branch를 목록 순서로 처리.
# 후보는 Anchor 제외 현재 NORMAL이면서 입구 영역에 있는 로봇이다. 수신 ID와 LOS는
# 실제 조건에 포함되지 않는다. 앞서 봉쇄한 Branch 로봇은 SHEPHERD로 바뀌므로
# 다음 Branch의 NORMAL 후보에서 제외된다. 중앙에서 집단 전체를 선정한다.
# 초기 형성과 재폐쇄 모두 Hop 확장 후 전체 모집 집합의 Coverage를 검사한다.
# 최초 형성에서는 벽면 빈틈과 내부 빈틈을 별도로 판정한다. 재폐쇄는 기존 직경 기준을 쓴다.
# 미충족이면 역할을 바꾸지 않고
# 다음 호출에서 재평가한다. 충족 시 cohort 전체를 SHEPHERD로 바꿔 현재 world
# 위치에 고정하고 initial_sealed=True; 전체 Branch가 sealed일 때만 True 반환.
# 고정 전 NORMAL 이동은 Main Loop의 SPH 적분과 벽 검사에 의존하며 이 함수는
# 슬롯 배치·개별 목표·이동 속도·로봇 간 충돌 검사를 수행하지 않는다.
def form_initial_junction_shepherd_boundaries(
    observation: LocalObservation,
    robots_by_id: dict[int, environment.Robot],
    branches: list[dict],
    branch_states: dict,
    junction_message_received_ids: set[int],
    *,
    required_cohort: set[int] | None = None,
    reclosure: bool = False,
    recovery_owned_ids: Collection[int] = (),
    line_of_sight: Callable[[environment.Robot, environment.Robot], bool] | None = None,
) -> bool:

    # 각 로봇의 Anchor-relative local 위치를 ID별로 저장
    local_position_by_id = {
        robot_id: local_position
        for robot_id, local_position in zip(observation.robot_ids, observation.relative_positions)
    }

    progressive_branches = set()
    if ENABLE_PROGRESSIVE_INITIAL_SHEPHERD_FORMATION and required_cohort is None and not reclosure:
        progressive_branches = {
            branch["id"] for branch in branches
            if not (state := branch_states[branch["id"]])["initial_sealed"]
            and not state.get("opened") and state.get("marker_id") is None
            and state.get("initial_formation_phase") != "FORMATION_COMPLETE"
        }
    seed_ids = {
        branch_states[branch_id].get("initial_seed_id") for branch_id in progressive_branches
    } - {None}
    reserved_ids: set[int] = set()
    observed_positions = {}
    eligible_ids: set[int] = set()
    if progressive_branches:
        observed_positions = {
            rid: position for rid, position in local_position_by_id.items()
            if _valid_local_position(position)
        }
        eligible_ids = {
            rid for rid in observed_positions if rid != observation.lidar_robot_id
            and rid not in recovery_owned_ids and (robot := robots_by_id.get(rid)) is not None
            and not getattr(robot, "dmlst_active", False)
            and getattr(robot, "global_recovery_session_id", None) is None
        }

    @cache
    def visible_pair(first_id: int, second_id: int) -> bool:
        return line_of_sight is None or line_of_sight(robots_by_id[first_id], robots_by_id[second_id])

    def link_visible(first_id: int, second_id: int) -> bool:
        return visible_pair(min(first_id, second_id), max(first_id, second_id))

    # 각 Branch의 Initial Shepherd boundary를 독립적으로 형성
    for branch in branches:
        branch_id = branch["id"]
        state = branch_states[branch_id]

        # 이미 Initial Shepherd wall이 완성된 Branch는 다시 처리하지 않는다.
        if state["initial_sealed"]:
            continue

        if not reclosure and "initial_formation_started_at" not in state:
            state["initial_formation_started_at"] = environment.simulation_time
            simulation_event(
                "[InitialShepherdFormationStarted] "
                f"branch={branch_id} started_at={environment.simulation_time:.6f}"
            )

        if branch_id in progressive_branches:
            # Fixed seeds keep their Branch reservation across observation rounds.
            # The rest of each moving cohort is rebuilt and reserved for this round only.
            other_seeds = seed_ids - {state.get("initial_seed_id")}
            candidate_ids = {
                rid for rid in eligible_ids - other_seeds - reserved_ids
                if (robot := robots_by_id[rid]).role == "NORMAL" and not getattr(robot, "role_frozen", False)
                and getattr(robot, "role_branch", None) in (None, branch_id)
                and robot_is_at_branch_entrance(observed_positions[rid], branch)
            }
            reserved_ids.update(_advance_progressive_initial_shepherd_formation(
                observation, robots_by_id, branch, state, observed_positions, candidate_ids,
                eligible_ids, link_visible if line_of_sight is not None else None,
            ))
            if state.get("initial_seed_id") is not None:
                seed_ids.add(state["initial_seed_id"])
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

            # 실제 Branch entrance 영역에 진입한 로봇만 후보로 인정
            if not robot_is_at_branch_entrance(local_position, branch):
                continue

            current_ids.add(robot_id)

        # 현재 Branch entrance에 존재하는 NORMAL 로봇들을 multi-hop 모집 후보로 사용
        candidate_ids = set(current_ids)

        # =================================================
        # 2. Multi-hop Initial Shepherd cohort 구성
        #
        # 가장 깊이 진입한 로봇 = Hop 0
        # → COMM_RANGE를 따라 Hop 1 → Hop 2 → ... 확장
        # hop_layers = Hop별 로봇 집합
        # hop_region_ids = 모든 Hop을 합친 전체 cohort
        # =================================================
        hop_region_ids, hop_layers = collect_initial_shepherd_hop_region(
            observation, branch, candidate_ids,
        )

        # DEBUG용 Hop별 로봇 수
        hop_counts = [len(layer) for layer in hop_layers]

        # =================================================
        # 3. Multi-hop cohort의 최종 물리적 봉쇄 확인
        #
        # 통신상 연결만으로는 입구 봉쇄를 보장할 수 없으므로,
        # 전체 cohort의 lateral coverage를 이용해 Branch 입구의 최대 빈틈(max_gap)을 검사한다.
        # =================================================
        # The legacy reclosure can also revisit the initial formation call
        # site. Keep the uniform tolerance for an opened or marked Branch.
        initial_formation = not reclosure and not state.get("opened") and state.get("marker_id") is None
        coverage = _evaluate_shepherd_coverage(
            observation, branch, hop_region_ids, initial_formation=initial_formation,
        )
        cohort_matches = required_cohort is None or hop_region_ids == required_cohort
        sealed = coverage.covered and cohort_matches
        if ENABLE_SIMULATION_VERBOSE_LOG:
            gap_details = _shepherd_gap_details(coverage)
            role_debug(
                f"initial-shepherd-{branch_id}",
                (
                    "[InitialShepherdCoverage] "
                    f"branch_id={branch_id} candidate_count={len(candidate_ids)} "
                    f"hop_counts={hop_counts} cohort_count={len(hop_region_ids)} "
                    f"{gap_details} "
                    f"left_edge_covered={coverage.left_edge_covered} right_edge_covered={coverage.right_edge_covered} "
                    f"internal_covered={coverage.internal_covered} cohort_covered={coverage.covered} "
                    f"coverage_failure={coverage.failure_reason} required_cohort_matched={cohort_matches} sealed={sealed}"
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

        _freeze_initial_shepherd_cohort(frozen_ids, robots_by_id, branch_id)

        # 해당 Branch의 Initial Shepherd ID와 봉쇄 완료 상태 저장
        state["initial_shepherd_ids"] = set(frozen_ids)
        state["initial_sealed"] = True
        state["opened"] = False

        gap_details = _shepherd_gap_details(coverage)
        simulation_event(
            "[InitialShepherdBoundaryLocked] "
            f"branch={branch_id} count={len(frozen_ids)} "
            f"hop_counts={hop_counts} {gap_details} "
            f"ids={sorted(frozen_ids)}"
        )

        if not reclosure:
            midpoint = branch["entrance_midpoint"]
            axis = branch["branch_axis"].normalize()
            lateral_limit, min_depth = branch_entrance_capture_limits(branch)
            depths = {rid: (local_position_by_id[rid] - midpoint).dot(axis) for rid in frozen_ids}
            seed_id = next(iter(hop_layers[0]))
            started_at = state["initial_formation_started_at"]
            completed_at = environment.simulation_time
            simulation_event(
                "[InitialShepherdFormationCompleted] "
                f"branch={branch_id} entrance_midpoint_local=({midpoint.x:.3f},{midpoint.y:.3f}) "
                f"recruitment_depth=[{min_depth:.3f},inf) "
                f"recruitment_lateral=[{-lateral_limit:.3f},{lateral_limit:.3f}] "
                f"seed_id={seed_id} seed_depth={depths[seed_id]:.3f} "
                f"shepherd_min_depth={min(depths.values()):.3f} "
                f"shepherd_max_depth={max(depths.values()):.3f} "
                f"{gap_details} "
                f"started_at={started_at:.6f} completed_at={completed_at:.6f}"
            )

    # 모든 Branch의 Initial Shepherd boundary가 완성되어야 True
    return all(
        branch_states[branch["id"]]["initial_sealed"]
        for branch in branches
    )


def plan_initial_shepherd_reclosure(branch, cohort_positions, robots_by_id, slots):
    """Assign and verify one settled transverse row in the Junction frame."""
    midpoint = branch["entrance_midpoint"]
    tangent = branch["entrance_tangent"].normalize()
    width = branch["entrance_a"].distance_to(branch["entrance_b"])
    # Leave room for the simulator's rounded wall-contact footprint.
    inset = math.ceil(max(WALL_CONTACT_RADIUS, environment.ROBOT_RADIUS)) + 0.5
    usable_half = width / 2 - inset
    if usable_half <= 0:
        return {}, {}, False
    tolerance = min(environment.FRONTIER_LINE_TARGET_TOLERANCE,
                    0.1 * environment.ROBOT_RADIUS, 0.02 * usable_half)
    coverage_radius = max(WALL_CONTACT_RADIUS, environment.ROBOT_RADIUS)
    spacing = min(environment.FRONTIER_LINE_MAX_INTERNAL_GAP,
                  2 * (coverage_radius + environment.ROBOT_RADIUS)) - 2 * tolerance
    count = math.ceil(2 * usable_half / spacing) + 1
    if not slots.keys() <= cohort_positions.keys():
        slots = {}
    if not slots:
        targets = [midpoint + tangent * (-usable_half + 2 * usable_half * i / (count - 1))
                   for i in range(count)]
        candidates = [SimpleNamespace(robot_id=rid, position=position)
                      for rid, position in sorted(cohort_positions.items())]
        slots = {candidate.robot_id: target for candidate, target, _ in
                 environment.assign_shepherd_slots(candidates, targets)}
    if len(slots) != count:
        return {}, {}, False

    errors = {rid: target - cohort_positions[rid] for rid, target in slots.items()}
    settled = all(error.length() <= tolerance
                  and robots_by_id[rid].velocity.length_squared() <= environment.EPSILON ** 2
                  for rid, error in errors.items())
    laterals = sorted((cohort_positions[rid] - midpoint).dot(tangent) for rid in slots)
    left_gap = max(0.0, laterals[0] + usable_half)
    right_gap = max(0.0, usable_half - laterals[-1])
    internal_gap = max(b - a for a, b in zip(laterals, laterals[1:]))
    ready = (settled and laterals[-1] - laterals[0] >= 2 * usable_half * environment.FRONTIER_LINE_MIN_SPAN_RATIO
             and max(left_gap, right_gap) <= environment.FRONTIER_LINE_MAX_EDGE_GAP
             and internal_gap <= environment.FRONTIER_LINE_MAX_INTERNAL_GAP)
    corrections = {rid: error if error.length() > tolerance else pygame.Vector2()
                   for rid, error in errors.items()}
    return slots, corrections, ready



# Initial Shepherd Role Assignment
# “이 로봇은 이제 이 Branch의 Initial Shepherd야”라고 역할만 바꾸는 함수 (SHEPHERD 역할만 주고 계속 SPH로 움직이게 하는 것)
# Junction 입구 형성 중 선택된 로봇을 임시 SHEPHERD로 전환한다.
# 아직 입구가 완성되지 않았으므로 고정하지 않고 SPH에 따라 계속 이동한다.
# [CURRENT] formation이 봉쇄 판정 후 호출. Robot.role과 role_branch를 설정하고
# freeze를 해제한다. 같은 호출 안에서 이어 freeze_role_robot()이 호출되므로
# 이 경로에는 목표 slot까지 이동하는 중간 Shepherd 단계가 없다. 반환값은 None.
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
# [SHARED] formation 및 dfs_logic의 Marker 생성에서 호출한다. 현재 world 위치를
# role_frozen_position으로 복사하고 역할·Branch 및 속도/가속도를 설정·초기화한다.
# Main Loop의 role_frozen 분기가 이후 위치를 유지한다. 반환값은 None이다.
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
