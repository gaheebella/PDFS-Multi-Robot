# [CURRENT] Distributed Backtracking 준비 중 Anchor를 초기 Shepherd들을 지나
# 전방 NORMAL에 접근시키고, 관측 기반 완료 상태와 이동 명령을 계산한다.
# 목적은 재배치 후 현재 Anchor 위치를 기준으로 Hop과 Shepherd 역할을 다시
# 정하는 것이다. 완료 판정은 군집 전체의 형상이나 연결성을 검증하지 않는다.
#
# final_pdfs Main Loop는 INITIAL_RECRUITMENT에서 Anchor를 정지시키고 초기
# Shepherd ID 집합을 확정한다. 같은 지점에서 yaw를 normalize(yaw+180°)로
# 즉시 변경한 뒤 REPOSITIONING으로 전환한다. 180° 전환은 이 파일이 아니라
# Main Loop에서 수행되며, 이 파일의 이동 함수는 이후 free gap을 따라 회전한다.
# REPOSITIONING 매 substep에 Anchor 관측을 만들고 update_anchor_repositioning()
# 을 호출한다. 완료 시 HOP_REINITIALIZATION으로 전환해 Anchor를 정지시키고,
# 다음 통신 갱신에서 Hop·상대 자세를 다시 계산해 FSM 역할을 재선정한다.
# 재선정된 Shepherd가 있고 계산 완료로 보고되면 ACTIVE_BACKTRACKING으로 간다.
#
# perception의 Anchor 로봇 관측과 LiDAR free gap, anchor_control의 정지 및
# 이동 함수를 사용한다. 관측은 시뮬레이터의 실제 위치 차이를 Anchor heading
# 기준 local 좌표로 변환하며 센싱 범위 밖 로봇은 제외한다. x는 전방(+)/
# 후방(-), y는 우측(+)/좌측(-), 거리는 시뮬레이터 거리 단위다.
# 재배치 중 조건에 해당하는 SHEPHERD는 Main Loop에서 정지하고, NORMAL은
# SPH 힘을 계산해 적분한다. 역할 고정 로봇은 별도 고정 처리된다.
# 로봇 간 경로 충돌 검사 함수는 정의되어 있지만 현재 이동 경로에서 호출되지
# 않는다 [UNVERIFIED]. 통신 연결성 유지 검사도 이 이동 함수에는 없다.

from dataclasses import dataclass
import math
import pygame

from .anchor_control import (
    move_anchor_through_free_gap,
    stop_anchor,
)

from .config import ENABLE_SIMULATION_VERBOSE_LOG
from .perception import (
    find_branch_free_gap,
)

# [CURRENT] evaluate_repositioning_status()가 생성하고 Main Loop와 이동 함수가
# 읽는 상태 묶음이다. 값은 평가 시점의 관측을 반영하며 이후 자동 갱신되지 않는다.
@dataclass
class RepositioningStatus:

    # 초기 ID 집합이 비어 있지 않고 모든 초기 ID가 현재 관측에 포함되는지.
    all_shepherds_observed: bool

    # 전원 관측되고 모든 초기 Shepherd의 Anchor-local x가 -rear_clearance 미만인지.
    shepherds_passed: bool

    # 초기 Shepherd ID를 제외한 전방 NORMAL이 하나 이상 있는지.
    normal_detected: bool

    # 그 전방 NORMAL 중 가장 가까운 중심 간 유클리드 거리; 없으면 무한대.
    nearest_normal_distance: float

    # 추월 및 전방 NORMAL 탐지 및 거리 임계값을 모두 만족했는지.
    completed: bool


def evaluate_repositioning_status(
    observation,
    initial_shepherd_ids,
    normal_approach_distance,
    rear_clearance=0.0,
) -> RepositioningStatus:

    # [CURRENT] update_anchor_repositioning()이 매 호출마다 평가한다.
    # observation은 AnchorNeighborObservation 목록, initial_shepherd_ids는
    # 초기 모집 당시 ID 집합이다. 두 거리 인자와 반환 거리는 시뮬레이터 거리 단위.
    # rear_clearance는 Anchor 후방 x축 여유, normal_approach_distance는
    # 전방 NORMAL 중심까지 허용하는 최대 직선 거리이다. Main Loop 설정값은
    # 각각 2×ROBOT_RADIUS와 3×ROBOT_RADIUS이다.

    # 1. 현재 역할 문자열이 아니라 초기 ID에 속하는 관측 이웃을 수집한다.
    observed_shepherds = [
        neighbor
        for neighbor in observation.neighbors
        if neighbor.robot_id in initial_shepherd_ids
    ]

    observed_shepherd_ids = {
        neighbor.robot_id
        for neighbor in observed_shepherds
    }

    # 2. 빈 초기 집합은 실패다. 관측된 초기 ID 집합이 초기 집합과 같아야 한다.
    #    범위 밖 등으로 한 명이라도 누락되면 추월 완료로 판단하지 않는다.
    all_shepherds_observed = (
        bool(initial_shepherd_ids)
        and observed_shepherd_ids
        == set(initial_shepherd_ids)
    )

    # 3. 각 초기 Shepherd에 대해 local x < -rear_clearance를 모두 요구한다.
    #    이는 현재 Anchor heading의 후방 축 방향 거리 조건이며, 경로상 실제로
    #    추월했는지의 이력이나 횡방향 간격은 검사하지 않는다. 등호는 불충족이다.
    #    예: rear_clearance=2이면 x=-2.1은 통과, x=-2.0은 통과하지 못한다.
    shepherds_passed = (
        all_shepherds_observed
        and all(
            neighbor.relative_position.x
            < -rear_clearance
            for neighbor in observed_shepherds
        )
    )

    # 4. 현재 role이 NORMAL이고 초기 Shepherd ID가 아니며 local x > 0인
    #    관측 이웃만 선택한다. x=0은 전방에 포함되지 않는다.
    front_normals = [
        neighbor
        for neighbor in observation.neighbors
        if neighbor.role == "NORMAL"
        and neighbor.robot_id not in initial_shepherd_ids
        and neighbor.relative_position.x > 0
    ]

    normal_detected = bool(front_normals)

    # 5. 전방 성분 x가 아니라 중심 간 유클리드 거리의 최솟값을 사용한다.
    #    후보가 없으면 inf이므로 거리 판정만으로 완료될 수 없다.
    nearest_normal_distance = min(
        (
            neighbor.distance
            for neighbor in front_normals
        ),
        default=float("inf"),
    )

    # 6. 완료 = 전원 관측 및 전원 x < -rear_clearance 및 전방 NORMAL 존재
    #    및 min(중심 간 거리) <= normal_approach_distance. 경계 거리는 포함된다.
    #    이는 한 전방 NORMAL에 대한 근접 판정이며 군집 전체 후방 여부는 아니다.
    completed = (
        shepherds_passed
        and normal_detected
        and nearest_normal_distance
        <= normal_approach_distance
    )

    return RepositioningStatus(
        all_shepherds_observed=all_shepherds_observed,
        shepherds_passed=shepherds_passed,
        normal_detected=normal_detected,
        nearest_normal_distance=nearest_normal_distance,
        completed=completed,
    )


# =====================================================
# Repositioning Local Robot Collision Check [UNVERIFIED]
# 저장소 Python 호출 검색에서 호출 지점이 확인되지 않아 현재 이동의 충돌 방지로
# 간주할 수 없다. 독립적으로 주어진 local 이동 선분과 관측 로봇을 검사한다.
# =====================================================

def is_repositioning_direction_clear(
    observation,
    direction_local,
    travel_distance,
    anchor_radius,
    robot_radius,
    clearance=0.0,
):

    # observation은 Anchor 주변 관측, direction_local은 local 방향 벡터,
    # travel_distance는 선분 길이, 두 radius와 clearance는 거리 단위다.
    # 충돌 가능성이 없으면 True. 양수가 아닌 이동 거리는 ValueError,
    # 거의 영벡터인 방향은 False를 반환한다.
    # 1. 입력값 검사
    if travel_distance <= 0:
        raise ValueError(
            "travel_distance must be positive"
        )

    if direction_local.length_squared() <= 1e-12:
        return False

    # 2. 이동 방향 정규화
    direction = direction_local.normalize()

    # 3. 최소 중심 거리 = Anchor 반경 + 이웃 반경 + 추가 여유.
    minimum_distance = (
        anchor_radius
        + robot_radius
        + clearance
    )

    # 4. Anchor가 관측한 모든 주변 로봇 검사
    for neighbor in observation.neighbors:

        relative_position = (
            neighbor.relative_position
        )

        # 5. 상대 위치를 단위 이동 방향에 내적해 선분 방향의 투영 거리를 구한다.
        projection = relative_position.dot(
            direction
        )

        # 6. 투영 거리를 [0, travel_distance]로 제한해 선분의 최근접점을 구한다.
        projection = max(
            0.0,
            min(
                projection,
                travel_distance,
            ),
        )

        closest_point = (
            direction * projection
        )

        # 7. 이동 경로와 주변 로봇 사이의 최소 거리
        distance_to_path = (
            relative_position
            - closest_point
        ).length()

        # 8. 최근접 거리가 최소 중심 거리보다 작으면 False; 같으면 통과한다.
        if distance_to_path < minimum_distance:

            return False

    return True



def update_anchor_repositioning(
    anchor,
    observation,
    initial_shepherd_ids,
    normal_approach_distance,
    rear_clearance,
    forward_speed,
    dt,
    corridor_observation,
    yaw_degrees,
):

    # [CURRENT] final_pdfs의 REPOSITIONING 분기가 physics substep마다 호출한다.
    # forward_speed는 전진 속도 상한(거리/초), dt는 시간(초), yaw_degrees는
    # world 기준 heading(도), corridor_observation은 LiDAR scan을 제공한다.
    # 반환값은 (이동 전 평가 status, 새 yaw, 실제 Anchor-local 이동량)이다.
    # free-gap 이동기가 직선 통로의 좌우 벽 거리 보정도 함께 처리한다.


    # 1. 이동 전 관측으로 완료 여부를 평가한다. 이동 후 결과는 다음 호출에 반영된다.
    status = evaluate_repositioning_status(
        observation=observation,
        initial_shepherd_ids=initial_shepherd_ids,
        normal_approach_distance=normal_approach_distance,
        rear_clearance=rear_clearance,
    )

    # 2. Repositioning이 완료되면 Anchor 정지
    if status.completed:

        stop_anchor(anchor)

        return (
            status,
            yaw_degrees,
            pygame.Vector2(),
        )

    # 3. 현재 LiDAR scan 획득
    scan = corridor_observation.lidar_scan

    # 4. scan을 평활화하고 전방 FOV의 연속 free gap 중 유효 폭을 가진 후보를
    #    폭·평균 거리·정면 근접도 순으로 선택해 그 중심 local 각도를 구한다.
    target_gap_angle = find_branch_free_gap(
        scan
    )
    if ENABLE_SIMULATION_VERBOSE_LOG:
        print(
            "[RepositioningNavigation] "
            f"yaw={yaw_degrees:.2f} "
            f"target_gap={target_gap_angle}"
        )

    # 5. 이동 가능한 방향이 없으면 정지
    if target_gap_angle is None:

        stop_anchor(anchor)

        return (
            status,
            yaw_degrees,
            pygame.Vector2(),
        )

    # 6. free gap 방향으로 회전 속도를 제한해 yaw를 갱신한다. 호출된 이동기는
    #    정면 LiDAR 거리와 목표 회전각으로 전진 속도를 정하고 forward_speed로
    #    상한을 둔다. 정면이 막히고 목표 각도가 30°보다 크면 제자리 회전한다.
    #    유효한 직선 통로에서는 횡속도를 더해 새 yaw로 한 번 이동을 시도한다.
    #    integrate_anchor_local_command()는 다음 위치의 벽 walkability를 검사해
    #    막히면 위치를 유지한다. 이 경로는 주변 로봇과의 충돌 검사를 호출하지 않는다.
    new_yaw, local_delta = (
        move_anchor_through_free_gap(
            anchor=anchor,
            scan=scan,
            yaw_degrees=yaw_degrees,
            target_local_angle=target_gap_angle,
            dt=dt,
            max_forward_speed=forward_speed,
        )
    )

    # 7. Anchor의 개별 Heading 동기화
    anchor.heading_deg = new_yaw

    # 8. 이동 전 상태, 새 heading, 벽 검사 결과가 반영된 실제 local 변위를 반환한다.
    return (
        status,
        new_yaw,
        local_delta,
    )
    # [UNVERIFIED] 아래 출력은 바로 앞 return 이후에 있어 이 함수의 정상 실행에서
    # 도달하지 않는다. 기존 코드는 그대로 보존한다.
    print(
        "[RepositioningMovement] "
        f"old_yaw={yaw_degrees:.2f} "
        f"new_yaw={new_yaw:.2f} "
        f"turn={new_yaw - yaw_degrees:.2f} "
        f"moved={local_delta.length():.4f}"
    )
