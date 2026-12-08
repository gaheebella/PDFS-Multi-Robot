from dataclasses import dataclass
import math
import pygame

from .anchor_control import (
    move_anchor_through_free_gap,
    stop_anchor,
)

from .perception import (
    find_branch_free_gap,
)

@dataclass
class RepositioningStatus:

    all_shepherds_observed: bool

    shepherds_passed: bool

    normal_detected: bool

    nearest_normal_distance: float

    completed: bool


def evaluate_repositioning_status(
    observation,
    initial_shepherd_ids,
    normal_approach_distance,
    rear_clearance=0.0,
) -> RepositioningStatus:

    # 1. 현재 Anchor가 관측한 초기 Shepherd
    observed_shepherds = [
        neighbor
        for neighbor in observation.neighbors
        if neighbor.robot_id in initial_shepherd_ids
    ]

    observed_shepherd_ids = {
        neighbor.robot_id
        for neighbor in observed_shepherds
    }

    # 2. 초기 Shepherd 전원 관측 여부
    all_shepherds_observed = (
        bool(initial_shepherd_ids)
        and observed_shepherd_ids
        == set(initial_shepherd_ids)
    )

    # 3. Anchor가 모든 Shepherd를 앞질렀는지 확인
    shepherds_passed = (
        all_shepherds_observed
        and all(
            neighbor.relative_position.x
            < -rear_clearance
            for neighbor in observed_shepherds
        )
    )

    # 4. Anchor 전방의 NORMAL 탐색
    front_normals = [
        neighbor
        for neighbor in observation.neighbors
        if neighbor.role == "NORMAL"
        and neighbor.robot_id not in initial_shepherd_ids
        and neighbor.relative_position.x > 0
    ]

    normal_detected = bool(front_normals)

    # 5. 가장 가까운 전방 NORMAL까지의 거리
    nearest_normal_distance = min(
        (
            neighbor.distance
            for neighbor in front_normals
        ),
        default=float("inf"),
    )

    # 6. 최종 Repositioning 완료 판단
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
# Repositioning Local Robot Collision Check
# =====================================================

def is_repositioning_direction_clear(
    observation,
    direction_local,
    travel_distance,
    anchor_radius,
    robot_radius,
    clearance=0.0,
):

    # 1. 입력값 검사
    if travel_distance <= 0:
        raise ValueError(
            "travel_distance must be positive"
        )

    if direction_local.length_squared() <= 1e-12:
        return False

    # 2. 이동 방향 정규화
    direction = direction_local.normalize()

    # 3. 로봇 사이에 필요한 최소 중심 거리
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

        # 5. 주변 로봇 위치를 이동 방향에 투영
        projection = relative_position.dot(
            direction
        )

        # 6. 이동 경로 선분에서 가장 가까운 지점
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

        # 8. 충돌 가능성이 있으면 이동 불가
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

    # 1. 현재 Repositioning 완료 여부 판단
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

    # 4. 기존 Anchor 알고리즘으로
    #    이동 가능한 통로 방향 탐색
    target_gap_angle = find_branch_free_gap(
        scan
    )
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

    # 6. 기존 Anchor 이동 알고리즘 재사용
    #    Heading 갱신 및 전진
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

    # 8. 완료 상태, 변경된 Heading,
    #    실제 이동량 반환
    return (
        status,
        new_yaw,
        local_delta,
    )
    print(
        "[RepositioningMovement] "
        f"old_yaw={yaw_degrees:.2f} "
        f"new_yaw={new_yaw:.2f} "
        f"turn={new_yaw - yaw_degrees:.2f} "
        f"moved={local_delta.length():.4f}"
    )
