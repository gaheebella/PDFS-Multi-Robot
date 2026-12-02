import pygame

from .config import (
    FOLLOWING_GAIN,
    FOLLOWING_TARGET_DISTANCE,
    FOLLOWING_MAX_SPEED,
    FOLLOWING_EPSILON,
)


from dataclasses import dataclass

# =========================================================
# Relative Position-based Following
# =========================================================

def compute_following_velocity(
    relative_position,
    target_distance=FOLLOWING_TARGET_DISTANCE,
    gain=FOLLOWING_GAIN,
    max_speed=FOLLOWING_MAX_SPEED,
):

    # 1. 추종 대상이 없으면 정지
    if relative_position is None:

        return pygame.Vector2()

    # 2. 현재 상대 거리 계산
    distance = relative_position.length()

    # 3. 0으로 나누는 오류 방지
    if distance <= FOLLOWING_EPSILON:

        return pygame.Vector2()

    # 4. 추종 대상 방향의 단위 벡터
    direction = relative_position / distance

    # 5. 현재 거리와 목표 거리의 오차
    error = distance - target_distance

    # 6. Following 목표 속도 계산
    velocity = gain * error * direction

    # 7. 최대 속도 제한
    if velocity.length() > max_speed:

        velocity.scale_to_length(max_speed)

    # 8. Local Coordinate 기준 목표 속도 반환
    return velocity



# =========================================================
# Direct Anchor Following
# =========================================================

def compute_direct_anchor_following(
        
    observation,
    target_distance=FOLLOWING_TARGET_DISTANCE,
    gain=FOLLOWING_GAIN,
    max_speed=FOLLOWING_MAX_SPEED,
):

    # Anchor 직접 관측 불가
    if not observation.anchor_visible:

        return pygame.Vector2()

    # Anchor의 상대 위치를 이용하여 추종
    return compute_following_velocity(
        relative_position=(
            observation.anchor_relative_position
        ),
        target_distance=target_distance,
        gain=gain,
        max_speed=max_speed,
    )



# =========================================================
# Parent Candidate Selection
# =========================================================

def select_following_parent(
        
    observation,
    own_hop,
    neighbor_hops,
    previous_parent_id=None,
):

    # 1. 자신의 Hop 정보가 유효하지 않으면
    # Parent 선택 불가
    if not (1 <= own_hop < float("inf")):
        return None

    candidates = []

    # 2. 자신의 센싱 범위 내 이웃만 확인
    for neighbor in observation.neighbors:

        neighbor_id = neighbor.robot_id

        # 3. 이웃의 Hop 정보 확인
        neighbor_hop = neighbor_hops.get(
            neighbor_id,
            float("inf"),
        )

        # 4. 자신보다 낮은 Hop만 후보로 선택
        if not (1 <= neighbor_hop < own_hop):
            continue

        candidates.append(neighbor)

    # 5. 후보가 없으면 None 반환
    if not candidates:
        return None

    # 6. 기존 Parent가 유효하면 유지
    for candidate in candidates:

        if candidate.robot_id == previous_parent_id:

            return candidate

    # 7. 새로운 Parent가 필요하면
    # 가장 가까운 후보 선택
    return min(
        candidates,
        key=lambda neighbor: (
            neighbor.distance,
            neighbor.robot_id,
        ),
    )



# =========================================================
# Following Control Result
# =========================================================

@dataclass
class FollowingResult:

    velocity_local: pygame.Vector2

    parent_id: int | None

    following_type: str


# =========================================================
# Integrated Following Control
# =========================================================

def compute_shepherd_following(
    observation,
    anchor_id,
    own_hop,
    neighbor_hops,
    previous_parent_id=None,
    target_distance=FOLLOWING_TARGET_DISTANCE,
    gain=FOLLOWING_GAIN,
    max_speed=FOLLOWING_MAX_SPEED,
):

    # 1. 자신의 Hop 정보가 유효하지 않으면 정지
    if not (1 <= own_hop < float("inf")):

        return FollowingResult(
            velocity_local=pygame.Vector2(),
            parent_id=None,
            following_type="STOP",
        )

    # 2. Anchor를 직접 관측할 수 있으면 우선 추종
    if (
        observation.anchor_visible
        and observation.anchor_relative_position is not None
    ):

        velocity = compute_following_velocity(
            relative_position=(
                observation.anchor_relative_position
            ),
            target_distance=target_distance,
            gain=gain,
            max_speed=max_speed,
        )

        return FollowingResult(
            velocity_local=velocity,
            parent_id=anchor_id,
            following_type="DIRECT",
        )

    # 3. Anchor를 관측할 수 없으면 Parent 선택
    parent = select_following_parent(
        observation=observation,
        own_hop=own_hop,
        neighbor_hops=neighbor_hops,
        previous_parent_id=previous_parent_id,
    )

    # 4. Parent가 없으면 정지
    if parent is None:

        return FollowingResult(
            velocity_local=pygame.Vector2(),
            parent_id=None,
            following_type="STOP",
        )

    # 5. Parent 기준 Following 속도 계산
    velocity = compute_following_velocity(
        relative_position=parent.relative_position,
        target_distance=target_distance,
        gain=gain,
        max_speed=max_speed,
    )

    return FollowingResult(
        velocity_local=velocity,
        parent_id=parent.robot_id,
        following_type="PARENT",
    )


# =========================================================
# Following + Conditional Local SPH
# =========================================================

def combine_following_and_sph_velocity(
    following_velocity_local: pygame.Vector2,
    sph_velocity_local: pygame.Vector2,
    max_speed: float = FOLLOWING_MAX_SPEED,
) -> pygame.Vector2:

    # 1. 유효한 최대 속도 확인
    if max_speed <= 0.0:

        raise ValueError(
            "max_speed must be positive"
        )

    # 2. Following과 SPH 속도 보정 결합
    velocity = (
        following_velocity_local
        + sph_velocity_local
    )

    # 3. 최종 이동 속도 제한
    if velocity.length() > max_speed:

        velocity.scale_to_length(max_speed)

    # 4. 최종 Local Coordinate 속도 반환
    return velocity