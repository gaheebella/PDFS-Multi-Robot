import pygame

from .config import (
    FOLLOWING_GAIN,
    FOLLOWING_TARGET_DISTANCE,
    FOLLOWING_MAX_SPEED,
    FOLLOWING_EPSILON,
)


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