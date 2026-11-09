from __future__ import annotations

import math

import pygame

import pygame_simulator.modules.single_junction_sph_dfs_environment as environment

from pygame_simulator.modules.config import WALL_CONTACT_RADIUS


# world 좌표계에서 표현된 위치 차이(offset)를 Anchor 기준의 로컬 좌표계로 변환한다.
# Anchor의 yaw(진행 방향)를 기준으로 forward(전방)와 right(우측) 단위벡터를 만들고,
# offset을 각 방향에 투영(dot product)하여 전방/우측 상대거리를 계산한다.
# 반환값의 x는 Anchor 기준 앞(+)/뒤(-) 방향 거리,
# y는 Anchor 기준 오른쪽(+)/왼쪽(-) 방향 거리를 의미한다.
# 따라서 map상의 절대 위치를 직접 사용하는 것이 아니라,
# 두 위치 사이의 offset을 Anchor 방향 기준의 상대 좌표로 표현할 때 사용한다.
def world_offset_to_anchor_local(
    offset: pygame.Vector2,
    yaw_degrees: float,
) -> pygame.Vector2:

    # Anchor의 yaw를 degree에서 radian으로 변환
    yaw = math.radians(yaw_degrees)

    # Anchor가 바라보는 전방 방향의 단위벡터
    forward = pygame.Vector2(
        math.cos(yaw),
        math.sin(yaw),
    )

    # Anchor의 전방 방향에서 90° 회전한 우측 방향의 단위벡터
    right = pygame.Vector2(
        -math.sin(yaw),
        math.cos(yaw),
    )

    # offset을 forward와 right 방향에 각각 투영하여
    # world-frame offset → Anchor-local (전방, 우측) 상대좌표로 변환
    return pygame.Vector2(
        offset.dot(forward),
        offset.dot(right),
    )



# Anchor 기준 로컬 좌표계로 표현된 벡터를 다시 world 좌표계의 방향 벡터로 변환한다.
# local_vector.x는 Anchor 기준 전방(+)/후방(-) 성분,
# local_vector.y는 Anchor 기준 우측(+)/좌측(-) 성분을 의미한다.
# Anchor의 yaw를 이용해 world 좌표계에서의 forward와 right 단위벡터를 만든 뒤,
# 두 방향 성분을 결합하여 실제 world-frame 벡터를 계산한다.
# world_offset_to_anchor_local()과 반대 방향의 좌표 변환에 해당한다.
def anchor_local_to_world(
    local_vector: pygame.Vector2,
    yaw_degrees: float,
) -> pygame.Vector2:

    # Anchor의 yaw를 degree에서 radian으로 변환
    yaw = math.radians(yaw_degrees)

    # world 좌표계에서 Anchor가 바라보는 전방 방향 단위벡터
    forward = pygame.Vector2(
        math.cos(yaw),
        math.sin(yaw),
    )

    # world 좌표계에서 Anchor 기준 우측 방향 단위벡터
    right = pygame.Vector2(
        -math.sin(yaw),
        math.cos(yaw),
    )

    # 로컬 벡터의 전방 성분(x)과 우측 성분(y)을
    # 각각 world-frame의 forward/right 방향으로 변환한 뒤 합산
    return (
        forward * local_vector.x
        + right * local_vector.y
    )


# 로봇의 현재 위치에서 로봇 반경까지 포함한 영역이 실제 이동 가능한 공간인지 검사한다.
# 사전 정의된 UP/LEFT/RIGHT/BOTTOM 영역은 사용하지 않고,
# 실제 map의 walkable_mask만 이용하여 벽 및 obstacle과의 물리적 충돌 여부를 판단한다.
# 로봇 중심과 상·하·좌·우·대각선 총 9개 지점을 검사하며,
# 하나라도 map 밖이거나 이동 불가능한 pixel이면 False, 모두 안전하면 True를 반환한다.
def physical_is_walkable(
    position: pygame.Vector2,
    radius: float,
) -> bool:

    # 검사할 로봇 중심 위치를 pixel 좌표의 정수값으로 변환
    x = int(round(position.x))

    y = int(round(position.y))

    # 실제 충돌 판정에 사용할 반경 결정
    # 로봇 자체 radius와 벽 접촉을 고려한 WALL_CONTACT_RADIUS 중
    # 더 큰 값을 사용하여 로봇 외곽이 벽을 침범하지 않도록 한다.
    contact_radius = max(radius, WALL_CONTACT_RADIUS)

    # 실제 pixel 단위로 검사할 반경 계산
    # 최소 1 pixel 이상이며 소수점 반경은 ceil하여 보수적으로 처리
    pixel_radius = max(1, int(math.ceil(contact_radius)))

    # 로봇 중심에서 대각선 방향으로도 같은 반경만큼 떨어진 점을 검사하기 위해
    # x, y 각각의 대각선 offset을 계산한다.
    # diagonal² + diagonal² ≈ pixel_radius²
    diagonal = int(round(pixel_radius/ math.sqrt(2.0)))

    # 로봇이 차지하는 원형 영역을 근사하기 위해 총 9개 지점을 검사
    # 중심 1개 + 상하좌우 4개 + 대각선 4개
    test_points = [
        (x, y),                         # 중심
        (x + pixel_radius, y),          # 오른쪽
        (x - pixel_radius, y),          # 왼쪽
        (x, y + pixel_radius),          # 아래쪽
        (x, y - pixel_radius),          # 위쪽
        (x + diagonal, y + diagonal),   # 오른쪽 아래
        (x + diagonal, y - diagonal),   # 오른쪽 위
        (x - diagonal, y + diagonal),   # 왼쪽 아래
        (x - diagonal, y - diagonal),   # 왼쪽 위
    ]

    # 실제 map geometry를 기반으로 생성된 이동 가능 영역 mask
    mask = environment.walkable_mask

    # mask의 가로/세로 크기
    mask_width, mask_height = mask.get_size()

    # 9개의 검사점이 모두 이동 가능한 영역에 있는지 확인
    for px, py in test_points:

        # 검사점이 map 범위를 벗어나면 이동 불가능
        if not (
            0 <= px < mask_width
            and
            0 <= py < mask_height
        ):
            return False

        if mask.get_at((px, py)) == 0:
            print(
                "[WallCollisionPixel] "
                f"position=({position.x:.4f}, {position.y:.4f}) "
                f"center_pixel=({x}, {y}) "
                f"blocked_pixel=({px}, {py}) "
                f"radius={pixel_radius}"
            )
            return False

    # 로봇 중심과 외곽의 모든 검사점이 이동 가능한 영역이면
    # 해당 위치에 로봇이 물리적으로 존재할 수 있다고 판단
    return True



# 두 각도(first, second) 사이의 최소 각도 차이를 계산한다.
# 360° 원형 각도를 고려하여 -180°~+180° 범위로 차이를 정규화한 뒤 절댓값을 반환한다.
# 따라서 0°와 359°처럼 숫자상 차이는 크지만 실제 방향은 가까운 경우에도
# 실제 최소 각도 차이인 1°로 계산할 수 있다.
# LiDAR Opening의 방향이나 center angle이 서로 얼마나 가까운지 비교할 때 사용한다.
def circular_error(first: float, second: float) -> float:
    return abs((first - second + 180.0) % 360.0 - 180.0)



# 두 대각선 선분의 실제 교차점을 계산한다.
# 두 선분이 평행하거나, 교차점이 두 선분의 범위 밖에 있으면 None을 반환한다.
# Junction의 네 corner로 만든 두 대각선의 교차점을 Junction center로 구할 때 사용한다.
def diagonal_segment_intersection(
    first_start: pygame.Vector2,
    first_end: pygame.Vector2,
    second_start: pygame.Vector2,
    second_end: pygame.Vector2,
) -> pygame.Vector2 | None:

    # 각 대각선의 시작점→끝점 방향 벡터
    first_direction = first_end - first_start
    second_direction = second_end - second_start

    # 두 방향 벡터의 cross product로 평행 여부 확인
    determinant = first_direction.cross(second_direction)

    # cross product가 거의 0이면 두 대각선이 평행하므로 교차점 계산 불가
    if abs(determinant) <= environment.EPSILON:
        return None

    # 두 대각선 시작점 사이의 상대 벡터
    offset = second_start - first_start

    # 각 선분에서 교차점이 시작점으로부터 어느 비율(t)에 위치하는지 계산
    first_t = offset.cross(second_direction) / determinant
    second_t = offset.cross(first_direction) / determinant

    # t가 0~1 범위를 벗어나면 무한 직선끼리는 만나더라도
    # 실제 두 대각선 '선분' 내부에서 교차하는 것은 아니므로 제외
    if not (0.0 <= first_t <= 1.0 and 0.0 <= second_t <= 1.0):
        return None

    # 첫 번째 대각선을 따라 교차점의 실제 좌표 계산
    return first_start + first_direction * first_t



# 같은 방향을 나타내는 여러 각도 표현을 -180° ~ +180° 범위 하나로 통일하는 함수
# 입력된 각도를 -180° ~ +180° 범위로 정규화한다.
# LiDAR Opening 방향이나 Anchor 회전 방향의 각도 차이를 일관되게 비교할 때 사용한다.
def normalize_angle(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0



# 특정 각도가 Branch/Opening의 angular sector 안에 들어오는지 검사하는 함수
# 주어진 angle이 start~end로 정의된 각도 구간(sector) 안에 포함되는지 판단한다.
# 0°/360° 경계를 넘어가는 sector도 올바르게 처리한다.
def angle_inside_sector(angle: float, start: float, end: float) -> bool:

    # 비교하기 쉽도록 모든 각도를 0°~360° 범위로 변환
    angle = angle % 360.0
    start = start % 360.0
    end = end % 360.0

    # 일반적인 sector: start → end가 0° 경계를 지나지 않는 경우
    if start <= end:
        return start <= angle <= end

    # 0°/360° 경계를 넘어가는 sector는
    # start 이상이거나 end 이하이면 sector 내부로 판단
    return angle >= start or angle <= end



# Anchor에서 특정 방향으로 ray를 쐈을 때
# Branch 입구와 만나는 지점까지의 거리를 계산한다.
def ray_to_branch_mouth_range(
    direction: pygame.Vector2,
    mouth_a: pygame.Vector2,
    mouth_b: pygame.Vector2,
) -> float | None:

    # Branch mouth의 한쪽 끝점에서 다른 끝점으로 향하는 선분 벡터
    mouth_vector = mouth_b - mouth_a

    # ray 방향과 mouth 선분의 cross product 계산
    # 두 벡터가 평행하면 교차점을 계산할 수 없음
    denominator = direction.cross(mouth_vector)

    if abs(denominator) <= environment.EPSILON:
        return None

    # Anchor 원점에서 direction을 따라 얼마만큼 이동하면
    # mouth 선분과 만나는지 나타내는 ray상의 거리
    ray_range = mouth_a.cross(mouth_vector) / denominator

    # 교차점이 mouth_a→mouth_b 선분의 어느 위치에 있는지 나타내는 비율
    # 0 = mouth_a, 1 = mouth_b, 0~1 = 실제 mouth 선분 내부
    segment_ratio = mouth_a.cross(direction) / denominator

    # 교차점이 Anchor 뒤쪽에 있으면 유효한 ray 교차가 아니므로 제외
    if ray_range < 0.0:
        return None

    # 무한 직선끼리는 만나더라도 실제 Branch mouth 선분 밖에서 만나면 제외
    if not (0.0 <= segment_ratio <= 1.0):
        return None

    # Anchor에서 Branch mouth와의 교차점까지의 local range 반환
    return float(ray_range)