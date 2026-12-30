# [SHARED] 시뮬레이터의 좌표계 변환, mask 기반 벽 검사, 원형 각도와 선분
# 교차를 제공한다. perception은 상대 관측과 Junction 대각선 교점을 만들고,
# anchor_control과 swarm_control은 물리 이동 후보를 검사한다. Branch mouth·
# tangent·normal 생성과 통로 폭 계산은 주로 perception.py에서 수행하며,
# Initial Shepherd coverage의 위치 투영과 구간 합병은 initial_shepherd.py에 있다.
# 일반적인 점-선분 최단거리 함수는 이 파일에서 확인되지 않았다.
#
# world 좌표는 시뮬레이터 map/mask의 공통 좌표다. Pygame 화면에서는 x가
# 오른쪽, y가 아래쪽이 양수이고 heading/yaw는 world +x에서 (cosθ,sinθ)로
# 향하는 각도(도)이므로 양의 각은 화면상 시계 방향이다. local 원점은 기준
# 로봇의 중심이며 x는 전방, y는 우측이다. Anchor-local은 Anchor heading,
# Robot-local은 해당 Robot heading을 기준으로 하므로 서로 일반적으로 다르다.
# 같은 변환 함수를 어느 로봇의 heading과 offset으로 부르느냐에 따라 구별된다.
#
# 두 변환 함수는 벡터의 축만 회전한다. world 절대 위치 p를 local 위치로 바꾸려면
# 먼저 원점 o를 빼 R(-θ)(p-o)를 계산하고, local 위치 p_l을 world 절대 위치로
# 만들려면 o+R(θ)p_l을 계산해야 한다. 함수들은 원점의 평행이동을 직접 하지
# 않는다. 센싱 모사는 world 위치 차이를 입력으로 사용하고 물리 엔진은 world
# 위치를 갱신한다. 개별 제어 판단의 local 관측과 이를 생성하는 시뮬레이터의
# 절대 상태 접근은 구별해야 한다. 실제 로봇에는 대응 상대 관측과 기준 heading
# 또는 좌표계 간 상대 회전이 필요하며 이 파일이 센서/localization을 제공하지 않는다.
# [UNVERIFIED] 아래 표시 함수의 현재 호출 여부는 확인되지 않았고, Coverage
# 미실행만으로 이전 코드나 삭제 가능 코드라고 판단하지 않는다.

from __future__ import annotations

import math

import pygame

import pygame_simulator.modules.single_junction_sph_dfs_environment as environment

from pygame_simulator.modules.config import ENABLE_SIMULATION_VERBOSE_LOG, WALL_CONTACT_RADIUS


# world 좌표계에서 표현된 위치 차이(offset)를 Anchor 기준의 로컬 좌표계로 변환한다.
# Anchor의 yaw(진행 방향)를 기준으로 forward(전방)와 right(우측) 단위벡터를 만들고,
# offset을 각 방향에 투영(dot product)하여 전방/우측 상대거리를 계산한다.
# 반환값의 x는 Anchor 기준 앞(+)/뒤(-) 방향 거리,
# y는 Anchor 기준 오른쪽(+)/왼쪽(-) 방향 거리를 의미한다.
# 따라서 map상의 절대 위치를 직접 사용하는 것이 아니라,
# 두 위치 사이의 offset을 Anchor 방향 기준의 상대 좌표로 표현할 때 사용한다.
# [SHARED] perception의 Anchor/개별 관측 및 anchor_control의 실제 이동량이 호출.
# world offset=(dx,dy), θ=yaw_degrees(도), c=cosθ, s=sinθ이면 반환은
# (c·dx+s·dy, -s·dx+c·dy)=R(-θ)offset이다. 입력·출력의 거리 또는 속도
# 단위는 그대로다. 예: θ=90°, world offset=(0,2)이면 local=(2,0).
# 절대 위치를 그대로 넘기면 원점 차감이 없어 상대 위치가 되지 않는다.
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
# [SHARED] anchor_control.integrate_anchor_local_command() 등에서 호출한다.
# local=(x,y), c=cosθ, s=sinθ이면 반환은 (c·x-s·y, s·x+c·y)=R(θ)local.
# θ=90°, local=(2,0)이면 world 변위=(0,2). yaw는 도이고 함수는 기준 원점의
# 위치를 더하지 않는다. 위 world→local의 역회전으로 벡터의 단위를 유지한다.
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
# [SHARED] world 후보 중심 position과 물리 radius를 받아 bool 반환. M은 맵
# 다각형의 자유영역에서 장애물을 제거한 walkable_mask를 생성한다. Anchor의
# integrate_anchor_local_command()와 NORMAL/분산 Shepherd의 move_sph_by_axes()
# 가 후보 끝점을 검사한다. 기존 Shepherd 이동에서도 호출되나 경로별 도달성은 별도다.
# 중심을 round해 정수 pixel로 만들고 r=max(1,ceil(max(radius,WALL_CONTACT_RADIUS))),
# 대각 offset=round(r/√2). 중심·상하좌우·네 대각의 9점이 mask 안이고 모두
# nonzero면 True, 하나라도 범위 밖/0이면 False다. 벽까지의 정확한 거리나 원판
# 전체를 계산하지 않으며 시작점→끝점 연속 경로와 다른 로봇은 검사하지 않는다.
# 따라서 얇은 벽 관통 및 원판 외곽 전체의 비충돌을 일반적으로 보장하지 않는다.
# 현재 M의 Robot 반경 0.8×0.576=0.4608, WALL_CONTACT_RADIUS=3이므로 검사
# r=3 pixel이다. 전자는 Robot.radius 및 다른 물리 계산의 값, 후자는 렌더링 반경
# 2와 벽 표시 폭 2/2에서 정의된 벽 여유다. 둘의 차이만으로 오류라 단정할 수 없다.
# I의 Guard coverage도 max(ROBOT_RADIUS,WALL_CONTACT_RADIUS)=3을 투영 반폭으로
# 쓰지만 허용 최대 gap은 2×ROBOT_RADIUS=0.9216이다. 이는 별도의 투영 판정이다.
def physical_is_walkable(
    position: pygame.Vector2,
    radius: float,
    *,
    log_collision: bool = True,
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
            if log_collision and ENABLE_SIMULATION_VERBOSE_LOG:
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
# [SHARED] 각도 두 개(도)의 원형 최소 차이 |((first-second+180)%360)-180|를
# 0~180도로 반환. perception의 ray 선택·Opening association/등록에서 사용한다.
def circular_error(first: float, second: float) -> float:
    return abs((first - second + 180.0) % 360.0 - 180.0)



# 두 대각선 선분의 실제 교차점을 계산한다.
# 두 선분이 평행하거나, 교차점이 두 선분의 범위 밖에 있으면 None을 반환한다.
# Junction의 네 corner로 만든 두 대각선의 교차점을 Junction center로 구할 때 사용한다.
# [CURRENT] perception.estimate_local_junction_center()가 같은 좌표계의 네
# corner를 전달한다. d1=b-a, d2=d-c, Δ=d1×d2, o=c-a에 대해
# t=(o×d2)/Δ, u=(o×d1)/Δ. |Δ|<=EPSILON 또는 t,u가 [0,1] 밖이면 None,
# 아니면 a+t·d1을 반환한다. 무한 직선이 아닌 두 선분의 교점이다.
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
# [SHARED] 각도(도)를 (angle+180)%360-180으로 [-180,180)에 정규화한다.
# perception·relative_pose·anchor_control 및 Main Loop가 사용; 180도는 -180도다.
def normalize_angle(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0



# 특정 각도가 Branch/Opening의 angular sector 안에 들어오는지 검사하는 함수
# 주어진 angle이 start~end로 정의된 각도 구간(sector) 안에 포함되는지 판단한다.
# 0°/360° 경계를 넘어가는 sector도 올바르게 처리한다.
# [UNVERIFIED] 각도 세 값을 [0,360)으로 바꾼 뒤 start→end의 양 끝 포함
# sector 내 여부를 반환한다. wrap이면 angle>=start 또는 angle<=end다.
# 저장소 modules의 Python 정적 호출 지점은 확인되지 않았다.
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
# [UNVERIFIED] 같은 local 프레임의 ray 방향 d와 mouth 끝점 a,b로 원점에서
# ray와 선분의 교차 계수 t를 반환한다. m=b-a, Δ=d×m,
# t=(a×m)/Δ, u=(a×d)/Δ; 평행, t<0 또는 u가 [0,1] 밖이면 None이다.
# d가 단위벡터일 때 t가 거리이며 이 함수는 d의 길이를 검증하지 않는다.
# 저장소 modules의 Python 정적 호출 지점은 확인되지 않았다.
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
