from __future__ import annotations

import math

import pygame

import pygame_simulator.modules.single_junction_sph_dfs_environment as environment

from pygame_simulator.modules.geometry import physical_is_walkable


# This is selected from the initial deployment's row/column topology, before
# the simulation begins.  It is not inferred from runtime world positions.
INITIAL_ANCHOR_ID: int | None = None


# Initial Robot Grid / Anchor Creation
# Base 영역에 로봇들을 staggered grid 형태로 배치하고, 군집 중앙보다 앞쪽 row의 중앙 로봇을 초기 Anchor로 선택한다.
def create_staggered_grid_robots(
    robot_count: int,
) -> list[environment.Robot]:

    global INITIAL_ANCHOR_ID

    # 초기 Anchor와 로봇/배치정보 초기화
    INITIAL_ANCHOR_ID = None
    robots: list[environment.Robot] = []
    spawn_slots: list[tuple[int, int, int, int]] = []

    # 로봇 간 가로/세로 배치 간격
    dx = environment.GRID_SPACING
    dy = math.sqrt(3.0) / 3.0 * dx

    # Base 내부에서 로봇을 배치할 수 있는 좌우/상하 범위 계산
    usable_left = (
        environment.center_x - environment.half_width
        + environment.ROBOT_RADIUS + environment.INITIAL_GRID_SIDE_MARGIN
    )
    usable_right = (
        environment.center_x + environment.half_width
        - environment.ROBOT_RADIUS - environment.INITIAL_GRID_SIDE_MARGIN
    )
    top = (
        environment.center_y + environment.half_width
        + 12.0 * environment.MAP_SCALE
    )
    bottom = (
        environment.center_y + environment.half_width + environment.base_length
        - environment.ROBOT_RADIUS - 7.0 * environment.MAP_SCALE
    )

    # 한 row에 배치할 수 있는 최대 로봇 수
    max_columns = max(1, int((usable_right - usable_left) // dx) + 1)

    # Base 아래쪽부터 위쪽으로 staggered grid 형태의 로봇 생성
    robot_id = 0
    row = 0

    while robot_id < robot_count:
        y = bottom - row * dy

        # Base 배치 영역을 벗어나면 생성 종료
        if y < top:
            print(f"Warning: only {len(robots)} robots fit.")
            break

        # 홀수 row는 한 칸 줄여 staggered 형태 생성
        row_count = max_columns if row % 2 == 0 else max(1, max_columns - 1)
        row_width = (row_count - 1) * dx
        row_left = environment.center_x - 0.5 * row_width

        # 현재 row의 로봇 생성 및 배치정보 저장
        for column in range(row_count):
            if robot_id >= robot_count:
                break

            robot = environment.Robot(row_left + column * dx, y, robot_id)
            robots.append(robot)
            spawn_slots.append((row, column, row_count, robot_id))
            robot_id += 1

        row += 1

    # 생성된 로봇이 없으면 그대로 반환
    if not spawn_slots:
        return robots

    # 실제 로봇이 배치된 row 목록
    used_rows = sorted({
        row for row, _, _, _ in spawn_slots
    })

    # 전체 군집 중앙보다 앞쪽에 있는 row를 Anchor row로 선택
    center_index = len(used_rows) // 2
    anchor_index = min(len(used_rows) - 1, center_index + 16)
    anchor_row = used_rows[anchor_index]

    # 선택된 Anchor row에 속한 로봇들
    anchor_row_slots = [
        item for item in spawn_slots
        if item[0] == anchor_row
    ]

    # 해당 row에서 좌우 중앙에 가장 가까운 로봇을 초기 Anchor로 선택
    _, _, _, INITIAL_ANCHOR_ID = min(
        anchor_row_slots,
        key=lambda item: abs(item[1] - (item[2] - 1) / 2.0),
    )

    # 선택된 초기 Anchor 정보 출력
    print(
        "[InitialAnchor] "
        f"id={INITIAL_ANCHOR_ID} "
        f"row={anchor_row} "
        "source=FORWARD_DEPLOYMENT_SLOT"
    )

    return robots




# [1] 주변 로봇 탐색
#     ↓
# Spatial Grid에서 주변 cell의 로봇들을 후보로 탐색
#     ↓
# 실제 거리 ≤ Smoothing Length h 인 로봇만 SPH 이웃으로 사용

# [2] SPH Pressure Force 계산
#     ↓
# 각 이웃의 density와 pressure를 이용해 압력력 계산
#     ↓
# 밀도 차이에 따라 로봇들이 퍼지거나 모이는 힘 발생

# [3] SPH Viscosity Force 계산
#     ↓
# 상대 위치 + 상대 속도 확인
#     ↓
# 서로 접근 중인 이웃에 Artificial Viscosity 적용
#     ↓
# 급격한 상대 운동을 완화

# [4] 최종 SPH 가속도
#     ↓
# f_SPH = f_press + f_vis
#     ↓
# force limit / acceleration limit
#     ↓
# robot.acceleration 저장

# [5] 가속도 → 속도
#     ↓
# v ← v + a·dt
#     ↓
# 최대 속도 제한

# [6] 속도 → 위치
#     ↓
# x, y 방향 이동 시도
#     ↓
# physical_is_walkable()로 벽 충돌 검사
#     ↓
# 이동 가능 → 위치 갱신
# 벽 충돌 → 해당 방향 속도 반사

# [7] 실제 이동 결과 저장
#     ↓
# commanded_velocity = 계산된 속도
# observed_velocity = 실제 위치 변화 / dt
#     ↓
# acceleration 초기화
#     ↓
# 다음 simulation step



# =========================================================
# Shared SPH Pairwise Pressure Force
# =========================================================

def compute_sph_pair_pressure_force(
    relative_offset: pygame.Vector2,
    density_i: float,
    density_j: float,
    pressure_i: float,
    pressure_j: float,
    smoothing_length: float,
) -> pygame.Vector2:

    # 1. 두 로봇 사이의 거리
    distance_sq = relative_offset.length_squared()

    # 2. SPH 상호작용 범위 확인
    if (
        distance_sq <= environment.EPSILON
        or distance_sq > smoothing_length**2
    ):

        return pygame.Vector2()

    # 3. 기존 SPH Kernel Gradient
    gradient = environment.spiky_gradient(
        relative_offset,
        smoothing_length,
    )

    # 4. 기존 대칭형 Pressure coefficient
    pressure_coefficient = (
        pressure_i
        / max(density_i**2, environment.EPSILON)

        + pressure_j
        / max(density_j**2, environment.EPSILON)
    )

    # 5. 기존 SPH Pressure Force
    return -pressure_coefficient * gradient




# =========================================================
# SPH Internal Force
#
# 각 로봇의 주변 이웃에 대해 압력력과 점성력을 계산하고,
# f_SPH = f_press + f_vis 로 최종 SPH 가속도를 결정한다.

# limit_vector() 는 수식 자체의 구성 요소가 아닌, 
# 시뮬레이션 구현 시 힘이나 가속도가 비정상적으로 커져 로봇이 튀는 것을 방지하기 위해 최대값에서 잘라서 더 이상 커지지 않도록 상한을 두는 것
# =========================================================
def compute_sph_only_forces(
    robots: list[environment.Robot],
    physics_grid,
    reference_density: float,
    smoothing_length: float | None = None,
) -> None:
    """Shared NORMAL / Shepherd SPH pressure and viscosity forces."""
    h = environment.SMOOTHING_LENGTH if smoothing_length is None else smoothing_length
    # SPH 이웃 범위를 제곱거리 형태로 저장
    h_sq = h**2

    # 각 로봇 i에 대해 SPH force 계산
    for robot_i in robots:
        pressure_force = pygame.Vector2()
        viscosity_force = pygame.Vector2()

        # Spatial grid의 주변 cell에서 이웃 후보 robot j 탐색
        for robot_j in environment.iter_physics_neighbor_candidates(robot_i, physics_grid):

            # 자기 자신은 이웃 계산에서 제외
            if robot_i is robot_j:
                continue

            # 두 로봇 사이의 상대 위치와 거리 계산
            r_ij = robot_i.position - robot_j.position
            distance_sq = r_ij.length_squared()

            # 너무 가깝거나 smoothing length h 밖이면 SPH 이웃에서 제외
            if distance_sq <= environment.EPSILON or distance_sq > h_sq:
                continue

            # 두 로봇 사이의 SPH kernel gradient 계산
            gradient = environment.spiky_gradient(r_ij, h)

            # 공통 SPH Pressure 계산 함수 재사용
            pressure_force += compute_sph_pair_pressure_force(
                relative_offset=r_ij,
                density_i=robot_i.density,
                density_j=robot_j.density,
                pressure_i=robot_i.pressure,
                pressure_j=robot_j.pressure,
                smoothing_length=h,
            )

            # 두 로봇의 상대속도로 서로 접근 중인지 확인
            v_ij = robot_i.velocity - robot_j.velocity
            approach = v_ij.dot(r_ij)

            # 서로 접근하는 경우에만 artificial viscosity 적용
            if approach < 0.0:

                # 상대 위치와 상대속도로 접근률 mu_ij 계산
                mu_ij = (
                    h * approach
                    / (distance_sq + 0.01 * h**2)
                )

                # 각 로봇의 압력/밀도로 local sound-speed 항 계산
                c_i_sq = (
                    robot_i.pressure + environment.PRESSURE_GAIN * robot_i.density
                ) / max(robot_i.density, environment.EPSILON)

                c_j_sq = (
                    robot_j.pressure + environment.PRESSURE_GAIN * robot_j.density
                ) / max(robot_j.density, environment.EPSILON)

                # 두 로봇의 평균 sound-speed와 평균 밀도 계산
                c_ij = 0.5 * (
                    math.sqrt(max(c_i_sq, 0.0))
                    + math.sqrt(max(c_j_sq, 0.0))
                )
                mean_density = 0.5 * (robot_i.density + robot_j.density)

                # Monaghan 형태의 artificial viscosity coefficient 계산
                pi_ij = (
                    -environment.VISCOSITY_XI1 * c_ij * mu_ij
                    + environment.VISCOSITY_XI2 * mu_ij**2
                ) / max(mean_density, environment.EPSILON)

                # 점성력 누적
                viscosity_force += -pi_ij * gradient

        # 압력력과 점성력이 지나치게 커지지 않도록 각각 제한
        pressure_force = environment.limit_vector(
            pressure_force, environment.SPH_PRESSURE_FORCE_LIMIT
        )
        viscosity_force = environment.limit_vector(
            viscosity_force, environment.SPH_VISCOSITY_FORCE_LIMIT
        )

        # 최종 SPH force = pressure force + viscosity force → 로봇 가속도로 적용
        robot_i.acceleration = environment.limit_vector(
            pressure_force + viscosity_force,
            environment.MAX_ACCELERATION,
        )

        # 계산된 가속도와 디버깅용 SPH force 정보 저장
        robot_i.filtered_acceleration.update(robot_i.acceleration)
        robot_i.last_sph_pressure_force = pressure_force.length()
        robot_i.last_goal_force = 0.0


def move_sph_by_axes(
    robot: environment.Robot,
    requested_delta: pygame.Vector2,
    collision_step=None,
) -> tuple[pygame.Vector2, dict[str, bool], set[str]]:
    """NORMAL/SPH 공통 X→Y 이동. Shepherd는 추가 로봇 충돌 검사를 전달한다.

    collision_step(robot, axis_delta) -> (actual_delta, fraction, causes)
    collision_step=None이면 기존 NORMAL처럼 벽만 검사하며, 막힌 축은 이동하지 않는다.
    """
    original = robot.position.copy()
    blocked = {"x": False, "y": False}
    reasons: set[str] = set()

    for axis in ("x", "y"):
        component = requested_delta.x if axis == "x" else requested_delta.y
        if abs(component) <= 1e-12:
            continue
        axis_delta = (pygame.Vector2(component, 0.0) if axis == "x"
                      else pygame.Vector2(0.0, component))
        if collision_step is None:
            target = robot.position + axis_delta
            if physical_is_walkable(target, robot.radius):
                robot.position.update(target)
            else:
                blocked[axis] = True
                reasons.add("WALL")
        else:
            actual, fraction, causes = collision_step(robot, axis_delta)
            reasons.update(causes)
            if fraction < 1.0 - 1e-6:
                blocked[axis] = True

    return robot.position - original, blocked, reasons


# =========================================================
# SPH Robot Motion Integration
#
# 계산된 SPH 가속도를 실제 속도와 위치 변화로 반영한다.
# 벽 충돌을 X/Y 방향으로 각각 검사하고 실제 이동 결과를 관측 속도로 저장한다.
# =========================================================
def integrate_sph_only_robot(
    robot: environment.Robot,
    dt: float,
) -> None:

    # 이동 전 위치 저장
    old_position = robot.position.copy()

    # SPH acceleration을 dt 동안 적분하여 velocity 갱신
    robot.velocity += robot.acceleration * dt

    # 로봇의 최대 이동 속도 제한
    speed_limit = environment.INITIAL_SAFE_MAX_SPEED
    if robot.velocity.length() > speed_limit:
        robot.velocity.scale_to_length(speed_limit)

    # NORMAL의 기존 X/Y 독립 벽 충돌 처리 (Shepherd와 같은 공통 helper 사용)
    _, blocked_axes, _ = move_sph_by_axes(robot, robot.velocity * dt)
    if blocked_axes["x"]:
        robot.velocity.x = -robot.velocity.x * environment.INITIAL_WALL_RESTITUTION
    if blocked_axes["y"]:
        robot.velocity.y = -robot.velocity.y * environment.INITIAL_WALL_RESTITUTION

    # 제어상 계산된 현재 velocity 저장
    robot.commanded_velocity.update(robot.velocity)

    # 실제 위치 변화량 / dt로 실제 이동한 observed velocity 계산
    realized_velocity = (
        robot.position - old_position
    ) / max(dt, environment.EPSILON)

    robot.observed_velocity.update(
        realized_velocity.x,
        realized_velocity.y,
    )

    # 다음 step 계산을 위해 이전 위치 저장
    robot.previous_position.update(old_position)

    # 이번 step에서 사용한 acceleration 초기화
    robot.acceleration.update(0.0, 0.0)