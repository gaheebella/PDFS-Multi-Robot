# [CURRENT] 시뮬레이터 swarm의 초기 배치, SPH 압력·인공 점성 가속도와
# 축별 이동을 담당한다. SPH는 주변 로봇의 커널 밀도와 상대 운동으로 군집의
# 간격 및 운동을 조절하는 모델이며, 원판 비관통 충돌 보장과는 다르다.
# geometry.physical_is_walkable은 벽 검사, environment는 Robot·물리 상수,
# spatial grid·커널·밀도·압력 계산을 제공한다.
#
# final_pdfs의 각 physics substep: Anchor를 제외한 swarm으로 grid 구성 →
# compute_densities → compute_pressures → compute_sph_only_forces → 기존
# Backtracking contact 가속도 추가(있을 때 NORMAL만) → 역할별 이동 처리.
# 물리 grid cell 크기는 현재 h이며 위치를 cell로 나누고 주변 3×3 cell을
# 후보로 찾은 뒤 실제 거리로 h 이내를 거른다. h는 상호작용 반경이다.
#
# Exploration과 분산 Backtracking의 INITIAL_RECRUITMENT, REPOSITIONING,
# HOP_REINITIALIZATION, ACTIVE_BACKTRACKING 모두 위 공통 계산을 거친다.
# Anchor는 swarm에서 제외되어 이 계산/일반 적분에 참여하지 않고 별도 제어된다.
# 고정 Marker/Shepherd도 swarm에 있으면 밀도·힘 계산에 참여한 뒤 위치와
# 속도가 고정된다. 준비 단계의 해당 BACKTRACKING Shepherd도 이후 정지한다.
# ACTIVE_BACKTRACKING Shepherd는 계산된 world 가속도를 복사해 조건부 보정에
# 쓰며 일반 SPH 적분은 건너뛴다. 나머지는 별도 역할 분기에 걸리지 않으면
# integrate_sph_only_robot()으로 이동한다. Marker 고정 여부는 role 문자열이
# 아니라 role_frozen 조건으로 결정된다.
#
# 일반 밀도는 자기 커널과 grid 이웃을 합산하되 PEBBLE·LiDAR 이웃을 제외한다.
# 따라서 범위 안의 Shepherd/Marker는 NORMAL의 밀도에 기여한다. 힘 계산에는
# 별도 역할 필터가 없어 grid에 든 로봇을 이웃으로 사용한다. 이웃으로 관측된
# 로봇만 쓰는 Shepherd local density는 Anchor가 neighbors에서 분리되는 등
# 일반 grid 밀도와 대상이 다를 수 있다. Anchor는 초기 배치 시 밀도 계산에는
# 포함될 수 있지만 Main Loop swarm 물리 계산에서는 제외된다.
#
# [SHARED] 쌍 압력과 축 이동은 이전 Shepherd PUSH/복구에서도 재사용된다.
# 기본 이동에는 goal force나 별도의 robot-to-robot 비관통 검사가 없다.
# 이전 PUSH의 contact 가속도는 별도 경로에서 생성되어 조건부로 더해진다.
# backtracking_shepherd의 비관통 함수는 정의되어 있으나 현재 Main Loop에서
# 호출된 것은 확인되지 않았다. Coverage 미실행만으로 Legacy로 단정하지 않는다.

from __future__ import annotations

import math

import pygame

import pygame_simulator.modules.single_junction_sph_dfs_environment as environment

from pygame_simulator.modules.geometry import physical_is_walkable
from .utils import simulation_event


# This is selected from the initial deployment's row/column topology, before
# the simulation begins.  It is not inferred from runtime world positions.
INITIAL_ANCHOR_ID: int | None = None


# Initial Robot Grid / Anchor Creation
# Base 영역에 로봇들을 staggered grid 형태로 배치하고, 군집 중앙보다 앞쪽 row의 중앙 로봇을 초기 Anchor로 선택한다.
# [CURRENT] final_pdfs가 environment.create_grid_robots에 연결하고 grid spawn
# 시 initialize_simulation()이 호출한다. robot_count개 이하 Robot 목록을 반환하고
# INITIAL_ANCHOR_ID를 설정한다. dx=GRID_SPACING, dy=√3/3×dx로 아래에서
# 위쪽 row를 배치하며 홀수 row는 열 수를 하나 줄여 중앙 정렬한다. 영역을
# 벗어나면 조기 종료한다. 사용 row 중 중앙 인덱스+16(마지막으로 제한)의
# 중앙 열 ID가 Anchor다. 이는 runtime 위치 탐색이 아닌 초기 슬롯 선택이다.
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
    simulation_event(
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
# Shared SPH Pairwise Pressure Force [SHARED]
# 입력 r_ij=position_i-position_j는 world 거리 벡터, ρ_i/ρ_j는 커널 밀도,
# P_i/P_j는 코드의 압력, h는 거리 단위다. 반환 벡터는 코드에서 가속도
# 구성항으로 취급되며 별도의 질량 곱/나눗셈은 없다. SI 물리 단위로 보정된
# 질량·힘이라는 근거는 코드에 없다.
# =========================================================

def compute_sph_pair_pressure_force(
    relative_offset: pygame.Vector2,
    density_i: float,
    density_j: float,
    pressure_i: float,
    pressure_j: float,
    smoothing_length: float,
) -> pygame.Vector2:

    # 단일 쌍 계산용 API. 전체 swarm 루프는 점성력과 gradient를 공유한다.
    # 0 < r <= h에서 q=1-r/h, ∇W=-30/(πh³)q²(r_ij/r).
    # f_ij=-(P_i/max(ρ_i²,ε)+P_j/max(ρ_j²,ε))∇W를 반환한다.
    # 압력이 음수일 수 있으므로 항상 반발력만 뜻하지는 않는다.
    # 1. 두 로봇 사이의 거리
    distance_sq = relative_offset.length_squared()

    # 2. SPH 상호작용 범위 확인
    if (
        distance_sq <= environment.EPSILON
        or distance_sq > smoothing_length**2
    ):

        return pygame.Vector2()

    # 3. 기존 SPH Kernel Gradient
    gradient = environment.spiky_gradient_at_distance(
        relative_offset, math.sqrt(distance_sq), smoothing_length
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
# SPH Internal Force [CURRENT]
#
# 각 로봇의 주변 이웃에 대해 압력력과 점성력을 계산하고,
# f_SPH = f_press + f_vis 로 최종 SPH 가속도를 결정한다.

# limit_vector() 는 수식 자체의 구성 요소가 아닌, 
# 시뮬레이션 구현 시 힘이나 가속도가 비정상적으로 커져 로봇이 튀는 것을 방지하기 위해 최대값에서 잘라서 더 이상 커지지 않도록 상한을 두는 것
# =========================================================
def _sph_coefficients(density, pressure):
    epsilon = environment.EPSILON
    pressure_factor = pressure / max(density**2, epsilon)
    c_sq = (pressure + environment.PRESSURE_GAIN * density) / max(density, epsilon)
    return pressure_factor, math.sqrt(max(c_sq, 0.0))


def compute_sph_only_forces(
    robots: list[environment.Robot],
    physics_grid,
    reference_density: float,
    smoothing_length: float | None = None,
    *,
    static_passage=None,
) -> None:
    """Shared NORMAL / Shepherd SPH pressure and viscosity forces."""
    # Main Loop는 모든 swarm 로봇과 동일 시점 grid를 전달한다. 이전 개별
    # Shepherd PUSH도 자체 대상·grid·h로 호출한다 [SHARED]. static_passage
    # 보정 시에는 같은 reference_density로 이동 로봇의 압력을 다시 구한다.
    # 반환값은 없고 각 로봇 acceleration 및 진단 필드를 갱신한다.
    #
    # 일반 밀도: W(r,h)=10/(πh²)(1-r/h)³ (0<=r<=h), 그 밖은 0;
    # ρ_i=max(W(0,h)+ΣW(r_ij,h), ε). 2차원 단위 입자 합이므로 밀도는
    # 시뮬레이터 거리^-2 척도다. 기준 ρ0는 이 밀도와 같은 척도의 설정값이며
    # 현재 Main Loop는 spacing 기반 추정치 대신 0.025를 사용한다.
    # P_i=PRESSURE_GAIN×ρ_i×((ρ_i/max(ρ0,ε))^STIFFNESS_EXPONENT-1).
    # positive_only=False이므로 음압도 허용한다. PRESSURE_GAIN 등은 코드의
    # 시뮬레이션 계수이며 SI 단위는 명시되어 있지 않다.
    h = environment.SMOOTHING_LENGTH if smoothing_length is None else smoothing_length
    # SPH 이웃 범위를 제곱거리 형태로 저장
    h_sq = h**2
    epsilon = environment.EPSILON
    sqrt = math.sqrt
    gradient_scale = environment.spiky_gradient_scale(h) if h > 0.0 else 0.0
    viscosity_offset = 0.01 * h_sq
    xi1 = environment.VISCOSITY_XI1
    xi2 = environment.VISCOSITY_XI2

    # 이번 호출의 일반 밀도·압력만 사용한다. 고정 로봇도 이웃으로 참여한다.
    coefficients = {
        id(robot): _sph_coefficients(robot.density, robot.pressure)
        for cell in physics_grid.values()
        for robot in cell
    }

    # 각 로봇 i에 대해 SPH force 계산
    for robot_i in robots:
        # A Filter-Formation hold is a physical protocol barrier, not merely
        # a later integration preference.  Keep the robot in density/neighbor
        # observation, but do not overwrite its verified zero acceleration
        # with a newly computed SPH force before the Main Loop can validate
        # HOLD_READY on the following physics substep.
        if (getattr(robot_i, 'recovery_filter_formation_hold', False)
                or getattr(robot_i, 'recovery_boundary_static_hold', False)):
            robot_i.acceleration.update(0.0, 0.0)
            robot_i.filtered_acceleration.update(0.0, 0.0)
            robot_i.last_sph_pressure_force = 0.0
            robot_i.last_sph_viscosity_force = 0.0
            robot_i.last_goal_force = 0.0
            continue
        pressure_force = pygame.Vector2()
        viscosity_force = pygame.Vector2()
        excluded = static_passage.get(robot_i.robot_id, ()) if static_passage else ()
        position_i = robot_i.position
        velocity_i = robot_i.velocity
        density_i = robot_i.density
        if excluded:
            # Only this mover's force uses the reduced density. Other robots
            # still see its ordinary SPH density and pressure.
            density_i = environment.compute_robot_density(robot_i, physics_grid, excluded_neighbor_ids=excluded)
            pressure_i = environment.compute_individual_pressure(density_i, reference_density)
            factor_i, c_i = _sph_coefficients(density_i, pressure_i)
        else:
            ordinary = coefficients.get(id(robot_i))
            if ordinary is None:
                ordinary = _sph_coefficients(density_i, robot_i.pressure)
            factor_i, c_i = ordinary

        # Spatial grid의 주변 cell에서 이웃 후보 robot j 탐색
        for robot_j in environment.iter_physics_neighbor_candidates(robot_i, physics_grid):

            # 자기 자신은 이웃 계산에서 제외
            if robot_i is robot_j or (excluded and robot_j.robot_id in excluded):
                continue

            # 두 로봇 사이의 상대 위치와 거리 계산
            r_ij = position_i - robot_j.position
            distance_sq = r_ij.length_squared()

            # 너무 가깝거나 smoothing length h 밖이면 SPH 이웃에서 제외
            if distance_sq <= epsilon or distance_sq > h_sq:
                continue

            # spiky_gradient의 거리 경계와 정규화 순서를 유지한다.
            distance = sqrt(distance_sq)
            if distance <= epsilon or distance > h:
                continue
            q = 1.0 - distance / h
            gradient = r_ij / distance
            gradient *= gradient_scale * q**2

            factor_j, c_j = coefficients[id(robot_j)]
            pressure_force += -(factor_i + factor_j) * gradient

            # 상대속도 v_ij=v_i-v_j와 r_ij의 내적이 음수일 때만 접근 중이다.
            v_ij = velocity_i - robot_j.velocity
            approach = v_ij.dot(r_ij)

            # 서로 접근하는 경우에만 artificial viscosity 적용
            if approach < 0.0:

                # μ=h(v_ij·r_ij)/(r²+0.01h²); 분모 보정은 근거리 발산 완화.
                mu_ij = h * approach / (distance_sq + viscosity_offset)
                c_ij = 0.5 * (c_i + c_j)
                mean_density = 0.5 * (density_i + robot_j.density)

                # π_ij=(-ξ1 c_ij μ+ξ2 μ²)/max(평균 밀도,ε).
                pi_ij = (
                    -xi1 * c_ij * mu_ij
                    + xi2 * mu_ij**2
                ) / max(mean_density, epsilon)

                # 점성 가속도 구성항 -π_ij∇W를 누적한다.
                viscosity_force += -pi_ij * gradient

        # 압력·점성 합을 각각 크기 제한한 후 합산하고 MAX_ACCELERATION으로
        # 다시 제한한다. 이 값은 world 가속도(거리/초²)로 저장되지만 실제
        # 이동 적용 여부는 Main Loop의 역할/phase 조건이 결정한다.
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
        robot_i.last_sph_viscosity_force = viscosity_force.length()
        robot_i.last_goal_force = 0.0


_MIN_AXIS_DISPLACEMENT = 1e-12


def move_sph_by_axes(
    robot: environment.Robot,
    requested_delta: pygame.Vector2,
    collision_step=None,
) -> tuple[pygame.Vector2, dict[str, bool], set[str]]:
    """NORMAL/SPH 공통 X→Y 이동. Shepherd는 추가 로봇 충돌 검사를 전달한다.

    collision_step(robot, axis_delta) -> (actual_delta, fraction, causes)
    collision_step=None이면 기존 NORMAL처럼 벽만 검사하며, 막힌 축은 이동하지 않는다.
    """
    # [SHARED] 입력 requested_delta는 world 변위(거리). X를 먼저 적용한 위치에서
    # Y를 검사한다. 기본 경로는 각 축의 끝 위치와 반경으로 벽만 검사하고,
    # 막힌 축은 위치를 유지한다. 반환은 (실제 변위, 축별 차단 dict, 사유 집합).
    # 속도 반사는 이 함수가 아니라 일반 적분기가 처리한다. callback을 전달한
    # 이전 Shepherd PUSH 경로는 callback 자체가 이동·로봇 충돌을 처리한다.
    # 현재 NORMAL 및 분산 ACTIVE Shepherd 호출에는 callback이 없어 로봇 간
    # 비관통을 보장하지 않는다. 순차 축 검사 또한 연속 경로 검사는 아니다.
    original = robot.position.copy()
    blocked = {"x": False, "y": False}
    reasons: set[str] = set()

    for axis in ("x", "y"):
        component = requested_delta.x if axis == "x" else requested_delta.y
        if abs(component) <= _MIN_AXIS_DISPLACEMENT:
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


def recovery_step_displacement(velocity_local, heading_deg, dt, max_speed, max_step_distance):
    """Convert one Recovery command to the capped displacement used by physics."""
    if dt <= 0 or not math.isfinite(dt) or not math.isfinite(max_speed) or max_speed < 0:
        raise ValueError('invalid DMLST integration timing or speed')
    try:
        local = pygame.Vector2(velocity_local)
    except (TypeError, ValueError) as exc:
        raise ValueError('invalid local DMLST velocity') from exc
    if not (math.isfinite(local.x) and math.isfinite(local.y)):
        raise ValueError('invalid local DMLST velocity')
    if local.length() > max_speed:
        local.scale_to_length(max_speed)
    world = local.rotate(heading_deg)
    requested = world * dt
    if max_step_distance is not None:
        if not math.isfinite(max_step_distance) or max_step_distance <= 0:
            raise ValueError('invalid DMLST step distance')
        if requested.length() > max_step_distance:
            requested.scale_to_length(max_step_distance)

    return requested


def _recovery_displacement_wall_risk(position, radius, delta, *, alternate_axes=False):
    target = position + delta
    if not physical_is_walkable(target, radius, log_collision=False):
        return 'PIXEL_WALL_ENDPOINT'
    if abs(delta.x) <= _MIN_AXIS_DISPLACEMENT or abs(delta.y) <= _MIN_AXIS_DISPLACEMENT:
        return None
    if physical_is_walkable(position + pygame.Vector2(delta.x, 0), radius, log_collision=False):
        return None
    if alternate_axes and physical_is_walkable(
            position + pygame.Vector2(0, delta.y), radius, log_collision=False):
        return None
    return 'PIXEL_WALL_AXIS'


def preview_recovery_step_wall_risk(robot, velocity_local, dt, max_speed, max_step_distance, *,
                                    alternate_axes=False):
    """Query the same Recovery wall mask used at commit time."""
    delta = recovery_step_displacement(velocity_local, robot.heading_deg, dt, max_speed,
                                       max_step_distance)
    return _recovery_displacement_wall_risk(robot.position, robot.radius, delta, alternate_axes=alternate_axes)


def integrate_dmlst_local_command(
    robot: environment.Robot,
    velocity_local,
    dt: float,
    peers,
    max_speed: float,
    *,
    max_step_distance: float | None = None,
    accept_position=None,
    alternate_wall_axes=False,
) -> dict:
    """Integrate exactly one DMLST local command with conservative collision stops.

    This is intentionally not SPH integration: acceleration/contact pressure is
    discarded, and the caller invokes it only for an already-authorized LEAF.
    World coordinates are used here solely for physical wall/disk collision
    simulation. An optional sensor check can reject the tentative position
    before it is committed. Any prospective wall, robot-overlap, or step-budget failure
    returns a zero realized velocity without moving the Robot.
    """
    requested = recovery_step_displacement(velocity_local, robot.heading_deg, dt, max_speed,
                                           max_step_distance)
    world = requested / dt

    old_position = robot.position.copy()
    target = old_position + requested
    reasons = set()
    wall_risk = (_recovery_displacement_wall_risk(old_position, robot.radius, requested, alternate_axes=True)
                 if alternate_wall_axes else None)
    if wall_risk:
        reasons.update(('WALL', wall_risk))
    elif not alternate_wall_axes and not physical_is_walkable(target, robot.radius):
        reasons.add('WALL')
    else:
        for other in peers:
            if other is robot:
                continue
            clearance = robot.radius + other.radius
            target_distance = (target - other.position).length()
            if target_distance < clearance - 1.0e-6:
                # A pre-existing overlap must be able to separate without
                # teleporting or pushing the other body.  Keep rejecting any
                # command that retains/worsens the overlap.
                current_distance = (old_position - other.position).length()
                if not (current_distance < clearance - 1.0e-6
                        and target_distance > current_distance + 1.0e-6):
                    reasons.add('ROBOT')
                    break
    if reasons:
        robot.previous_position.update(old_position)
        robot.velocity.update(0.0, 0.0)
        robot.acceleration.update(0.0, 0.0)
        robot.filtered_acceleration.update(0.0, 0.0)
        robot.commanded_velocity.update(0.0, 0.0)
        robot.observed_velocity.update(0.0, 0.0)
        return {'moved': False, 'reasons': frozenset(reasons), 'realized_velocity': pygame.Vector2()}

    if alternate_wall_axes:
        # Both endpoints of at least one axis order passed the same mask
        # check as the preview. Commit only that final position.
        robot.position.update(target)
        actual, axis_blocked = robot.position - old_position, False
    else:
        actual, blocked, axis_reasons = move_sph_by_axes(robot, requested)
        reasons.update(axis_reasons)
        axis_blocked = blocked['x'] or blocked['y']
    realized = actual / max(dt, environment.EPSILON)
    if axis_blocked:
        # Axis collision means the requested guide direction is no longer
        # physically safe; do not retain a residual SPH/Following velocity.
        realized.update(0.0, 0.0)
        robot.position.update(old_position)
        reasons.add('WALL')
    elif accept_position is not None and not accept_position():
        robot.position.update(old_position)
        realized.update(0.0, 0.0)
        reasons.add('RADIO_LINK_ROLLBACK')
    robot.previous_position.update(old_position)
    robot.velocity.update(realized)
    robot.acceleration.update(0.0, 0.0)
    robot.filtered_acceleration.update(0.0, 0.0)
    robot.commanded_velocity.update(world if not reasons else pygame.Vector2())
    robot.observed_velocity.update(realized)
    return {'moved': not reasons and actual.length_squared() > 0,
            'reasons': frozenset(reasons), 'realized_velocity': realized}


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

    # [CURRENT] Main Loop에서 고정/특수 Shepherd 분기를 제외한 나머지 swarm에
    # 호출한다. 입력 dt는 초이고 반환 없이 위치·속도 등을 갱신한다. 기본 역할
    # 조건은 별도 NORMAL 검사 없이 앞선 분기를 통과한 로봇을 적분한다.
    # v_new=clip(v_old+a·dt, 최대속도), Δx=v_new·dt: 갱신한 속도를 위치에
    # 쓰는 semi-implicit Euler다. dt가 양수라는 검사는 여기서 별도로 하지 않는다.
    # 압력에 의한 밀집 완화는 물리적 충돌 방지가 아니며 기본 축 이동은 벽만 본다.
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
