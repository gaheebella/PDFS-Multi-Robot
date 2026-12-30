# Anchor의 local 속도 적분, LiDAR 기반 통로/빈 공간 이동, Junction 중심 이동과
# 이전 Backtracking 대형·코너 보조를 모은다. 의존하는 perception은 LiDAR 및
# 상대 관측을, geometry는 좌표 변환과 벽 walkability를, config는 속도·각도
# 제한을 제공한다. local x는 전방(+), y는 우측(+), yaw는 world 기준 도 단위다.
# 속도는 시뮬레이터 거리/초, 위치·변위는 시뮬레이터 거리, dt는 초다.
#
# [CURRENT] Main Loop: Junction 접근은 follow_corridor_locally(), Branch 탐색은
# find_branch_free_gap() → swarm 선두 속도 상한 → move_anchor_through_free_gap().
# Distributed Repositioning은 repositioning_control이 같은 free-gap 이동기를,
# ACTIVE_BACKTRACKING은 Main Loop가 같은 이동기와 별도 고정 속도 상한을 쓴다.
# gap이 없으면 각각 호출 측에서 정지한다. Junction 중심은 잠근 목표와 누적
# odometry로 move_anchor_to_locked_center()가 이동한다.
# 접근, Branch 진입·탐색, Recovery 복귀는 유효한 직선 통로에서 같은
# LiDAR 횡속도 보정을 사용한다.
#
# [SHARED] 정지·좌표 적분 등은 여러 단계에서 사용한다. [UNVERIFIED] 이전
# Backtracking/코너 방식은 Main Loop에 분기가 남아 있거나 호출자가 미확인이다.
# 현재 Distributed Parent Following은 개별 Shepherd가 Anchor 또는 lower-hop
# 이웃을 추종하며, 아래 이전 그룹 강체 이동·명령·통신 보호와 구별된다.
# Coverage 미실행만으로 [LEGACY] 또는 삭제 가능하다고 판단하지 않는다.

from __future__ import annotations

import math
from bisect import bisect_left
from collections import deque
from dataclasses import dataclass, field

import pygame

import pygame_simulator.modules.single_junction_sph_dfs_environment as environment

from pygame_simulator.modules.config import (
    ENABLE_SIMULATION_VERBOSE_LOG,
    ANCHOR_FORWARD_SPEED,
    ANCHOR_LATERAL_GAIN,
    ANCHOR_MAX_LATERAL_SPEED,
    ANCHOR_FRONT_GAP_GAIN,
    ANCHOR_FRONT_LATERAL_MARGIN_ROWS,
    ANCHOR_FRONT_OBSERVATION_HOPS,
    ANCHOR_FRONT_TARGET_GAP_ROWS,
    ANCHOR_MAX_TURN_RATE_DEG,
    ANCHOR_MIN_EXPLORE_SPEED,
    ANCHOR_TRAVERSABLE_RANGE,
    BACKTRACK_FLOW_EVAL_HOPS,
    BACKTRACK_CORNER_MIN_TURN_DEG,
    BACKTRACK_CORNER_EXIT_ANGLE_DEG,
    BACKTRACK_CORNER_EXIT_STABLE_SCANS,
    BACKTRACK_ANCHOR_FORWARD_SPEED,
    ANCHOR_CENTERING_SPEED,
    ANCHOR_CENTER_MAX_LATERAL_SPEED,
    ANCHOR_LOCAL_CENTER_GAIN,
    ANCHOR_LOCAL_CENTER_TOLERANCE,
    ANCHOR_CENTER_STABLE_SCANS,
    ANCHOR_ENTRANCE_STATIONARY_SCANS,
    ANCHOR_TARGET_SAMPLE_TOLERANCE,
    STATIONARY_MIN_PERSISTENT_OBSERVATIONS,
)

from pygame_simulator.modules.map_geometry import (
    KNOWN_CORRIDOR_WIDTH,
)

from pygame_simulator.modules.geometry import (
    world_offset_to_anchor_local,
    anchor_local_to_world,
    physical_is_walkable,
    normalize_angle,
)

from pygame_simulator.modules.perception import (
    AnchorLidar,
    LidarScan,
    LocalObservation,
    LocalObservationBuilder,
    extract_lateral_wall_ranges,
    lidar_range_at_local_angle,
    find_branch_free_gap,
    extract_front_mouth_corners,
    estimate_local_junction_center,
    freeze_stationary_threshold,
    update_stationary_junction_confirmation,
)

from pygame_simulator.modules.backtracking_shepherd import (
    release_robot_to_normal,
)

from pygame_simulator.modules.utils import role_debug, simulation_event



# 독립적으로 제어되는 Anchor를 완전히 정지시키기 위해 모든 동적 상태를 0으로 초기화한다.
# 실제 velocity뿐만 아니라 acceleration, 제어 명령 속도(commanded_velocity),
# 관측 속도(observed_velocity)까지 제거하여 이전 이동 명령이나 운동 상태가 남지 않도록 한다.
# Junction entrance 도달 후 Anchor를 정지시키고 stationary LiDAR verification을 수행할 때 사용한다.
# [SHARED] Anchor 인스턴스의 속도·가속도·명령/관측 속도를 0으로 갱신한다.
# 반환값은 None이며 위치·heading은 바꾸지 않는다. 탐색 정지, gap 부재,
# 재배치 완료, Backtracking 및 Junction 대기 등 Main Loop와 보조 제어가 호출한다.
def stop_anchor(anchor: environment.Robot) -> None:

    # Anchor의 실제 현재 속도를 0으로 설정
    anchor.velocity.update(0.0, 0.0)

    # 이전 제어에서 남아 있는 가속도를 제거
    anchor.acceleration.update(0.0, 0.0)

    # Anchor에 내려진 이동 명령 속도를 제거하여 다시 움직이지 않도록 함
    anchor.commanded_velocity.update(0.0, 0.0)

    # 알고리즘이 관측하는 Anchor의 속도 역시 0으로 초기화
    anchor.observed_velocity.update(0.0, 0.0)


# 현재 Physical DFS state machine의 motion_mode를
# Anchor가 실제로 수행해야 하는 명령(command) 이름으로 변환한다.
# 즉 내부 상태 이름을 사람이 이해하기 쉬운 Anchor 행동 이름으로 매핑하여,
# 현재 Anchor가 통로 이동, Branch 탐색, Shepherd 모집/밀기, Backtracking,
# Junction 복귀, 다음 Branch 선택, 최종 Base 복귀 중 어떤 동작을 수행하는지 나타낸다.
# 정의되지 않은 motion_mode가 들어오면 "UNKNOWN"을 반환한다.
# [CURRENT] Main Loop 진단 출력용: motion_mode 문자열을 명령 이름으로 바꾸고
# 미등록 상태는 UNKNOWN 반환. 이 매핑은 이동 명령을 실행하지 않는다.
def anchor_command_name(
    motion_mode: str,
) -> str:
    """Return the command that the Anchor is currently executing."""

    return {
        # 초기 Root corridor를 따라 Junction 방향으로 이동
        "ROOT_SETUP": "FOLLOW_CORRIDOR",
        "JUNCTION_SETUP": "HOLD_AT_JUNCTION_CENTER",
        "JUNCTION_APPROACH": "CONFIRM_AND_CENTER_JUNCTION",
        "JUNCTION_DISCOVERY_FAILED": "HOLD_AT_JUNCTION_CENTER",

        # 선택된 Branch 입구로 진입
        "BRANCH_ENTRY": "ENTER_BRANCH",

        # 현재 Branch 내부를 전진하며 탐색
        "BRANCH_EXPLORE": "EXPLORE_BRANCH",

        # Backtracking에 사용할 Shepherd 로봇 모집
        "BACKTRACK_WAIT_SHEPHERD": "RECRUIT_SHEPHERD",

        # Shepherd가 NORMAL 군집을 물리적으로 밀어 Backtracking 시작
        "PRESSURE_PUSH": "PUSH_SHEPHERD",

        # 형성된 역방향 flow를 따라 Junction으로 복귀
        "FLOW_BACKTRACK": "RETURN_TO_JUNCTION",

        # Dead-end wall에서 Backtracking Shepherd를 분리
        "BACKTRACK_WALL_DETACH": "DETACH_SHEPHERD_FROM_WALL",

        # 복귀 과정에서 corridor corner 방향으로 회전
        "BACKTRACK_CORNER_TURN": "TURN_RETURN_CORNER",

        # 복귀한 Junction의 Branch 입구에서 대기
        "RETURN_JUNCTION_ENTRANCE": "HOLD_AT_JUNCTION_MOUTH",

        # 로컬 관측으로 Junction center를 추정
        "RETURN_CENTER_ESTIMATE": "ESTIMATE_JUNCTION_CENTER",

        # 추정된 Junction center 방향으로 이동
        "RETURN_CENTER_TRANSIT": "MOVE_TO_JUNCTION_CENTER",

        # Junction center에 도착한 상태로 대기
        "RETURN_JUNCTION_CENTERED": "HOLD_AT_JUNCTION_CENTER",

        # 나머지 swarm이 Junction으로 복귀할 때까지 대기
        "WAIT_SWARM_RETURN": "WAIT_FOR_SWARM_RETURN",

        # Branch 복귀 완료 후 Backtracking Shepherd 역할 해제
        "FINALIZE_BRANCH_RETURN": "RELEASE_BACKTRACK_SHEPHERD",

        # 탐색 완료된 Branch 입구의 Shepherd 경계를 다시 형성
        "REFORM_VISITED_BRANCH_SHEPHERD": "REFORM_ENTRANCE_SHEPHERD",

        # DFS 상태에 따라 다음 탐색 Branch 선택
        "SELECT_NEXT_BRANCH": "SELECT_NEXT_BRANCH",

        # Root Junction의 모든 탐색 완료 후 최종 복귀 준비
        "ROOT_COMPLETE": "PREPARE_FINAL_RETURN",
        "ROOT_WAIT_INITIAL_BOUNDARIES": "HOLD_AT_JUNCTION_CENTER",

        # Base 방향 최종 복귀를 위한 push 역할 할당
        "FINAL_RETURN_PREP": "ASSIGN_FINAL_PUSH",

        # 양쪽에 분산된 swarm이 합류할 때까지 대기
        "FINAL_WAIT_SIDE_MERGE": "WAIT_SIDE_SWARM_MERGE",

        # 군집을 Base 방향으로 최종적으로 밀어 복귀
        "FINAL_BASE_PUSH": "FINAL_BASE_PUSH",

        # Anchor 자체를 Base로 최종 복귀
        "FINAL_ANCHOR_RETURN": "RETURN_ANCHOR_TO_BASE",

        # 전체 Physical DFS 탐색 및 복귀 완료
        "SYSTEM_COMPLETE": "SYSTEM_STOP",

    # 등록되지 않은 motion_mode이면 UNKNOWN 반환
    }.get(
        motion_mode,
        "UNKNOWN",
    )

# Anchor-local 좌표계에서 주어진 속도 명령을 실제 시뮬레이션 이동으로 적용하고,
# 실제로 이동한 거리를 다시 Anchor-local 좌표계의 odometry로 반환한다.
# 이동 전에는 충돌 여부를 검사하며, 이동할 수 없는 위치라면 Anchor를 정지시킨다.
# [SHARED] Anchor, local 속도, yaw(도), dt(초)를 받아 실제 local 변위를 반환.
# world 속도 = local x×(cos yaw,sin yaw) + local y×(-sin yaw,cos yaw),
# 후보 위치 = 기존 위치 + world 속도×dt. 후보 위치와 반경의 벽 검사만 수행하며
# 선분 전체나 로봇 간 충돌은 이 함수에서 검사하지 않는다. 통과하면 위치·속도를
# 갱신하고 실패하면 위치 유지 및 속도 0; 실제 변위를 같은 yaw의 local로 돌린다.
# Main Loop Branch 진입과 corridor/free-gap/중심 이동 등에서 재사용한다.
def integrate_anchor_local_command(
    anchor: environment.Robot,
    local_velocity: pygame.Vector2,
    yaw_degrees: float,
    dt: float,
) -> pygame.Vector2:
    """Actuate a local command and return actual local-frame odometry."""

    # 이동 전 Anchor 위치 저장 → 이후 실제 이동량(odometry) 계산에 사용
    previous_position = anchor.position.copy()

    # Anchor-local 속도 명령을 시뮬레이션 world 방향의 속도 벡터로 변환
    world_velocity = anchor_local_to_world(local_velocity, yaw_degrees)

    # 속도 × 시간으로 이번 step에서 이동할 다음 위치 계산
    next_position = anchor.position + world_velocity * dt
    anchor.previous_position.update(anchor.position)

    # 다음 위치가 벽과 충돌하지 않고 실제로 이동 가능한지 검사
    if physical_is_walkable(next_position, anchor.radius):
        # 이동 가능하면 계산된 위치와 속도를 Anchor에 실제 적용
        anchor.position.update(next_position)
        anchor.velocity.update(world_velocity)
    else:
        # 벽과 충돌할 경우 위치는 변경하지 않고 속도를 0으로 설정
        anchor.velocity.update(0.0, 0.0)

    # 독립 Anchor 제어에서는 별도의 가속도 적분 없이 현재 이동 결과를 상태에 반영
    anchor.acceleration.update(0.0, 0.0)
    anchor.commanded_velocity.update(anchor.velocity)
    anchor.observed_velocity.update(anchor.velocity)

    # 실제로 이동한 world-frame 변위를 다시 Anchor-local 좌표계로 변환하여 반환
    # 따라서 명령한 이동량이 아니라 충돌 검사까지 반영된 실제 odometry가 반환됨
    return world_offset_to_anchor_local(
        anchor.position - previous_position,
        yaw_degrees,
    )



def corridor_lateral_speed(lateral_error: float) -> float:
    return max(-ANCHOR_MAX_LATERAL_SPEED,
               min(ANCHOR_MAX_LATERAL_SPEED, ANCHOR_LATERAL_GAIN * lateral_error))


def corridor_centering_speed(
    scan: LidarScan,
    forward_speed: float,
    *,
    heading_change: float = 0.0,
    stalled: bool = False,
) -> tuple[float, str]:
    """Return the lateral correction and its status for this LiDAR scan."""
    if forward_speed <= 0.0:
        return 0.0, 'NO_FORWARD_MOTION'
    if stalled:
        return 0.0, 'STALL_RECOVERY'

    walls = _corridor_centering_walls(scan, heading_change)
    if walls is None:
        return 0.0, 'NO_VALID_CORRIDOR'
    axis, left, right = walls
    # Apply the corridor-normal correction along the command frame's lateral axis.
    return (corridor_lateral_speed(right - left)
            * math.cos(math.radians(axis - heading_change))), 'VALID_CORRIDOR'


def _corridor_centering_walls(
    scan: LidarScan, heading_change: float,
) -> tuple[float, float, float] | None:
    """Find opposing walls supported on both sides of the local cross section."""
    angles = scan.angles_deg
    if not angles:
        return None
    support = KNOWN_CORRIDOR_WIDTH / 10.0
    tolerance = KNOWN_CORRIDOR_WIDTH / 100.0
    max_axis_angle = 45.0

    def hit(bearing: float) -> pygame.Vector2 | None:
        # AnchorLidar returns sorted local bearings over a full revolution.
        bearing = normalize_angle(bearing)
        index = bisect_left(angles, bearing) % len(angles)
        previous = (index - 1) % len(angles)
        if abs(normalize_angle(angles[previous] - bearing)) < abs(normalize_angle(angles[index] - bearing)):
            index = previous
        distance = scan.ranges[index]
        if not 0.0 < distance < scan.max_range - 1.0:
            return None
        return pygame.Vector2(distance, 0.0).rotate(angles[index])

    def wall_axis(bearing: float) -> float | None:
        half_probe = BACKTRACK_CORNER_EXIT_ANGLE_DEG / 2.0
        first, last = hit(bearing - half_probe), hit(bearing + half_probe)
        if first is None or last is None:
            return None
        direction = last - first
        return (direction.as_polar()[1] + 90.0) % 180.0 - 90.0

    def wall_distance(axis: float, side: int) -> float | None:
        along = pygame.Vector2(1.0, 0.0).rotate(axis)
        outward = pygame.Vector2(0.0, side).rotate(axis)
        center = hit(axis + side * 90.0)
        if center is None:
            return None
        distance = center.dot(outward)
        # Probe a physical span on each side of the perpendicular foot. A side
        # opening or corner breaks the constant perpendicular distance.
        for offset in (-support, -support / 2, support / 2, support):
            bearing = axis + math.degrees(math.atan2(side * distance, offset))
            point = hit(bearing)
            if (point is None or abs(point.dot(outward) - distance) > tolerance
                    or point.dot(along) * offset <= 0.0):
                return None
        return distance

    # Search around travel, then refine using the actual wall directions. The
    # center ray is only used after finding a pair of parallel wall candidates.
    for offset in (0, -12, 12, -24, 24, -36, 36, -45, 45):
        trial = heading_change + offset
        left_axis, right_axis = wall_axis(trial - 90.0), wall_axis(trial + 90.0)
        if left_axis is None or right_axis is None:
            continue
        left_axis = trial + (left_axis - trial + 90.0) % 180.0 - 90.0
        right_axis = trial + (right_axis - trial + 90.0) % 180.0 - 90.0
        if (abs(left_axis - right_axis) > BACKTRACK_CORNER_EXIT_ANGLE_DEG
                or max(abs(left_axis - trial), abs(right_axis - trial)) > BACKTRACK_CORNER_EXIT_ANGLE_DEG):
            continue
        axis = (left_axis + right_axis) / 2.0
        if abs(axis - heading_change) > max_axis_angle:
            continue
        left, right = wall_distance(axis, -1), wall_distance(axis, 1)
        if (left is not None and right is not None
                and 0.75 * KNOWN_CORRIDOR_WIDTH <= left + right <= 1.25 * KNOWN_CORRIDOR_WIDTH):
            return axis, left, right
    return None


def follow_corridor_locally(
    anchor: environment.Robot,
    observation: LocalObservation,
    yaw_degrees: float,
    dt: float,
    forward_speed: float = ANCHOR_FORWARD_SPEED,
    *,
    base_approach: bool = False,
) -> pygame.Vector2:
    """Advance with LiDAR centering and return the realized local displacement."""

    if base_approach:
        # Preserve the original left/right correction until the first Junction entrance.
        left_range, right_range = extract_lateral_wall_ranges(observation.lidar_scan)
        lateral_speed = corridor_lateral_speed(right_range - left_range)
    else:
        lateral_speed, _ = corridor_centering_speed(observation.lidar_scan, forward_speed)

    # local x축으로 일정한 속도로 전진하면서,
    # local y축으로 lateral_speed만큼 보정하여 통로 중앙을 따라 이동
    # 실제 이동 후 Anchor-local odometry를 반환
    return integrate_anchor_local_command(
        anchor,
        pygame.Vector2(
            forward_speed,
            lateral_speed,
        ),
        yaw_degrees,
        dt,
    )


# Backtracking 중 Anchor가 NORMAL swarm보다 혼자 앞서가지 않도록 선두 cohort를 따라 이동시킨다.
# NORMAL 선두의 위치·속도로 전진 속도를 결정하고 LiDAR로 통로 중앙을 유지하며,
# 이동 후 captured Shepherd와의 직접 통신 거리(COMM_RANGE)가 유지되는지도 검사한다.
# [UNVERIFIED] 이전 FLOW/PRESSURE 경로의 그룹 추종: 복귀축 앞 Shepherd와
# 간격·속도로 전진속도를 제한하고 좌우 벽 차이 횡속도를 합친다. 후보 이동의
# 로봇 간 거리와 이동 후 COMM_RANGE 그래프 연결성을 검사해 필요시 되돌린다.
# 입력은 Anchor·로봇·LiDAR·그룹·yaw·dt·복귀 yaw, 반환은 실제 local 변위.
# 분산 Parent Following과 달리 Anchor가 그룹을 추종하며 기존 Main Loop 분기에
# 호출이 남아 있지만 해당 Coverage에서는 본문이 실행되지 않았다.
def follow_backtrack_corridor_with_comm_guard(
    anchor: environment.Robot,
    robots: list[environment.Robot],
    lidar: AnchorLidar,
    shepherd_ids: set[int],
    yaw_degrees: float,
    dt: float,
    return_yaw_degrees: float | None = None,
) -> pygame.Vector2:
    """Follow the Shepherd cohort with local relative observations.

    Do not require the Anchor to be behind *every* Shepherd. Use the nearest
    Shepherd ahead on the return axis for collision-limited forward tracking.
    When no Shepherd is ahead and direct contact was lost, approach the nearest
    Shepherd at a guarded low speed. Never move through a robot or wall.
    """
    if return_yaw_degrees is None or dt <= 0.0:
        stop_anchor(anchor)
        return pygame.Vector2()

    observation = LocalObservationBuilder.build(anchor, robots, lidar, yaw_degrees)
    local_by_id = dict(zip(observation.robot_ids, observation.relative_positions))
    local_vel_by_id = dict(zip(observation.robot_ids, observation.velocities))
    robots_by_id = {robot.robot_id: robot for robot in robots}
    active_ids = {
        rid for rid in shepherd_ids
        if rid in local_by_id and rid in robots_by_id
        and robots_by_id[rid].role == 'SHEPHERD'
    }
    if not active_ids or active_ids != shepherd_ids:
        stop_anchor(anchor)
        if ENABLE_SIMULATION_VERBOSE_LOG:
            print(f'[AnchorCohortHold] reason=MISSING_SHEPHERDS observed={len(active_ids)}/{len(shepherd_ids)}')
        return pygame.Vector2()

    return_axis = world_offset_to_anchor_local(
        anchor_local_to_world(pygame.Vector2(1, 0), return_yaw_degrees),
        yaw_degrees,
    )
    forward_offsets = {rid: local_by_id[rid].dot(return_axis) for rid in active_ids}
    nearest_id = min(active_ids, key=lambda rid: local_by_id[rid].length_squared())
    nearest_distance = local_by_id[nearest_id].length()
    direct_before = {
        rid for rid in active_ids
        if local_by_id[rid].length() <= environment.COMM_RANGE
    }
    minimum_clearance = 2.0 * environment.ROBOT_RADIUS + 1e-3
    desired_gap = max(minimum_clearance, environment.GRID_SPACING)

    # A Shepherd behind the Anchor is not a reason to stop following a
    # different Shepherd ahead. This was the ANCHOR_NOT_BEHIND deadlock.
    ahead_ids = [rid for rid in active_ids if forward_offsets[rid] > 0.0]
    if ahead_ids:
        follow_id = min(ahead_ids, key=lambda rid: forward_offsets[rid])
        gap = forward_offsets[follow_id]
        follow_speed = max(0.0, local_vel_by_id[follow_id].dot(return_axis))
        forward_speed = max(0.0, min(
            ANCHOR_FORWARD_SPEED,
            follow_speed + 1.5 * (gap - desired_gap),
            follow_speed + (gap - minimum_clearance) / dt,
        ))
        lateral_speed, _ = corridor_centering_speed(observation.lidar_scan, forward_speed)
        lateral_speed = max(-0.25 * forward_speed, min(0.25 * forward_speed, lateral_speed))
        requested_velocity = return_axis * forward_speed + pygame.Vector2(0.0, lateral_speed)
        mode = 'FOLLOW_AHEAD'
    elif not direct_before and nearest_distance > minimum_clearance:
        # Recovery is allowed only while disconnected; target is a measured
        # relative vector to a Shepherd, not an absolute world position.
        direction = local_by_id[nearest_id].normalize()
        requested_velocity = direction * min(0.35 * ANCHOR_FORWARD_SPEED,
                                             0.5 * (nearest_distance - minimum_clearance) / dt)
        follow_id = nearest_id
        mode = 'RECOVER_DIRECT_LINK'
    else:
        stop_anchor(anchor)
        if ENABLE_SIMULATION_VERBOSE_LOG:
            print(f'[AnchorCohortHold] reason=NO_SAFE_FORWARD_OR_RECOVERY '
                  f'nearest={nearest_distance:.3f} direct={len(direct_before)}')
        return pygame.Vector2()

    if requested_velocity.length_squared() <= 1e-12:
        stop_anchor(anchor)
        return pygame.Vector2()

    # Check clearance from ALL nearby robots, not just the rearmost Shepherd.
    # The physics engine may use robot world positions for collision checks;
    # the controller chooses motion using only Anchor-local observations.
    def collision_free_at_local_delta(delta: pygame.Vector2) -> bool:
        for rid, pos in local_by_id.items():
            if rid == observation.lidar_robot_id or rid not in robots_by_id:
                continue
            separation = (pos - delta).length()
            limit = anchor.radius + robots_by_id[rid].radius
            if separation < limit - 1e-5 and separation < pos.length() - 1e-7:
                return False
        return True

    full_delta = requested_velocity * dt
    safe_fraction = 1.0
    if not collision_free_at_local_delta(full_delta):
        lo, hi = 0.0, 1.0
        for _ in range(15):
            mid = (lo + hi) * 0.5
            if collision_free_at_local_delta(full_delta * mid):
                lo = mid
            else:
                hi = mid
        safe_fraction = lo
    if safe_fraction < 1e-4:
        stop_anchor(anchor)
        if ENABLE_SIMULATION_VERBOSE_LOG:
            print(f'[AnchorCohortHold] reason=ROBOT_CLEARANCE mode={mode} follow={follow_id}')
        return pygame.Vector2()

    prev_pos = anchor.position.copy()
    prev_previous = anchor.previous_position.copy()
    local_delta = integrate_anchor_local_command(
        anchor, requested_velocity * safe_fraction, yaw_degrees, dt,
    )
    post_obs = LocalObservationBuilder.build(anchor, robots, lidar, yaw_degrees)
    post_local = dict(zip(post_obs.robot_ids, post_obs.relative_positions))
    present = active_ids & set(post_local)
    direct_after = {
        rid for rid in present
        if post_local[rid].length() <= environment.COMM_RANGE
    }
    reached = set(direct_after)
    frontier = deque(direct_after)
    while frontier:
        rid = frontier.popleft()
        for other in present - reached:
            if (post_local[other] - post_local[rid]).length() <= environment.COMM_RANGE:
                reached.add(other)
                frontier.append(other)

    nearest_after = min((post_local[rid].length() for rid in present), default=float('inf'))
    # Protect a previously connected communication tree. If it is already
    # incomplete, permit only a motion that improves the nearest distance.
    connected_after = reached == active_ids
    before_reached = set(direct_before)
    before_frontier = deque(direct_before)
    while before_frontier:
        rid = before_frontier.popleft()
        for other in active_ids - before_reached:
            if (local_by_id[other] - local_by_id[rid]).length() <= environment.COMM_RANGE:
                before_reached.add(other)
                before_frontier.append(other)
    connected_before = before_reached == active_ids
    approach_ok = nearest_after < nearest_distance - 1e-7
    if not connected_after and (connected_before or not approach_ok):
        anchor.position.update(prev_pos)
        anchor.previous_position.update(prev_previous)
        stop_anchor(anchor)
        if ENABLE_SIMULATION_VERBOSE_LOG:
            print(f'[AnchorCohortHold] reason=COMM_GUARD mode={mode} '
                  f'direct={len(direct_before)}->{len(direct_after)} '
                  f'reachable={len(reached)}/{len(active_ids)} '
                  f'nearest={nearest_distance:.3f}->{nearest_after:.3f}')
        return pygame.Vector2()

    if ENABLE_SIMULATION_VERBOSE_LOG:
        print(f'[AnchorCohortFollow] mode={mode} follow={follow_id} '
              f'direct={len(direct_before)}->{len(direct_after)} '
              f'reachable={len(reached)}/{len(active_ids)} '
              f'nearest={nearest_distance:.3f}->{nearest_after:.3f} '
              f'delta={local_delta.length():.4f}')
    return local_delta


# Anchor가 특정 로봇 그룹 전체에 직접 명령을 전달할 수 있는 통신 범위 내에 있는지 확인한다.
# 각 로봇의 Anchor-local 상대 위치를 이용해 Anchor와의 거리를 계산하고,
# group_ids의 모든 로봇이 COMM_RANGE 이내에 있을 때만 True를 반환한다.
# [UNVERIFIED] 관측과 그룹 ID를 받아 비어 있지 않은 그룹 전원이 관측되고
# Anchor 직접 통신거리 이내면 True. 현재 저장소 Python 호출자는 확인되지 않았다.
def anchor_can_command_group(
    observation: LocalObservation,
    group_ids: set[int],
) -> bool:

    # robot ID별 Anchor-local 상대 위치를 빠르게 조회할 수 있도록 dictionary 생성
    local_by_id = {
        robot_id: local_position
        for robot_id, local_position
        in zip(observation.robot_ids, observation.relative_positions)
    }

    # 그룹이 비어 있지 않고, 모든 로봇이 관측되며 Anchor와 직접 통신 가능한 거리 안에 있는지 확인
    return bool(
        group_ids
        and all(
            robot_id in local_by_id
            and local_by_id[robot_id].length() <= environment.COMM_RANGE
            for robot_id in group_ids
        )
    )


# Branch 탐색 중 Anchor가 NORMAL swarm 선두보다 일정 거리 앞을 유지하면서 함께 이동하도록 전진 속도 상한을 계산한다.
# Anchor-relative 위치·속도만 사용하며, 선두와의 간격이 너무 크면 감속하고 너무 가까우면 가속한다.
# [CURRENT] Branch 탐색에서 관측·Robot 사전·통로 폭으로 NORMAL 선두를 찾는다.
# 횡폭과 관측 깊이 안의 최대 local x를 선택한다. gap=-x, 목표 간격은
# max(3×반경, 설정 행 수×격자 간격), 선두속도=max(0,vx)이다.
# 상한=clip(선두속도+이득×(목표 간격-gap), 0, ANCHOR_FORWARD_SPEED).
# 반환은 (속도 상한, ID, gap, 선두속도); 후보가 없으면 (0,None,inf,0).
# Main Loop가 free-gap 속도 상한으로 전달하며 로봇 충돌 회피 보장은 아니다.
def compute_branch_explore_anchor_speed_cap(
    observation: LocalObservation,
    robots_by_id: dict[int, environment.Robot],
    corridor_width: float,
    *,
    excluded_robot_ids: frozenset[int] = frozenset(),
) -> tuple[float, int | None, float, float]:

    # 현재 Branch corridor 폭에 여유 margin을 추가하여 선두 NORMAL 후보를 찾을 횡방향 범위 설정
    half_width = 0.5 * corridor_width + ANCHOR_FRONT_LATERAL_MARGIN_ROWS * environment.GRID_SPACING

    # Anchor 주변에서 swarm 선두를 탐색할 종방향 관측 거리 설정
    observation_depth = ANCHOR_FRONT_OBSERVATION_HOPS * environment.COMM_RANGE

    candidates: list[tuple[int, pygame.Vector2, pygame.Vector2]] = []

    # Anchor-local 관측에서 현재 Branch 내부의 NORMAL 로봇만 선두 후보로 추출
    for robot_id, local_position, local_velocity in zip(
        observation.robot_ids,
        observation.relative_positions,
        observation.velocities,
    ):
        if robot_id == observation.lidar_robot_id or robot_id in excluded_robot_ids:
            continue  # Anchor 자신 제외

        robot = robots_by_id[robot_id]
        if robot.role != "NORMAL":
            continue  # swarm 선두 판단에는 NORMAL만 사용
        if abs(local_position.y) > half_width:
            continue  # 현재 Branch corridor 폭 밖의 로봇 제외
        if abs(local_position.x) > observation_depth:
            continue  # Anchor에서 너무 멀리 떨어진 로봇 제외

        candidates.append((robot_id, local_position, local_velocity))

    # 주변에 NORMAL swarm이 없으면 Anchor가 혼자 선행하지 않도록 전진 속도를 0으로 제한
    if not candidates:
        return 0.0, None, float("inf"), 0.0

    # Anchor-local +x가 진행 방향이므로 x가 가장 큰 NORMAL을 현재 swarm의 선두 로봇으로 선택
    front_robot_id, front_position, front_velocity = max(candidates, key=lambda item: item[1].x)

    # 선두 NORMAL이 Anchor 뒤에 있는 거리 계산: front_position.x=-4이면 Anchor가 4만큼 앞에 있음
    front_gap = -front_position.x

    # Anchor가 NORMAL 선두보다 유지해야 할 목표 거리 설정
    target_gap = max(
        3.0 * environment.ROBOT_RADIUS,
        ANCHOR_FRONT_TARGET_GAP_ROWS * environment.GRID_SPACING,
    )

    # 선두 NORMAL의 실제 진행 방향(+x) 속도 사용
    front_speed = max(0.0, front_velocity.x)

    # 목표 간격과 현재 간격의 오차 계산
    # 양수: Anchor와 선두가 너무 가까움 → Anchor 속도 증가
    # 음수: Anchor가 너무 앞서 있음 → Anchor 속도 감소
    gap_error = target_gap - front_gap

    # 선두 NORMAL의 실제 속도를 기준으로 gap error에 비례하여 Anchor 속도 상한 조절
    speed_cap = front_speed + ANCHOR_FRONT_GAP_GAIN * gap_error

    # 최종 속도 상한을 0 ~ ANCHOR_FORWARD_SPEED 범위로 제한
    speed_cap = max(0.0, min(ANCHOR_FORWARD_SPEED, speed_cap))

    # 속도 상한, 선두 NORMAL ID, 현재 선두 간격, 선두 속도 반환
    return speed_cap, front_robot_id, front_gap, front_speed


# LiDAR가 찾은 free gap 방향으로 Anchor의 yaw를 조금씩 회전시키면서 전진시킨다.
# 정면 장애물 거리와 회전량에 따라 전진 속도를 조절하고, 필요하면 swarm 선두 기준 속도 상한도 적용한다.
# [SHARED] scan과 호출자가 find_branch_free_gap()으로 고른 Anchor-local 목표
# 각도(도), 현재 yaw, dt, 선택적 전진속도 상한을 받는다. yaw 회전량은 목표
# 각도를 ±(ANCHOR_MAX_TURN_RATE_DEG×dt)로 제한하고 정규화한다.
# 정면 거리 f < traversable이고 |목표 각| > 30°면 전진속도는 0이다. 그 외에는
# clearance=clip(f/traversable,0,1), turn=max(0.2,1-|각|/90),
# ratio=min(clearance,turn), v=최소 탐색 속도+(기본 전진 속도-최소 속도)×ratio.
# 상한이 주어지면 v=min(v,max(0,상한)); free_gap_motion은 (새 yaw, v)를 반환한다.
# 이동기는 통로 횡속도를 결합해 새 yaw로 한 번 적분하고 실제 local 변위를 반환한다.
# Branch 탐색, Repositioning, ACTIVE_BACKTRACKING 및 기존 대형 이동에서 호출.
def free_gap_motion(
    scan: LidarScan,
    yaw_degrees: float,
    target_local_angle: float,
    dt: float,
    max_forward_speed: float | None = None,
) -> tuple[float, float]:

    # 한 step에서 Anchor가 회전할 수 있는 최대 각도 계산
    max_turn_this_step = ANCHOR_MAX_TURN_RATE_DEG * dt

    # free gap 방향으로 회전하되 최대 회전 속도를 넘지 않도록 제한
    applied_turn = max(-max_turn_this_step, min(max_turn_this_step, target_local_angle))

    # 실제 적용된 회전량을 현재 yaw에 더해 새로운 Anchor heading 계산
    new_yaw = normalize_angle(yaw_degrees + applied_turn)

    # Anchor 정면(0°)의 LiDAR 거리 확인
    front_range = lidar_range_at_local_angle(scan, 0.0)

    # 정면이 막혀 있고 목표 free gap이 옆쪽에 있으면 전진하지 않고 먼저 제자리 회전
    if front_range < ANCHOR_TRAVERSABLE_RANGE and abs(target_local_angle) > 30.0:
        forward_speed = 0.0

    else:
        # 정면 공간이 충분히 열려 있는 정도를 0~1 비율로 계산
        clearance_ratio = max(0.0, min(1.0, front_range / ANCHOR_TRAVERSABLE_RANGE))

        # 회전각이 클수록 전진 속도를 낮추고, 최소 20%의 비율은 유지
        turn_ratio = max(0.20, 1.0 - abs(target_local_angle) / 90.0)

        # 장애물 여유와 회전 정도 중 더 보수적인 값을 속도 결정에 사용
        speed_ratio = min(clearance_ratio, turn_ratio)

        # speed_ratio에 따라 최소 탐색 속도~최대 전진 속도 사이에서 실제 전진 속도 계산
        forward_speed = ANCHOR_MIN_EXPLORE_SPEED + (ANCHOR_FORWARD_SPEED - ANCHOR_MIN_EXPLORE_SPEED) * speed_ratio

    # swarm 선두를 기준으로 계산된 속도 상한이 있으면 Anchor가 그보다 빠르게 전진하지 못하도록 제한
    # LiDAR가 계산한 안전 속도를 증가시키지는 않고 필요할 때 감소시키기만 한다.
    if max_forward_speed is not None:
        forward_speed = min(forward_speed, max(0.0, max_forward_speed))

    return new_yaw, forward_speed


def move_anchor_through_free_gap(
    anchor: environment.Robot,
    scan: LidarScan,
    yaw_degrees: float,
    target_local_angle: float,
    dt: float,
    max_forward_speed: float | None = None,
    *,
    center_in_corridor: bool = True,
) -> tuple[float, pygame.Vector2]:

    new_yaw, forward_speed = free_gap_motion(scan, yaw_degrees, target_local_angle, dt, max_forward_speed)
    lateral_speed = 0.0
    if center_in_corridor:
        lateral_speed, _ = corridor_centering_speed(
            scan, forward_speed, heading_change=normalize_angle(new_yaw - yaw_degrees))
    local_delta = integrate_anchor_local_command(
        anchor,
        pygame.Vector2(forward_speed, lateral_speed),
        new_yaw,
        dt,
    )

    # 갱신된 Anchor yaw와 실제 Anchor-local 이동량 반환
    return new_yaw, local_delta


@dataclass
class RecoveryAnchorMotion:
    """LiDAR steering history for one active Anchor return leg."""

    travel_heading: float | None = None
    reacquire_heading: float | None = None
    stopped_time: float = 0.0
    stopped_steps: int = 0
    max_stopped_time: float = 0.0
    wall_rejections: int = 0
    distance: float = 0.0

    def step(
        self, anchor: environment.Robot, lidar: AnchorLidar, yaw: float, dt: float,
        *, sample: bool = False, phase: str = '',
    ) -> float:
        # The Main Loop has just scanned in yaw before reading Marker evidence.
        scan = lidar.last_scan
        if self.travel_heading is None:
            self.travel_heading = yaw
        left, right = extract_lateral_wall_ranges(scan)
        corridor_angle = _recovery_corridor_angle(scan, left, right)
        gap = find_branch_free_gap(scan)
        stalled = self.stopped_steps >= BACKTRACK_CORNER_EXIT_STABLE_SCANS
        if stalled and self.reacquire_heading is None:
            escape = _recovery_gap_away_from_contact(scan, gap, yaw, self.travel_heading)
            if escape is not None:
                self.reacquire_heading = normalize_angle(yaw + escape)

        turn_only = False
        target = None if stalled else gap
        if self.reacquire_heading is not None:
            target = normalize_angle(self.reacquire_heading - yaw)
            turn_only = abs(target) > ANCHOR_MAX_TURN_RATE_DEG * dt
            if not turn_only:
                self.reacquire_heading = None
        elif gap is not None and not stalled:
            # Keep an aligned approach through a side opening if it is clear.
            aligned = corridor_angle if corridor_angle is not None else 0.0
            if lidar_range_at_local_angle(scan, aligned) >= ANCHOR_TRAVERSABLE_RANGE:
                target = aligned

        if target is not None and not _recovery_preserves_direction(yaw + target, self.travel_heading):
            target = None

        forward = 0.0
        if target is not None:
            new_yaw, forward = free_gap_motion(scan, yaw, target, dt, BACKTRACK_ANCHOR_FORWARD_SPEED)
            if abs(normalize_angle(new_yaw - yaw)) > 1e-9:
                yaw = new_yaw
                scan = lidar.scan(anchor.position, yaw)
                left, right = extract_lateral_wall_ranges(scan)
            if turn_only:
                forward = 0.0

        lateral, centering_status = corridor_centering_speed(scan, forward, stalled=stalled)
        anchor.heading_deg = yaw
        delta = integrate_anchor_local_command(anchor, pygame.Vector2(forward, lateral), yaw, dt)
        distance = delta.length()
        self.distance += distance
        if distance <= 1e-9:
            self.stopped_steps += 1
            self.stopped_time += dt
            self.max_stopped_time = max(self.max_stopped_time, self.stopped_time)
            self.wall_rejections += int(forward != 0.0 or lateral != 0.0)
        else:
            self.stopped_steps = 0
            self.stopped_time = 0.0
            if delta.x > 0.0:
                self.travel_heading = yaw
        if sample:
            if ENABLE_SIMULATION_VERBOSE_LOG:
                print(f'[RecoveryAnchorMotion] t={environment.simulation_time:.6f} phase={phase} '
                      f'yaw={yaw:.3f} left={left:.3f} right={right:.3f} error={right-left:.3f} '
                      f'forward={forward:.3f} lateral={lateral:.3f} centering={centering_status} '
                      f'odom=({delta.x:.6f},{delta.y:.6f}) distance={self.distance:.3f} '
                      f'wall={self.wall_rejections} stopped={self.stopped_time:.6f} '
                      f'max_stopped={self.max_stopped_time:.6f}')
        return yaw


def _recovery_corridor_angle(scan: LidarScan, left: float, right: float) -> float | None:
    # Keep the original heading selection independent of the centering wall fit.
    if (not 0.75 * KNOWN_CORRIDOR_WIDTH <= left + right <= 1.25 * KNOWN_CORRIDOR_WIDTH
            or not all(0 < measured < scan.max_range - 1.0 for measured in (left, right))):
        return None

    def wall_angle(side):
        offset = math.copysign(BACKTRACK_CORNER_EXIT_ANGLE_DEG, side)
        forward, backward = side - offset, side + offset
        a = lidar_range_at_local_angle(scan, forward)
        b = lidar_range_at_local_angle(scan, backward)
        if not all(0 < measured < scan.max_range - 1.0 for measured in (a, b)):
            return None
        direction = pygame.Vector2(a, 0.0).rotate(forward) - pygame.Vector2(b, 0.0).rotate(backward)
        return math.degrees(math.atan2(direction.y, direction.x))

    left_angle, right_angle = wall_angle(-90.0), wall_angle(90.0)
    if (left_angle is None or right_angle is None
            or abs(left_angle - right_angle) > BACKTRACK_CORNER_EXIT_ANGLE_DEG):
        return None
    return (left_angle + right_angle) * 0.5


def _recovery_preserves_direction(heading: float, travel_heading: float) -> bool:
    return abs(normalize_angle(heading - travel_heading)) <= 90.0 + BACKTRACK_CORNER_EXIT_ANGLE_DEG


def _recovery_gap_away_from_contact(
    scan: LidarScan, gap: float | None, yaw: float, travel_heading: float,
) -> float | None:
    # Discard the rejected forward bearing and keep the last travel hemisphere.
    clearance = ANCHOR_TRAVERSABLE_RANGE
    offset = BACKTRACK_CORNER_EXIT_ANGLE_DEG
    if (gap is not None and abs(gap) >= offset
            and _recovery_preserves_direction(yaw + gap, travel_heading)):
        return gap
    candidates = [
        (distance, angle) for angle, distance in zip(scan.angles_deg, scan.ranges)
        if offset <= abs(angle) <= 90.0 and distance >= clearance
        and _recovery_preserves_direction(yaw + angle, travel_heading)
        and min(lidar_range_at_local_angle(scan, angle - offset / 2),
                lidar_range_at_local_angle(scan, angle + offset / 2)) >= clearance
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda candidate: (candidate[0], -abs(candidate[1])))[1]


# Backtracking 중 코너를 돌 때 Anchor의 이동·회전을 현재 PUSH Shepherd들이 그대로 따라가도록 한다.
# Shepherd를 새로 선정하지 않고 기존 Shepherd들의 Anchor-relative 대형을 유지한 채 rigid motion으로 함께 이동시킨다.
# [UNVERIFIED] 이전 rigid formation: PUSH Shepherd들의 Anchor-local offset을
# 보존하며 Anchor free-gap 이동 후 새 yaw에 맞춰 그룹을 함께 이동시킨다.
# 한 목표 위치라도 벽에 막히면 Anchor 이동을 되돌린다. (yaw, 변위, 성공) 반환.
# 현재 Main Loop 호출은 확인되지 않았고 backup 분기에는 호출이 남아 있다.
def move_anchor_with_backtracking_shepherds(
    anchor: environment.Robot,
    scan: LidarScan,
    shepherd_ids: set[int],
    robots_by_id: dict[int, environment.Robot],
    yaw_degrees: float,
    target_local_angle: float,
    dt: float,
) -> tuple[float, pygame.Vector2, bool]:

    # 기존 shepherd_ids 중 현재 실제 SHEPHERD이면서 PUSH 모드인 로봇만 사용
    active_ids = {
        robot_id for robot_id in shepherd_ids
        if robots_by_id[robot_id].role == "SHEPHERD"
        and getattr(robots_by_id[robot_id], "shepherd_mode", None) == "PUSH"
    }

    # 따라올 PUSH Shepherd가 없으면 Anchor를 정지시키고 코너 이동 실패 반환
    if not active_ids:
        stop_anchor(anchor)
        return yaw_degrees, pygame.Vector2(), False

    # 이동 실패 시 복원할 수 있도록 이동 전 Anchor 위치와 yaw 저장
    old_anchor_position = anchor.position.copy()
    old_anchor_previous = anchor.previous_position.copy()
    old_yaw = yaw_degrees

    # 각 Shepherd의 현재 Anchor-local 상대 위치를 저장하여 기존 대형(capture topology)을 보존
    local_offsets = {}
    old_shepherd_positions = {}

    for robot_id in active_ids:
        robot = robots_by_id[robot_id]
        old_shepherd_positions[robot_id] = robot.position.copy()
        local_offsets[robot_id] = world_offset_to_anchor_local(
            robot.position - old_anchor_position,
            old_yaw,
        )

    # LiDAR free gap controller로 Anchor를 먼저 이동·회전시킴
    new_yaw, anchor_delta = move_anchor_through_free_gap(
        anchor,
        scan,
        old_yaw,
        target_local_angle,
        dt,
        center_in_corridor=False,
    )
    new_anchor_position = anchor.position.copy()

    # 저장했던 Anchor-local offset을 새로운 yaw에 적용하여 각 Shepherd의 목표 위치 계산
    target_positions = {}

    for robot_id in active_ids:
        target_position = new_anchor_position + anchor_local_to_world(
            local_offsets[robot_id],
            new_yaw,
        )

        # 한 Shepherd라도 목표 위치에서 벽과 충돌하면 Anchor의 이번 코너 이동 전체를 취소
        if not physical_is_walkable(target_position, robots_by_id[robot_id].radius):
            anchor.position.update(old_anchor_position)
            anchor.previous_position.update(old_anchor_previous)
            stop_anchor(anchor)

            if ENABLE_SIMULATION_VERBOSE_LOG:
                role_debug(
                    "backtrack-corner-rigid-block",
                    f"[BacktrackCornerRigidBlock] robot_id={robot_id}",
                )
            return old_yaw, pygame.Vector2(), False

        target_positions[robot_id] = target_position

    # 모든 Shepherd가 이동 가능하면 동일한 상대 대형을 유지한 채 실제 위치를 함께 이동
    for robot_id in active_ids:
        robot = robots_by_id[robot_id]
        old_position = old_shepherd_positions[robot_id]
        target_position = target_positions[robot_id]

        robot.previous_position.update(old_position)
        robot.position.update(target_position)

        # 실제 이동 변위/dt로 Shepherd의 실현 속도를 계산하여 동적 상태에 반영
        realized_velocity = (target_position - old_position) / max(dt, environment.EPSILON)
        robot.velocity.update(realized_velocity)
        robot.observed_velocity.update(realized_velocity)
        robot.commanded_velocity.update(realized_velocity)
        robot.acceleration.update(0.0, 0.0)

    # Anchor와 Shepherd가 함께 수행한 코너 이동 상태 출력
    if ENABLE_SIMULATION_VERBOSE_LOG:
        role_debug(
            "backtrack-anchor-copy",
            f"[BacktrackAnchorCopy] count={len(active_ids)} yaw={old_yaw:.2f}->{new_yaw:.2f} "
            f"anchor_move={anchor_delta.length():.4f}",
        )

    # 새로운 yaw, Anchor의 실제 이동량, 코너 이동 성공 여부 반환
    return new_yaw, anchor_delta, True

# 코너링을 했을 때 Shepherd 전체를 다시 뽑는 게 아니라 새 통로에 들어갈 수 있는 기존 Shepherd만 유지하고, 걸림을 만드는 바깥쪽 Shepherd만 NORMAL로 풀어주기
# Backtracking Shepherd들이 코너를 돌아 새 corridor 방향으로 정렬된 뒤,
# 새 corridor의 LiDAR 폭 안에 들어오는 Shepherd만 유지하고 바깥쪽 Shepherd는 NORMAL로 해제한다.
# [UNVERIFIED] 이전 코너 후 정리: 좌우 LiDAR와 반경·격자로 안전 반폭을 잡고
# local |y|가 바깥인 Shepherd를 release_robot_to_normal()로 해제한다.
# (유지 ID, 해제 ID) 반환; 관측 누락 대상은 유지한다. 현재 호출자 미확인.
def trim_backtracking_shepherds_to_corridor(
    observation: LocalObservation,
    active_shepherd_ids: set[int],
    robots_by_id: dict[int, environment.Robot],
) -> tuple[set[int], set[int]]:

    # 현재 활성 Shepherd가 없으면 유지/해제할 로봇 없이 종료
    if not active_shepherd_ids:
        return set(), set()

    # 새 corridor 방향 기준 좌·우 벽까지의 LiDAR 거리 측정
    left_range = lidar_range_at_local_angle(observation.lidar_scan, +90.0)
    right_range = lidar_range_at_local_angle(observation.lidar_scan, -90.0)

    # Anchor가 corridor 정중앙이 아닐 수 있으므로 더 가까운 벽을 기준으로 안전한 사용 폭 계산
    # 로봇 반지름과 추가 여유 공간을 빼서 Shepherd가 벽에 닿지 않는 범위만 허용
    safe_half_width = (
        min(left_range, right_range)
        - environment.ROBOT_RADIUS
        - 0.5 * environment.GRID_SPACING
    )
    safe_half_width = max(environment.ROBOT_RADIUS, safe_half_width)

    # 각 로봇 ID에 대응하는 Anchor-local 상대 위치 생성
    local_position_by_id = {
        robot_id: local_position
        for robot_id, local_position in zip(
            observation.robot_ids,
            observation.relative_positions,
        )
    }

    kept_ids: set[int] = set()
    released_ids: set[int] = set()

    # 각 Shepherd의 횡방향(local y) 위치가 새 corridor의 안전 폭 안에 있는지 검사
    for robot_id in active_shepherd_ids:
        local_position = local_position_by_id.get(robot_id)

        # 현재 local observation에서 찾을 수 없는 Shepherd는 임의로 해제하지 않고 일단 유지
        if local_position is None:
            kept_ids.add(robot_id)
            continue

        # corridor 안전 폭 안이면 Shepherd 유지, 폭 밖이면 해제 대상으로 분류
        if abs(local_position.y) <= safe_half_width:
            kept_ids.add(robot_id)
        else:
            released_ids.add(robot_id)

    # 새 corridor 폭 밖에 있는 Shepherd의 역할을 NORMAL로 전환
    for robot_id in released_ids:
        robot = robots_by_id[robot_id]
        release_robot_to_normal(robot)

    # trimming 전후 Shepherd 수와 해제된 ID를 디버그 출력
    if ENABLE_SIMULATION_VERBOSE_LOG:
        print(
            "[BacktrackCorridorTrim] "
            f"left={left_range:.2f} right={right_range:.2f} "
            f"safe_half_width={safe_half_width:.2f} "
            f"before={len(active_shepherd_ids)} kept={len(kept_ids)} "
            f"released={len(released_ids)} released_ids={sorted(released_ids)}"
        )

    # 계속 사용할 Shepherd와 NORMAL로 해제한 Shepherd ID를 각각 반환
    return kept_ids, released_ids


# ---------------------------------------------------------
# Shared corner gate in a frozen Anchor-local frame.
# All decisions use LiDAR, relative observations and local odometry,
# never a global map position or a robot-specific target point.
# This is a first-pass centerline approximation for corridor corners.
# ---------------------------------------------------------
# [UNVERIFIED] 이전 코너 유도 상태. entry/old/new yaw는 도, old/new_axis와
# gate_local은 고정된 진입 local 좌표계의 축·추정 gate, width는 거리다.
# anchor_displacement_local은 진입 이후 실제 변위 누적; turned/cleared ID와
# 진행·이전 위치·heading dict는 개별 Shepherd 유도 이력을 저장한다.
# gate는 LiDAR 거리에서 만든 근사이며 실제 측정된 코너 중심이 아니다.
@dataclass
class BacktrackCornerPlan:
    entry_yaw_deg: float
    old_yaw_deg: float
    new_yaw_deg: float
    old_axis: pygame.Vector2
    new_axis: pygame.Vector2
    gate_local: pygame.Vector2
    width: float
    anchor_displacement_local: pygame.Vector2 = field(default_factory=pygame.Vector2)
    turned_ids: set[int] = field(default_factory=set)
    turn_start_new_progress: dict[int, float] = field(default_factory=dict)
    cleared_ids: set[int] = field(default_factory=set)
    # Shepherd별 코너 회전 시작 후 누적 전진 거리
    turn_travel_by_id: dict[int, float] = field(
        default_factory=dict
    )

    # Shepherd별 직전 관측 위치 (코너 진입 좌표계)
    last_position_by_id: dict[int, pygame.Vector2] = field(
        default_factory=dict
    )

    # Shepherd별 마지막으로 계산한 이동 방향
    last_heading_by_id: dict[int, float] = field(
        default_factory=dict
    )


# [UNVERIFIED] 기존 코너 검출 분기에서 호출. scan·현재/기존 yaw·회전각·폭·
# 반경으로 고정 진입 프레임의 두 축과 gate를 계산해 plan 반환한다.
# gate 거리=max(0, 기존 축 LiDAR 거리 - 폭/2 - 반경)의 휴리스틱이다.
def create_backtrack_corner_plan(
    scan: LidarScan,
    anchor_yaw_deg: float,
    old_return_yaw_deg: float,
    turn_angle_deg: float,
    width: float,
    robot_radius: float,
) -> BacktrackCornerPlan:
    """Anchor decides one shared corner reference; no robot waypoints."""
    old_axis = pygame.Vector2(1, 0).rotate(old_return_yaw_deg - anchor_yaw_deg)
    new_yaw_deg = normalize_angle(anchor_yaw_deg + turn_angle_deg)
    new_axis = pygame.Vector2(1, 0).rotate(new_yaw_deg - anchor_yaw_deg)
    # Range toward previous return heading, in the current LiDAR frame.
    front_distance = lidar_range_at_local_angle(
        scan, normalize_angle(old_return_yaw_deg - anchor_yaw_deg)
    )
    # Estimated intersection between corridor centerlines. This is a
    # heuristic, NOT yet a measured corner-center estimate.
    gate_distance = max(0.0, front_distance - 0.5 * width - robot_radius)
    if ENABLE_SIMULATION_VERBOSE_LOG:
        print(
        "[CornerPlanGeometry] "
        f"anchor_yaw={anchor_yaw_deg:.2f} "
        f"old_yaw={old_return_yaw_deg:.2f} "
        f"turn_angle={turn_angle_deg:.2f} "
        f"new_yaw={new_yaw_deg:.2f} "
        f"front_distance={front_distance:.2f} "
        f"gate_distance={gate_distance:.2f} "
        f"gate=({(old_axis.normalize() * gate_distance).x:.2f}, "
        f"{(old_axis.normalize() * gate_distance).y:.2f})"
    )
    
    return BacktrackCornerPlan(
        entry_yaw_deg=anchor_yaw_deg,
        old_yaw_deg=old_return_yaw_deg,
        new_yaw_deg=new_yaw_deg,
        old_axis=old_axis.normalize(),
        new_axis=new_axis.normalize(),
        gate_local=old_axis.normalize() * gate_distance,
        width=width,
    )



# [UNVERIFIED] 이전 corner gathering 분기에서 호출. 관측된 그룹 연결성을
# 확인하고 새 통로 방향의 제한된 후보 이동을 시도한다. 벽·전체 관측 로봇 간격,
# 최근접 Shepherd 거리 개선과 링크 보존을 확인해 (실제 변위, 사유)를 반환한다.
# 실패 시 상태를 복원·정지하며 모든 로봇이 코너에 들어갈 공간을 보장하지 않는다.
def clear_anchor_corner_entry_locally(
    anchor: environment.Robot,
    robots: list[environment.Robot],
    lidar: AnchorLidar,
    shepherd_ids: set[int],
    yaw_degrees: float,
    dt: float,
    plan: BacktrackCornerPlan,
) -> tuple[pygame.Vector2, str]:
    """Make limited room for incoming Shepherds without moving through robots.

    This is an obstacle- and link-guarded *local* clearance maneuver, not a
    global waypoint or a guarantee that all Shepherds fit inside the corner.
    The candidate is the Anchor-selected NEW corridor heading. Moving is
    permitted only when a nearby Shepherd's clearance strictly improves.
    """
    if dt <= 0 or not shepherd_ids:
        stop_anchor(anchor)
        return pygame.Vector2(), "CLEARANCE_NO_COHORT"

    lidar.scan(anchor.position, yaw_degrees)
    before = LocalObservationBuilder.build(anchor, robots, lidar, yaw_degrees)
    positions = dict(zip(before.robot_ids, before.relative_positions))
    robots_by_id = {robot.robot_id: robot for robot in robots}
    local_shepherds = {
        rid: positions[rid] for rid in shepherd_ids
        if rid in positions and rid in robots_by_id
        and robots_by_id[rid].role == "SHEPHERD"
    }
    if len(local_shepherds) != len(shepherd_ids):
        stop_anchor(anchor)
        return pygame.Vector2(), "CLEARANCE_MISSING_SHEPHERD_REPORT"

    nearest_before = min(p.length() for p in local_shepherds.values())
    max_radius = max(
        anchor.radius + robots_by_id[rid].radius for rid in local_shepherds
    )
    # No reason to leave the corner if nobody is close enough to be blocked.
    if nearest_before > max_radius + 2.0 * environment.GRID_SPACING:
        stop_anchor(anchor)
        return pygame.Vector2(), "CLEARANCE_NO_NEARBY_BLOCKER"

    # Avoid moving indefinitely away from the LiDAR-derived corner reference.
    # This is a conservative travel budget, NOT a proven staging-space bound.
    current_new_progress = plan.anchor_displacement_local.dot(plan.new_axis)
    max_new_progress = max(
        2.0 * environment.ROBOT_RADIUS,
        0.35 * plan.width,
    )
    if current_new_progress >= max_new_progress:
        stop_anchor(anchor)
        return pygame.Vector2(), "CLEARANCE_TRAVEL_LIMIT"

    def reachable_ids(local_positions: dict[int, pygame.Vector2]) -> set[int]:
        seen = {
            rid for rid, pos in local_positions.items()
            if rid != before.lidar_robot_id and pos.length() <= environment.COMM_RANGE
        }
        queue = deque(seen)
        while queue:
            source = queue.popleft()
            source_pos = local_positions.get(source)
            if source_pos is None:
                continue
            for rid, pos in local_positions.items():
                if (rid != before.lidar_robot_id and rid not in seen
                        and (pos - source_pos).length() <= environment.COMM_RANGE):
                    seen.add(rid)
                    queue.append(rid)
        return seen & shepherd_ids

    connected_before = reachable_ids(positions)
    # A disconnected cohort cannot be "repaired" by guessing a displacement.
    if connected_before != shepherd_ids:
        stop_anchor(anchor)
        return pygame.Vector2(), "CLEARANCE_COHORT_DISCONNECTED"

    # Convert the NEW corridor direction into the current Anchor-local frame.
    direction = pygame.Vector2(1.0, 0.0).rotate(
        plan.new_yaw_deg - yaw_degrees
    )
    if direction.length_squared() <= 1e-12:
        stop_anchor(anchor)
        return pygame.Vector2(), "CLEARANCE_INVALID_DIRECTION"
    direction = direction.normalize()
    available = max_new_progress - current_new_progress
    speed = min(ANCHOR_FORWARD_SPEED * 0.4, available / dt)

    saved = (
        anchor.position.copy(), anchor.previous_position.copy(),
        anchor.velocity.copy(), anchor.commanded_velocity.copy(),
        anchor.observed_velocity.copy(), anchor.acceleration.copy(),
    )

    def restore() -> None:
        (position, previous, velocity, commanded, observed, accel) = saved
        anchor.position.update(position)
        anchor.previous_position.update(previous)
        anchor.velocity.update(velocity)
        anchor.commanded_velocity.update(commanded)
        anchor.observed_velocity.update(observed)
        anchor.acceleration.update(accel)

    for fraction in (1.0, 0.5, 0.25, 0.125):
        restore()
        moved = integrate_anchor_local_command(
            anchor, direction * speed * fraction, yaw_degrees, dt
        )
        if moved.length_squared() <= 1e-12:
            continue

        # Check ALL observed robots, including NORMALs and held Shepherds.
        if any(
            (pos - moved).length() < anchor.radius + robots_by_id[rid].radius + 1e-4
            for rid, pos in positions.items()
            if rid != before.lidar_robot_id and rid in robots_by_id
        ):
            continue

        new_nearest = min((pos - moved).length() for pos in local_shepherds.values())
        if new_nearest <= nearest_before + 1e-5:
            continue

        lidar.scan(anchor.position, yaw_degrees)
        after = LocalObservationBuilder.build(anchor, robots, lidar, yaw_degrees)
        after_positions = dict(zip(after.robot_ids, after.relative_positions))
        if not connected_before <= reachable_ids(after_positions):
            continue
        return moved, f"CLEARANCE_NEW_CORRIDOR_{fraction:.3f}"

    restore()
    lidar.scan(anchor.position, yaw_degrees)
    stop_anchor(anchor)
    return pygame.Vector2(), "CLEARANCE_NO_SAFE_STEP"


# [UNVERIFIED] 기존 코너 그룹 추종: 움직이는 관측 Shepherd 방향으로 속도와
# 간격을 제한하고 후보별 충돌·도달 링크를 검사한다. (변위, 사유) 반환;
# 현재 저장소 Python 호출자 미확인. 분산 개별 Parent Following과 별개다.
def follow_corner_shepherds_locally(
    anchor: environment.Robot,
    robots: list[environment.Robot],
    lidar: AnchorLidar,
    shepherd_ids: set[int],
    yaw_degrees: float,
    dt: float,
) -> tuple[pygame.Vector2, str]:
    """Follow moving Shepherds using Anchor-local positions and velocities.

    Preserve already reachable Shepherd links; when disconnected, allow a
    collision-free recovery step only if it improves nearest link distance.
    No global map, fixed robot targets, or group-rigid movements are used.
    """
    if dt <= 0 or not shepherd_ids:
        stop_anchor(anchor)
        return pygame.Vector2(), "NO_ACTIVE_SHEPHERDS"

    lidar.scan(anchor.position, yaw_degrees)
    before = LocalObservationBuilder.build(anchor, robots, lidar, yaw_degrees)
    local_pos = dict(zip(before.robot_ids, before.relative_positions))
    local_vel = dict(zip(before.robot_ids, before.velocities))
    robot_by_id = {robot.robot_id: robot for robot in robots}

    # Both NORMAL and SHEPHERD robots can relay communication.
    def reachable(observation: LocalObservation) -> set[int]:
        positions = {
            rid: pos for rid, pos in zip(
                observation.robot_ids, observation.relative_positions
            ) if rid != observation.lidar_robot_id and rid in robot_by_id
        }
        seen = {
            rid for rid, pos in positions.items()
            if pos.length() <= environment.COMM_RANGE
        }
        queue = deque(seen)
        while queue:
            source = queue.popleft()
            for rid, pos in positions.items():
                if rid not in seen and (pos - positions[source]).length() <= environment.COMM_RANGE:
                    seen.add(rid)
                    queue.append(rid)
        return seen

    before_reached = reachable(before) & shepherd_ids
    minimum_clearance = 2.0 * environment.ROBOT_RADIUS + 1e-3

    # Candidate direction comes from an actually moving Shepherd, not from a
    # speculative global way-point or an unrelated LiDAR free gap.
    candidates = []
    for rid in shepherd_ids:
        if rid not in local_pos or rid not in local_vel:
            continue
        if rid not in robot_by_id or robot_by_id[rid].role != "SHEPHERD":
            continue
        velocity = pygame.Vector2(local_vel[rid])
        if velocity.length_squared() <= 1e-8:
            continue
        unit = velocity.normalize()
        depth = local_pos[rid].dot(unit)
        if depth <= minimum_clearance:
            continue
        candidates.append((local_pos[rid].length(), rid, unit, depth, velocity.length()))

    if not candidates:
        stop_anchor(anchor)
        return pygame.Vector2(), "NO_MOVING_SHEPHERD_AHEAD"

    candidates.sort(key=lambda item: item[0])
    _, follow_id, direction, depth, leader_speed = candidates[0]
    speed = min(
        ANCHOR_FORWARD_SPEED,
        leader_speed,
        max(0.0, (depth - minimum_clearance) / dt),
    )
    if speed <= 1e-6:
        stop_anchor(anchor)
        return pygame.Vector2(), "NO_FORWARD_CLEARANCE"

    prev_position = anchor.position.copy()
    prev_previous = anchor.previous_position.copy()
    prev_velocity = anchor.velocity.copy()
    prev_command = anchor.commanded_velocity.copy()
    prev_observed = anchor.observed_velocity.copy()
    prev_accel = anchor.acceleration.copy()

    nearest_before = min(
        (local_pos[rid].length() for rid in shepherd_ids if rid in local_pos),
        default=float("inf"),
    )
    # Check all local robots, not only Shepherds, to avoid passing through NORMAL.
    for fraction in (1.0, 0.75, 0.5, 0.25, 0.125):
        anchor.position.update(prev_position)
        anchor.previous_position.update(prev_previous)
        delta = integrate_anchor_local_command(
            anchor, direction * speed * fraction, yaw_degrees, dt
        )
        if delta.length_squared() <= 1e-12:
            continue
        if any(
            (pos - delta).length() < anchor.radius + robot_by_id[rid].radius - 1e-5
            and (pos - delta).length() < pos.length() - 1e-7
            for rid, pos in local_pos.items()
            if rid != before.lidar_robot_id and rid in robot_by_id
        ):
            continue

        lidar.scan(anchor.position, yaw_degrees)
        after = LocalObservationBuilder.build(anchor, robots, lidar, yaw_degrees)
        after_reached = reachable(after) & shepherd_ids
        after_positions = dict(zip(after.robot_ids, after.relative_positions))
        nearest_after = min(
            (after_positions[rid].length() for rid in shepherd_ids if rid in after_positions),
            default=float("inf"),
        )
        # Connected links must not be lost. If links are already broken,
        # the Anchor may approach the disconnected cohort to recover them.
        no_link_loss = before_reached <= after_reached
        recovery = (
            before_reached != shepherd_ids
            and nearest_after < nearest_before - 1e-7
        )
        if no_link_loss and (bool(after_reached) or recovery):
            return delta, f"FOLLOW_{follow_id}_FRACTION_{fraction:.3f}"

    # Every attempted candidate rejected; restore all physical state.
    anchor.position.update(prev_position)
    anchor.previous_position.update(prev_previous)
    anchor.velocity.update(prev_velocity)
    anchor.commanded_velocity.update(prev_command)
    anchor.observed_velocity.update(prev_observed)
    anchor.acceleration.update(prev_accel)
    lidar.scan(anchor.position, yaw_degrees)
    stop_anchor(anchor)
    return pygame.Vector2(), "NO_SAFE_CONNECTED_STEP"

# [UNVERIFIED] 기존 corner gathering 호출: 현재 local 실제 변위를 현재 yaw와
# entry yaw 차이만큼 회전해 plan의 고정 진입 프레임 odometry에 누적한다.
def advance_backtrack_corner_plan(
    plan: BacktrackCornerPlan,
    anchor_delta_current_local: pygame.Vector2,
    current_anchor_yaw_deg: float,
) -> None:
    """Integrate measured Anchor-local displacement in the frozen entry frame."""
    plan.anchor_displacement_local += anchor_delta_current_local.rotate(
        current_anchor_yaw_deg - plan.entry_yaw_deg
    )






# [UNVERIFIED] 기존 Anchor 중심 코너 유도: plan과 관측을 진입 프레임으로
# 변환하고 old/new 축 진행도와 횡거리로 접근·회전·통과를 판단한다. 각 Shepherd의
# lookahead 방향 dict와 통과 ID를 반환한다. 현재 저장소 Python 호출자 미확인.
# 기존 heading alignment/명령 relay와 달리 분산 Parent Following은 각자 대상을 고른다.
def backtrack_corner_shepherd_directions(
    plan: BacktrackCornerPlan,
    observation: LocalObservation,
    current_anchor_yaw_deg: float,
    shepherd_ids: set[int],
    robot_radius: float,
) -> tuple[dict[int, float], set[int]]:
    """Anchor-only corner steering using a local L-shaped corridor centerline.

    The Shepherd never chooses an alternate heading. The Anchor observes each
    robot, picks an individual look-ahead point on the NEW corridor axis, and
    relays the resulting heading. The point is an intermediate local steering
    reference, not a global-map target assigned to the Shepherd.

    NOTE: plan.gate_local is a LiDAR-range heuristic. If the gate is inaccurate,
    the resulting headings still need validation against local free space.
    """
    local_positions = dict(zip(
        observation.robot_ids, observation.relative_positions,
    ))
    directions: dict[int, float] = {}

    # Use the robot's physical radius and the observed corridor width. Keep
    # the look-ahead short enough not to aim straight through the outer wall.
    lookahead = max(
        2.0 * robot_radius,
        min(0.25 * plan.width, 6.0 * robot_radius),
    )
    approach_distance = max(
        2.0 * robot_radius,
        min(0.20 * plan.width, 4.0 * robot_radius),
    )
    safe_half_width = max(0.0, 0.5 * plan.width - robot_radius)

    for rid in shepherd_ids:
        position_local = local_positions.get(rid)
        if position_local is None:
            # No fresh observation: only a previously Anchor-issued heading
            # can be retained. Never invent a Shepherd-local avoidance angle.
            directions[rid] = plan.last_heading_by_id.get(
                rid,
                plan.new_yaw_deg if rid in plan.cleared_ids
                else plan.old_yaw_deg,
            )
            continue

        # Transform Anchor-relative observed position into the frozen
        # Anchor-local frame in which the corner gate was first detected.
        robot_in_entry = (
            plan.anchor_displacement_local
            + position_local.rotate(
                current_anchor_yaw_deg - plan.entry_yaw_deg
            )
        )
        from_gate = robot_in_entry - plan.gate_local
        old_progress = from_gate.dot(plan.old_axis)
        new_progress = from_gate.dot(plan.new_axis)
        lateral_offset = abs(from_gate.cross(plan.new_axis))

        if rid in plan.cleared_ids:
            yaw = plan.new_yaw_deg
            stage = "NEW_CORRIDOR"
        elif old_progress < -approach_distance and rid not in plan.turned_ids:
            # Still approaching the gate along the old corridor.
            yaw = plan.old_yaw_deg
            stage = "APPROACH"
        else:
            # Turn BEFORE reaching the wall. Each Shepherd gets a distinct
            # direction from its own position to a point ON the new corridor
            # centerline, ahead of the corner gate.
            if rid not in plan.turned_ids:
                plan.turned_ids.add(rid)
                plan.turn_start_new_progress[rid] = new_progress
                simulation_event(
                    "[ShepherdTurnStarted] "
                    f"id={rid} old_progress={old_progress:.3f} "
                    f"new_progress={new_progress:.3f}"
                )

            target_new_progress = max(lookahead, new_progress + lookahead)
            lookahead_point = (
                plan.gate_local + plan.new_axis * target_new_progress
            )
            steering = lookahead_point - robot_in_entry

            if steering.length_squared() <= 1e-12:
                yaw = plan.new_yaw_deg
            else:
                # pygame.Vector2 angle is measured in degrees in the frozen
                # local frame. Convert back to world yaw for the relay.
                yaw = normalize_angle(
                    plan.entry_yaw_deg + steering.as_polar()[1]
                )
            stage = "TURN"

            # Mark the corner cleared only after entering the new corridor,
            # rather than after accumulating a commanded travel distance.
            if (
                new_progress >= max(3.0 * robot_radius, 0.20 * plan.width)
                and lateral_offset <= safe_half_width
            ):
                plan.cleared_ids.add(rid)
                yaw = plan.new_yaw_deg
                stage = "NEW_CORRIDOR"

        directions[rid] = yaw
        plan.last_position_by_id[rid] = robot_in_entry.copy()
        plan.last_heading_by_id[rid] = yaw

        if rid in (138, 157, 192):
            if ENABLE_SIMULATION_VERBOSE_LOG:
                print(
                    "[ShepherdCornerGuidance] "
                    f"id={rid} stage={stage} yaw={yaw:.2f} "
                    f"old_progress={old_progress:.3f} "
                    f"new_progress={new_progress:.3f} "
                    f"lateral_offset={lateral_offset:.3f} "
                    f"cleared={rid in plan.cleared_ids}"
                )

    return directions, set(plan.cleared_ids)



# “코너인가 + 어느 방향으로 꺾어야 하는가”를 판단해서 각도를 반환하는 함수 (직접 앵커를 움직이는 함수는 아님)
# Backtracking 중 Anchor가 Junction 방향으로 복귀할 때 정면 corridor가 끝나고
# 좌/우로 꺾어야 하는 corner에 도달했는지 LiDAR free gap을 이용해 판단한다.
# [UNVERIFIED] 기존 PUSH/FLOW 분기에서 호출: free gap이 있고 정면 거리가
# traversable 미만이며 |gap 각|이 최소 회전각 이상일 때 그 각도, 아니면 None.
# 별도 Wall Detach는 backtracking_shepherd 모듈의 이전 그룹 처리다.
def detect_backtrack_corner(
    scan: LidarScan,
) -> float | None:

    # 전방 LiDAR에서 현재 진행 가능한 free gap의 중심 방향 탐색
    target_gap_angle = find_branch_free_gap(scan)

    # 진행 가능한 free gap 자체가 없으면 corner 방향을 결정할 수 없으므로 종료
    if target_gap_angle is None:
        return None

    # 현재 Anchor 정면(0°)의 장애물까지 거리 측정
    front_range = lidar_range_at_local_angle(scan, 0.0)

    # 정면 진행 공간이 막혀 있으면서 free gap이 충분히 큰 좌/우 각도에 존재하면 corner로 판단
    corner_detected = (
        front_range < ANCHOR_TRAVERSABLE_RANGE
        and abs(target_gap_angle) >= BACKTRACK_CORNER_MIN_TURN_DEG
    )

    # 조건을 만족하지 않으면 아직 직선 corridor라고 판단
    if not corner_detected:
        return None

    # corner가 검출되면 Anchor가 회전해야 할 local free-gap 방향 반환
    return target_gap_angle

# "코너링 중 → 새 통로가 좌우에 제대로 잡힘 → Anchor 방향도 새 통로와 나란해짐 → 코너링 종료 → 다시 직선 Backtracking" 를 판단하는 함수
# Backtracking 코너를 돈 뒤 Anchor가 새로운 직선 corridor 방향으로 완전히 진입했는지 판단한다.
# 좌·우 LiDAR로 측정한 통로 폭이 기존 corridor 폭과 유사하고,
# 목표 free-gap 방향이 Anchor 정면과 충분히 정렬되었을 때 새 corridor에 진입했다고 판단한다.
# [UNVERIFIED] 이전 코너 종료 판정: gap 각이 존재하고 양쪽 LiDAR가 유효하며
# 좌우 거리 합이 기준 폭의 75~125%, |gap 각|이 허용 각 이내이면 True.
# 현재 호출자 미확인; backup Main Loop에 호출이 남아 있다.
def backtrack_corridor_reacquired(
    scan: LidarScan,
    target_gap_angle: float | None,
) -> bool:

    # 아직 코너에서 따라갈 free-gap 방향이 없으면 새 corridor 진입 여부를 판단하지 않음
    if target_gap_angle is None:
        return False

    # 현재 Anchor 기준 좌·우 벽까지의 LiDAR 거리 측정
    left_range, right_range = extract_lateral_wall_ranges(scan)

    # 좌우 벽이 정상적으로 측정되지 않았거나 LiDAR 최대 거리 부근이면 corridor로 인정하지 않음
    if (
        not math.isfinite(left_range)
        or not math.isfinite(right_range)
        or left_range >= scan.max_range - 1.0
        or right_range >= scan.max_range - 1.0
    ):
        return False

    # 좌측 벽 거리 + 우측 벽 거리로 현재 통로 폭 계산
    measured_width = left_range + right_range

    # 측정된 폭이 기존 corridor 폭의 75~125% 범위인지 확인
    corridor_width_valid = (
        0.75 * KNOWN_CORRIDOR_WIDTH
        <= measured_width
        <= 1.25 * KNOWN_CORRIDOR_WIDTH
    )

    # free gap 방향이 거의 정면(0°)으로 들어왔는지 확인하여 코너 회전이 끝났는지 판단
    heading_aligned = abs(target_gap_angle) <= BACKTRACK_CORNER_EXIT_ANGLE_DEG

    # 정상적인 corridor 폭 + Anchor heading 정렬을 모두 만족하면 새 직선 corridor 진입 완료
    return corridor_width_valid and heading_aligned

# 처음 계산한 Junction Center까지 가려면 지금부터 얼마나 더 이동해야 하는가? 를 계산
# 정지 LiDAR scan으로 미리 계산하여 고정한 Junction center까지
# Anchor의 누적 local 이동량(odometry)만 이용하여 Anchor를 이동시킨다.
# 현재 위치를 다시 추정하지 않고, 목표 local 좌표 - 누적 이동량으로 남은 이동 벡터를 계산한다.
# [SHARED] 최초 local 목표와 누적 local 변위를 받아 remaining=목표-누적을 계산.
# 길이가 허용오차 이하면 정지 후 (True, 영벡터), 아니면 각 축의 이득×오차를
# 각각 전후·횡 속도 상한으로 제한해 적분하고 (False, 실제 local 변위)를 반환.
# yaw 회전은 수행하지 않으며 적분기의 벽 검사만 적용한다. Main Loop의 Junction
# 중심 진입 및 기존 복귀 중심 이동에서 호출하며 이동 후 도착은 다음 호출에 판정한다.
def move_anchor_to_locked_center(
    anchor: environment.Robot,
    locked_target_local: pygame.Vector2,
    traveled_local: pygame.Vector2,
    yaw_degrees: float,
    dt: float,
) -> tuple[bool, pygame.Vector2]:

    # 지금까지의 누적 이동량을 빼서 Junction center까지 얼마나 더 이동해야 하는지 계산
    remaining = locked_target_local - traveled_local

    if ENABLE_SIMULATION_VERBOSE_LOG:
        print(
            "[AnchorCenterTransit] "
            f"target=({locked_target_local.x:.2f},{locked_target_local.y:.2f}) "
            f"travel=({traveled_local.x:.2f},{traveled_local.y:.2f}) "
            f"remaining=({remaining.x:.2f},{remaining.y:.2f})"
    )

    # 목표 center와의 남은 거리가 허용 오차 이내이면 Anchor를 정지시키고 이동 완료
    if remaining.length() <= ANCHOR_LOCAL_CENTER_TOLERANCE:
        stop_anchor(anchor)
        return True, pygame.Vector2()

    # 남은 전후방 오차(remaining.x)에 비례해 전진/후진 속도를 계산하고 최대 속도로 제한
    forward_speed = max(
        -ANCHOR_CENTERING_SPEED,
        min(ANCHOR_CENTERING_SPEED, ANCHOR_LOCAL_CENTER_GAIN * remaining.x),
    )

    # 남은 좌우 오차(remaining.y)에 비례해 lateral 속도를 계산하고 최대 속도로 제한
    lateral_speed = max(
        -ANCHOR_CENTER_MAX_LATERAL_SPEED,
        min(ANCHOR_CENTER_MAX_LATERAL_SPEED, ANCHOR_LOCAL_CENTER_GAIN * remaining.y),
    )

    # 계산된 local 속도로 Anchor를 실제 이동시키고 이번 step의 실제 local 이동량을 반환
    local_delta = integrate_anchor_local_command(
        anchor,
        pygame.Vector2(forward_speed, lateral_speed),
        yaw_degrees,
        dt,
    )

    # 아직 center에 도착하지 않았으므로 False와 이번 step의 local 이동량 반환
    return False, local_delta


def observe_junction_center(lidar, entrance_corners):
    """Estimate the center from the same four measured mouth corners on every approach."""
    front = extract_front_mouth_corners(lidar)
    if front is None:
        return None, None
    return estimate_local_junction_center(*entrance_corners, *front), front


@dataclass
class ObservedJunctionApproach:
    """Stationary LiDAR confirmation followed by the existing local center controller."""

    entrance_corners: tuple[pygame.Vector2, pygame.Vector2]
    phase: str = 'CONFIRM'
    samples: list[pygame.Vector2] = field(default_factory=list)
    estimate_scans: int = 0
    target: pygame.Vector2 | None = None
    traveled: pygame.Vector2 = field(default_factory=pygame.Vector2)
    stable_scans: int = 0

    @classmethod
    def from_entrance(cls, lidar):
        freeze_stationary_threshold(lidar)
        return cls((pygame.Vector2(0, -lidar.lateral_baseline_left),
                    pygame.Vector2(0, lidar.lateral_baseline_right)))

    def advance(self, anchor, lidar, yaw, dt, *, sample):
        if self.phase == 'TRANSIT':
            centered, delta = move_anchor_to_locked_center(anchor, self.target, self.traveled, yaw, dt)
            self.traveled += delta
            if not centered:
                self.stable_scans = 0
            elif sample:
                self.stable_scans += 1
                if self.stable_scans >= ANCHOR_CENTER_STABLE_SCANS:
                    self.phase = 'CENTERED'
            return self.phase

        stop_anchor(anchor)
        if not sample:
            return self.phase
        if self.phase == 'CONFIRM':
            if update_stationary_junction_confirmation(lidar):
                self.phase = 'ESTIMATE'
            elif lidar.stationary_samples >= 3 * STATIONARY_MIN_PERSISTENT_OBSERVATIONS:
                self.phase = 'REJECTED'
        elif self.phase == 'ESTIMATE':
            self.estimate_scans += 1
            candidate, _ = observe_junction_center(lidar, self.entrance_corners)
            if (candidate is None or (self.samples and
                    candidate.distance_to(self.samples[-1]) > ANCHOR_TARGET_SAMPLE_TOLERANCE)):
                self.samples.clear()
            if candidate is not None:
                self.samples.append(candidate)
            if len(self.samples) >= ANCHOR_ENTRANCE_STATIONARY_SCANS:
                self.target = sum(self.samples, pygame.Vector2()) / len(self.samples)
                self.phase = 'TRANSIT'
            elif self.estimate_scans >= 3 * STATIONARY_MIN_PERSISTENT_OBSERVATIONS:
                self.phase = 'UNSUPPORTED'
        return self.phase
