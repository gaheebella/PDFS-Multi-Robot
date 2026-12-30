# [CURRENT] Anchor LiDAR, Junction/Opening 및 로봇 상대 관측을 생성하는 경계다.
# Main Loop: AnchorLidar.scan → 이동 중 입구 검출 → 정지·threshold 고정 →
# 정지 scan의 Opening 지속성 확인 → corner/중심 추정 → Branch 등록. Branch
# 탐색과 분산 복귀에서는 같은 scan으로 free gap을 선택한다. 개별 로봇 관측은
# 통신 round에서 Hop·상대 자세·FSM·Following 및 조건부 Local SPH에 전달된다.
#
# world 절대 위치와 heading은 scan의 정적 벽 선분 교차 및 관측 모사에 쓰인다.
# 제어용 결과는 Anchor/Robot local 상대 벡터와 거리·각도로 제공된다. local x는
# 전방(+), y는 우측(+), 각도는 도, 거리는 시뮬레이터 거리 단위, 시간은 초다.
# build_local_observation은 입력된 전체 로봇을 거리/벽 필터 없이 포함한다.
# 개별 및 Anchor 로봇 관측은 거리 제한만 사용하고 벽 LOS를 검사하지 않는다.
# Sensing range와 통신 range는 별개이며 실제 통신은 별도 모듈이 판정한다.
# LiDAR는 현재 맵의 벽 선분에 대한 이상적 기하 교차를 모사한다.
# 실제 센서의 잡음·반사·로봇 가림을 여기서 모델링한다고 가정할 수 없다.
#
# [SHARED] 관측과 커널 보조는 여러 단계가 공유한다. [UNVERIFIED]는 이전
# 방식 또는 호출 관계/현재 도달성이 확인되지 않은 경로다. Coverage 미실행은
# Legacy나 삭제 가능성의 증거가 아니다. Free Gap은 좌우 차이 기반 centering을
# 직접 계산하지 않으며, 측정된 ray들은 gap의 모양에 간접 영향을 줄 수 있다.

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import pygame

import pygame_simulator.modules.single_junction_sph_dfs_environment as environment

from pygame_simulator.modules.config import (
    ENABLE_SPATIAL_HASH_GRID,
    ENABLE_SIMULATION_VERBOSE_LOG,
    ADAPTIVE_W_MARGIN_RATIO,
    ANCHOR_EXPLORE_HALF_FOV_DEG,
    ANCHOR_MIN_FREE_GAP_WIDTH_DEG,
    ANCHOR_TRAVERSABLE_RANGE,
    DEAD_END_CORNER_TOLERANCE,
    DEAD_END_CORRIDOR_WIDTH_RATIO,
    DEAD_END_FRONT_TILT_TOLERANCE_DEG,
    DEAD_END_LINE_TOLERANCE,
    DEAD_END_MAX_ANGULAR_GAP_STEPS,
    DEAD_END_MIN_WALL_SUPPORT,
    DEAD_END_OPENING_MARGIN,
    DEAD_END_SIDE_HEADING_TOLERANCE_DEG,
    DEAD_END_SIDE_PARALLEL_TOLERANCE_DEG,
    DEAD_END_WALL_SAMPLE_SPACING_FACTOR,
    LATERAL_BASELINE_SAMPLES,
    LATERAL_RANGE_JUMP_THRESHOLD,
    LIDAR_MAX_RANGE,
    LIDAR_RAYS,
    LOCAL_OBSTACLE_SENSING_RANGE,
    ROBOT_SENSING_RANGE,
    STATIONARY_ASSOCIATION_TOLERANCE_DEG,
    STATIONARY_MIN_PERSISTENT_OBSERVATIONS,
    STATIONARY_PERSISTENCE_RATIO,
    WALL_CONTACT_RADIUS,
    W_TAU_ALPHA,
    W_TAU_NOISE_FRACTION,
)
from .spatial_hash_grid import SpatialHashGrid

from pygame_simulator.modules.map_geometry import (
    KNOWN_CORRIDOR_WIDTH,
    KNOWN_JUNCTION_DEPTH,
    current_wall_segments,
)

from pygame_simulator.modules.geometry import (
    circular_error,
    diagonal_segment_intersection,
    normalize_angle,
    world_offset_to_anchor_local,
)





# left_range, right_range
#         ↓
# compute_adaptive_worst_wall_range()
#         ↓
# adaptive_worst_wall_range
#         ↓
# select_adaptive_w_tau_threshold(adaptive_w)
#         ↓
# 최종 adaptive threshold T



# 좌·우 벽까지의 LiDAR 거리로 현재 통로 폭을 반영한 worst wall range를 계산
# 이 값은 고정 임계값 대신 환경에 맞게 LiDAR의 adaptive threshold를 설정하는 기준으로 사용됨
# 입력 거리값이 유효하지 않으면 None을 반환
# [CURRENT] scan 및 stationary threshold 고정에서 호출. 양의 유한 좌우 거리
# L,R로 W=√((L+R)²+max(L,R)²)를 반환하며 누락/비유효 값은 None이다.
def compute_adaptive_worst_wall_range(
    left_range: float | None,
    right_range: float | None,
) -> float | None:
    if (
        left_range is None
        or right_range is None
        or not math.isfinite(left_range)
        or not math.isfinite(right_range)
        or left_range <= 0.0
        or right_range <= 0.0
    ):
        return None
    # 앵커로부터 좌우 벽 거리의 합과 더 먼 쪽 벽 거리를 이용해 피타고라스 방식으로 worst wall range 계산
    return math.hypot(left_range + right_range, max(left_range, right_range))





# 현재 통로에서 계산된 adaptive_w를 이용해
# Opening 판별에 사용할 최종 LiDAR 거리 임계값 T를 계산한다.
#
# 1. adaptive_w가 없으면 현재 벽 구조에 기반한 임계값을 만들 수 없으므로 None 반환
# 2. lower는 adaptive_w에 margin을 추가한 값으로,
#    정상적인 벽의 LiDAR 측정값이 Opening으로 잘못 분류되는 것을 방지하기 위한 하한값
# 3. upper는 LiDAR 최대 측정거리에서 최대거리 부근의 noise 영역을 제외한 상한값
# 4. lower >= upper이면 유효한 threshold 선택 구간이 존재하지 않으므로 None 반환
# 5. 최종 threshold T는 lower와 upper 사이에서 W_TAU_ALPHA(α)의 비율로 선택
#
#    T = lower + α(upper - lower)
#
#    α가 0에 가까울수록 threshold는 lower에 가까워지고,
#    α가 1에 가까울수록 threshold는 upper에 가까워진다.
#    따라서 고정된 threshold가 아니라 현재 통로의 벽 거리 구조를 반영한
#    adaptive threshold를 생성하여 이후 LiDAR ray의 Opening 여부 판별에 사용한다.
# [CURRENT] scan과 freeze에서 호출. lower=W(1+margin), upper=LIDAR_MAX_RANGE
# ×(1-noise_fraction); lower<upper이면 T=lower+α(upper-lower), 아니면 None.
def select_adaptive_w_tau_threshold(adaptive_w: float | None) -> float | None:

    # adaptive_w를 계산하지 못한 경우 threshold 계산 불가
    if adaptive_w is None:
        return None

    # 정상적인 벽 거리보다 일정 비율의 margin을 추가하여
    # threshold가 선택될 수 있는 최소값(lower)을 설정
    lower = adaptive_w * (1.0 + ADAPTIVE_W_MARGIN_RATIO)

    # LiDAR 최대 측정거리 부근의 noise 영역을 제외하여
    # threshold가 선택될 수 있는 최대값(upper)을 설정
    upper = LIDAR_MAX_RANGE * (1.0 - W_TAU_NOISE_FRACTION)

    # lower가 upper 이상이면 유효한 threshold 범위가 존재하지 않음
    if lower >= upper:
        return None

    # lower와 upper 사이에서 α 비율만큼 이동한 위치를
    # 최종 adaptive LiDAR threshold T로 선택
    #
    # T = lower + α(upper - lower)
    return lower + W_TAU_ALPHA * (upper - lower)





# 한 번의 LiDAR scan 결과를 저장하는 데이터 구조이다.
# 각 ray의 Anchor 기준 상대 각도(angles_deg)와 측정 거리(ranges),
# 그리고 LiDAR의 최대 측정 거리(max_range)를 하나의 객체로 묶어 관리한다.
# map의 절대 좌표를 저장하지 않고 Anchor-local 관측값만 저장한다.
#
# frozen=True이므로 생성된 scan 데이터는 이후 수정할 수 없으며,
# 하나의 시점에서 얻은 LiDAR 관측값을 고정된 상태로 유지한다.
# [SHARED] 한 scan의 local 각도·거리 배열과 최대거리. frozen은 필드 재할당을 막는다.
@dataclass(frozen=True)
class LidarScan:
    """Anchor-local angle/range observation, independent of map coordinates."""

    # 각 LiDAR ray의 Anchor 기준 상대 각도 [degree]
    angles_deg: tuple[float, ...]

    # 각 각도에서 측정된 벽/장애물까지의 거리
    # angles_deg와 같은 index끼리 하나의 LiDAR ray를 구성
    ranges: tuple[float, ...]

    # LiDAR가 측정할 수 있는 최대 거리
    max_range: float





# 한 시점에서 로봇 군집이 관측한 로컬 상태를 하나로 묶어 저장하는 데이터 구조이다.
# 각 로봇의 ID, 상대 위치, 속도와 함께 현재 LiDAR 담당 Anchor의 ID 및 LiDAR scan을 저장한다.
# 절대 map 좌표가 아니라 로봇 간 상대 위치와 Anchor-local LiDAR 정보만을 사용하므로,
# 이후 Junction/Branch 인식과 군집 상태 판단에 필요한 runtime observation으로 사용된다.
#
# frozen=True이므로 한 번 생성된 관측 데이터는 이후 수정되지 않는다.
# [CURRENT] Anchor 기준 전체 입력 로봇의 ID, 위치 및 관측 속도와 LiDAR scan을
# 같은 인덱스로 묶는다. 거리/LOS 제한된 개별 관측과는 다르다.
@dataclass(frozen=True)
class LocalObservation:
    """The runtime boundary: relative swarm state plus one Anchor LiDAR scan."""

    # 해당 관측 데이터가 생성된 시점
    timestamp: float

    # 현재 관측에 포함된 로봇들의 ID
    robot_ids: tuple[int, ...]

    # 각 로봇의 상대 위치
    # robot_ids와 같은 index끼리 대응됨
    relative_positions: tuple[pygame.Vector2, ...]

    # 각 로봇의 현재 속도 벡터
    # robot_ids와 같은 index끼리 대응됨
    velocities: tuple[pygame.Vector2, ...]

    # 현재 LiDAR scan을 수행한 Anchor 로봇의 ID
    lidar_robot_id: int

    # 해당 Anchor가 측정한 한 시점의 LiDAR scan 데이터
    lidar_scan: LidarScan


# =========================================================
# Individual Robot Local Observation
# =========================================================

# [CURRENT] 개별 Robot이 관측한 비Anchor 이웃의 ID, Robot-local 상대 위치,
# 중심 간 거리, heading 차이(도)를 저장한다. 위치·heading은 관측 로봇 기준이다.
@dataclass
class NeighborObservation:
    """개별 로봇이 관측한 하나의 이웃 로봇 정보."""

    robot_id: int

    relative_position: pygame.Vector2

    distance: float

    relative_heading: float = 0.0

    # Kept in the observer's local frame.  The default preserves compatibility
    # with existing call sites that construct NeighborObservation directly.
    relative_velocity: pygame.Vector2 = field(default_factory=pygame.Vector2)


# [CURRENT] 자신의 ID, Anchor 가시성·상대 위치·상대 heading 및 비Anchor
# 이웃 tuple을 담는다. Hop/상대 자세/FSM/Following의 Robot 갱신에 전달된다.
@dataclass
class IndividualObservation:
    """개별 로봇의 국소 관측 정보."""

    robot_id: int

    anchor_visible: bool

    anchor_relative_position: pygame.Vector2 | None

    neighbors: tuple[NeighborObservation, ...]

    anchor_relative_heading: float | None = None


@dataclass(frozen=True)
class LocalStaticObstacleObservation:
    """One static surface contact represented entirely in robot-local space."""

    relative_position: pygame.Vector2
    distance: float
    bearing_degrees: float
    segment_start_local: pygame.Vector2
    segment_end_local: pygame.Vector2


@dataclass(frozen=True)
class LocalObstacleObservation:
    """Short-range, 360° local obstacle sensor result for one robot.

    ``static_obstacles`` is produced by the simulator sensor adapter from
    static map segments.  ``robot_neighbors`` reuses the existing relative
    robot observation, including relative velocity.  No world point or map
    identifier crosses this interface.
    """

    robot_id: int
    sensing_range: float
    static_obstacles: tuple[LocalStaticObstacleObservation, ...]
    robot_neighbors: tuple[NeighborObservation, ...]


# =========================================================
# Anchor Local Robot Sensing
# =========================================================

# [CURRENT] Main Loop 통신 갱신에서 호출. Anchor 및 로봇 목록의 world 위치
# 차이를 구해 중심 거리 <= sensing_range인 이웃만 Anchor-local로 투영한다.
# ID·상대 위치·거리·역할을 반환하며 상대 heading과 LOS는 계산하지 않는다.
def build_anchor_robot_observation(
    anchor,
    robots,
    sensing_range,
) -> AnchorRobotObservation:

    neighbors = []

    for robot in robots:

        # Anchor 자신 제외
        if robot.robot_id == anchor.robot_id:
            continue

        # Anchor 기준 상대 위치 계산
        offset = robot.position - anchor.position

        distance = offset.length()

        # Anchor 관측 범위 밖의 로봇 제외
        if distance > sensing_range:
            continue

        # Anchor Local Coordinate 변환
        relative_position = (
            world_offset_to_anchor_local(
                offset,
                anchor.heading_deg,
            )
        )

        neighbors.append(
            AnchorNeighborObservation(
                robot_id=robot.robot_id,
                relative_position=relative_position,
                distance=distance,
                role=robot.role,
            )
        )

    return AnchorRobotObservation(
        anchor_id=anchor.robot_id,
        neighbors=tuple(neighbors),
    )

# =========================================================
# Anchor Robot Observation
# =========================================================

# [CURRENT] Anchor가 감지 범위에서 본 이웃 ID·Anchor-local 위치·거리·역할.
@dataclass
class AnchorNeighborObservation:

    robot_id: int

    relative_position: pygame.Vector2

    distance: float

    role: str


# [CURRENT] Anchor ID와 AnchorNeighborObservation tuple. 재배치 완료 판정 등에 사용.
@dataclass
class AnchorRobotObservation:

    anchor_id: int

    neighbors: tuple[AnchorNeighborObservation, ...]


# LiDAR의 각 ray 거리값에 원형 이동평균(Circular Moving Average)을 적용하여
# 순간적인 거리 측정 noise와 작은 변동을 완화하고 부드러운 range profile을 생성한다.
# 360° LiDAR는 첫 번째 ray와 마지막 ray가 서로 인접하므로,
# % 연산을 사용하여 배열의 양 끝도 연결된 것처럼 처리한다.
# 이렇게 smoothing된 거리값은 이후 wall boundary의 급격한 변화와
# Opening Candidate를 보다 안정적으로 검출하는 데 사용된다.
# [SHARED] scan 분류·좌우 벽·free gap 등이 사용. 양의 홀수 window만 허용하며
# s_i=Σ(r_(i+k mod N))/window_size를 반환한다. 빈 입력은 빈 tuple이다.
def smooth_ranges(
    ranges: tuple[float, ...] | list[float],
    window_size: int = 5,
) -> tuple[float, ...]:

    # 이동평균 window는 중심값을 기준으로 좌우에 같은 개수의 값을 사용해야 하므로
    # 0보다 큰 홀수만 허용한다.
    if window_size <= 0 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer")

    # 중심 ray를 기준으로 좌우 몇 개의 ray를 평균에 포함할지 계산
    # 예: window_size=5이면 half=2 → [i-2, i-1, i, i+1, i+2] 사용
    half = window_size // 2

    # 전체 LiDAR ray 개수
    count = len(ranges)

    # 각 ray를 중심으로 주변 window_size개의 거리값을 평균낸다.
    # (index + offset) % count를 사용하여 마지막 ray 다음을 첫 번째 ray로 연결하므로
    # 360° LiDAR의 원형 구조를 유지한 채 moving average를 계산한다.
    return tuple(
        sum(
            ranges[(index + offset) % count]
            for offset in range(-half, half + 1)
        )
        / window_size
        for index in range(count)
    )






# 360° LiDAR의 인접한 두 ray 사이의 거리 변화량(range gradient)을 계산한다.
# 현재 ray의 거리값을 다음 ray의 거리값에서 빼서,
# 벽의 끝이나 Opening 시작/끝에서 나타나는 급격한 거리 변화를 찾는 데 사용한다.
#
# gradient > 0 : 다음 ray에서 측정 거리가 갑자기 증가
#                → 가까운 벽이 끝나고 먼 공간/Opening이 시작될 가능성
# gradient < 0 : 다음 ray에서 측정 거리가 갑자기 감소
#                → 먼 공간/Opening이 끝나고 가까운 벽이 시작될 가능성
#
# 마지막 ray와 첫 번째 ray도 서로 인접한 360° scan이므로
# % count를 사용하여 원형(circular)으로 gradient를 계산한다.
# [UNVERIFIED] raw scan의 순환 차분 r_(i+1)-r_i를 반환하는 별도 보조 함수.
# 저장소 Python 호출자는 확인되지 않았다. 현재 Opening 분류는 이 함수를
# 호출하지 않고 평활화된 range에서 직접 순환 차분을 계산한다.
def circular_range_gradient(scan: LidarScan) -> tuple[float, ...]:

    # 전체 LiDAR ray 개수
    count = len(scan.angles_deg)

    # 각 ray와 바로 다음 ray의 거리 차이를 계산
    # Δr[i] = range[i+1] - range[i]
    # 마지막 index에서는 다음 index를 0으로 연결하여 360° 경계를 처리
    return tuple(
        scan.ranges[(index + 1) % count] - scan.ranges[index]
        for index in range(count)
    )







# LiDAR scan에서 로봇 진행 방향 기준 좌측(-90°)과 우측(+90°) 벽까지의 대표 거리를 추출한다.
# 먼저 전체 range에 moving-average smoothing을 적용하여 LiDAR noise를 줄인다.
# 정확히 한 개의 ray만 사용하는 대신 목표 각도 ±2° 범위의 여러 ray를 선택하고,
# 그 거리값들의 중앙값(median)을 사용하여 좌·우 벽 거리를 안정적으로 계산한다.
# 이렇게 얻은 left_range와 right_range는 이후 현재 통로의 폭/벽 구조를 반영한
# adaptive worst wall range와 adaptive threshold를 계산하는 입력값으로 사용된다.
# [SHARED] 평활화 후 각 ±90°의 원형 각도차 <=2° ray 거리의 정렬 중간값을
# (왼쪽, 오른쪽)으로 반환한다. scan·corridor centering·폭 추정·진단이 사용.
def extract_lateral_wall_ranges(
    scan: LidarScan,
    window_size: int = 5,
) -> tuple[float, float]:

    # Raw LiDAR range에 원형 이동평균을 적용하여 거리 측정 noise를 완화
    smoothed = smooth_ranges(scan.ranges, window_size)

    def lateral_median(target_angle: float) -> float:

        # 목표 방향(target_angle)을 중심으로 ±2° 이내에 있는 LiDAR ray들의 smoothing된 거리값만 선택한다.
        # 각도 차이는 360° wrap-around를 고려하여 -180°~180° 범위로 계산한다.
        nearby = [
            measured_range
            for angle, measured_range in zip(scan.angles_deg, smoothed)
            if abs(((angle - target_angle + 180.0) % 360.0) - 180.0) <= 2.0
        ]

        # 선택된 여러 거리값을 정렬한 뒤 중앙값을 대표 거리로 사용하여
        # 개별 ray의 순간적인 이상값에 덜 민감하도록 한다.
        return sorted(nearby)[len(nearby) // 2]

    # 로봇 진행 방향 기준 +90° 방향의 오른쪽 벽 거리 추출
    right_range = lateral_median(90.0)

    # 로봇 진행 방향 기준 -90° 방향의 왼쪽 벽 거리 추출
    left_range = lateral_median(-90.0)

    # 좌측 및 우측 벽까지의 대표 거리 반환
    return left_range, right_range




# Mobile Anchor가 사용하는 360° LiDAR의 전체 처리 과정을 담당하는 클래스
# 360° ray 생성 → 벽까지 거리 측정 → 좌우 벽 거리 추출 → adaptive threshold 계산
# → threshold보다 먼 ray를 Opening 후보로 분류 → gradient로 Opening 경계 보정
# → 각 Opening의 방향과 입구 geometry를 계산한다.
# [CURRENT] 각도/range, 마지막 유효 W·threshold, lock, opening descriptor,
# 입구 baseline/history 및 stationary track을 유지하는 Anchor 센서 인스턴스다.
# LIDAR_RAYS=360의 균등 -180°부터 각 ray에 대해 최대 LIDAR_MAX_RANGE까지
# 정적 벽과 교차를 계산한다. 측정은 world 기하를 사용하지만 출력은 local scan.
class AnchorLidar:
    """Local 360-degree LiDAR adapted from the attached LiDAR simulator."""

    # [CURRENT] 각도 배열과 빈 분류·baseline·track 상태를 초기화한다.
    def __init__(self) -> None:

        # 360°를 LIDAR_RAYS 개수만큼 균등하게 나누어
        # Anchor 기준 -180° ~ +180°의 LiDAR ray 각도를 생성한다.
        self.angles = tuple(
            -180.0 + 360.0 * index / LIDAR_RAYS
            for index in range(LIDAR_RAYS)
        )

        # 각 ray의 초기 측정 거리를 LiDAR 최대 측정거리로 설정
        self.ranges = [LIDAR_MAX_RANGE] * LIDAR_RAYS

        # 각 ray가 Opening 영역으로 판정되었는지를 저장
        # True = Opening을 지지하는 ray, False = 벽 영역
        self.open_support = [False] * LIDAR_RAYS

        # 연속된 Opening ray들을 하나의 Opening으로 묶어 저장
        self.opening_groups: list[dict] = []

        # 마지막으로 정상적으로 측정된 좌측/우측 벽 거리 저장
        # 현재 scan에서 벽 거리 계산이 불가능할 때 이전 유효값을 사용할 수 있다.
        self.last_valid_left_wall_range: float | None = None
        self.last_valid_right_wall_range: float | None = None

        # 마지막으로 정상적으로 계산된 adaptive worst wall range
        self.last_valid_adaptive_w: float | None = None

        # 현재 Opening 판별에 실제 사용 중인 adaptive_w
        self.active_adaptive_w: float | None = None

        # adaptive_w를 이용하여 계산된 현재 Opening 판별 threshold T
        self.selected_w_tau_threshold: float | None = None

        # 현재 threshold를 계산할 수 있는 유효한 범위가 존재하는지 저장
        self.threshold_interval_valid = False

        # Junction 접근 과정에서 threshold를 고정해서 사용할지 여부
        self.threshold_locked = False

        # threshold가 lock되었을 때 유지할 threshold와 adaptive_w
        self.locked_w_tau_threshold: float | None = None
        self.locked_adaptive_w: float | None = None

        # 현재 LiDAR 관측에서 Junction으로 볼 수 있는 Opening 증거가 있는지 저장
        self.junction_evidence = False

        # 좌우 벽 거리의 시간에 따른 관측 기록
        self.lateral_range_history: list[tuple[float, float]] = []

        # 정상 통로에서 기준으로 사용할 좌우 벽 거리
        self.lateral_baseline_left: float | None = None
        self.lateral_baseline_right: float | None = None

        # Anchor가 정지한 상태에서 누적한 LiDAR 관측 횟수
        self.stationary_samples = 0

        # 정지 관측 동안 지속적으로 확인되는 Opening track 저장
        self.stationary_tracks: list[dict] = []

        # 최초 LiDAR scan 상태 생성
        self.last_scan = LidarScan(
            self.angles,
            tuple(self.ranges),
            LIDAR_MAX_RANGE,
        )

    # [CURRENT] scan이 호출. 원점 o, 단위방향 d, 선분 a→b에 대해 외적으로
    # o+t d=a+u(b-a)를 풀어 t>=0, u∈[0,1]이면 거리 t; 평행/범위 밖은 None.
    @staticmethod
    def _ray_hit(
        origin: pygame.Vector2,
        direction: pygame.Vector2,
        segment: tuple[pygame.Vector2, pygame.Vector2],
    ) -> float | None:

        # 하나의 LiDAR ray와 하나의 벽 선분이 교차하는지 계산하고,
        # 교차한다면 ray 시작점에서 교차점까지의 거리를 반환한다.
        # 교차하지 않거나 서로 평행하면 None을 반환한다.

        # 벽 선분의 시작점과 끝점
        start, end = segment

        # 벽 선분의 방향 벡터
        edge = end - start

        # ray 방향과 벽 방향의 2D cross product
        # 0에 가까우면 두 선이 평행하므로 교차점을 계산할 수 없다.
        denominator = direction.x * edge.y - direction.y * edge.x

        if abs(denominator) < 1.0e-10:
            return None

        # LiDAR ray 시작점에서 벽 시작점까지의 벡터
        offset = start - origin

        # ray를 따라 얼마나 이동하면 교차점에 도달하는지 계산
        ray_t = (
            offset.x * edge.y - offset.y * edge.x
        ) / denominator

        # 교차점이 벽 선분 내부의 어느 위치에 있는지 계산
        # 0 <= segment_t <= 1이어야 실제 벽 선분 위에 존재한다.
        segment_t = (
            offset.x * direction.y - offset.y * direction.x
        ) / denominator

        # ray의 앞쪽에 있고 동시에 실제 벽 선분 내부에 교차점이 존재하면
        # LiDAR ray에서 교차점까지의 거리 ray_t 반환
        if (
            ray_t >= 0.0
            and -1.0e-9 <= segment_t <= 1.0 + 1.0e-9
        ):
            return ray_t

        return None

    # [CURRENT] Main Loop가 world 위치와 yaw로 호출. yaw+local 각도의 단위 ray를
    # 각 정적 벽 선분과 교차시켜 가장 가까운 거리 또는 최대거리를 저장한다.
    # 좌우 대표 거리→W/T(고정 시 저장값)→Opening 분류→3개 이상 증거를 갱신하고
    # LidarScan을 반환한다. 로봇 자체를 ray 장애물로 검사하지 않는다.
    def scan(
        self,
        position: pygame.Vector2,
        yaw_degrees: float,
    ) -> LidarScan:
        """Measure wall ranges using only the Anchor's local pose and rays."""

        # =====================================================
        # 1. 360° LiDAR ray casting
        # =====================================================

        ranges: list[float] = []
        wall_segments = current_wall_segments(base_end_wall_removed=environment.base_end_wall_removed,
                                              multi_junction=environment.multi_junction_map_enabled)

        for angle in self.angles:

            # Anchor의 현재 yaw와 각 LiDAR ray의 상대각도를 합쳐
            # 해당 ray가 향하는 방향 벡터를 계산
            radians = math.radians(yaw_degrees + angle)

            direction = pygame.Vector2(
                math.cos(radians),
                math.sin(radians),
            )

            # 현재 ray와 모든 벽 선분의 교차 여부를 검사
            hits = (
                self._ray_hit(
                    position,
                    direction,
                    wall,
                )
                for wall in wall_segments
            )

            # 여러 벽과 교차했다면 Anchor에서 가장 가까운 벽을
            # 실제 LiDAR 측정거리로 사용
            nearest = min(
                (
                    hit
                    for hit in hits
                    if hit is not None
                ),
                default=LIDAR_MAX_RANGE,
            )

            # 최대 측정거리보다 먼 값은 LIDAR_MAX_RANGE로 제한
            ranges.append(
                min(LIDAR_MAX_RANGE, nearest)
            )

        # 현재 360° LiDAR 거리 측정 결과 저장
        self.ranges = ranges

        self.last_scan = LidarScan(
            self.angles,
            tuple(ranges),
            LIDAR_MAX_RANGE,
        )

        # =====================================================
        # 2. 좌·우 벽 거리 추출
        # =====================================================

        # Anchor 진행방향 기준 -90°/+90° 주변 ray를 이용해
        # 현재 통로의 좌측/우측 벽까지의 대표 거리를 계산
        left_range, right_range = (
            extract_lateral_wall_ranges(
                self.last_scan,
                window_size=5,
            )
        )

        # =====================================================
        # 3. Adaptive worst wall range 계산
        # =====================================================

        current_w = None

        # 좌우 모두 실제 벽을 관측하고 있을 때만
        # 현재 통로 구조에 대한 adaptive_w를 계산한다.
        if (
            left_range < LIDAR_MAX_RANGE - 1.0
            and right_range < LIDAR_MAX_RANGE - 1.0
        ):
            current_w = (
                compute_adaptive_worst_wall_range(
                    left_range,
                    right_range,
                )
            )

        # threshold가 아직 lock되지 않았다면
        # 현재 정상적으로 계산된 좌우 벽 거리와 adaptive_w를 저장
        if (
            not self.threshold_locked
            and current_w is not None
        ):
            self.last_valid_left_wall_range = left_range
            self.last_valid_right_wall_range = right_range
            self.last_valid_adaptive_w = current_w

        # =====================================================
        # 4. Adaptive threshold 결정
        # =====================================================

        if self.threshold_locked:

            # threshold가 이미 lock된 경우 Junction 접근 중 측정값 변화에 따라
            # threshold가 계속 바뀌지 않도록 기존 값을 그대로 사용
            self.active_adaptive_w = (
                self.locked_adaptive_w
            )
            self.selected_w_tau_threshold = (
                self.locked_w_tau_threshold
            )

        else:

            # 현재 adaptive_w가 정상적으로 계산되면 현재 값을 사용하고,
            # 계산되지 않으면 마지막으로 유효했던 값을 유지한다.
            self.active_adaptive_w = (
                current_w
                if current_w is not None
                else self.last_valid_adaptive_w
            )

            # adaptive_w를 이용하여 Opening 판별용
            # 최종 adaptive threshold T를 계산
            self.selected_w_tau_threshold = (
                select_adaptive_w_tau_threshold(
                    self.active_adaptive_w
                )
            )

        # threshold가 정상적으로 계산되었는지 확인
        self.threshold_interval_valid = (
            self.selected_w_tau_threshold
            is not None
        )

        # =====================================================
        # 5. Opening 검출
        # =====================================================

        # threshold와 LiDAR range profile을 이용하여
        # 연속적인 Opening sector를 검출
        self._classify_openings()

        # 유효한 threshold가 존재하고 Opening이 3개 이상 관측되면
        # 현재 scan에 Junction 구조의 증거가 있다고 판단
        self.junction_evidence = (
            self.threshold_interval_valid
            and len(self.opening_groups) >= 3
        )

        # 이번 시점의 LiDAR scan 반환
        return self.last_scan

    # [CURRENT] scan 내부: 평활 거리 >=T를 OPEN으로 분류하고 원형 연속 구간을
    # 묶는다. T가 없으면 빈 결과, 5 ray 미만은 제외한다. 경계 ±6 index에서
    # 최대 양/최소 음 gradient를 택해 보정하고 폭 <5° 또는 >=359°를 제외한다.
    # 두 끝점을 극좌표→local 직교좌표로 바꾼 후 길이 0인 mouth는 제외하고
    # 중심각·끝점·중점·접선·opening 쪽 법선 axis를 descriptor로 저장한다.
    def _classify_openings(self) -> None:
        """Infer opening sectors solely from the Anchor's local scan."""

        # =====================================================
        # 1. LiDAR range smoothing
        # =====================================================

        # Raw LiDAR range에 원형 이동평균을 적용하여
        # 작은 noise와 순간적인 거리 변동을 완화
        smoothed = smooth_ranges(
            self.last_scan.ranges,
            window_size=5,
        )

        # 현재 adaptive threshold T
        threshold = self.selected_w_tau_threshold

        # threshold를 계산할 수 없으면 Opening 판별을 수행하지 않는다.
        if threshold is None:
            self.open_support = [False] * LIDAR_RAYS
            self.opening_groups = []
            return

        # =====================================================
        # 2. Threshold 기반 Opening ray 분류
        # =====================================================

        # smoothing된 측정거리가 threshold 이상이면
        # 해당 ray를 "Opening을 지지하는 ray"로 분류
        #
        # True  → Opening 후보
        # False → 일반 벽 영역
        self.open_support = [
            value >= threshold
            for value in smoothed
        ]

        # =====================================================
        # 3. 인접 ray 사이의 range gradient 계산
        # =====================================================

        # Δr[i] = r[i+1] - r[i]
        #
        # 큰 양수 gradient → 가까운 벽에서 먼 공간으로 변화
        # 큰 음수 gradient → 먼 공간에서 가까운 벽으로 변화
        # 이를 이용해 Opening의 시작/끝 경계를 더 정확하게 찾는다.
        gradients = [
            smoothed[(index + 1) % LIDAR_RAYS]
            - smoothed[index]
            for index in range(LIDAR_RAYS)
        ]

        self.opening_groups = []

        # =====================================================
        # 4. 연속된 Opening ray를 하나의 Opening으로 grouping
        # =====================================================

        for start in range(LIDAR_RAYS):

            # 현재 ray가 Opening이고 바로 이전 ray는 Opening이 아닐 때만
            # 새로운 Opening sector의 시작점으로 판단
            if (
                not self.open_support[start]
                or self.open_support[
                    (start - 1) % LIDAR_RAYS
                ]
            ):
                continue

            indices = [start]

            cursor = (
                start + 1
            ) % LIDAR_RAYS

            # 연속적으로 threshold 이상인 ray들을 하나의 그룹으로 묶는다.
            while (
                self.open_support[cursor]
                and cursor != start
            ):
                indices.append(cursor)
                cursor = (
                    cursor + 1
                ) % LIDAR_RAYS

            # 너무 적은 ray로 구성된 영역은
            # 작은 noise일 가능성이 있으므로 Opening 후보에서 제외
            if len(indices) < 5:
                continue

            # =================================================
            # 5. Range gradient를 이용한 Opening 경계 보정
            # =================================================

            # threshold 기반으로 얻은 대략적인 Opening 시작/끝 index
            coarse_start = (
                indices[0] - 1
            ) % LIDAR_RAYS

            coarse_end = (
                indices[-1]
            ) % LIDAR_RAYS

            # 대략적인 시작 경계 주변 ±6 ray를 후보로 설정
            start_candidates = [
                (coarse_start + delta)
                % LIDAR_RAYS
                for delta in range(-6, 7)
            ]

            # 대략적인 끝 경계 주변 ±6 ray를 후보로 설정
            end_candidates = [
                (coarse_end + delta)
                % LIDAR_RAYS
                for delta in range(-6, 7)
            ]

            # 거리값이 가장 크게 증가하는 위치를
            # Opening의 실제 시작 wall boundary로 선택
            start_index = max(
                start_candidates,
                key=lambda index: gradients[index],
            )

            # 거리값이 가장 크게 감소하는 위치를
            # Opening의 실제 끝 wall boundary로 선택
            end_index = (
                min(
                    end_candidates,
                    key=lambda index: gradients[index],
                )
                + 1
            ) % LIDAR_RAYS

            # =================================================
            # 6. Opening의 각도와 폭 계산
            # =================================================

            start_angle = self.angles[start_index]
            end_angle = self.angles[end_index]

            # Opening의 angular width 계산
            # % 360을 사용하여 -180°/+180° 경계도 처리
            width = (
                end_angle - start_angle
            ) % 360.0

            # 지나치게 작은 영역이나 거의 360° 전체인 영역은 제거
            if (
                width < 5.0
                or width >= 359.0
            ):
                continue

            # Opening 중앙 방향 계산
            center_angle = (
                (
                    start_angle
                    + width / 2.0
                    + 180.0
                )
                % 360.0
            ) - 180.0

            # =================================================
            # 7. Opening mouth의 양쪽 끝점 계산
            # =================================================

            start_rad = math.radians(
                start_angle
            )
            end_rad = math.radians(
                end_angle
            )

            # Opening 시작 경계의 거리와 각도를
            # Anchor 기준 2D 상대좌표로 변환
            mouth_a = pygame.Vector2(
                smoothed[start_index]
                * math.cos(start_rad),
                smoothed[start_index]
                * math.sin(start_rad),
            )

            # Opening 끝 경계 역시 Anchor 기준
            # 2D 상대좌표로 변환
            mouth_b = pygame.Vector2(
                smoothed[end_index]
                * math.cos(end_rad),
                smoothed[end_index]
                * math.sin(end_rad),
            )

            # Opening 입구를 가로지르는 벡터
            mouth_vector = (
                mouth_b - mouth_a
            )

            # 두 mouth endpoint가 사실상 동일하면
            # 유효한 입구 방향을 정의할 수 없으므로 제외
            if (
                mouth_vector.length_squared()
                <= environment.EPSILON
            ):
                continue

            # =================================================
            # 8. Branch-local 좌표축 생성
            # =================================================

            # mouth_a → mouth_b 방향의 단위벡터
            # 즉 Branch 입구를 가로지르는 tangent 방향
            mouth_tangent = (
                mouth_vector.normalize()
            )

            # mouth tangent에 수직인 벡터를 만들어
            # Branch 내부로 향하는 axis 후보 생성
            branch_axis = pygame.Vector2(
                -mouth_tangent.y,
                mouth_tangent.x,
            )

            # LiDAR에서 관측된 Opening 중앙 방향 벡터
            center_rad = math.radians(
                center_angle
            )

            opening_direction = pygame.Vector2(
                math.cos(center_rad),
                math.sin(center_rad),
            )

            # branch_axis가 Opening 반대 방향을 가리키고 있다면
            # 방향을 뒤집어 실제 Branch 내부 방향과 일치시킨다.
            if (
                branch_axis.dot(
                    opening_direction
                )
                < 0.0
            ):
                branch_axis *= -1.0

            # =================================================
            # 9. 최종 Opening descriptor 저장
            # =================================================

            # 검출된 Branch 입구의 각도와 geometry를 저장한다.
            # 모든 좌표는 Anchor 기준 상대 geometry이다.
            self.opening_groups.append(
                {
                    "start_angle": start_angle,
                    "end_angle": end_angle,
                    "center_angle": center_angle,

                    # Branch 입구의 양쪽 wall endpoint
                    "mouth_a": mouth_a,
                    "mouth_b": mouth_b,

                    # Branch 입구 중앙점
                    "mouth_midpoint":
                        (mouth_a + mouth_b) * 0.5,

                    # Branch 입구를 가로지르는 방향
                    "mouth_tangent":
                        mouth_tangent,

                    # Branch 내부로 향하는 방향
                    "branch_axis":
                        branch_axis,
                }
            )




# 현재 시점의 로봇 군집 상태를 Anchor 기준의 LocalObservation으로 생성한다.
# 각 로봇의 world 좌표 자체를 저장하지 않고,
# Anchor와 각 로봇 사이의 위치 차이 및 속도를 Anchor 기준 로컬 좌표계로 변환하여 저장한다.
# 여기에 Anchor의 ID와 가장 최근 360° LiDAR scan을 함께 묶어,
# 이후 Junction/Branch 인식 및 로봇 군집 제어가 사용하는 로컬 관측 데이터를 만든다.
# [CURRENT] Builder가 호출. 전달된 모든 로봇의 (world 위치-Anchor 위치)와
# observed_velocity를 Anchor yaw 기준 투영해 ID·시각·마지막 scan과 묶는다.
# 속도는 Anchor 속도를 뺀 상대속도가 아니라 world 속도의 local 표현이다.
def build_local_observation(
    anchor: environment.Robot,
    robots: list[environment.Robot],
    lidar: AnchorLidar,
    anchor_yaw_degrees: float,
) -> LocalObservation:

    # 현재 simulation 시점의 모든 로컬 관측 정보를 하나의 LocalObservation으로 생성
    return LocalObservation(

        # 현재 관측이 생성된 simulation 시간
        timestamp=environment.simulation_time,

        # 현재 관측 대상인 모든 로봇의 ID 저장
        # 이후 상대 위치/속도와 동일한 index로 대응된다.
        robot_ids=tuple(
            robot.robot_id
            for robot in robots
        ),

        # 각 로봇의 위치에서 Anchor 위치를 빼서
        # "Anchor → 해당 로봇"의 상대 위치 벡터를 계산한다.
        #
        # 이후 world_offset_to_anchor_local()을 통해
        # world 방향으로 표현된 상대 벡터를
        # Anchor 기준 (전방/후방, 우측/좌측) 좌표로 변환한다.
        relative_positions=tuple(
            world_offset_to_anchor_local(
                robot.position - anchor.position,
                anchor_yaw_degrees,
            )
            for robot in robots
        ),

        # 각 로봇의 관측 속도 벡터도 Anchor 기준 로컬 좌표계로 변환한다.
        # 따라서 로봇이 Anchor 기준으로 어느 방향으로 움직이고 있는지를
        # 로컬 정보만으로 판단할 수 있다.
        velocities=tuple(
            world_offset_to_anchor_local(
                robot.observed_velocity,
                anchor_yaw_degrees,
            )
            for robot in robots
        ),

        # 현재 LiDAR 관측을 수행하고 있는 Anchor 로봇의 ID
        lidar_robot_id=anchor.robot_id,

        # Anchor가 가장 최근에 측정한 360° LiDAR scan
        lidar_scan=lidar.last_scan,
    )





# 시뮬레이터 내부의 실제 로봇 상태를 알고리즘이 사용할 수 있는
# Anchor 기준 LocalObservation으로 변환하는 명확한 경계(interface) 역할을 하는 클래스이다.
# 실제 변환 작업은 build_local_observation()에 위임하며,
# 이후 알고리즘이 simulator의 world 상태에 직접 접근하지 않고
# LocalObservation만 전달받도록 구조를 분리하는 역할을 한다.
# [SHARED] Main Loop 등의 정적 build 진입점. 실제 작업은 build_local_observation에 위임.
class LocalObservationBuilder:
    """Explicit simulator-ground-truth to local-runtime observation boundary."""

    @staticmethod
    def build(
        anchor: environment.Robot,
        robots: list[environment.Robot],
        lidar: AnchorLidar,
        anchor_yaw_degrees: float,
    ) -> LocalObservation:

        # 별도의 객체 생성 없이 호출할 수 있는 static method로,
        # Anchor와 전체 로봇 상태, LiDAR, Anchor yaw를 전달하여
        # Anchor-relative LocalObservation을 생성하고 반환한다.
        return build_local_observation(
            anchor,
            robots,
            lidar,
            anchor_yaw_degrees,
        )



# =========================================================
# Individual Robot Sensing
# =========================================================

def build_observation_grid(robots):
    """Index one unchanged batch of simulator-side robot positions."""
    if ENABLE_SPATIAL_HASH_GRID:
        return SpatialHashGrid(robots, max(1.0, environment.COMM_RANGE, ROBOT_SENSING_RANGE))
    return None


# [CURRENT] 분산 통신 업데이트가 각 참여 NORMAL/SHEPHERD에 대해 호출한다.
# 후보에서 자신을 제외하고 거리 <= sensing_range를 관측한다.
# world offset을 자기 heading에 맞춰 local로 투영하고 상대 heading은
# normalize(other.heading_deg - robot.heading_deg). Anchor는 별도 필드로,
# 나머지는 neighbors에 저장한다. 거리만 검사하며 벽 차폐/LOS는 검사하지 않는다.
def build_individual_observation(
    robot,
    robots,
    anchor,
    sensing_range,
    *,
    include_anchor_as_neighbor=False,
    spatial_grid=None,
) -> IndividualObservation:

    # Anchor 관측 정보 초기화
    anchor_visible = False
    anchor_relative_position = None
    anchor_relative_heading = None

    # 관측된 이웃 로봇 목록
    neighbors = []

    # 센서 관측 모사
    candidates = robots if spatial_grid is None else spatial_grid.candidates(robot.position, sensing_range)
    for other in candidates:

        # 1. 자기 자신은 관측 대상에서 제외
        if other.robot_id == robot.robot_id:
            continue

        # 2. 자신과 다른 로봇 사이의 위치 차이
        offset = other.position - robot.position

        # 3. 상대 거리 계산
        distance = offset.length()

        # 4. 센싱 범위 밖의 로봇 제외
        if distance > sensing_range:
            continue

        # 5. 자신의 좌표계로 상대 위치 변환
        relative_position = (
            world_offset_to_anchor_local(
                offset,
                robot.heading_deg,
            )
        )
        relative_heading = normalize_angle(
            other.heading_deg - robot.heading_deg
        )

        # 6. Anchor인지 확인
        if other.robot_id == anchor.robot_id:

            anchor_visible = True
            anchor_relative_position = relative_position
            anchor_relative_heading = relative_heading

        # 7. 일반 이웃 로봇 정보 저장
        if other.robot_id != anchor.robot_id or include_anchor_as_neighbor:

            neighbors.append(
                NeighborObservation(
                    robot_id=other.robot_id,
                    relative_position=relative_position,
                    distance=distance,
                    relative_heading=relative_heading,
                    relative_velocity=world_offset_to_anchor_local(
                        other.velocity - robot.velocity,
                        robot.heading_deg,
                    ),
                )
            )

    # 8. 자신의 국소 관측 정보 반환
    return IndividualObservation(
        robot_id=robot.robot_id,
        anchor_visible=anchor_visible,
        anchor_relative_position=anchor_relative_position,
        neighbors=tuple(neighbors),
        anchor_relative_heading=anchor_relative_heading,
    )


def _closest_point_on_segment(point, start, end):
    """Simulator-only nearest point query for a static surface segment."""
    segment = end - start
    length_squared = segment.length_squared()
    if length_squared <= 1.0e-12:
        return start.copy()
    fraction = max(0.0, min(1.0, (point - start).dot(segment) / length_squared))
    return start + segment * fraction


def _clip_local_segment_to_sensing_circle(start, end, sensing_range):
    """Return only the part of a local segment observable inside the range."""
    direction = end - start
    quadratic_a = direction.length_squared()
    candidate_t = []
    for value in (0.0, 1.0):
        point = start + direction * value
        if point.length_squared() <= sensing_range * sensing_range + 1.0e-12:
            candidate_t.append(value)
    if quadratic_a > 1.0e-15:
        quadratic_b = 2.0 * start.dot(direction)
        quadratic_c = start.length_squared() - sensing_range * sensing_range
        discriminant = quadratic_b * quadratic_b - 4.0 * quadratic_a * quadratic_c
        if discriminant >= 0.0:
            root = math.sqrt(discriminant)
            for value in ((-quadratic_b - root) / (2.0 * quadratic_a),
                          (-quadratic_b + root) / (2.0 * quadratic_a)):
                if 0.0 <= value <= 1.0:
                    candidate_t.append(value)
    if not candidate_t:
        return None
    first, last = min(candidate_t), max(candidate_t)
    return start + direction * first, start + direction * last


def build_local_obstacle_observation(
        robot,
        robots,
        anchor,
        sensing_range=LOCAL_OBSTACLE_SENSING_RANGE,
        *,
        static_segments=None,
        include_robot_neighbors=True,
) -> LocalObstacleObservation:
    """Simulate a 360° short-range local obstacle sensor for one robot.

    World/map geometry is read only here, at the simulator sensor boundary.
    The returned data contains local vectors, ranges, bearings, and existing
    local robot observations only.  It intentionally issues no motion command
    and does not alter SPH, DMLST, Recovery, or Anchor sensing state.

    ``static_segments`` is an optional simulator/test adapter input.  Runtime
    callers omit it and use the current map walls, including the Base end wall until its removal.
    """
    if (isinstance(sensing_range, bool)
            or not isinstance(sensing_range, (int, float))
            or not math.isfinite(sensing_range)
            or sensing_range <= 0.0):
        raise ValueError('local obstacle sensing range must be a positive finite number')

    if static_segments is None:
        static_segments = current_wall_segments(base_end_wall_removed=environment.base_end_wall_removed,
                                               multi_junction=environment.multi_junction_map_enabled)

    static_obstacles = []
    for segment in static_segments:
        if not isinstance(segment, (tuple, list)) or len(segment) != 2:
            raise ValueError('static obstacle segment must contain two endpoints')
        start_world = pygame.Vector2(segment[0])
        end_world = pygame.Vector2(segment[1])
        start_local = world_offset_to_anchor_local(
            start_world - robot.position, robot.heading_deg)
        end_local = world_offset_to_anchor_local(
            end_world - robot.position, robot.heading_deg)
        clipped = _clip_local_segment_to_sensing_circle(
            start_local, end_local, sensing_range)
        if clipped is None:
            continue
        start_local, end_local = clipped
        relative_position = _closest_point_on_segment(
            pygame.Vector2(), start_local, end_local)
        distance = relative_position.length()
        static_obstacles.append(LocalStaticObstacleObservation(
            relative_position=relative_position,
            distance=distance,
            bearing_degrees=math.degrees(math.atan2(relative_position.y,
                                                     relative_position.x)),
            segment_start_local=start_local,
            segment_end_local=end_local,
        ))

    nearby_robots = []
    if include_robot_neighbors:
        # Reuse the standard relative robot sensor and only expose its nearby
        # subset through this short-range obstacle interface.
        individual = build_individual_observation(
            robot, robots, anchor, ROBOT_SENSING_RANGE)
        nearby_robots = [neighbor for neighbor in individual.neighbors
                         if neighbor.distance <= sensing_range]
        # IndividualObservation intentionally keeps the Anchor in a separate
        # field.  For physical obstacle prediction it is still a nearby body, so
        # expose the same local measurement without changing the legacy API.
        if (individual.anchor_visible
                and individual.anchor_relative_position is not None
                and individual.anchor_relative_position.length() <= sensing_range):
            nearby_robots.append(NeighborObservation(
                robot_id=anchor.robot_id,
                relative_position=individual.anchor_relative_position.copy(),
                distance=individual.anchor_relative_position.length(),
                relative_heading=(individual.anchor_relative_heading or 0.0),
                relative_velocity=world_offset_to_anchor_local(
                    anchor.velocity - robot.velocity, robot.heading_deg),
            ))
    return LocalObstacleObservation(
        robot_id=robot.robot_id,
        sensing_range=float(sensing_range),
        static_obstacles=tuple(sorted(
            static_obstacles,
            key=lambda obstacle: (obstacle.distance, obstacle.bearing_degrees),
        )),
        robot_neighbors=tuple(nearby_robots),
    )

# =========================================================
# Individual Local Density
# =========================================================

# [CURRENT] Robot.update_local_sph() 호출. h>0에서 자신 W(0,h)와 관측된
# neighbors 중 거리<=h의 W(r,h)=10/(πh²)(1-r/h)³를 합하고 ε 이상 반환.
# 일반 grid 밀도와 달리 이웃 관측의 거리 제한 및 Anchor 분리의 영향을 받는다.
def compute_individual_local_density(
    observation: IndividualObservation,
    smoothing_length: float,
) -> float:

    # 1. 유효한 smoothing length인지 확인
    if smoothing_length <= 0.0:

        raise ValueError(
            "smoothing_length must be positive"
        )

    # 2. 자기 자신의 밀도 기여도
    density = environment.spiky_kernel(
        0.0,
        smoothing_length,
    )

    # 3. 관측된 주변 로봇의 밀도 기여도
    for neighbor in observation.neighbors:

        distance = neighbor.distance

        # SPH 영향 범위 밖의 로봇 제외
        if distance > smoothing_length:

            continue

        # 기존 SPH Kernel 재사용
        density += environment.spiky_kernel(
            distance,
            smoothing_length,
        )

    # 4. 최종 국소 밀도 반환
    return max(
        density,
        environment.EPSILON,
    )


# =========================================================
# Individual Local Crowding Detection
# =========================================================

# [CURRENT] Robot.update_local_sph() 호출. reference_density>0, threshold>=1
# 확인 후 local_density/reference_density > threshold이면 True다. 활성 시 기존
# SPH world 가속도를 감쇠된 속도 보정에 더하고 제한·local 회전 후 Following과 합산한다.
def is_individual_overcrowded(
    local_density: float,
    reference_density: float,
    density_ratio_threshold: float,
) -> bool:

    # 1. 유효한 기준 밀도 확인
    if reference_density <= 0.0:

        raise ValueError(
            "reference_density must be positive"
        )

    # 2. 유효한 임계값 확인
    if density_ratio_threshold < 1.0:

        raise ValueError(
            "density_ratio_threshold must be at least 1.0"
        )

    # 3. 현재 밀도와 기준 밀도의 비율
    density_ratio = (
        local_density / reference_density
    )

    # 4. 밀집 여부 판단
    return density_ratio > density_ratio_threshold



# Adaptive W-τ 기반 LiDAR detector가 현재 관측에서 Junction 증거를 검출했는지 반환한다.
# AnchorLidar.scan() 과정에서 adaptive threshold로 Opening들을 검출하고,
# 유효한 threshold가 존재하면서 필요한 Opening 조건이 만족되면
# lidar.junction_evidence가 True가 된다.
# 이 함수는 해당 판정 결과만 가져와 Junction 검출 여부를 True/False로 반환한다.
# [UNVERIFIED] 단일 scan junction_evidence의 bool 래퍼. 현재 저장소 Python
# 호출자는 확인되지 않았고 Main Loop는 stationary confirmation을 사용한다.
def lidar_detects_junction(lidar: AnchorLidar) -> bool:

    # AnchorLidar에서 이미 계산된 Junction evidence를 boolean 값으로 반환
    return bool(lidar.junction_evidence)




# LiDAR scan에서 원하는 로컬 각도(target_angle)에 가장 가까운 ray를 찾아
# 해당 방향에서 측정된 LiDAR 거리값을 반환한다.
# circular_error()를 사용하므로 -180°/+180° 경계를 포함한 360° 원형 각도를 올바르게 비교한다.
# 정확히 target_angle과 일치하는 ray가 없어도 가장 가까운 LiDAR ray의 측정값을 사용할 수 있다.
# [SHARED] 목표 local 각도와 원형 각도차가 최소인 raw ray의 거리 반환.
# entrance 감지·free-gap 이동 속도·LOS 등 여러 함수에서 호출한다.
def lidar_range_at_local_angle(scan: LidarScan, target_angle: float) -> float:
    # 모든 LiDAR ray 중 target_angle과의 원형 각도 차이가 가장 작은 ray의 index를 선택
    index = min(
        range(len(scan.angles_deg)),
        key=lambda item: circular_error(
            scan.angles_deg[item],
            target_angle,
        ),
    )

    # 선택된 ray에서 측정된 거리값 반환
    return float(scan.ranges[index])




# Dead-end에서 Anchor의 로컬 LiDAR 관측만을 이용하여
# 전방 막힌 벽(dead-end wall)의 왼쪽/오른쪽 끝점을 Anchor-local 좌표로 생성한다.
# 전방 0° 거리와 좌·우 ±90° 벽 거리를 이용하며,
# +x는 Anchor 전방, -y는 왼쪽, +y는 오른쪽을 의미한다.
# 유효한 벽 거리값을 얻지 못하면 None을 반환한다.
# 생성된 wall_left와 wall_right는 이후 Dead-end wall의 위치/폭을 표현하고,
# wall 앞의 로봇 분포를 확인하거나 Backtracking Shepherd 형성에 사용할 수 있다.
# [UNVERIFIED] 전방 및 측방 유효 거리로 local (front,-left),(front,right)
# 끝점을 추정한다. 유효하지 않으면 None; 현재 저장소 Python 호출자 미확인.
def extract_dead_end_wall_segment(
    scan: LidarScan,
) -> tuple[
    pygame.Vector2,
    pygame.Vector2,
] | None:

    # Anchor 정면(0°) LiDAR ray의 거리값을 가져와
    # Dead-end 전방 벽까지의 거리를 얻는다.
    front_range = (
        lidar_range_at_local_angle(
            scan,
            0.0,
        )
    )

    # Anchor 기준 좌측(-90°)과 우측(+90°) 벽까지의
    # 대표 거리값을 추출한다.
    (
        left_range,
        right_range,
    ) = (
        extract_lateral_wall_ranges(
            scan
        )
    )

    # 전방/좌측/우측 거리 중 하나라도
    # NaN 또는 무한대 등 유효하지 않은 값이면
    # Dead-end wall geometry를 만들 수 없으므로 None 반환
    if (
        not math.isfinite(front_range)
        or not math.isfinite(left_range)
        or not math.isfinite(right_range)
    ):
        return None

    # 전방/좌측/우측 중 하나라도 LiDAR 최대 측정거리에 가까우면
    # 해당 방향에서 실제 벽을 안정적으로 관측했다고 볼 수 없으므로
    # Dead-end wall segment를 생성하지 않는다.
    if (
        front_range
        >= scan.max_range - 1.0
        or left_range
        >= scan.max_range - 1.0
        or right_range
        >= scan.max_range - 1.0
    ):
        return None

    # Anchor-local 좌표에서 Dead-end 전방 벽의 왼쪽 끝점 생성
    #
    # x = front_range → Anchor 전방의 벽까지 거리
    # y = -left_range → Anchor 기준 왼쪽 방향
    #
    # wall_left = (전방 거리, 왼쪽 거리)
    wall_left = pygame.Vector2(
        front_range,
        -left_range,
    )

    # Anchor-local 좌표에서 Dead-end 전방 벽의 오른쪽 끝점 생성
    #
    # x = front_range → 왼쪽 끝점과 동일한 전방 벽 위치
    # y = +right_range → Anchor 기준 오른쪽 방향
    #
    # wall_right = (전방 거리, 오른쪽 거리)
    wall_right = pygame.Vector2(
        front_range,
        right_range,
    )

    # Dead-end wall을 구성하는 왼쪽/오른쪽 끝점을 반환
    return (
        wall_left,
        wall_right,
    )




# 새로운 corridor에 진입했을 때 Junction entrance 검출을 새로 시작할 수 있도록
# 이전 corridor에서 누적한 좌·우 lateral LiDAR 거리 기록과 baseline을 초기화한다.
# 이전 통로의 폭/벽 거리 기준이 새로운 통로의 Junction 검출에 영향을 주는 것을 방지한다.
# world/map상의 절대 위치는 사용하지 않고 LiDAR의 local lateral 관측 상태만 reset한다.
# [CURRENT] Main Loop가 새 탐지 시작 시 history와 좌우 baseline을 비운다.
def reset_junction_entrance_detector(
    lidar: AnchorLidar,
) -> None:

    # 이전 corridor에서 누적한 좌·우 벽 거리 관측 기록 삭제
    lidar.lateral_range_history.clear()

    # 이전 corridor에서 설정된 좌측 벽 거리 baseline 제거
    lidar.lateral_baseline_left = None

    # 이전 corridor에서 설정된 우측 벽 거리 baseline 제거
    lidar.lateral_baseline_right = None





# Anchor가 corridor를 이동하는 동안 ±90° LiDAR 거리 변화를 추적하여 Junction entrance 도달 여부를 판단한다.
# 최근 lateral 거리의 중앙값을 현재 corridor의 좌·우 baseline으로 사용하고,
# 현재 거리와 baseline의 차이(delta)가 양쪽 모두 threshold를 초과하면 통로가 양쪽으로 넓어진 것으로 판단한다.
# [CURRENT] Main Loop의 이동 중 frame 첫 substep 호출. raw ±90° 최근 N개의
# 중앙값을 baseline으로 삼고 양쪽 변화량이 모두 jump threshold보다 클 때만
# True와 현재 거리·변화량을 반환한다. Main Loop가 검출 시 Anchor를 정지한다.
def update_junction_entrance_detector(
    lidar: AnchorLidar,
) -> tuple[bool, float, float, float, float]:

    # 현재 Anchor 기준 왼쪽(-90°), 오른쪽(+90°) 벽 거리 측정
    left = lidar_range_at_local_angle(lidar.last_scan, -90.0)
    right = lidar_range_at_local_angle(lidar.last_scan, 90.0)
    history = lidar.lateral_range_history

    # baseline 계산에 필요한 lateral 관측값이 충분하지 않으면 현재 값을 누적
    if len(history) < LATERAL_BASELINE_SAMPLES:
        history.append((left, right))
        return False, left, right, 0.0, 0.0

    # 최근 lateral 관측값을 사용하여 현재 corridor의 좌·우 벽 거리 baseline 계산
    window = history[-LATERAL_BASELINE_SAMPLES:]
    baseline_left = sorted(value[0] for value in window)[LATERAL_BASELINE_SAMPLES // 2]
    baseline_right = sorted(value[1] for value in window)[LATERAL_BASELINE_SAMPLES // 2]

    # 현재 좌·우 벽 거리가 평소 corridor보다 얼마나 멀어졌는지 계산
    delta_left, delta_right = left - baseline_left, right - baseline_right

    # 좌우 벽 거리가 동시에 threshold 이상 증가하면 Junction entrance에 도달했다고 판단
    reached = (
        delta_left > LATERAL_RANGE_JUMP_THRESHOLD
        and delta_right > LATERAL_RANGE_JUMP_THRESHOLD
    )

    if reached:
        # Junction entrance 검출 당시의 corridor baseline 저장
        lidar.lateral_baseline_left = baseline_left
        lidar.lateral_baseline_right = baseline_right
    else:
        # 아직 Junction이 아니면 현재 값을 추가하여 baseline을 계속 갱신
        history.append((left, right))
        if len(history) > 30:
            del history[:-30]  # 최근 30개의 관측값만 유지

    # Junction 도달 여부, 현재 좌우 거리, baseline 대비 좌우 거리 변화량 반환
    return reached, left, right, delta_left, delta_right




# Junction entrance가 검출되어 Anchor가 정지하면, 직전 corridor의 좌·우 baseline을 이용해
# adaptive_w와 W-τ threshold를 다시 계산하고 고정한다.
# 정지 후 Junction 내부의 넓어진 거리값 때문에 threshold가 변하는 것을 방지하여,
# 동일한 기준으로 stationary LiDAR scan을 누적하고 Opening들을 검증하기 위해 사용한다.
# [CURRENT] Main Loop가 정지 후 baseline의 W/T를 계산해 lock하고 관측 track을
# 초기화한다. W/T가 없으면 RuntimeError; 다음 scan부터 고정 임계값을 사용한다.
def freeze_stationary_threshold(lidar: AnchorLidar) -> None:

    # Junction 진입 직전 corridor의 좌·우 baseline으로 adaptive worst wall range 계산
    adaptive_w = compute_adaptive_worst_wall_range(
        lidar.lateral_baseline_left,
        lidar.lateral_baseline_right,
    )

    # 계산된 adaptive_w를 이용해 stationary Opening 검출에 사용할 W-τ threshold 계산
    threshold = select_adaptive_w_tau_threshold(adaptive_w)

    # 유효한 corridor baseline이 없어 threshold를 만들 수 없으면 실행 중단
    if adaptive_w is None or threshold is None:
        raise RuntimeError("Missing lateral corridor baseline.")

    # 이후 LiDAR scan에서 threshold가 다시 계산되지 않도록 현재 값을 고정
    lidar.threshold_locked = True
    lidar.locked_adaptive_w = lidar.active_adaptive_w = adaptive_w
    lidar.locked_w_tau_threshold = lidar.selected_w_tau_threshold = threshold

    # 새로운 stationary verification을 시작하기 위해 이전 누적 상태 초기화
    lidar.stationary_samples = 0
    lidar.stationary_tracks.clear()





# Anchor가 Junction entrance에서 정지한 동안 반복적으로 검출되는 Opening을 추적하여
# 일시적인 LiDAR noise가 아닌 지속적인 Branch Opening인지 확인하고 Junction을 최종 확정한다.
# 각 Opening의 center angle을 이전 track과 매칭하여 관측 횟수와 persistence ratio를 계산하고,
# 지속 조건을 만족하는 Opening track이 3개 이상이면 Junction으로 확인한다.
# [CURRENT] 정지 중 frame마다 호출. opening 중심각을 허용 원형 각도 내 첫
# track에 연결하거나 새로 만들고 횟수/전체 sample의 비율과 최소 횟수를 검사한다.
# persistent track >=3이면 True. track 중심은 기존 값이고 일대일 매칭은 강제하지 않는다.
def update_stationary_junction_confirmation(
    lidar: AnchorLidar,
) -> bool:

    # Anchor 정지 후 수행된 LiDAR 관측 횟수 증가
    lidar.stationary_samples += 1

    # 현재 scan에서 검출된 각 Opening을 기존 stationary track과 비교
    for opening in lidar.opening_groups:
        center = opening["center_angle"]

        # center angle이 허용 오차 이내인 기존 track을 찾아 같은 Opening으로 association
        match = next(
            (
                track
                for track in lidar.stationary_tracks
                if circular_error(center, track["center"])
                <= STATIONARY_ASSOCIATION_TOLERANCE_DEG
            ),
            None,
        )

        # 대응되는 기존 track이 없으면 새로운 Opening track 생성
        if match is None:
            lidar.stationary_tracks.append(
                {
                    "center": center,
                    "observations": 1,
                }
            )

        # 기존 track과 매칭되면 해당 Opening의 반복 관측 횟수 증가
        else:
            match["observations"] += 1

    # 충분한 횟수로 관측되었고 전체 stationary scan 중 일정 비율 이상 계속 나타난
    # Opening만 persistent Opening으로 인정
    persistent_tracks = [
        track
        for track in lidar.stationary_tracks
        if (
            track["observations"] >= STATIONARY_MIN_PERSISTENT_OBSERVATIONS
            and
            track["observations"] / lidar.stationary_samples
            >= STATIONARY_PERSISTENCE_RATIO
        )
    ]

    # 10 scan마다 현재 threshold, 좌/정면/우 거리, Opening 및 track 상태를 출력하여 디버깅
    if ENABLE_SIMULATION_VERBOSE_LOG and lidar.stationary_samples % 10 == 0:
        left_range = lidar_range_at_local_angle(lidar.last_scan, -90.0)
        front_range = lidar_range_at_local_angle(lidar.last_scan, 0.0)
        right_range = lidar_range_at_local_angle(lidar.last_scan, 90.0)

        print(
            "[StationaryJunctionDebug] "
            f"samples={lidar.stationary_samples} "
            f"T={lidar.selected_w_tau_threshold:.2f} "
            f"ranges=L:{left_range:.2f},F:{front_range:.2f},R:{right_range:.2f} "
            f"opening_count={len(lidar.opening_groups)} "
            f"opening_angles={[round(o['center_angle'], 1) for o in lidar.opening_groups]} "
            f"tracks={[(round(t['center'], 1), t['observations']) for t in lidar.stationary_tracks]} "
            f"persistent={len(persistent_tracks)}"
        )

    # 지속적으로 관측되는 Opening이 3개 이상이면 실제 Junction으로 최종 확인
    return len(persistent_tracks) >= 3




# Anchor 전방 반구의 LiDAR에서 충분히 멀리 열린 ray들이 연속되는 free gap을 찾고,
# 실제 진행 가능한 폭을 가진 gap 중 가장 적합한 하나를 선택하여 그 중심 각도를 진행 방향으로 반환한다.
# [CURRENT] Branch 탐색·재배치·활성 Backtracking 및 기존 코너 검출에서 사용.
# scan을 5-ray 원형 평균하고 전방 FOV에서 range>=ANCHOR_TRAVERSABLE_RANGE인
# 연속 ray를 묶는다. 양 끝 각도 차이가 최소 폭 이상인 후보 중 (폭, 평균 거리,
# -|중심각|)의 사전식 최댓값을 골라 중심각(도)을 반환하며 없으면 None이다.
# 직선/코너 별도 분기 없이 동일 선택; 정면에 가까운 gap은 앞의 두 점수가 같을 때
# 우선한다. 좌우 벽 거리 차이 기반 centering 항은 사용하지 않는다. 호출 측이
# 반환각을 move_anchor_through_free_gap()에 넘기며 gap이 없으면 정지한다.
def find_branch_free_gap(
    scan: LidarScan,
) -> float | None:

    # LiDAR range의 순간적인 변동을 줄이기 위해 먼저 smoothing
    smoothed = smooth_ranges(scan.ranges, window_size=5)

    # 전체 360° scan 중 Anchor가 탐색할 전방 FOV 안의 LiDAR ray만 추출
    samples = [
        (angle, measured_range)
        for angle, measured_range in zip(scan.angles_deg, smoothed)
        if -ANCHOR_EXPLORE_HALF_FOV_DEG <= angle <= ANCHOR_EXPLORE_HALF_FOV_DEG
    ]

    gaps: list[list[tuple[float, float]]] = []
    current_gap: list[tuple[float, float]] = []

    # 측정 거리가 traversable threshold 이상인 연속 ray들을 하나의 free gap으로 grouping
    for angle, measured_range in samples:
        if measured_range >= ANCHOR_TRAVERSABLE_RANGE:
            current_gap.append((angle, measured_range))
        else:
            if current_gap:
                gaps.append(current_gap)
                current_gap = []

    # 마지막까지 열린 상태로 끝난 gap도 저장
    if current_gap:
        gaps.append(current_gap)

    # 각도 폭이 너무 좁은 gap은 Anchor가 통과하기 어렵다고 보고 제외
    valid_gaps = [
        gap for gap in gaps
        if gap[-1][0] - gap[0][0] >= ANCHOR_MIN_FREE_GAP_WIDTH_DEG
    ]

    # 실제 진행 가능한 free gap이 없으면 탐색 방향 없음
    if not valid_gaps:
        return None

    # 각 free gap의 폭, 평균 LiDAR 거리, 정면과의 각도 차이를 이용해 우선순위 계산
    def gap_score(gap):
        start_angle = gap[0][0]
        end_angle = gap[-1][0]
        width = end_angle - start_angle
        center_angle = 0.5 * (start_angle + end_angle)
        mean_range = sum(measured_range for _, measured_range in gap) / len(gap)

        # max() 기준: 넓은 gap → 평균 거리가 먼 gap → 정면에 가까운 gap 순으로 우선
        return (width, mean_range, -abs(center_angle))

    # 가장 높은 우선순위를 가진 free gap 선택
    best_gap = max(valid_gaps, key=gap_score)

    # 선택된 free gap의 중심 각도를 Anchor-local 진행 목표 방향으로 반환
    return 0.5 * (best_gap[0][0] + best_gap[-1][0])


@dataclass(frozen=True)
class LidarDeadEndGeometry:
    classification: str = 'UNKNOWN'
    front_range: float | None = None
    left_range: float | None = None
    right_range: float | None = None
    estimated_corridor_width: float | None = None
    front_wall_valid: bool = False
    front_wall_coverage: float = 0.0
    left_corner_connected: bool = False
    right_corner_connected: bool = False
    traversable_opening_exists: bool = False
    rejection_reason: str = 'INSUFFICIENT_SCAN'
    wall_signature: tuple[float, float] | None = None


def _lidar_wall_runs(rays, max_range, angular_gap, clearance):
    """Break the polyline at missing returns, angular holes, or distance jumps."""
    runs = []
    run = []
    previous_angle = previous_range = 0.0
    for angle, distance in rays:
        if distance is None or distance >= max_range:
            if run:
                runs.append(run)
                run = []
            continue
        point = pygame.Vector2(distance, 0).rotate(angle)
        if run:
            step = angle - previous_angle
            spacing = max(distance, previous_range) * math.radians(step)
            limit = min(clearance, max(DEAD_END_LINE_TOLERANCE, DEAD_END_WALL_SAMPLE_SPACING_FACTOR * spacing))
            if step > angular_gap or point.distance_to(run[-1]) > limit:
                runs.append(run)
                run = []
        run.append(point)
        previous_angle, previous_range = angle, distance
    if run:
        runs.append(run)
    return runs


def _lidar_line_segments(runs):
    """Split each observed run at bends and keep only supported linear pieces."""
    segments = []
    for run in runs:
        pending = [(0, len(run) - 1)]
        while pending:
            first, last = pending.pop()
            start, end = run[first], run[last]
            axis = end - start
            if axis.length() < DEAD_END_MIN_WALL_SUPPORT:
                # A run wrapping most of a closed corridor can have nearby
                # endpoints even though its interior contains several walls.
                if last - first > 1:
                    split = max(range(first + 1, last), key=lambda i: start.distance_squared_to(run[i]))
                    if start.distance_to(run[split]) >= DEAD_END_MIN_WALL_SUPPORT:
                        pending.extend(((first, split), (split, last)))
                continue
            axis = axis.normalize()
            if last - first > 1:
                split = max(range(first + 1, last), key=lambda i: abs(axis.cross(run[i] - start)))
                if abs(axis.cross(run[split] - start)) > DEAD_END_LINE_TOLERANCE:
                    pending.extend(((first, split), (split, last)))
                    continue
            segments.append((start, end))
    return segments


def _lidar_side_line(segments, side, lateral_range):
    candidates = []
    for start, end in segments:
        axis = (end - start).normalize()
        heading = normalize_angle(math.degrees(math.atan2(axis.y, axis.x)))
        if abs(heading) > 90.0:
            axis = -axis
            heading = normalize_angle(heading + 180.0)
        if abs(heading) > DEAD_END_SIDE_HEADING_TOLERANCE_DEG:
            continue
        if not min(start.x, end.x) - DEAD_END_CORNER_TOLERANCE <= 0 <= max(start.x, end.x) + DEAD_END_CORNER_TOLERANCE:
            continue
        intercept = start.y - start.x * axis.y / axis.x
        error = abs(intercept - side * lateral_range)
        if side * intercept > 0 and error <= DEAD_END_CORNER_TOLERANCE:
            candidates.append((error, start, end, axis))
    if not candidates:
        return None
    _, start, end, axis = min(candidates, key=lambda line: (line[0], -line[1].distance_to(line[2])))
    return start, end, axis


def _lidar_traversable_span(rays, yaw, normal, tangent, offset, limits, clearance, angular_gap):
    """Require a body-wide run of rays crossing a plane with clearance beyond it."""
    first = previous = None
    previous_angle = 0.0
    for angle, distance in rays:
        direction = pygame.Vector2(1, 0).rotate(angle - yaw)
        projected = direction.dot(normal)
        if distance is None or projected <= 0 or distance * projected < offset + clearance:
            first = previous = None
            continue
        lateral = direction.dot(tangent) * offset / projected
        if not limits[0] <= lateral <= limits[1]:
            first = previous = None
            continue
        if (previous is None or angle - previous_angle > angular_gap
                or abs(lateral - previous) > clearance):
            first = lateral
        if abs(lateral - first) >= 2 * clearance:
            return True
        previous, previous_angle = lateral, angle
    return False


def _lidar_front_wall_coverage(runs, normal, offset, left, right):
    """Measure a union of observed intervals and report whether one run joins both sides."""
    intervals = []
    for run in runs:
        projected = []
        for point in run:
            if abs(point.dot(normal) - offset) <= DEAD_END_LINE_TOLERANCE:
                projected.append(point.y)
            elif projected:
                intervals.append((min(projected), max(projected)))
                projected = []
        if projected:
            intervals.append((min(projected), max(projected)))
    coverage = 0.0
    covered_to = left
    for start, end in sorted(intervals):
        end = min(right, end)
        coverage += max(0.0, end - max(start, covered_to))
        covered_to = max(covered_to, end)
    left_seen = any(start <= left + DEAD_END_CORNER_TOLERANCE and end >= left for start, end in intervals)
    right_seen = any(start <= right and end >= right - DEAD_END_CORNER_TOLERANCE for start, end in intervals)
    continuous = any(start <= left + DEAD_END_CORNER_TOLERANCE and end >= right - DEAD_END_CORNER_TOLERANCE
                     for start, end in intervals)
    return coverage / (right - left), left_seen, right_seen, continuous


def detect_lidar_dead_end(scan: LidarScan, *, robot_radius: float) -> LidarDeadEndGeometry:
    """Distinguish a measured corridor cap from an opening using only local LiDAR rays."""
    result = LidarDeadEndGeometry()
    if not math.isfinite(scan.max_range) or scan.max_range <= 0:
        return result
    rays = sorted(
        ((normalize_angle(angle), distance if math.isfinite(distance) and 0 < distance <= scan.max_range else None)
         for angle, distance in zip(scan.angles_deg, scan.ranges) if math.isfinite(angle)),
        key=lambda ray: ray[0],
    )
    if not rays:
        return result
    front_range = min(rays, key=lambda ray: abs(ray[0]))[1]
    ray_steps = sorted(b[0] - a[0] for a, b in zip(rays, rays[1:]) if a[0] < b[0])
    result = replace(result, front_range=front_range)
    if not ray_steps or any(not any(abs(angle - side) <= 2 for angle, _ in rays) for side in (-90, 90)):
        return result
    angular_gap = ray_steps[len(ray_steps) // 2] * DEAD_END_MAX_ANGULAR_GAP_STEPS
    clearance = math.ceil(max(robot_radius, WALL_CONTACT_RADIUS)) + DEAD_END_OPENING_MARGIN
    reach = ANCHOR_TRAVERSABLE_RANGE + clearance
    lateral_scan = LidarScan(tuple(angle for angle, _ in rays),
                             tuple(distance if distance is not None else scan.max_range for _, distance in rays),
                             scan.max_range)
    left_range, right_range = extract_lateral_wall_ranges(lateral_scan, window_size=1)
    result = replace(result, left_range=left_range, right_range=right_range)
    runs = _lidar_wall_runs(rays, scan.max_range, angular_gap, clearance)
    segments = _lidar_line_segments(runs)
    left = _lidar_side_line(segments, -1, left_range)
    right = _lidar_side_line(segments, 1, right_range)
    forward, lateral = pygame.Vector2(1, 0), pygame.Vector2(0, 1)
    if left is None or right is None or abs(left[2].angle_to(right[2])) > DEAD_END_SIDE_PARALLEL_TOLERANCE_DEG:
        opening = _lidar_traversable_span(
            rays, 0.0, forward, lateral, ANCHOR_TRAVERSABLE_RANGE,
            (-KNOWN_CORRIDOR_WIDTH / 2, KNOWN_CORRIDOR_WIDTH / 2), clearance, angular_gap)
        return replace(result, classification='OPENING' if opening else 'UNKNOWN',
                       traversable_opening_exists=opening, rejection_reason='NO_CONFIRMED_SIDE_WALL_PAIR')

    yaw = forward.angle_to(left[2] + right[2])
    left, right = (tuple(point.rotate(-yaw) for point in wall) for wall in (left, right))
    left_y, right_y = (start.y - start.x * axis.y / axis.x for start, _, axis in (left, right))
    width = right_y - left_y
    result = replace(result, estimated_corridor_width=width)
    min_ratio, max_ratio = DEAD_END_CORRIDOR_WIDTH_RATIO
    if not min_ratio * KNOWN_CORRIDOR_WIDTH <= width <= max_ratio * KNOWN_CORRIDOR_WIDTH:
        return replace(result, rejection_reason='CORRIDOR_WIDTH_OUTSIDE_TOLERANCE')

    rotated_runs = [[point.rotate(-yaw) for point in run] for run in runs]
    front_candidates = []
    for raw_start, raw_end in segments:
        start, end = raw_start.rotate(-yaw), raw_end.rotate(-yaw)
        normal = (end - start).normalize().rotate(90)
        if normal.x < 0:
            normal = -normal
        offset = start.dot(normal)
        if (abs(forward.angle_to(normal)) <= DEAD_END_FRONT_TILT_TOLERANCE_DEG and 0 < offset <= reach
                and min(start.y, end.y) < right_y and max(start.y, end.y) > left_y):
            front_candidates.append((normal, offset, abs(end.y - start.y)))
    if not front_candidates:
        opening = any(
            _lidar_traversable_span(rays, yaw, normal, tangent, offset, limits, clearance, angular_gap)
            for normal, tangent, offset, limits in (
                (forward, lateral, ANCHOR_TRAVERSABLE_RANGE, (left_y, right_y)),
                (-lateral, forward, -left_y, (0, reach)),
                (lateral, forward, right_y, (0, reach)),
            ))
        return replace(result, classification='OPENING' if opening else 'UNKNOWN',
                       traversable_opening_exists=opening, rejection_reason='NO_TRANSVERSE_WALL')

    normal, offset, _ = max(front_candidates, key=lambda wall: wall[2])
    corners = [start + axis * ((offset - normal.dot(start)) / normal.dot(axis))
               for start, _, axis in (left, right)]
    left_corner, right_corner = corners
    if left_corner.y >= right_corner.y:
        return replace(result, rejection_reason='INVALID_FRONT_WALL_INTERSECTIONS')
    coverage, left_seen, right_seen, continuous = _lidar_front_wall_coverage(
        rotated_runs, normal, offset, left_corner.y, right_corner.y)
    left_connected, right_connected = (
        seen and corner.distance_to(_closest_point_on_segment(corner, start, end)) <= DEAD_END_CORNER_TOLERANCE
        for seen, corner, (start, end, _) in zip((left_seen, right_seen), corners, (left, right)))
    tangent = normal.rotate(90)
    opening = any(
        _lidar_traversable_span(rays, yaw, plane_normal, plane_tangent, plane_offset, limits, clearance, angular_gap)
        for plane_normal, plane_tangent, plane_offset, limits in (
            (normal, tangent, offset, (left_corner.dot(tangent), right_corner.dot(tangent))),
            (-lateral, forward, -left_y, (0, left_corner.x)),
            (lateral, forward, right_y, (0, right_corner.x)),
        ))
    closed = continuous and left_connected and right_connected and not opening
    return replace(
        result, classification='DEAD_END' if closed else 'OPENING' if opening else 'UNKNOWN',
        front_wall_valid=True, front_wall_coverage=coverage, left_corner_connected=left_connected,
        right_corner_connected=right_connected, traversable_opening_exists=opening,
        rejection_reason=('NONE' if closed else 'BODY_WIDTH_OPENING' if opening else 'WALL_GAP_OR_UNCONNECTED_CORNER'),
        wall_signature=(offset, yaw + forward.angle_to(normal)) if closed else None,
    )




# 사각형 Junction 입구에서 Anchor의 360° LiDAR Opening 정보를 이용해
# 정면 Branch 입구의 양쪽 벽 모서리(corner)를 LiDAR range profile로부터 찾아 Anchor-local 좌표로 반환한다.
# 이후 Base 쪽 입구의 두 corner와 함께 Junction center를 추정하는 데 사용한다.
# [CURRENT] 정지 Junction 중심 추정: 좌/전/우에 가장 가까운 서로 다른 세 opening을
# 골라 인접 중심각 사이 평활 range 최솟값을 두 corner의 local 좌표로 반환한다.
# opening 부족·중복·ray 부재면 None이다. Main Loop가 base corner와 함께 사용한다.
def extract_front_mouth_corners(lidar: AnchorLidar) -> tuple[pygame.Vector2, pygame.Vector2] | None:

    # Junction이라면 최소 LEFT / FRONT / RIGHT의 3개 Opening이 필요하다.
    if len(lidar.opening_groups) < 3:
        if ENABLE_SIMULATION_VERBOSE_LOG:
            print("[FrontCornerFail] " f"reason=NOT_ENOUGH_OPENINGS " f"count={len(lidar.opening_groups)}")
        return None

    scan = lidar.last_scan

    # LiDAR range noise 때문에 잘못된 corner가 선택되는 것을 줄이기 위해 range profile을 smoothing한다.
    smoothed = smooth_ranges(scan.ranges, window_size=5)

    # =====================================================
    # 1. LEFT / FRONT / RIGHT Opening 구분
    # =====================================================

    # Anchor 정면 0°에 가장 가까운 Opening을 FRONT로 선택
    front_opening = min(
        lidar.opening_groups,
        key=lambda opening: abs(normalize_angle(opening["center_angle"])),
    )

    # -90°에 가장 가까운 Opening을 LEFT로 선택
    left_opening = min(
        lidar.opening_groups,
        key=lambda opening: circular_error(opening["center_angle"], -90.0),
    )

    # +90°에 가장 가까운 Opening을 RIGHT로 선택
    right_opening = min(
        lidar.opening_groups,
        key=lambda opening: circular_error(opening["center_angle"], 90.0),
    )

    # 같은 Opening이 두 방향으로 중복 선택되면 정상적인 L/F/R 구조로 볼 수 없으므로 실패
    if front_opening is left_opening or front_opening is right_opening or left_opening is right_opening:
        if ENABLE_SIMULATION_VERBOSE_LOG:
            print("[FrontCornerFail] reason=DUPLICATED_OPENING")
        return None

    # 이후 corner 탐색에 사용할 각 Opening의 Anchor-local 중심각
    left_angle = normalize_angle(left_opening["center_angle"])
    front_angle = normalize_angle(front_opening["center_angle"])
    right_angle = normalize_angle(right_opening["center_angle"])

    # =====================================================
    # 2. 두 Opening 사이의 실제 Junction corner 탐색
    # =====================================================

    # 두 Opening 중심각 사이의 LiDAR ray 중 range가 가장 짧은 지점을 찾는다.
    # Opening 사이에는 Junction 벽 모서리가 존재하므로 가장 가까운 wall point를
    # 두 Branch 사이의 물리적인 Junction corner로 사용한다.
    def find_corner_between(angle_a: float, angle_b: float) -> tuple[pygame.Vector2, float, float] | None:

        lower = min(angle_a, angle_b)
        upper = max(angle_a, angle_b)

        # 두 Opening 중심각 사이에 포함되는 LiDAR ray만 선택
        indices = [
            index for index, angle in enumerate(scan.angles_deg)
            if lower <= angle <= upper
        ]

        if not indices:
            return None

        # 해당 angular interval에서 가장 가까운 wall point를 corner로 선택
        corner_index = min(indices, key=lambda index: smoothed[index])

        corner_angle = scan.angles_deg[corner_index]
        corner_range = smoothed[corner_index]
        radians = math.radians(corner_angle)

        # polar LiDAR 측정값 (angle, range)을 Anchor-local Cartesian 좌표로 변환
        corner = pygame.Vector2(
            corner_range * math.cos(radians),
            corner_range * math.sin(radians),
        )

        return corner, corner_angle, corner_range

    # LEFT Opening과 FRONT Opening 사이의 Junction corner
    left_result = find_corner_between(left_angle, front_angle)

    # FRONT Opening과 RIGHT Opening 사이의 Junction corner
    right_result = find_corner_between(front_angle, right_angle)

    # 양쪽 corner를 모두 찾지 못하면 FRONT mouth geometry를 만들 수 없음
    if left_result is None or right_result is None:
        if ENABLE_SIMULATION_VERBOSE_LOG:
            print("[FrontCornerFail] reason=NO_CORNER")
        return None

    front_left, front_left_angle, front_left_range = left_result
    front_right, front_right_angle, front_right_range = right_result

    # local y값을 기준으로 두 corner의 순서를 일관되게 정렬
    if front_left.y > front_right.y:
        front_left, front_right = front_right, front_left
        front_left_angle, front_right_angle = front_right_angle, front_left_angle
        front_left_range, front_right_range = front_right_range, front_left_range

    # 검출된 Opening 방향과 실제 Junction corner 위치를 diagnostic으로 출력
    if ENABLE_SIMULATION_VERBOSE_LOG:
        print(
            "[FrontMouthCorners] "
            f"opening_angles=L:{left_angle:.1f},F:{front_angle:.1f},R:{right_angle:.1f} "
            f"corner_angles=FL:{front_left_angle:.1f},FR:{front_right_angle:.1f} "
            f"FL=({front_left.x:.2f},{front_left.y:.2f}) "
            f"FR=({front_right.x:.2f},{front_right.y:.2f}) "
            f"ranges={front_left_range:.2f},{front_right_range:.2f}"
        )

    # FRONT Branch mouth 양쪽의 물리적 Junction corner를 Anchor-local 좌표로 반환
    return front_left, front_right




# 이미 탐색 순서가 정해졌으므로, 정해진 Branch 방향을 target_angle로 받아
# 실제 LiDAR가 검출한 Opening 중 해당 방향에 가장 가까운 Opening을 선택한다.
# target_angle과 ±60° 이내에 있는 Opening만 후보로 인정하고,
# 그중 target_angle과 중심각 차이가 가장 작은 Opening을 선택한다.
# [UNVERIFIED] 목표각 ±60°의 opening 중 가장 가까운 descriptor를 반환한다.
# extract_base_entrance_corners에서만 호출되며 현재 Main Loop 연결은 미확인이다.
def get_lateral_opening(lidar: AnchorLidar, target_angle: float) -> dict | None:

    # target_angle 주변 ±60° 범위에 들어오는 Opening만 후보로 선택
    candidates = [
        opening for opening in lidar.opening_groups
        if abs(normalize_angle(opening["center_angle"] - target_angle)) <= 60.0
    ]

    # 해당 방향에서 Opening을 찾지 못하면 None 반환
    if not candidates:
        return None

    # 후보 중 target_angle과 중심각이 가장 가까운 Opening을 최종 선택
    return min(
        candidates,
        key=lambda opening: abs(normalize_angle(opening["center_angle"] - target_angle)),
    )




# 정지한 Anchor의 좌·우 Opening geometry를 이용해
# Anchor가 Junction으로 들어온 Base 쪽 입구의 좌·우 corner를 추출한다.
# 추출한 두 corner는 FRONT 쪽 corner와 함께 Junction center를 추정하는 데 사용한다.
# [UNVERIFIED] 좌우 opening mouth에서 작은 x의 점을 골라 폭·깊이 검증 후
# Base corner 쌍을 반환한다. 현재 Main Loop는 입구 검출 당시 baseline으로
# Base corner를 구성하며 이 함수의 Python 호출자는 확인되지 않았다.
def extract_base_entrance_corners(lidar: AnchorLidar) -> tuple[pygame.Vector2, pygame.Vector2] | None:

    # 정해진 좌(-90°), 우(+90°) 방향에 가장 가까운 lateral Opening을 각각 선택
    left_opening = get_lateral_opening(lidar, -90.0)
    right_opening = get_lateral_opening(lidar, 90.0)

    # 좌·우 Opening 중 하나라도 찾지 못하면 Base 입구 corner를 결정할 수 없음
    if left_opening is None or right_opening is None:
        return None

    # LEFT Opening의 두 mouth 끝점 중 local x가 더 작은 점을 Base 입구의 한쪽 corner로 선택
    base_left = min(
        (left_opening["mouth_a"], left_opening["mouth_b"]),
        key=lambda point: point.x,
    ).copy()

    # RIGHT Opening에서도 local x가 더 작은 mouth 끝점을 반대쪽 Base corner로 선택
    base_right = min(
        (right_opening["mouth_a"], right_opening["mouth_b"]),
        key=lambda point: point.x,
    ).copy()

    # local y 기준으로 두 점의 좌·우 순서를 일관되게 정렬
    if base_left.y > base_right.y:
        base_left, base_right = base_right, base_left

    # 두 corner 사이 거리 = 검출된 Base 입구 폭
    base_width = (base_right - base_left).length()

    # 두 corner의 중점 = Base 입구의 중심 위치
    base_midpoint = (base_left + base_right) * 0.5

    # 검출된 입구 폭이 알려진 corridor width와 지나치게 다르면 잘못된 corner로 판단
    if not (KNOWN_CORRIDOR_WIDTH * 0.65 <= base_width <= KNOWN_CORRIDOR_WIDTH * 1.35):
        if ENABLE_SIMULATION_VERBOSE_LOG:
            print("[RejectBaseCorners] " f"reason=width width={base_width:.2f}")
        return None

    # Base 입구의 중점이 Anchor-local x=0 부근에 있어야 하므로
    # 너무 앞/뒤로 떨어져 있으면 잘못된 Base corner 조합으로 판단
    if abs(base_midpoint.x) > 8.0:
        if ENABLE_SIMULATION_VERBOSE_LOG:
            print("[RejectBaseCorners] " f"reason=depth mid_x={base_midpoint.x:.2f}")
        return None

    # 검증을 통과한 Base 쪽 입구의 두 corner 반환
    return base_left, base_right




# Base 쪽 2개 corner와 Front 쪽 2개 corner로 Junction의 두 대각선을 만들고,
# 두 대각선의 교차점을 Anchor-local 좌표계의 Junction center로 추정한다.
# [CURRENT] Main Loop가 base/front 네 local corner를 전달한다. 두 대각선 선분의
# 교점을 local center로 반환하고, 선분 교차가 없으면 None이다.
def estimate_local_junction_center(
    base_left: pygame.Vector2,
    base_right: pygame.Vector2,
    front_left: pygame.Vector2,
    front_right: pygame.Vector2,
) -> pygame.Vector2 | None:

    # BL→FR 대각선과 BR→FL 대각선의 교차점을 계산
    # 사각형 Junction에서는 이 두 대각선의 교차점을 Junction center로 사용
    center = diagonal_segment_intersection(
        base_left,
        front_right,
        base_right,
        front_left,
    )

    # 두 대각선이 실제 선분 범위 안에서 만나지 않으면
    # 정상적인 Junction center를 추정할 수 없으므로 실패
    if center is None:
        if ENABLE_SIMULATION_VERBOSE_LOG:
            print(
                "[JunctionCenterFail] "
                "reason=DIAGONALS_DO_NOT_INTERSECT "
                f"BL={base_left} "
                f"BR={base_right} "
                f"FL={front_left} "
                f"FR={front_right}"
            )
        return None

    # 검출된 네 corner와 최종 Junction center를 diagnostic으로 출력
    if ENABLE_SIMULATION_VERBOSE_LOG:
        print(
            "[JunctionDiagonalGeometry] "
            f"BL=({base_left.x:.2f},{base_left.y:.2f}) "
            f"BR=({base_right.x:.2f},{base_right.y:.2f}) "
            f"FL=({front_left.x:.2f},{front_left.y:.2f}) "
            f"FR=({front_right.x:.2f},{front_right.y:.2f}) "
            f"C=({center.x:.2f},{center.y:.2f})"
    )

    # Anchor에서 바라본 Junction center의 local 좌표 반환
    return center






# Corridor Width Estimation
# LiDAR로 측정한 좌·우 side wall 거리를 이용해 현재 corridor 폭을 추정한다.
# Junction opening 등으로 측정값이 비정상적이면 기본 corridor 폭을 사용한다.
# [CURRENT] 측방 거리 합이 유한하고 기준 폭의 75~125%면 그 합을, 아니면
# KNOWN_CORRIDOR_WIDTH를 반환한다. Main Loop의 Backtracking 준비에서 호출.
def estimate_current_corridor_width(
    scan: LidarScan,
) -> float:

    # LiDAR에서 현재 로봇의 좌측/우측 벽까지의 거리 추출
    left_range, right_range = extract_lateral_wall_ranges(scan)

    # 양쪽 모두 실제 side wall로 측정 가능한 유효한 거리인지 확인
    if (
        math.isfinite(left_range)
        and math.isfinite(right_range)
        and left_range < scan.max_range - 1.0
        and right_range < scan.max_range - 1.0
    ):

        # 좌측 벽 거리 + 우측 벽 거리로 현재 corridor 폭 추정
        width = left_range + right_range

        # Junction의 lateral opening을 벽으로 잘못 사용하지 않도록
        # 알려진 corridor 폭의 75~125% 범위에 있는 측정값만 인정
        if (
            0.75 * KNOWN_CORRIDOR_WIDTH
            <= width
            <= 1.25 * KNOWN_CORRIDOR_WIDTH
        ):
            return width

    # 정상적인 좌·우 side wall pair를 얻지 못하면 기본 corridor 폭 사용
    return KNOWN_CORRIDOR_WIDTH





# Outgoing Branch Registration
# LiDAR로 opening 방향을 찾고 → 뒤쪽 parent corridor를 제외하고 → 나머지 opening마다 Branch ID와 입구 geometry를 만드는 함수
# Junction 중앙에서 검출된 LiDAR opening들을 이용해 각 outgoing Branch의 Anchor-local entrance geometry를 생성한다.
# [CURRENT] 중심에서 opening descriptor를 복사하고 후방 180°±45°의 가장
# 가까운 parent 후보를 제외한다. 나머지를 각도순으로 ID 부여하고 기준 폭과
# 깊이로 local 입구 축·접선·끝점을 생성해 list 반환; Main Loop가 등록한다.
def register_outgoing_branches(
    lidar: AnchorLidar, *, junction_id=None, require_parent_opening=False,
) -> list[dict]:

    # 검출된 opening이 없으면 등록할 Branch 없음
    if not lidar.opening_groups:
        return []

    # 현재 Junction에서 검출된 모든 opening 가져오기
    openings = list(lidar.opening_groups)


    # 검출된 opening의 중심각과 angular sector 출력
    if ENABLE_SIMULATION_VERBOSE_LOG:
        print(
            "[CenterOpeningGroups] "
            + " ".join(
                f"center={opening['center_angle']:.1f} "
                f"sector={opening['start_angle']:.1f}~{opening['end_angle']:.1f}"
                for opening in openings
            )
        )

    # Anchor 뒤쪽(180° ±45°) opening을 parent corridor 후보로 탐색
    rear_candidates = [
        opening for opening in openings
        if circular_error(opening["center_angle"], 180.0) <= 45.0
    ]

    # 실제 rear opening이 있으면 180°에 가장 가까운 opening을 parent corridor로 판단하여 제외
    if rear_candidates:
        parent = min(
            rear_candidates,
            key=lambda opening: circular_error(opening["center_angle"], 180.0),
        )
        outgoing_openings = [opening for opening in openings if opening is not parent]

        if ENABLE_SIMULATION_VERBOSE_LOG:
            print(
                "[ParentOpeningDetected] "
                f"center={parent['center_angle']:.1f}"
            )

    # Root Junction처럼 rear opening이 검출되지 않으면 모든 opening을 outgoing으로 유지
    else:
        if require_parent_opening:
            return []
        outgoing_openings = openings
        if ENABLE_SIMULATION_VERBOSE_LOG:
            print("[ParentOpeningNotVisible] keep_all_current_openings=True")

    # Branch ID를 일관되게 부여하기 위해 local bearing 순서로 정렬
    outgoing_openings.sort(
        key=lambda opening: normalize_angle(opening["center_angle"])
    )

    branches: list[dict] = []

    # 각 outgoing opening을 하나의 Branch로 등록
    for index, opening in enumerate(outgoing_openings):
        branch = dict(opening)
        branch["id"] = f"{junction_id}:B{index}" if junction_id is not None else f"B{index}"

        # LiDAR opening center angle로 Branch 진행방향 axis 생성
        center_rad = math.radians(branch["center_angle"])
        axis = pygame.Vector2(
            math.cos(center_rad),
            math.sin(center_rad),
        ).normalize()

        # Branch axis에 수직인 entrance 횡방향 tangent 생성
        tangent = pygame.Vector2(-axis.y, axis.x)

        # Junction 중앙에서 Branch entrance까지의 거리와 entrance 반폭 설정
        half_junction_depth = 0.5 * KNOWN_JUNCTION_DEPTH
        half_corridor_width = 0.5 * KNOWN_CORRIDOR_WIDTH

        # Junction 중앙 기준 Branch entrance 중심 계산
        entrance_midpoint = axis * half_junction_depth

        # entrance 중심에서 tangent 양쪽으로 이동하여 실제 입구 양 끝점 생성
        entrance_a = entrance_midpoint - tangent * half_corridor_width
        entrance_b = entrance_midpoint + tangent * half_corridor_width

        # 생성한 Anchor-local Branch geometry 저장
        branch["branch_axis"] = axis
        branch["entrance_tangent"] = tangent
        branch["entrance_midpoint"] = entrance_midpoint
        branch["entrance_a"] = entrance_a
        branch["entrance_b"] = entrance_b

        # 등록된 Branch entrance geometry 출력
        if ENABLE_SIMULATION_VERBOSE_LOG:
            print(
                "[TrueBranchEntrance] "
                f"id={branch['id']} "
                f"center_angle={branch['center_angle']:.1f} "
                f"A=({entrance_a.x:.2f},{entrance_a.y:.2f}) "
                f"B=({entrance_b.x:.2f},{entrance_b.y:.2f})"
        )

        branches.append(branch)

    # 등록된 모든 outgoing Branch 반환
    return branches



# [UNVERIFIED] 이전 집단 복귀 방향 보조: Anchor scan의 벽점에서 Shepherd
# 주변의 양쪽 평행 벽을 PCA·폭·길이 조건으로 골라 local 통로 축을 반환한다.
# select_best_shepherd_lidar_reference가 호출하며 현재 분산 Following 경로가 아닌
# 이전 Main Loop 분기에 연결되어 있다. 주어진 Coverage에서는 본문 미실행이다.
def estimate_shepherd_corridor_axis(
    scan,
    reference_shepherd_local,
    approximate_return_direction_local,
    corridor_width,
    debug_out=None,
):
    """
    Anchor의 LiDAR 데이터를 이용해 Shepherd가 위치한 통로의 축 방향을 추정합니다.

    입력:
        scan: Anchor의 LiDAR 스캔 데이터
        reference_shepherd_local: Anchor 기준 Shepherd의 상대 위치 (x, y)
        approximate_return_direction_local: 기존 코드와의 호환성을 위해 유지 (실제로 사용하지 않음)
        corridor_width: 예상 통로 너비
        debug_out: 분석용 디버그 정보 저장 딕셔너리 (선택)

    반환:
        axis: 통로의 축 방향을 나타내는 단위벡터
        None: 유효한 양쪽 벽을 찾지 못한 경우

    주의:
        통로 축은 방향성이 없는 축입니다.
        따라서 반환값은 복귀 방향을 의미하지 않으며,
        axis와 -axis는 동일한 통로 축을 나타냅니다.
    """

    # ============================================================
    # 1. 초기화 및 입력값 검사
    # ============================================================

    # 이전에 저장된 디버그 정보 초기화
    if debug_out is not None:
        debug_out.clear()

    # Shepherd 위치가 없거나 통로 너비가 유효하지 않으면 종료
    if reference_shepherd_local is None or corridor_width <= 0:
        return None

    # ============================================================
    # 2. LiDAR 데이터에서 벽의 짧은 선분 추출
    # ============================================================

    # 각 선분의 (중점, 방향 단위벡터)를 저장
    segments = []

    # LiDAR 측정값의 개수
    count = len(scan.ranges)

    for i in range(count):

        # 현재 측정점과 다음 측정점을 연결
        # 마지막 측정점 다음에는 첫 번째 측정점을 사용
        j = (i + 1) % count

        # 두 측정점까지의 거리
        r1, r2 = scan.ranges[i], scan.ranges[j]

        # 유효하지 않거나 최대 측정거리에 가까운 값 제외
        if not (0 < r1 < scan.max_range - 1.0 and
                0 < r2 < scan.max_range - 1.0):
            continue

        # LiDAR 측정 각도를 도(degree)에서 라디안으로 변환
        a1 = math.radians(scan.angles_deg[i])
        a2 = math.radians(scan.angles_deg[j])

        # 극좌표(거리, 각도)를 직교좌표(x, y)로 변환
        # Anchor를 원점으로 하는 로컬 좌표계
        p1 = pygame.Vector2(r1 * math.cos(a1), r1 * math.sin(a1))
        p2 = pygame.Vector2(r2 * math.cos(a2), r2 * math.sin(a2))

        # 두 측정점을 연결하는 벡터
        d = p2 - p1

        # 선분 길이가 너무 짧거나 너무 길면 제외
        # 긴 선분은 벽의 불연속 구간일 가능성이 있으므로 제외
        if not (0.01 < d.length() < corridor_width * 0.2):
            continue

        # 두 측정점의 중간 위치
        midpoint = (p1 + p2) * 0.5

        # Shepherd에서 너무 멀리 떨어진 벽은 제외
        # Shepherd 주변 반경 2 × 통로 너비 이내만 사용
        if (midpoint - reference_shepherd_local).length() > 2.0 * corridor_width:
            continue

        # 선분의 중점과 정규화된 방향벡터 저장
        segments.append((midpoint, d.normalize()))

    # 벽 선분이 10개 미만이면 추정할 데이터가 부족함
    if len(segments) < 10:
        if ENABLE_SIMULATION_VERBOSE_LOG:
            print("[ShepherdCorridorAxis] status=NOT_AVAILABLE reason=FEW_SEGMENTS")
        return None

    # ============================================================
    # 3. 여러 점으로부터 벽의 대표 방향 추정 (PCA 방식)
    # ============================================================

    def fit_axis(points):
        """
        여러 벽 측정점의 분포를 이용해 대표 축 방향을 계산합니다.

        점들이 가장 길게 퍼져 있는 방향을 벽의 방향으로 추정합니다.
        2차원 공분산 행렬의 주축을 구하는 방식입니다.
        """

        # 모든 점의 평균 위치 (중심점)
        center = sum(points, pygame.Vector2()) / len(points)

        # 점들의 분포를 나타내는 값
        xx = xy = yy = 0.0

        for p in points:

            # 중심점 기준 상대 위치
            v = p - center

            # 공분산 행렬에 사용되는 성분 누적
            xx += v.x * v.x
            xy += v.x * v.y
            yy += v.y * v.y

        # 점들이 거의 같은 위치에 모여 있으면
        # 안정적인 방향을 추정하기 어려움
        if xx + yy < 1e-6:
            return None, center

        # 2차원 점 분포의 주축 각도 계산
        theta = 0.5 * math.atan2(2 * xy, xx - yy)

        # 각도를 단위 방향벡터로 변환
        return pygame.Vector2(math.cos(theta), math.sin(theta)), center

    # ============================================================
    # 4. 실제 LiDAR 선분에서 통로 방향 후보 생성
    # ============================================================

    # 후보 방향을 5도 간격으로 묶어 중복을 줄임
    orientation_bins = set()

    for _, tangent in segments:

        # 선분 방향을 각도로 변환
        # 0~180도 범위만 사용 (반대 방향은 같은 축)
        degrees = math.degrees(
            math.atan2(tangent.y, tangent.x)
        ) % 180.0

        # 5도 간격의 방향 구간에 할당
        orientation_bins.add(int(round(degrees / 5.0)) % 36)

    # 가장 적합한 양쪽 벽 후보를 저장할 변수
    best = None

    # 후보 축과 벽 방향 사이의 허용 각도 오차: 18도
    # 벡터 내적을 이용해 평행 여부 판단
    max_angle_deviation = math.cos(math.radians(18.0))

    # ============================================================
    # 5. 각 통로 방향 후보에 대해 Shepherd 양쪽 벽 탐색
    # ============================================================

    for bin_id in sorted(orientation_bins):

        # 현재 후보 방향을 각도로 변환
        theta = math.radians(bin_id * 5.0)

        # 통로의 길이 방향 후보 벡터
        axis = pygame.Vector2(math.cos(theta), math.sin(theta))

        # 통로 길이 방향에 수직인 벡터
        # 양쪽 벽을 구분하는 기준으로 사용
        normal = pygame.Vector2(-axis.y, axis.x)

        # Shepherd 양쪽의 벽 측정점
        left, right = [], []

        for point, tangent in segments:

            # 벽 선분이 통로 후보 방향과 거의 평행한지 검사
            # |내적| >= cos(18도)인 선분만 사용
            if abs(tangent.dot(axis)) < max_angle_deviation:
                continue

            # Shepherd를 기준으로 벽 측정점의 상대 위치
            offset = point - reference_shepherd_local

            # 통로 길이 방향 거리
            longitudinal = offset.dot(axis)

            # 통로 좌우 방향 거리 (부호 포함)
            lateral = offset.dot(normal)

            # Shepherd 기준 앞뒤로 너무 먼 벽 제외
            if abs(longitudinal) > 1.25 * corridor_width:
                continue

            # Shepherd로부터 예상 통로 너비의
            # 20%~85% 범위에 있는 벽만 선택
            if not (0.20 * corridor_width < abs(lateral) < 0.85 * corridor_width):
                continue

            # 수직 방향 거리의 부호로 양쪽 벽 분류
            # left/right는 현재 후보 축 기준의 상대적 구분
            if lateral > 0:
                left.append(point)
            else:
                right.append(point)

        # 양쪽 벽에서 각각 최소 5개의 점이 필요
        if len(left) < 5 or len(right) < 5:
            continue

        # ========================================================
        # 6. 양쪽 벽의 실제 방향을 각각 추정
        # ========================================================

        left_axis, left_center = fit_axis(left)
        right_axis, right_center = fit_axis(right)

        # 어느 한쪽 벽이라도 방향 추정에 실패하면 제외
        if left_axis is None or right_axis is None:
            continue

        # 다음 세 가지 조건 검사:
        # 1) 양쪽 벽의 방향이 서로 거의 평행한가?
        # 2) 왼쪽 벽이 후보 통로 축과 평행한가?
        # 3) 오른쪽 벽이 후보 통로 축과 평행한가?
        #
        # 0.95는 양쪽 벽의 평행성 기준
        # max_angle_deviation은 후보 축과의 허용 오차 기준
        if (abs(left_axis.dot(right_axis)) < 0.95 or
                abs(left_axis.dot(axis)) < max_angle_deviation or
                abs(right_axis.dot(axis)) < max_angle_deviation):
            continue

        # ========================================================
        # 7. 양쪽 벽의 방향을 통일하고 통로 축 보정
        # ========================================================

        # PCA로 추정한 벽 방향은 부호가 반대일 수 있음
        # 따라서 두 벽 모두 후보 통로 축과 같은 방향으로 정렬
        if left_axis.dot(axis) < 0:
            left_axis = -left_axis

        if right_axis.dot(axis) < 0:
            right_axis = -right_axis

        # 두 벽의 방향을 평균하여 최종 통로 축 후보 계산
        refined_axis = (left_axis + right_axis).normalize()

        # 보정된 통로 축에 수직인 방향 계산
        refined_normal = pygame.Vector2(
            -refined_axis.y,
            refined_axis.x,
        )

        # ========================================================
        # 8. Shepherd가 실제로 두 벽 사이에 있는지 검사
        # ========================================================

        # Shepherd 기준 왼쪽 벽 중심까지의 수직 방향 거리
        signed_left = (
            left_center - reference_shepherd_local
        ).dot(refined_normal)

        # Shepherd 기준 오른쪽 벽 중심까지의 수직 방향 거리
        signed_right = (
            right_center - reference_shepherd_local
        ).dot(refined_normal)

        # 두 벽 중심이 Shepherd 기준 같은 쪽에 있으면 제외
        # 서로 반대 부호여야 Shepherd가 두 벽 사이에 있음
        if signed_left * signed_right >= 0:
            continue

        # ========================================================
        # 9. 실제 벽 사이 거리와 예상 통로 너비 비교
        # ========================================================

        # 양쪽 벽 중심 사이의 수직 방향 거리
        width = abs(signed_left - signed_right)

        # 예상 통로 너비와 실제 측정 너비의 상대 오차
        width_error = abs(width - corridor_width) / corridor_width

        # 너비 오차가 20%를 초과하면 잘못된 벽 후보로 판단
        if width_error > 0.20:
            continue

        # ========================================================
        # 10. 양쪽 벽이 충분히 길게 관측되었는지 검사
        # ========================================================

        # 왼쪽 벽 점들이 통로 길이 방향으로 퍼진 범위
        left_span = (
            max(p.dot(refined_axis) for p in left)
            - min(p.dot(refined_axis) for p in left)
        )

        # 오른쪽 벽 점들이 통로 길이 방향으로 퍼진 범위
        right_span = (
            max(p.dot(refined_axis) for p in right)
            - min(p.dot(refined_axis) for p in right)
        )

        # 양쪽 벽 모두 예상 통로 너비의 35% 이상
        # 길이로 관측되어야 유효한 벽으로 인정
        if min(left_span, right_span) < 0.35 * corridor_width:
            continue

        # ========================================================
        # 11. Shepherd가 양쪽 벽의 관측 구간과 겹치는지 검사
        # ========================================================

        # Shepherd 위치를 통로 축에 투영
        ref_projection = reference_shepherd_local.dot(refined_axis)

        # 양쪽 벽 각각에 대해 검사:
        # Shepherd의 길이 방향 위치가 벽의 관측 구간에서
        # 너무 멀리 벗어나 있으면 해당 후보 제외
        # 허용 여유: 통로 너비의 25%
        if any(
            ref_projection
            < min(p.dot(refined_axis) for p in side)
            - 0.25 * corridor_width
            or ref_projection
            > max(p.dot(refined_axis) for p in side)
            + 0.25 * corridor_width
            for side in (left, right)
        ):
            continue

        # ========================================================
        # 12. 양쪽 벽과 Shepherd 사이의 거리 균형 평가
        # ========================================================

        # Shepherd에서 양쪽 벽까지의 거리 차이를 계산
        # 값이 작을수록 Shepherd가 통로 중앙에 가까움
        balance = (
            abs(abs(signed_left) - abs(signed_right))
            / corridor_width
        )

        # ========================================================
        # 13. 가장 적합한 통로 후보 선택
        # ========================================================

        # Python의 튜플 비교는 왼쪽 항목부터 순서대로 진행
        #
        # 우선순위:
        # 1) 통로 너비 오차가 작은 후보
        # 2) Shepherd가 중앙에 가까운 후보
        # 3) 양쪽 벽의 최소 관측 길이가 긴 후보
        # 4) 사용된 벽 측정점이 많은 후보
        #
        # 음수(-)는 값이 클수록 우선하도록 하기 위한 처리
        score = (
            width_error,
            balance,
            -min(left_span, right_span),
            -(len(left) + len(right)),
        )

        # 기존 최적 후보보다 점수가 좋으면 갱신
        if best is None or score < best[0]:
            best = (
                score,
                refined_axis,
                left,
                right,
                width,
                left_span,
                right_span,
            )

    # ============================================================
    # 14. 최종 후보 존재 여부 검사
    # ============================================================

    # 모든 조건을 통과한 양쪽 벽 후보가 없으면 추정 실패
    if best is None:
        if ENABLE_SIMULATION_VERBOSE_LOG:
            print(
                "[ShepherdCorridorAxis] "
                "status=NOT_AVAILABLE reason=NO_VALID_WALL_PAIR"
            )
        return None

    # 가장 적합한 후보의 결과를 꺼냄
    score, axis, left, right, width, left_span, right_span = best

    # ============================================================
    # 15. 디버깅용 정보 저장
    # ============================================================

    if debug_out is not None:

        # 선택된 양쪽 벽의 측정점
        debug_out["left"] = [p.copy() for p in left]
        debug_out["right"] = [p.copy() for p in right]

        # 두 벽의 평행 정도
        # 1에 가까울수록 평행
        debug_out["parallelism"] = abs(
            fit_axis(left)[0].dot(fit_axis(right)[0])
        )

        # 예상 통로 너비 대비 상대 오차
        debug_out["width_error_ratio"] = score[0]

        # 양쪽 벽의 관측 길이
        debug_out["left_span"] = left_span
        debug_out["right_span"] = right_span

    # ============================================================
    # 16. 결과 로그 출력
    # ============================================================

    if ENABLE_SIMULATION_VERBOSE_LOG:
        print(
            "[ShepherdCorridorAxis] status=VALID "
            f"local_axis_yaw={math.degrees(math.atan2(axis.y, axis.x)):.2f} "
            f"width={width:.2f} error_ratio={score[0]:.3f} "
            f"left={len(left)} right={len(right)}"
        )

    # ============================================================
    # 17. 최종 통로 축 방향 반환
    # ============================================================

    # Anchor 로컬 좌표계 기준 통로 축 단위벡터
    # 실제 복귀 이동 방향은 별도로 결정해야 함
    return axis



# [UNVERIFIED] 이전 집단 복귀 분기에서 직접 통신거리·LiDAR 가시성을 만족하는
# Shepherd마다 위 축 추정을 실행하고 폭 오차·평행도·벽 길이 순으로 선정한다.
# (ID, 축, 진단 dict), 실패 시 (None,None,{}) 반환. 해당 Coverage 본문 미실행.
def select_best_shepherd_lidar_reference(
    scan,
    shepherd_positions_local,
    average_return_direction_local,
    corridor_width,
    comm_range,
    visibility_margin,
):
    """
    Anchor의 LiDAR 데이터를 이용해 통로 축 추정에 가장 적합한
    기준 Shepherd를 선택합니다.

    입력:
        scan:
            Anchor의 LiDAR 스캔 데이터

        shepherd_positions_local:
            Shepherd ID와 Anchor 기준 상대 위치를 저장한 딕셔너리
            예: {221: Vector2(10, 5), 222: Vector2(15, 3)}

        average_return_direction_local:
            평균 복귀 방향 벡터
            하위 함수로 전달되지만 현재 통로 축 추정에는 사용되지 않음

        corridor_width:
            예상 통로 너비

        comm_range:
            Anchor의 최대 직접 통신 거리

        visibility_margin:
            LiDAR 거리 비교 시 허용하는 오차 여유

    반환:
        best_id:
            최적 기준 Shepherd의 ID

        best_axis:
            해당 Shepherd 주변에서 추정한 통로 축 방향벡터

        best_debug:
            벽 측정점, 평행도, 너비 오차 등 디버그 정보

        유효한 Shepherd가 없으면 (None, None, {}) 반환
    """

    # ============================================================
    # 1. 최적 Shepherd 선택을 위한 변수 초기화
    # ============================================================

    # 현재까지 선택된 최적 Shepherd ID
    best_id = None

    # 최적 Shepherd 주변에서 추정한 통로 축
    best_axis = None

    # 최적 후보의 LiDAR 벽 추정 정보
    best_debug = None

    # 최적 후보의 평가 점수
    best_score = None

    # ============================================================
    # 2. 모든 Shepherd를 순회하며 후보 평가
    # ============================================================

    # rid: Shepherd ID
    # position: Anchor 기준 Shepherd의 상대 위치 (x, y)
    for rid, position in shepherd_positions_local.items():

        # ========================================================
        # 3. Anchor와 직접 통신 가능한 1-Hop Shepherd인지 확인
        # ========================================================

        # Anchor가 로컬 좌표계의 원점이라고 가정
        # position.length()는 Anchor에서 Shepherd까지의 직선거리
        distance = position.length()

        # 거리가 거의 0이거나 최대 통신 거리를 초과하면 제외
        if distance < 1e-6 or distance > comm_range:
            continue

        # ========================================================
        # 4. LiDAR의 최대 측정 범위에 있는지 확인
        # ========================================================

        # 통신 가능하더라도 LiDAR 측정 범위 밖이면 제외
        if distance > scan.max_range:
            continue

        # ========================================================
        # 5. Shepherd 방향에 해당하는 LiDAR 측정값 탐색
        # ========================================================

        # Anchor에서 Shepherd를 바라보는 방향 계산
        # atan2(y, x): 상대 위치로부터 방향각 계산
        # degrees(): 라디안을 도(degree)로 변환
        bearing = math.degrees(
            math.atan2(position.y, position.x)
        )

        # LiDAR가 측정한 각도 중 Shepherd 방향과
        # 가장 가까운 측정 각도의 인덱스를 찾음
        nearest_index = min(
            range(len(scan.angles_deg)),
            key=lambda i: abs(
                (scan.angles_deg[i] - bearing + 180.0)
                % 360.0 - 180.0
            )
        )

        # 해당 방향에서 LiDAR가 측정한 거리
        measured_range = scan.ranges[nearest_index]

        # ========================================================
        # 6. Anchor와 Shepherd 사이의 가시성 검사
        # ========================================================

        # LiDAR가 측정한 장애물 거리가 Shepherd 거리보다
        # 충분히 짧으면 중간에 벽이 있다고 판단하고 제외
        #
        # visibility_margin은 측정 오차를 허용하기 위한 여유값
        #
        # 예:
        # Shepherd까지 거리 = 15
        # LiDAR 측정 거리 = 10
        # visibility_margin = 1
        #
        # 10 < 15 - 1 이므로 후보 제외
        if measured_range < distance - visibility_margin:
            continue

        # ========================================================
        # 7. 해당 Shepherd 주변의 통로 축 추정
        # ========================================================

        # 현재 후보의 통로 벽 추정 결과를 저장할 딕셔너리
        candidate_debug = {}

        # 기존 함수 호출
        #
        # 해당 Shepherd를 기준으로:
        # 1) LiDAR에서 양쪽 벽 후보 추출
        # 2) 양쪽 벽의 평행성 검사
        # 3) 예상 통로 너비와 비교
        # 4) 통로 축 방향 계산
        axis = estimate_shepherd_corridor_axis(
            scan,
            position,
            average_return_direction_local,
            corridor_width,
            debug_out=candidate_debug,
        )

        # 유효한 양쪽 벽을 찾지 못했다면 해당 Shepherd 제외
        if axis is None:
            continue

        # ========================================================
        # 8. 통로 벽 추정 품질 지표 가져오기
        # ========================================================

        # 양쪽 벽의 평행도
        # 1에 가까울수록 두 벽이 평행함
        parallelism = candidate_debug.get("parallelism")

        # 실제 측정 통로 너비와 예상 너비의 상대 오차
        # 0에 가까울수록 정확함
        width_error = candidate_debug.get("width_error_ratio")

        # 왼쪽 벽이 통로 축 방향으로 관측된 길이
        left_span = candidate_debug.get("left_span")

        # 오른쪽 벽이 통로 축 방향으로 관측된 길이
        right_span = candidate_debug.get("right_span")

        # 필수 평가 지표 중 하나라도 없으면 후보 제외
        if None in (
            parallelism,
            width_error,
            left_span,
            right_span,
        ):
            continue

        # ========================================================
        # 9. Shepherd 후보의 품질 점수 계산
        # ========================================================

        # Python 튜플은 첫 번째 값부터 순서대로 비교
        #
        # 평가 우선순위:
        # 1) width_error: 통로 너비 오차가 작을수록 좋음
        # 2) parallelism: 양쪽 벽의 평행도가 높을수록 좋음
        # 3) min(span): 양쪽 벽 중 짧은 관측 길이가 길수록 좋음
        #
        # 평행도와 관측 길이에 음수를 붙인 이유:
        # score가 작은 후보를 선택하기 때문에
        # 원래 값이 클수록 유리하도록 음수로 변환
        score = (
            width_error,
            -parallelism,
            -min(left_span, right_span),
        )

        # ========================================================
        # 10. 현재 후보의 평가 결과 로그 출력
        # ========================================================

        if ENABLE_SIMULATION_VERBOSE_LOG:
            print(
                "[ShepherdReferenceCandidate] "
                f"id={rid} "
                f"distance={distance:.2f} "
                f"parallelism={parallelism:.3f} "
                f"width_error={width_error:.3f} "
                f"score={score}"
            )

        # ========================================================
        # 11. 기존 최적 후보와 비교하여 갱신
        # ========================================================

        # 아직 최적 후보가 없거나
        # 현재 Shepherd의 점수가 더 좋으면 갱신
        if best_score is None or score < best_score:

            # 현재 후보의 점수 저장
            best_score = score

            # 현재 Shepherd를 최적 기준 로봇으로 선택
            best_id = rid

            # 해당 Shepherd 주변에서 계산한 통로 축 저장
            best_axis = axis

            # 해당 Shepherd의 디버그 정보 저장
            best_debug = candidate_debug

    # ============================================================
    # 12. 유효한 기준 Shepherd가 없을 때
    # ============================================================

    # 모든 Shepherd가 통신 거리, 가시성, 벽 추정 조건 중
    # 하나 이상을 통과하지 못한 경우
    if best_id is None:
        if ENABLE_SIMULATION_VERBOSE_LOG:
            print(
                "[ShepherdReferenceSelection] "
                "status=NOT_AVAILABLE"
            )

        # 기준 Shepherd와 통로 축을 결정하지 못함
        return None, None, {}

    # ============================================================
    # 13. 최종 선택된 Shepherd 결과 출력
    # ============================================================

    if ENABLE_SIMULATION_VERBOSE_LOG:
        print(
            "[ShepherdReferenceSelection] "
            f"status=SELECTED "
            f"id={best_id} "
            f"score={best_score}"
        )

    # ============================================================
    # 14. 최적 Shepherd ID, 통로 축, 디버그 정보 반환
    # ============================================================

    return best_id, best_axis, best_debug
