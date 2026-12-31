# 설정값은 import 시 평가된다. 아래 [CURRENT]는 현재 Main Loop 경로의 정적
# 참조, [SHARED]는 현재 및 다른 단계의 공통 참조, [UNVERIFIED]는 기존 분기
# 또는 현재 사용 연결이 확인되지 않은 설정이다. 정의 실행/Import는 소비 증거가
# 아니며 Coverage 100%는 모든 설정의 실행 경로 사용을 뜻하지 않는다.
#
# 길이 배율 S=map_geometry.SIMULATION_LENGTH_SCALE=0.576, MAP_SCALE=0.288,
# 기준 통로 폭 W=27.072. 길이·속도는 별도 명시가 없으면 시뮬레이터 거리 및
# 거리/초, 각도는 도, 시간은 초이며 실제 SI 환산은 코드에서 확인되지 않는다.
# 매개변수가 커질 때의 영향은 조건을 통과하는 범위 또는 계산 상한의 변화이며
# 전체 시뮬레이션 결과의 단조 증가를 보장하지 않는다. dt는 속도·위치 적분과
# 회전 상한에 곱해진다. 이 파일에 없는 로봇 수·반경·SPH 상수와 timeout은
# final_pdfs.main이 설정한다: count=300, radius=0.8S=0.4608, h=18S=10.368,
# COMM_RANGE=24S=13.824, 기준 밀도=0.025, timeout=0.5초. Sensing range와
# COMM_RANGE는 별개 설정이다. 고정 timestep은 HEADLESS에서 1/FPS 후 8분할된다.
#
# 아래 DEAD_END 관련 다섯 값은 environment의 import 시점 ROBOT_RADIUS와
# GRID_SPACING으로 한 번 계산된다. final_pdfs의 이후 반경·간격 재할당이 이 값들을
# 재계산하지 않는다. 현재 Main Loop에서 해당 값의 직접 참조는 확인되지 않았다.
#
# 참조 약어: P=perception, A=anchor_control, F=following_control,
# B=backtracking_shepherd, I=initial_shepherd, M=final_pdfs.main,
# R=single_junction_sph_dfs_environment.Robot, D=dfs_logic, G=geometry.
#
# [CURRENT] LIDAR_RAYS: 360개, P.AnchorLidar의 균등 각도 ray 수; 증가 시 각해상도 증가.
# [SHARED] LIDAR_MAX_RANGE: 150S=86.4, P.scan 거리 상한·T 상한·D Marker 범위.
# [CURRENT] ANCHOR_ROBOT_SENSING_RANGE: 150S=86.4, M의 Anchor 주변 관측 반경.
# [CURRENT] ROBOT_SENSING_RANGE: 24S=13.824, M의 개별 관측 반경; 통신 반경과 별개.
# [SHARED] FOLLOWING_GAIN: 2 1/s, F에서 v=K(d-d_target)방향의 비례 이득.
# [SHARED] FOLLOWING_TARGET_DISTANCE: 4S=2.304, F의 목표 중심 간 거리.
# [SHARED] FOLLOWING_MAX_SPEED: 11S=6.336 거리/초, F 추종/결합 상한 및 보정 기준.
# [SHARED] BACKTRACK_ANCHOR_FORWARD_SPEED: 13.824 거리/초, Anchor Backtracking 전진 상한.
# [SHARED] FOLLOWING_EPSILON: 1e-6 거리, F의 영거리 방향 정규화 회피 임계값.
# [CURRENT] SHEPHERD_LOCAL_SPH_DENSITY_RATIO: 1.2, R.update_local_sph에서
# local_density/reference_density가 이 값보다 클 때 보정 활성화.
#
# [SHARED] W_TAU_NOISE_FRACTION: 0.05, P threshold 상한과 TAU 계산에 사용.
# [CURRENT] W_TAU_ALPHA: 0.30, P의 T=lower+alpha(upper-lower) 보간 비율.
# [CURRENT] ADAPTIVE_W_MARGIN_RATIO: 0.05, P의 lower=W(1+margin) 여유 비율.
# [SHARED] W_TAU_MERGE_GAP_DEG: 3도, STATIONARY_ASSOCIATION_TOLERANCE의 입력.
# [SHARED] W_TAU_MIN_OPENING_WIDTH_DEG: 5도, 동일 association 허용각의 입력.
# 위 두 상수는 현재 P의 Opening grouping 자체에서 직접 참조되지 않는다.
# [UNVERIFIED] W_TAU_BOUNDARY_SEARCH_DEG=6도, W_TAU_GRADIENT_MAD_SCALE=4,
# W_TAU_MIN_GRADIENT_THRESHOLD=0.05: 현재 modules Python의 직접 읽기 미확인.
# P의 현재 경계 탐색은 상수가 아닌 ±6 index를 사용한다.
# [CURRENT] ANCHOR_YAW_DEG=-90도, M의 초기 heading.
# [SHARED] ANCHOR_FORWARD_SPEED=24S=13.824 거리/초, A의 통로/탐색 전진 기준.
# [CURRENT] ANCHOR_CENTERING_SPEED=48S=27.648 거리/초, A의 중심 전후 속도 상한.
# [CURRENT] ANCHOR_BRANCH_ENTRY_MARGIN=5S=2.88, M의 Branch 진입 거리 여유.
# [SHARED] ANCHOR_LATERAL_GAIN=0.8 1/s, A의 좌우 거리차→횡속도 이득.
# [SHARED] ANCHOR_MAX_LATERAL_SPEED=6S=3.456 거리/초, A의 통로 횡속도 상한.
# [CURRENT] ANCHOR_CENTER_MAX_LATERAL_SPEED=10S=5.76 거리/초, 중심 이동 횡상한.
# [CURRENT] ANCHOR_LOCAL_CENTER_GAIN=7 1/s, A의 목표 중심 오차→속도 이득.
# [CURRENT] ANCHOR_LOCAL_CENTER_TOLERANCE=1S=0.576, 중심 도착 거리 허용치.
# [CURRENT] ANCHOR_CENTER_STABLE_SCANS=3, M의 중심 도착 연속 확인 횟수.
# [CURRENT] ANCHOR_ENTRANCE_STATIONARY_SCANS=5, M의 중심 목표 표본 수 기준.
# [CURRENT] LATERAL_BASELINE_SAMPLES=10, P의 좌우 baseline 중앙값 표본 수.
# [SHARED] TAU=86.4×0.05=4.32 거리, 입구 jump 임계값 계산에 사용.
# [CURRENT] LATERAL_RANGE_JUMP_THRESHOLD=2×TAU=8.64 거리, P 양쪽 변화 임계값.
# [CURRENT] STATIONARY_MIN_PERSISTENT_OBSERVATIONS=24회, P track 최소 관측 수.
# [CURRENT] STATIONARY_PERSISTENCE_RATIO=0.60, P track 관측 횟수/전체 sample 하한.
# [CURRENT] STATIONARY_ASSOCIATION_TOLERANCE_DEG=max(2×3,5)=6도, P track 매칭.
# [CURRENT] ANCHOR_TARGET_SAMPLE_TOLERANCE=2S=1.152 거리, M의 중심 표본 안정성.
# [UNVERIFIED] FRONT_OPENING_MAX_ABS_ANGLE=45도, 현재 modules 직접 읽기 미확인.
# [UNVERIFIED] FINAL_SIDE_MERGE_STABLE_SCANS=8, FINAL_BASE_RETURN_STABLE_SCANS=8:
# M의 기존 최종 복귀 연속 frame 기준; 현재 분산 active에서 연결은 미확인.
#
# [CURRENT] ANCHOR_EXPLORE_HALF_FOV_DEG=90도, P free-gap 탐색 반각.
# [SHARED] ANCHOR_TRAVERSABLE_RANGE=0.6W=16.2432, P gap 및 A 전진 판정 거리.
# [CURRENT] ANCHOR_MIN_FREE_GAP_WIDTH_DEG=12도, P의 유효 gap 최소 각폭.
# [SHARED] ANCHOR_MAX_TURN_RATE_DEG=140도/초, A의 회전량 상한=값×dt.
# [CURRENT] ANCHOR_MIN_EXPLORE_SPEED=3S=1.728 거리/초, A gap 속도 보간 하한.
# [CURRENT] DEAD_END_CONFIRM_FRAMES=3, 동일한 LiDAR 끝 벽 형상 연속 확인 기준.
# [CURRENT] ANCHOR_FRONT_TARGET_GAP_ROWS=2, A의 목표 선두 간격 배수.
# [CURRENT] ANCHOR_FRONT_GAP_GAIN=1.5 1/s, A의 선두 간격 오차 속도 보정.
# [CURRENT] ANCHOR_FRONT_LATERAL_MARGIN_ROWS=1, A의 후보 횡폭 여유 배수.
# [CURRENT] ANCHOR_FRONT_OBSERVATION_HOPS=2, A의 후보 깊이=값×COMM_RANGE.
# [CURRENT] MARKER_DETECTION_RANGE=LIDAR_MAX_RANGE=86.4 거리, D Marker 거리 상한.
# [CURRENT] MARKER_HALF_ANGLE_DEG=20도, D의 Marker 전방 반시야각.
# [CURRENT] MARKER_LINE_OF_SIGHT_MARGIN=2S=1.152 거리, D의 벽 가시성 여유.
# [CURRENT] MARKER_ACTIVATION_DISTANCE=W=27.072 거리, M의 Marker 탐지 활성 odometry.
#
# [UNVERIFIED] BACKTRACK_SHEPHERD_SPACING_RATIO=1, B의 이전 대형 간격 배수.
# [UNVERIFIED] SHEPHERD_CONTROL_FORM/ALIGNING/PUSH/CORNER_HOLD/LOCAL_SPH/FAULT:
# 해당 문자열 상수는 modules에서 직접 읽는 곳이 확인되지 않았다. 동일 문자열을
# 리터럴로 비교하는 다른 코드는 존재하므로 문자열 상태 자체가 미사용이라는 뜻은 아니다.
# [UNVERIFIED] ENABLE_DYNAMIC_RECRUITMENT=True: M의 이전 중앙 동적 모집 분기 조건.
# [UNVERIFIED] BACKTRACK_INITIAL_HOPS=2: 직접 읽기 미확인; 현재 최대 Hop과 다르다.
# [UNVERIFIED] BACKTRACK_CORNER_MIN_TURN_DEG=30, EXIT_ANGLE_DEG=12도: A의 이전
# 코너 감지/재획득 임계값. EXIT_STABLE_SCANS=3은 직접 읽기 미확인.
# [UNVERIFIED] BACKTRACK_PUSH_SPEED_RATIO=0.65, WALL_DETACH_SPEED_RATIO=0.35,
# CONTACT_ACCEL_RATIO=2.5: B의 기존 PUSH·벽 이탈·접촉 가속도 배수.
# [UNVERIFIED] SHEPHERD_SPH_EQUILIBRIUM_NEIGHBORS=2 및 SUPPORT_RADIUS_RATIO=3:
# B의 이전 Shepherd 전용 기준 밀도 및 smoothing 반경 계산에 사용.
# [SHARED] SHEPHERD_SPH_GAIN=1, SHEPHERD_SPH_DAMPING=4 1/s,
# SHEPHERD_SPH_MAX_CORRECTION_RATIO=0.35: R.update_local_sph와 B의 기존 복구가
# 사용. 현재 보정 속도 상한은 0.35×FOLLOWING_MAX_SPEED=2.2176 거리/초.
#
# [UNVERIFIED] BACKTRACK_DEAD_END_ONE_HOP_DEPTH, BACKTRACK_DEAD_END_GAP_TOLERANCE,
# BACKTRACK_DEAD_END_WALL_HOPS=1, BACKTRACK_WALL_SEED_GAP, BACKTRACK_WALL_HOP_RADIUS:
# 아래 수식대로 import 시 정의되지만 현재 modules 직접 읽기는 확인되지 않았다.
# [UNVERIFIED] BACKTRACK_REVERSE_SPEED_THRESHOLD=0.5S=0.288 거리/초,
# BACKTRACK_REVERSE_RATIO_THRESHOLD=0.60, BACKTRACK_REVERSE_MIN_ROBOTS=8,
# BACKTRACK_REVERSE_STABLE_SCANS=3, SWARM_RETURN_STABLE_SCANS=3,
# BACKTRACK_FLOW_EVAL_HOPS=3: B/M의 이전 역류·복귀 조건과 깊이 배수다.
# [SHARED] ENTRANCE_CAPTURE_MARGIN=2S=1.152 거리, I 후보 횡범위 및 B 복귀 margin.
# [CURRENT] ENTRANCE_DEPTH_CAPTURE_MARGIN=5S=2.88 거리, I 후보 입구 깊이 여유.
# [CURRENT] INITIAL_SHEPHERD_HOPS=3, I의 seed 기준 최대 확장 Hop 수; 최종 봉쇄
# 판정은 별도의 투영 최대 gap이며 required_hop_ready는 그 조건에 사용되지 않는다.
# [UNVERIFIED] INITIAL_SHEPHERD_FRONT_BAND_ROWS=1.5,
# INITIAL_SHEPHERD_HOP_DEPTH_TOLERANCE_RATIO=0.5, FRONT_EDGE_SEARCH_DEG=60도,
# FRONT_MOUTH_WIDTH_MIN_RATIO=0.65, FRONT_MOUTH_WIDTH_MAX_RATIO=1.35,
# FRONT_MOUTH_LATERAL_TOLERANCE=0.35W=9.4752: modules 직접 읽기 미확인.
# [SHARED] ROBOT_DRAW_RADIUS=2 및 WALL_DRAW_WIDTH=2 pixel, rendering과 다음 값 사용.
# [SHARED] WALL_CONTACT_RADIUS=3 pixel, G의 벽 검사 및 I의 Guard 투영 반경 등에 사용;
# runtime ROBOT_RADIUS=0.4608과 별개이며 두 값의 최댓값을 쓰는 곳이 있다.
# [CURRENT] MOTION_HISTORY_FRAMES=15 frame, M의 이동 이력 deque 길이.
# [UNVERIFIED] MOTION_MIN_DISPLACEMENT=1e-4 거리, modules 직접 읽기 미확인.
# [UNVERIFIED] BACKTRACK_HOP_POLICY='FIXED', BACKTRACK_MAX_HOPS=4: M의 이전
# adaptive 모집 분기; 현재 분산 FSM과는 별개다.
# [SHARED] BACKTRACK_FIXED_HOPS=4: M의 distributed_max_hop과 이전 모집에 재사용.
# [UNVERIFIED] SHEPHERD_MAX_TURN_RATE_DEG=140도/초와
# HEADING_ALIGN_TOLERANCE_DEG=2도: M의 이전 heading alignment 분기.
# Parent 선택 순위·상대 자세 계산에는 이 파일의 별도 임계값이 없고 코드 조건을 쓴다.

import pygame_simulator.modules.single_junction_sph_dfs_environment as environment

from .map_geometry import (
    SIMULATION_LENGTH_SCALE,
    KNOWN_CORRIDOR_WIDTH,
)


# Console output only. The summary interval is measured in simulation seconds.
ENABLE_SIMULATION_EVENT_LOG = True
ENABLE_SIMULATION_SUMMARY_LOG = True
ENABLE_SIMULATION_VERBOSE_LOG = False
SIMULATION_SUMMARY_INTERVAL = 1.0

# Optional broad phase for existing full scans over stationary position snapshots.
ENABLE_SPATIAL_HASH_GRID = False

# The Anchor has the same 360-degree ray sensor used by the LiDAR reference
# simulation.  Only the Anchor owns this long-range sensor.
LIDAR_RAYS = 360
LIDAR_MAX_RANGE = 150.0 * SIMULATION_LENGTH_SCALE

# =========================================================
# Individual Robot Sensing
# =========================================================

# Anchor의 주변 로봇 관측 범위
ANCHOR_ROBOT_SENSING_RANGE = (
    150.0 * SIMULATION_LENGTH_SCALE
)

# NORMAL / SHEPHERD 공통 관측 범위
ROBOT_SENSING_RANGE = (
    24.0 * SIMULATION_LENGTH_SCALE
)

# Short-range 360° static-obstacle sensing for every robot role.  The live
# Main Loop configures COMM_RANGE to the same 24S value, so this is the
# requested initial 50% of communication range without changing either the
# existing robot sensing range or communication range.
LOCAL_OBSTACLE_SENSING_RANGE = 0.5 * ROBOT_SENSING_RANGE

# =========================================================
# Individual Following Control
# =========================================================

# 거리 오차에 대한 비례 제어 Gain (1/s)
FOLLOWING_GAIN = 2.0

# 추종 대상과 유지할 목표 중심 간 거리
FOLLOWING_TARGET_DISTANCE = (
    4.0 * SIMULATION_LENGTH_SCALE
)

# Shepherd 최대 추종 속도
FOLLOWING_MAX_SPEED = (
    11.0 * SIMULATION_LENGTH_SCALE
)

# 0으로 나누는 문제 방지
FOLLOWING_EPSILON = 1e-6

# =========================================================
# Shepherd Local SPH Activation
# =========================================================

# 국소 밀도 기반 SPH 활성화 임계값
# 초기 실험값: 기준 밀도의 120%
SHEPHERD_LOCAL_SPH_DENSITY_RATIO = 1.2




W_TAU_NOISE_FRACTION = 0.05
W_TAU_ALPHA = 0.30
ADAPTIVE_W_MARGIN_RATIO = 0.05
W_TAU_MERGE_GAP_DEG = 3.0
W_TAU_MIN_OPENING_WIDTH_DEG = 5.0
W_TAU_BOUNDARY_SEARCH_DEG = 6.0
W_TAU_GRADIENT_MAD_SCALE = 4.0
W_TAU_MIN_GRADIENT_THRESHOLD = 0.05
ANCHOR_YAW_DEG = -90.0
ANCHOR_FORWARD_SPEED = 24.0 * SIMULATION_LENGTH_SCALE
BACKTRACK_ANCHOR_FORWARD_SPEED = ANCHOR_FORWARD_SPEED

# Dynamic Spanning Tree followers and the moving Global Root have separate caps.
RECOVERY_MAX_SPEED_RATIO = 1.25
RECOVERY_MAX_SPEED = ANCHOR_FORWARD_SPEED * RECOVERY_MAX_SPEED_RATIO
GLOBAL_RECOVERY_ANCHOR_MAX_SPEED = ANCHOR_FORWARD_SPEED

# Junction center로 들어가는 최대 전후 속도
ANCHOR_CENTERING_SPEED = 48.0 * SIMULATION_LENGTH_SCALE

ANCHOR_BRANCH_ENTRY_MARGIN = 5.0 * SIMULATION_LENGTH_SCALE

# Base corridor 추종용
ANCHOR_LATERAL_GAIN = 0.8
ANCHOR_MAX_LATERAL_SPEED = 6.0 * SIMULATION_LENGTH_SCALE

# Junction center 이동에서만 사용할 lateral limit
ANCHOR_CENTER_MAX_LATERAL_SPEED = 10.0 * SIMULATION_LENGTH_SCALE

# Junction center로 접근할 때 local position error gain
ANCHOR_LOCAL_CENTER_GAIN = 7.0

ANCHOR_LOCAL_CENTER_TOLERANCE = 1.00 * SIMULATION_LENGTH_SCALE
ANCHOR_CENTER_STABLE_SCANS = 3


ANCHOR_ENTRANCE_STATIONARY_SCANS = 5
LATERAL_BASELINE_SAMPLES = 10
TAU = LIDAR_MAX_RANGE * W_TAU_NOISE_FRACTION
LATERAL_RANGE_JUMP_THRESHOLD = 2.0 * TAU
STATIONARY_MIN_PERSISTENT_OBSERVATIONS = 24
STATIONARY_PERSISTENCE_RATIO = 0.60
STATIONARY_ASSOCIATION_TOLERANCE_DEG = max(
    2.0 * W_TAU_MERGE_GAP_DEG,
    W_TAU_MIN_OPENING_WIDTH_DEG,
)
ANCHOR_TARGET_SAMPLE_TOLERANCE = 2.0 * SIMULATION_LENGTH_SCALE
FRONT_OPENING_MAX_ABS_ANGLE = 45.0

FINAL_SIDE_MERGE_STABLE_SCANS = 8
FINAL_BASE_RETURN_STABLE_SCANS = 8

# =========================================================
# Anchor branch exploration
# =========================================================

ANCHOR_EXPLORE_HALF_FOV_DEG = 90.0

# 단순히 옆 벽까지 보이는 정도는 free path로 인정하지 않는다.
# corridor width의 60% 이상 열린 방향만 진행 가능한 gap으로 본다.
ANCHOR_TRAVERSABLE_RANGE = (
    0.60 * KNOWN_CORRIDOR_WIDTH
)

ANCHOR_MIN_FREE_GAP_WIDTH_DEG = 12.0

ANCHOR_MAX_TURN_RATE_DEG = 140.0

ANCHOR_MIN_EXPLORE_SPEED = 3.0 * SIMULATION_LENGTH_SCALE

DEAD_END_CONFIRM_FRAMES = 3

# Dead-end fitting uses raw ray spacing and the nominal corridor cross-section.
# Keep the corner tolerance smaller than the wall-contact radius. The opening
# margin is half a map pixel per side, in addition to the physical radius.
DEAD_END_LINE_TOLERANCE = 0.025 * KNOWN_CORRIDOR_WIDTH
DEAD_END_CORNER_TOLERANCE = 0.06 * KNOWN_CORRIDOR_WIDTH
DEAD_END_MIN_WALL_SUPPORT = 0.25 * KNOWN_CORRIDOR_WIDTH
DEAD_END_OPENING_MARGIN = 0.5
DEAD_END_CORRIDOR_WIDTH_RATIO = (0.65, 1.35)
DEAD_END_SIDE_HEADING_TOLERANCE_DEG = 25.0
DEAD_END_SIDE_PARALLEL_TOLERANCE_DEG = 8.0
DEAD_END_FRONT_TILT_TOLERANCE_DEG = 15.0
DEAD_END_SAME_WALL_HEADING_TOLERANCE_DEG = 5.0
DEAD_END_MAX_ANGULAR_GAP_STEPS = 1.5
DEAD_END_WALL_SAMPLE_SPACING_FACTOR = 3.0

# =========================================================
# Anchor - swarm front following during branch exploration
# =========================================================

# Anchor가 가장 앞선 NORMAL보다
# 몇 GRID_SPACING 앞에 있도록 할 것인지.
ANCHOR_FRONT_TARGET_GAP_ROWS = 2.0

# 거리 오차를 Anchor 속도 보정으로 바꾸는 gain.
ANCHOR_FRONT_GAP_GAIN = 1.5

# 현재 Branch corridor로 볼 lateral 범위.
ANCHOR_FRONT_LATERAL_MARGIN_ROWS = 1.0

# 너무 멀리 있는 robot은 현재 front 후보에서 제외.
ANCHOR_FRONT_OBSERVATION_HOPS = 2.0

# =========================================================
# Marker detection
# =========================================================

MARKER_DETECTION_RANGE = (
    LIDAR_MAX_RANGE
)

MARKER_HALF_ANGLE_DEG = 20.0

MARKER_LINE_OF_SIGHT_MARGIN = 2.0 * SIMULATION_LENGTH_SCALE

# Branch 탐색 시작 직후 Root Junction의 sibling Marker를
# 잘못 보는 것을 막기 위한 local-odometry activation distance.
MARKER_ACTIVATION_DISTANCE = (
    1.0 * KNOWN_CORRIDOR_WIDTH
)

# =========================================================
# Backtracking Shepherd
# =========================================================

# Shepherd chain에서 이웃 로봇 사이의 목표 간격.
# world 좌표 target이 아니라 robot-to-robot relative spacing.
BACKTRACK_SHEPHERD_SPACING_RATIO = 1.0


# =========================================================
# Backtracking Shepherd - Individual Control States
# =========================================================

SHEPHERD_CONTROL_FORM = "FORM"
SHEPHERD_CONTROL_ALIGNING = "ALIGNING"
SHEPHERD_CONTROL_PUSH = "PUSH"
SHEPHERD_CONTROL_CORNER_HOLD = "CORNER_HOLD"
SHEPHERD_CONTROL_LOCAL_SPH = "LOCAL_SPH_RECOVERY"
SHEPHERD_CONTROL_FAULT = "FAULT"


# ==========================================
# Dynamic Backtracking Shepherd Recruitment
# ==========================================

# Dynamic Recruitment 활성화 여부
ENABLE_DYNAMIC_RECRUITMENT = True

# 기존 Backtracking 초기 모집 Hop 수
BACKTRACK_INITIAL_HOPS = 2



# Anchor-Centric Backtracking:
# FORM -> HEADING_ALIGN -> PUSH
# -> CORNER_GATHER -> CORNER_HEADING_ALIGN
# -> NEW_CORRIDOR_PUSH -> repeat
#
# LOCAL_SPH_RECOVERY:
# Individual recovery during PUSH or CORNER_GATHER



# 현재 return 방향 정면이 막히고,
# free gap이 이 각도 이상 옆으로 꺾이면 corner로 본다.
BACKTRACK_CORNER_MIN_TURN_DEG = 30.0

# 코너를 돈 뒤 새 corridor와 거의 정렬되었다고 보는 각도
BACKTRACK_CORNER_EXIT_ANGLE_DEG = 12.0

# 몇 frame 연속 새 corridor가 안정적으로 보여야
# 새 Shepherd 모집을 시작할지
BACKTRACK_CORNER_EXIT_STABLE_SCANS = 3

# 기존보다 강하게 밀기
BACKTRACK_PUSH_SPEED_RATIO = 0.65  # SPH 보정용 속도 여유 확보 (초기 실험값)
# Shepherd cohort가 wall 때문에 return 방향으로 진행할 수 없을 때
# 전체 topology를 유지한 채 lateral 방향으로 이동하는 속도.
BACKTRACK_WALL_DETACH_SPEED_RATIO = 0.35

# Shepherd motor drive가 NORMAL과 실제 접촉했을 때
# 전달되는 물리적 contact acceleration의 최대 비율.
#
# NORMAL에게 Junction 방향 goal force를 주는 것이 아니라
# robot-to-robot collision response이다.
BACKTRACK_CONTACT_ACCEL_RATIO = 2.5



# =========================================================
# Shepherd density-equilibrium SPH (PUSH 전용, 초기 실험값)
# =========================================================
# 목표 근접 이웃 2대(선형 분포 근사): 배치 자체를 강제하지 않음
SHEPHERD_SPH_EQUILIBRIUM_NEIGHBORS = 2
# SPH 영향 반경 = 목표 로봇 간격의 3배 (NORMAL의 SPH와 독립)
SHEPHERD_SPH_SUPPORT_RADIUS_RATIO = 3.0
# Signed pressure 적분 강도
SHEPHERD_SPH_GAIN = 1.0
# 속도 보정 감쇠 계수 [1/s]
SHEPHERD_SPH_DAMPING = 4.0
# SPH 속도 보정 상한 = 기준 최대 속도의 35%
SHEPHERD_SPH_MAX_CORRECTION_RATIO = 0.35


# =========================================================
# Dead-end wall Shepherd
# =========================================================

# Dead-end wall에서 첫 번째 robot layer로 인정할 깊이.
# wall과 거의 붙어 있는 한 층만 사용.
BACKTRACK_DEAD_END_ONE_HOP_DEPTH = (
    environment.ROBOT_RADIUS
    + 0.5 * environment.GRID_SPACING
)

# WL~WR coverage에서 허용할 아주 작은 수치 오차.
BACKTRACK_DEAD_END_GAP_TOLERANCE = (
    0.25 * environment.ROBOT_RADIUS
)

# =========================================================
# Dead-end wall based Shepherd recruitment
# =========================================================

# wall-contact seed에서 몇 robot-hop까지 Shepherd로 포함할지.
#
# 1:
#   wall 바로 앞 layer + 그 뒤 1-hop
#
# 2:
#   wall 바로 앞 layer + 1-hop + 2-hop
#
# 우선 1로 시작.
BACKTRACK_DEAD_END_WALL_HOPS = 1

# LiDAR wall과 robot center 사이의 여유가
# 이 정도 이내이면 wall-contact seed로 본다.
BACKTRACK_WALL_SEED_GAP = (
    environment.ROBOT_RADIUS
    + 1.0 * environment.GRID_SPACING
)

# robot-hop 판정용 물리적 이웃 거리.
# COMM_RANGE 전체를 쓰지 않는다.
BACKTRACK_WALL_HOP_RADIUS = max(
    2.2 * environment.ROBOT_RADIUS,
    1.6 * environment.GRID_SPACING,
)

# =========================================================
# Pressure Push -> Flow Backtracking transition
# =========================================================

# NORMAL robot이 Junction 방향으로 실제 이동한다고
# 인정할 최소 Anchor-local reverse speed.
#
# Anchor-local:
# +x = 탐색 진행방향
# -x = Junction 복귀방향
BACKTRACK_REVERSE_SPEED_THRESHOLD = 0.5 * SIMULATION_LENGTH_SCALE

# 평가 대상 NORMAL 중 이 비율 이상이
# 실제 Junction 방향으로 움직여야 reverse flow 인정.
BACKTRACK_REVERSE_RATIO_THRESHOLD = 0.60

# 너무 적은 robot만 보고 flow라고 판단하지 않도록
# 최소 평가 robot 수.
BACKTRACK_REVERSE_MIN_ROBOTS = 8

# reverse flow가 연속 몇 frame 유지되어야
# FLOW_BACKTRACK으로 넘어가는지.
BACKTRACK_REVERSE_STABLE_SCANS = 3

SWARM_RETURN_STABLE_SCANS = 3

# Shepherd wall 뒤쪽 몇 communication range까지
# reverse-flow 평가 대상으로 볼 것인지.
BACKTRACK_FLOW_EVAL_HOPS = 3.0

# Initial Shepherd formation
ENTRANCE_CAPTURE_MARGIN = 2.0 * SIMULATION_LENGTH_SCALE

# Branch entrance보다 Junction 쪽에서
# 얼마나 일찍 Initial Shepherd로 인정할지
ENTRANCE_DEPTH_CAPTURE_MARGIN = (
    5.0 * SIMULATION_LENGTH_SCALE
)

INITIAL_SHEPHERD_HOPS = 3
ENABLE_PROGRESSIVE_INITIAL_SHEPHERD_FORMATION = True

# Initial Junction Shepherd coverage tolerances, in robot diameters.
INITIAL_SHEPHERD_INTERNAL_GAP_FACTOR = 1.0
INITIAL_SHEPHERD_EDGE_GAP_FACTOR = 1.2

# Branch 안으로 가장 멀리 팽창한 front edge를
# 한 개의 seed layer로 묶을 depth band.
# staggered arrangement를 고려해 약 1.5 row 사용.
INITIAL_SHEPHERD_FRONT_BAND_ROWS = 1.5

INITIAL_SHEPHERD_HOP_DEPTH_TOLERANCE_RATIO = 0.5

FRONT_EDGE_SEARCH_DEG = 60.0
FRONT_MOUTH_WIDTH_MIN_RATIO = 0.65
FRONT_MOUTH_WIDTH_MAX_RATIO = 1.35
FRONT_MOUTH_LATERAL_TOLERANCE = KNOWN_CORRIDOR_WIDTH * 0.35

ROBOT_DRAW_RADIUS = 2
WALL_DRAW_WIDTH = 2
WALL_CONTACT_RADIUS = (
    ROBOT_DRAW_RADIUS
    + WALL_DRAW_WIDTH / 2.0
)

MOTION_HISTORY_FRAMES = 15
MOTION_MIN_DISPLACEMENT = 1e-4

# Anchor-rooted Adaptive k-Hop Recruitment

# FIXED / INVERSE / PROPORTIONAL
BACKTRACK_HOP_POLICY = "FIXED"

BACKTRACK_FIXED_HOPS = 4
BACKTRACK_MAX_HOPS = 4



# Simulated Shepherd yaw servo; tune by experiment.
SHEPHERD_MAX_TURN_RATE_DEG = ANCHOR_MAX_TURN_RATE_DEG
HEADING_ALIGN_TOLERANCE_DEG = 2.0


# =========================================================
# DMLST Backtracking Configuration
# =========================================================

# 선택적 DMLST 경로는 검증된 participant scope에서만 동적 Tree와 Leaf
# Mid-angle 물리 적분을 실행한다. UNVERIFIED_SCOPE에서는 Recovery로 전환하지 않는다.
ENABLE_DMLST_BACKTRACKING = True

# Centralized BFS remains the active Recovery experiment.
ENABLE_CENTRALIZED_BFS_RECOVERY = True
# With centralized Recovery enabled, opt in to maintaining a constraint tree.
ENABLE_DYNAMIC_SPANNING_TREE_RECOVERY = True
# Rank Branch Recovery parents by measured Marker-rooted BFS hop and local distance.
ENABLE_HOP_DISTANCE_PARENT_SELECTION = True
# Optional comparison mode; False permits connected internal and leaf nodes.
CENTRALIZED_BFS_LEAF_ONLY = False

# Recovery Filter는 기존 DMLST 복귀 경로와 분리된 선택 기능이다. 기본값을
# 비활성으로 두어 비교 실험 시 기존 알고리즘의 동작을 그대로 재현한다.
ENABLE_RECOVERY_FILTER = True
# Filter가 recovery 후보를 유지하기 위해 요구하는 최소 신뢰도와 유지 시간(초).
RECOVERY_FILTER_MIN_CONFIDENCE = 0.55
RECOVERY_FILTER_STABLE_TIME = 0.5
# Marker-rooted Filter Formation에 허용하는 최대 통신 Hop 수.
# Use the two-hop formation path; set to 1 to select the legacy one-hop path.
RECOVERY_FILTER_MAX_HOPS = 2
# Marker-local Filter Formation FSM.  These values govern only the
# post-Marker-detection Formation attempt, never Branch exploration.
RECOVERY_FILTER_FORMATION_TIMEOUT = 5.0
RECOVERY_FILTER_STABLE_ROUNDS = 3
RECOVERY_FILTER_FORMATION_MAX_RETRIES = 3
# Recovery-target/recruitment state is session-scoped.  Algorithms consuming
# these values are intentionally added in later steps.
RECOVERY_RECRUITMENT_MAX_HOPS = 8
RECOVERY_JUNCTION_ARRIVAL_RADIUS_FACTOR = 2.2
# Anchor가 Recovery Marking Message(RMM)를 직접 송신하는 최소 주기(초).
RECOVERY_MARKING_BROADCAST_INTERVAL = 0.1
# Recovery Start Message(RSM)의 직접 재전송 간격과 최대 송신 횟수.
RECOVERY_START_BROADCAST_INTERVAL = 0.1
RECOVERY_START_MAX_RETRANSMISSIONS = 3
# 범위 전체를 증명하지 못한 Filter 모집 집합에 대해 Tree 유효성만으로
# Recovery 이동을 실험적으로 허용할지 여부. 기본값은 안전하게 비활성이다.
ENABLE_UNVERIFIED_FILTER_RECOVERY_EXPERIMENT = True

# RMM(Recovery Motion Model)은 Filter가 통과시킨 recovery 이동 후보에 적용할
# 로컬 이동 모델 설정이다. 아직 기존 실행 경로에는 연결하지 않는다.
RMM_MAX_SPEED = FOLLOWING_MAX_SPEED
RMM_HEADING_TOLERANCE_DEG = HEADING_ALIGN_TOLERANCE_DEG

# Conditional Recruitment는 Recovery Filter/RMM의 유효한 로컬 증거가 있을 때만
# 모집을 허용하는 후속 정책의 보수적 기준이다.
CONDITIONAL_RECRUITMENT_MIN_CONFIDENCE = 0.55
CONDITIONAL_RECRUITMENT_STABLE_TIME = 0.5

# Boundary Navigation은 Recovery 중 경계 추종을 선택적으로 적용하는 기능이다.
# 기본 비활성으로 기존 Exploration, Shepherding, DMLST 이동 경로를 보존한다.
ENABLE_RECOVERY_BOUNDARY_NAVIGATION = True
RECOVERY_BOUNDARY_NAVIGATION_CLEARANCE_FACTOR = 1.0
RECOVERY_BOUNDARY_NAVIGATION_MAX_TURN_RATE_DEG = ANCHOR_MAX_TURN_RATE_DEG

# Recovery에 실제 참여 중인 NORMAL/SHEPHERD의 RGB 렌더링 색상이며
# RobotState를 변경하는 용도로 사용하지 않는다.
DMLST_ROBOT_COLOR = (147, 51, 234)

# 최대 ChildrenCount를 가진 Parent 후보가 여러 대일 때 사용할 확률 기반 동률 처리값.
DMLST_TIE_BREAK_PROBABILITY = 0.5

# Recovery 이동 속도 상한: 기존 추종 속도와 같은 시뮬레이터 거리/초 단위.
DMLST_MAX_SPEED = FOLLOWING_MAX_SPEED  # Legacy and distributed DMLST motion

# 안전 통신 거리는 이후 실제 실행 시점의 environment.COMM_RANGE에 이 비율을
# 곱해 계산한다. import 시점의 COMM_RANGE로 거리를 고정하지 않는다.
DMLST_COMM_SAFETY_RATIO = 0.9

# STEP 2: local-only candidate search.  These values are deliberately not
# consumed by Main Loop until STEP 3 wires the independently tested module.
DMLST_COLLISION_AVOIDANCE_ENABLED = True
DMLST_AVOIDANCE_MAX_ANGLE = 90.0
DMLST_AVOIDANCE_ANGLE_STEP = 15.0
DMLST_AVOIDANCE_SPEED_RATIOS = (1.0, 0.5, 0.25)
DMLST_AVOIDANCE_PREDICTION_TIME = 0.3
# The simulator's physical wall test uses the robot footprint radius and its
# robot-to-robot collision baseline is the sum of both radii.  Start with no
# additional clearance while retaining an explicit experiment parameter.
DMLST_AVOIDANCE_COLLISION_MARGIN = 0.0

# Recovery Broadcast 메시지의 유효시간(초).
DMLST_MESSAGE_TIMEOUT = 0.5

# Multi-seed recruitment is intentionally conservative: the values below are
# disclosed heuristic parameters, not a proof of Branch membership.  They are
# consumed when the future recruitment scheduler calls dmlst_recruitment.
DMLST_RECRUITMENT_MOTION_MAX_AGE = 1.0
DMLST_RECRUITMENT_MIN_MOTION_CONFIDENCE = 0.55
# Positive dot product support required when a Robot directly observes a Former
# Initial Shepherd's local exploration direction in its own local frame.
DMLST_RECRUITMENT_FORMER_DIRECTION_DOT = 0.25
# Scheduler limits only when to proceed with an explicitly unverified inferred
# cohort.  They never prove that all Branch-internal Robots were recruited.
DMLST_RECRUITMENT_WINDOW = 5.0
DMLST_RECRUITMENT_STABLE_TIME = 0.5

# A local Marker-goal radius is expressed in Robot radii at runtime, not in
# world coordinates.  It denotes Marker vicinity only, never Junction return.
DMLST_MARKER_GOAL_RADIUS_FACTOR = 2.2
# These limits report a failed/stalled recovery; neither implies Branch success.
DMLST_RECOVERY_TIMEOUT = 60.0
DMLST_RECOVERY_STALL_TIMEOUT = 10.0

# 활성 DMLST Recovery 중 Leaf Node의 선택적 Local SPH 보조 제어; 초기에는 비활성.
DMLST_ENABLE_LOCAL_SPH = False

# Parent–Child 연결 관계를 시각화할지 여부.
DMLST_DRAW_TREE_EDGES = True
