import pygame_simulator.modules.single_junction_sph_dfs_environment as environment

from .map_geometry import (
    SIMULATION_LENGTH_SCALE,
    KNOWN_CORRIDOR_WIDTH,
)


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

# Distributed Backtracking 중 Anchor 전진 속도
BACKTRACK_ANCHOR_SPEED_RATIO = 0.5

BACKTRACK_ANCHOR_FORWARD_SPEED = (
    FOLLOWING_MAX_SPEED
    * BACKTRACK_ANCHOR_SPEED_RATIO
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
