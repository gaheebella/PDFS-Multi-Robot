# 이 파일은 Distributed Backtracking의 SHEPHERD가 Anchor 또는 더 낮은 Hop의
# 이웃을 향해 유지할 국소 좌표계 속도를 계산한다. 현재 실행 경로에서는
# single_junction_sph_dfs_environment.Robot.update_shepherd_controller()가
# update_following()을 거쳐 compute_shepherd_following()을 호출하고, 이어서
# combine_following_and_sph_velocity()로 조건부 Local SPH 보정을 합성한다.
#
# 의존 관계:
# - pygame.Vector2: 상대 위치와 속도를 담고 회전/길이 연산을 수행한다.
# - config: 거리, 속도, 비례 이득의 시뮬레이터 단위 상수를 제공한다.
# - perception.IndividualObservation: Anchor 가시성 및 감지 범위 내 이웃의
#   상대 위치/거리 정보를 observation 인자로 제공한다.
# - communication에서 계산된 Hop 정보는 neighbor_hops 인자로 전달된다.
#
# 실행 순서 [CURRENT]: 유효 Hop 확인 → 직접 Anchor 추종 우선 판정 → 실패 시
# 낮은 Hop Parent 선택 → 비례 추종 속도 계산 → (밀집 시에만) Local SPH 보정 합산.
# 이 모듈은 위치를 직접 갱신하지 않는다. 반환한 local 속도는 호출 측에서 로봇
# heading만큼 회전되어 world 좌표계 이동 명령으로 사용된다.

import pygame

from .config import (
    FOLLOWING_GAIN,
    FOLLOWING_TARGET_DISTANCE,
    FOLLOWING_MAX_SPEED,
    FOLLOWING_EPSILON,
)


from dataclasses import dataclass

# =========================================================
# Relative Position-based Following [SHARED]
# 아래 함수는 직접 Anchor 추종과 Parent 추종이 공통으로 사용하는 거리 오차
# 비례 제어(P control)이다. relative_position은 호출 로봇의 local 좌표계에서
# 추종 대상까지 향하는 벡터이며, 길이는 시뮬레이터 거리 단위이다.
# =========================================================

def compute_following_velocity(
    relative_position,
    target_distance=FOLLOWING_TARGET_DISTANCE,
    gain=FOLLOWING_GAIN,
    max_speed=FOLLOWING_MAX_SPEED,
):

    # [SHARED] 호출 위치: compute_shepherd_following()의 DIRECT/PARENT 경로 및
    # 현재 호출 경로가 확인되지 않은 compute_direct_anchor_following().
    # 반환값은 local 좌표계 속도(시뮬레이터 거리 단위/초)이다.

    # 1. 상대 위치가 없으면 추종 대상을 특정할 수 없으므로 정지한다.
    if relative_position is None:

        return pygame.Vector2()

    # 2. 현재 중심 간 거리 d를 계산한다.
    distance = relative_position.length()

    # 3. d가 epsilon 이하이면 방향을 정규화할 수 없으므로 정지한다.
    if distance <= FOLLOWING_EPSILON:

        return pygame.Vector2()

    # 4. 대상 방향 단위 벡터 u = relative_position / d를 구한다.
    direction = relative_position / distance

    # 5. 거리 오차 e = d - target_distance를 구한다.
    #    e>0이면 대상 쪽으로, e<0이면 대상 반대쪽으로 이동하게 된다.
    error = distance - target_distance

    # 6. 비례 제어식 v = gain * e * u로 목표 속도를 계산한다.
    #    gain의 단위는 config 주석 기준 1/s이므로 v의 단위는 거리/초이다.
    velocity = gain * error * direction

    # 7. 큰 거리 오차가 있어도 명령 속도가 max_speed를 넘지 않도록 길이를 제한한다.
    if velocity.length() > max_speed:

        velocity.scale_to_length(max_speed)

    # 8. 좌표 변환 없이, 입력 relative_position과 동일한 local 좌표계의 속도를 반환한다.
    return velocity



# =========================================================
# Direct Anchor Following [UNVERIFIED]
# 이 전용 래퍼의 저장소 내 호출 지점은 확인되지 않았다. 직접 Anchor 관측 시의
# 공통 속도 계산을 캡슐화하지만, 현재 Main Loop 경로는 이를 거치지 않고
# compute_shepherd_following()에서 동일한 공통 함수를 직접 호출한다.
# =========================================================

def compute_direct_anchor_following(
        
    observation,
    target_distance=FOLLOWING_TARGET_DISTANCE,
    gain=FOLLOWING_GAIN,
    max_speed=FOLLOWING_MAX_SPEED,
):

    # observation은 IndividualObservation 호환 객체이며, anchor_visible과
    # anchor_relative_position을 제공해야 한다. 반환값은 Anchor를 향한 local 속도다.

    # Anchor가 감지 범위 밖이면 상대 위치가 없으므로 정지한다.
    if not observation.anchor_visible:

        return pygame.Vector2()

    # 직접 관측된 Anchor의 local 상대 위치를 공통 P 제어기에 전달한다.
    return compute_following_velocity(
        relative_position=(
            observation.anchor_relative_position
        ),
        target_distance=target_distance,
        gain=gain,
        max_speed=max_speed,
    )



# =========================================================
# Parent Candidate Selection [CURRENT]
# Anchor를 직접 보지 못하는 SHEPHERD가 distributed hop gradient를 따라갈
# 다음 Parent 후보를 고른다. 이 함수는 Relative Pose를 추정하지 않으며,
# observation에 이미 들어 있는 현재 감지 범위 내 이웃만 이용한다.
# =========================================================

def select_following_parent(
        
    observation,
    own_hop,
    neighbor_hops,
    previous_parent_id=None,
):

    # 호출 위치 [CURRENT]: compute_shepherd_following()의 직접 Anchor 비가시 경로.
    # own_hop과 neighbor_hops의 값은 Anchor까지의 통신 Hop 수이고, inf는
    # 유효한 경로가 없음을 뜻한다. 반환값은 선택된 NeighborObservation 또는 None이다.

    # 1. Hop=0은 Anchor 자신에게 해당하고, 1 이상 유한값만 SHEPHERD의
    #    Parent 선택에 유효하다. 그 외에는 hop gradient를 보장할 수 없다.
    if not (1 <= own_hop < float("inf")):
        return None

    candidates = []

    # 2. IndividualObservation이 구성한 현재 센싱 범위 내 이웃을 차례로 확인한다.
    for neighbor in observation.neighbors:

        neighbor_id = neighbor.robot_id

        # 3. 현재 session/sequence에서 전달된 Hop이 없으면 inf로 취급한다.
        neighbor_hop = neighbor_hops.get(
            neighbor_id,
            float("inf"),
        )

        # 4. 1 이상이면서 own_hop보다 작은 이웃만 남긴다. 이 조건은 매 hop에서
        #    Anchor 방향으로 진행하도록 하며, 같은/더 큰 Hop으로의 순환을 막는다.
        if not (1 <= neighbor_hop < own_hop):
            continue

        candidates.append(neighbor)

    # 5. 낮은 Hop 이웃이 없으면 안전하게 Parent를 만들지 않는다.
    if not candidates:
        return None

    # 6. 이전 Parent가 여전히 후보이면 거리 변화만으로 Parent가 흔들리지 않도록 유지한다.
    for candidate in candidates:

        if candidate.robot_id == previous_parent_id:

            return candidate

    # 7. 새 Parent가 필요하면 가장 가까운 후보를 선택한다. 거리가 같을 때 robot_id를
    #    두 번째 키로 사용해 선택 결과를 결정적으로 만든다.
    return min(
        candidates,
        key=lambda neighbor: (
            neighbor.distance,
            neighbor.robot_id,
        ),
    )



# =========================================================
# Following Control Result [CURRENT]
# 통합 추종 판정 결과를 Robot.update_following()으로 전달하는 불변이 아닌
# 데이터 묶음이다. 위치를 담지 않으며, 이번 physics substep의 명령만 표현한다.
# =========================================================

@dataclass
class FollowingResult:

    # velocity_local: 추종 제어기가 계산한 로봇 local 좌표계 속도(거리/초).
    # parent_id: DIRECT면 anchor_id, PARENT면 선택된 이웃 ID, STOP이면 None.
    # following_type: 호출 측의 Local SPH 활성화/정지 판단에 쓰는 "DIRECT",
    # "PARENT", "STOP" 상태 문자열.

    velocity_local: pygame.Vector2

    parent_id: int | None

    following_type: str


# =========================================================
# Integrated Following Control [CURRENT]
# Direct Following을 우선하고, Anchor가 보이지 않을 때만 Parent Following으로
# 전환하는 현재 distributed backtracking의 추종 결정 지점이다.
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

    # 호출 위치 [CURRENT]: Robot.update_following()이 활성 Backtracking SHEPHERD의
    # local observation 및 현재 유효한 neighbor_hops로 호출한다.
    # anchor_id는 결과의 DIRECT parent_id 표기에만 사용하며, 속도는 관측된 상대
    # 위치로 계산한다. 반환값은 FollowingResult다.

    # 1. 유효하지 않은 Hop이면 distributed Anchor 경로를 신뢰할 수 없어 정지한다.
    if not (1 <= own_hop < float("inf")):

        return FollowingResult(
            velocity_local=pygame.Vector2(),
            parent_id=None,
            following_type="STOP",
        )

    # 2. Anchor가 실제로 보이고 상대 위치도 있으면 multi-hop 선택보다 직접 관측을 우선한다.
    if (
        observation.anchor_visible
        and observation.anchor_relative_position is not None
    ):

        # 동일 local 좌표계의 Anchor 상대 위치로 P 제어 속도를 계산한다.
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

    # 3. 직접 관측이 불가능한 경우에만 lower-hop Parent를 찾아 multi-hop으로 추종한다.
    parent = select_following_parent(
        observation=observation,
        own_hop=own_hop,
        neighbor_hops=neighbor_hops,
        previous_parent_id=previous_parent_id,
    )

    # 4. 유효 Parent가 없으면 임의 방향으로 이동하지 않고 정지한다.
    if parent is None:

        return FollowingResult(
            velocity_local=pygame.Vector2(),
            parent_id=None,
            following_type="STOP",
        )

    # 5. 선택 Parent의 local 상대 위치로 같은 P 제어를 적용한다.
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
# Following + Conditional Local SPH [CURRENT]
# Local SPH의 활성 판정 및 보정 계산은 Robot.update_local_sph()가 담당한다.
# 이 함수는 전달된 두 local 속도를 합산하고 최종 속도 상한만 적용한다.
# =========================================================

def combine_following_and_sph_velocity(
    following_velocity_local: pygame.Vector2,
    sph_velocity_local: pygame.Vector2,
    max_speed: float = FOLLOWING_MAX_SPEED,
) -> pygame.Vector2:

    # 호출 위치 [CURRENT]: Robot.update_shepherd_controller(). 두 입력은 모두
    # 같은 로봇의 local 좌표계 속도(거리/초)여야 한다. 반환값도 같은 좌표계다.

    # 1. 0 이하 상한은 속도 제한 의미가 성립하지 않으므로 명시적으로 예외 처리한다.
    if max_speed <= 0.0:

        raise ValueError(
            "max_speed must be positive"
        )

    # 2. 추종 기본 속도와 이미 조건부로 계산된 SPH 간격 보정 속도를 벡터 합한다.
    velocity = (
        following_velocity_local
        + sph_velocity_local
    )


    # 3. 합산으로 상한을 넘을 수 있으므로 전체 명령에 다시 최대 속도 제한을 적용한다.
    if velocity.length() > max_speed:

        velocity.scale_to_length(max_speed)

    # 4. 호출 측은 이 local 속도를 robot.heading_deg만큼 회전해 world 이동 명령으로 쓴다.
    return velocity
