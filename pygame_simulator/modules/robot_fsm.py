# [CURRENT] 개별 로봇의 Backtracking 역할 전환 조건을 정의하는 모듈이다.
# final_pdfs.update_distributed_backtracking_states()가 통신 라운드 후 각
# Robot.update_state()를 호출하고, Robot은 이 모듈의 check_state_transition()을
# 호출해 반환 역할을 self.role에 저장한다. SHEPHERD 해제 시 Parent 초기화는
# Robot.update_state()가 수행한다. 이 모듈은 통신이나 이동을 직접 수행하지 않는다.
# [SHARED] Enum과 모집 정보는 communication 및 Robot 구현에서도 사용한다.
# [UNVERIFIED] 정의만으로 모든 phase 분기가 실제 Main Loop에서 실행된다고
# 판단할 수 없다. 특히 RETURN_COMPLETE와 FAILED 전달 경로는 확인되지 않았다.

from enum import Enum
from dataclasses import dataclass


# =========================================================
# Robot Mode [SHARED]: 작업의 큰 모드. phase와 역할을 대체하지 않는다.
# =========================================================

class RobotMode(str, Enum):

    EXPLORATION = "EXPLORATION"
    BACKTRACKING = "BACKTRACKING"



# =========================================================
# Robot State [SHARED]: 개별 로봇의 역할. mode 및 phase와 별도로 유지된다.
# 이 FSM은 NORMAL과 SHEPHERD만 전환하며 다른 역할은 그대로 반환한다.
# =========================================================

class RobotState(str, Enum):

    NORMAL = "NORMAL"
    SHEPHERD = "SHEPHERD"
    MARKER = "MARKER"


# =========================================================
# Backtracking Phase [SHARED]: BACKTRACKING 작업의 진행 단계.
# Anchor가 broadcast한 phase를 Robot이 수신하며, 같은 phase에서도 각 로봇의
# 관측과 Hop에 따라 역할이 다를 수 있다.
# =========================================================

class BacktrackingPhase(str, Enum):

    INITIAL_RECRUITMENT = "INITIAL_RECRUITMENT"
    REPOSITIONING = "REPOSITIONING"
    HOP_REINITIALIZATION = "HOP_REINITIALIZATION"
    ACTIVE_BACKTRACKING = "ACTIVE_BACKTRACKING"
    RETURN_COMPLETE = "RETURN_COMPLETE"
    FAILED = "FAILED"

    # 기존 Shepherd Following과 DMLST Recovery 경로를 분리하는 단계다.
    DMLST_RECRUITMENT = "DMLST_RECRUITMENT"
    DMLST_INITIALIZATION = "DMLST_INITIALIZATION"
    DMLST_RECOVERY = "DMLST_RECOVERY"

    # 선택적 Recovery Filter 경로의 세부 단계다. 기존 상태/모드/Tree FSM은
    # 변경하지 않으며, 기능 flag가 꺼진 기본 실행에서는 사용되지 않는다.
    RECOVERY_MARKING = "RECOVERY_MARKING"
    RECOVERY_START = "RECOVERY_START"
    BOUNDARY_NAVIGATION = "BOUNDARY_NAVIGATION"
    RECOVERY_FINALIZATION = "RECOVERY_FINALIZATION"


# Recovery recruitment/navigation are orthogonal to RobotState and TreeState.
# They intentionally describe only the optional Recovery Filter lifecycle.
class RecruitmentPhase(str, Enum):
    INACTIVE = "INACTIVE"
    SEED = "SEED"
    BEFORE_FILTER = "BEFORE_FILTER"
    INSIDE_FILTER = "INSIDE_FILTER"
    OUTSIDE_FILTER = "OUTSIDE_FILTER"
    RECRUITED = "RECRUITED"


class GlobalRecoveryPhase(str, Enum):
    INITIALIZATION = "GLOBAL_RECOVERY_INITIALIZATION"
    TARGET_COLLECTION = "GLOBAL_TARGET_COLLECTION"
    TREE_INITIALIZATION = "GLOBAL_TREE_INITIALIZATION"
    ACTIVE_RECOVERY = "GLOBAL_ACTIVE_RECOVERY"
    # Values retained for loading checkpoints written with staged Marker recovery.
    NORMAL_RETURN_COMPLETE = "GLOBAL_NORMAL_RETURN_COMPLETE"
    MARKER_RELEASE = "GLOBAL_MARKER_RELEASE"
    MARKER_RECOVERY = "GLOBAL_MARKER_RECOVERY"
    COMPLETE = "GLOBAL_RECOVERY_COMPLETE"


class GlobalNavigationPhase(str, Enum):
    NOT_CONNECTED = "GLOBAL_NOT_CONNECTED"
    CONNECTED = "GLOBAL_CONNECTED"
    RECOVERING = "GLOBAL_RECOVERING"
    BASE_GATE_PASSED = "BASE_GATE_PASSED"
    BASE_RETURN_COMPLETE = "BASE_RETURN_COMPLETE"


class RecoveryNavigationPhase(str, Enum):
    INACTIVE = "INACTIVE"
    MID_ANGLE = "MID_ANGLE"
    BOUNDARY_HOLD = "BOUNDARY_HOLD"
    BOUNDARY_NAVIGATION = "BOUNDARY_NAVIGATION"
    JUNCTION_APPROACH = "JUNCTION_APPROACH"
    ARRIVED_WAITING_TREE_EXIT = "ARRIVED_WAITING_TREE_EXIT"
    RETURNED_TO_NORMAL = "RETURNED_TO_NORMAL"


# [UNVERIFIED] 향후 DMLST Tree 상태로, RobotState와 독립적으로 관리한다.
# NORMAL과 SHEPHERD는 INTERNAL 또는 LEAF가 될 수 있고 Anchor는 참여하지 않는다.
# 현재 복귀 대상 Branch의 MARKER만 ROOT이며, Main Loop에는 아직 연결되지 않았다.
# 복귀 완료는 별도 변수로 관리할 예정이므로 COMPLETE 상태를 두지 않는다.
class TreeState(str, Enum):

    # 현재 DMLST에 참여하지 않는다.
    INACTIVE = "INACTIVE"
    # 현재 복귀 대상 Branch의 Marker가 고정 Root가 된다.
    ROOT = "ROOT"
    # 유효한 Hop 또는 Parent가 확정되지 않아 이동할 수 없다.
    UNDECIDED = "UNDECIDED"
    # 다른 로봇의 통신 연결을 유지하기 위해 정지해야 한다.
    INTERNAL = "INTERNAL"
    # Child 의존 관계가 없고 연결 유지 및 충돌 회피 검사를 통과하면 이동할 수 있다.
    LEAF = "LEAF"



# =========================================================
# Recruitment Information [CURRENT]
# Robot.update_recruitment_info()가 각 통신 갱신 후 생성하는 로컬 판정 입력.
# update_communication()은 유효한 Anchor 메시지에서 mode/phase를 읽고,
# update_distributed_hop()과 update_relative_pose()를 순서대로 실행한다.
# Hop은 직접 통신 및 유효 이웃 메시지로 계산된다. 상대 자세는 직접 관측을
# 우선하고, 없으면 낮은 Hop 이웃의 유효 메시지와 국소 관측을 합성한다.
# Anchor 메시지가 무효이면 Hop과 자세 정보를 초기화한 뒤 이 객체를 만든다.
# communication.get_own_recruitment_info()도 객체를 생성하지만 이 함수의
# 현재 Main Loop 호출 여부는 확인되지 않았다.
# =========================================================

@dataclass
class RecruitmentInformation:

    # hop: Anchor까지의 통신 Hop 수, 기본 inf는 경로 미확인이다.
    hop: float = float("inf")

    # visible_from_anchor: 현재 Robot 생성 경로에서는 자신의 Anchor 직접 관측 여부.
    # 호환용으로 보존되며 아래 모집/해제 조건에는 사용되지 않는다.
    visible_from_anchor: bool = False

    # Anchor-relative pose may be measured directly or estimated through a
    # valid local neighbor message. ``visible_from_anchor`` remains for
    # compatibility with existing callers but is no longer a role criterion.
    # relative_pose_valid: 직접 측정 또는 이웃을 통한 Anchor 상대 자세 유효 여부.
    relative_pose_valid: bool = False

    # is_behind_anchor: 추정 위치를 Anchor 좌표계로 변환했을 때 x < 0인지 여부.
    is_behind_anchor: bool = False

    # is_valid: Robot 생성 경로에서는 Anchor 메시지와 자세가 유효하고 Hop이
    # 1 이상 유한한지 나타낸다. max_hop 제한은 별도로 모집 함수에서 검사한다.
    is_valid: bool = False



# =========================================================
# Role Transition Conditions [CURRENT]
# information은 RecruitmentInformation, max_hop은 허용 Hop 상한(홉 수)이다.
# 두 함수는 bool을 반환하며 check_state_transition()에서 호출된다.
# =========================================================

def is_recruitment_eligible(
    information,
    max_hop,
):

    # 유효한 통신/정보와 상대 자세가 있어야 후방 판정을 신뢰할 수 있다.
    # Anchor 뒤쪽이고 1~max_hop 범위인 로봇만 Shepherd로 모집한다.
    # 직접 가시성은 필수가 아니므로 multi-hop 자세 추정도 사용할 수 있다.
    return (
        information.is_valid
        and information.relative_pose_valid
        and information.is_behind_anchor
        and 1 <= information.hop <= max_hop
    )


def is_release_required(
    information,
    max_hop,
):

    # 모집 조건 중 하나라도 깨지면 해제가 필요하다. 각 항은 모집 조건의
    # 논리적 부정이며, 실제 해제 시점은 아래 ACTIVE_BACKTRACKING 분기이다.
    return (
        not information.is_valid
        or not information.relative_pose_valid
        or not information.is_behind_anchor
        or not (1 <= information.hop <= max_hop)
    )


# =========================================================
# Individual State Transition [CURRENT]
# current_state는 현재 역할, mode와 phase는 수신 작업 상태, information은
# 해당 로봇의 모집 정보, max_hop은 허용 상한이다. 결과는 새 역할 문자열 또는
# 변경하지 않은 기존 역할이다. 직접 상태를 수정하지 않는 순수 판정 함수다.
# =========================================================

def check_state_transition(
    current_state,
    mode,
    phase,
    information,
    max_hop,
):

    # 1. NORMAL과 SHEPHERD 이외의 기존 역할 보호. 완료 분기보다 먼저 검사한다.
    if current_state not in (
        RobotState.NORMAL,
        RobotState.SHEPHERD,
    ):
        return current_state

    # 2. [UNVERIFIED 경로] 완료 phase는 mode 검사보다 먼저 NORMAL로 복귀시킨다.
    if phase == BacktrackingPhase.RETURN_COMPLETE:
        return RobotState.NORMAL.value

    # 3. 그 외 phase에서는 BACKTRACKING 모드일 때만 모집/해제를 수행한다.
    if mode != RobotMode.BACKTRACKING:
        return current_state

    # 4. 재배치 중에는 역할을 유지한다. FAILED도 유지하지만 Main Loop에서
    #    이 phase를 전달하는 경로는 확인되지 않았다 [UNVERIFIED].
    if phase in (
        BacktrackingPhase.REPOSITIONING,
        BacktrackingPhase.FAILED,
    ):
        return current_state

    # 5. 초기 모집: 조건을 만족하는 NORMAL만 SHEPHERD로 전환한다.
    #    이미 SHEPHERD인 로봇은 이 단계에서 조건이 깨져도 유지된다.
    if phase == BacktrackingPhase.INITIAL_RECRUITMENT:

        if current_state == RobotState.NORMAL:

            if is_recruitment_eligible(
                information,
                max_hop,
            ):
                return RobotState.SHEPHERD.value

        return current_state

    # 6. 재배치 후 Hop 재계산 단계: 기존 역할과 관계없이 현재 조건을 다시
    #    평가해 적격이면 SHEPHERD, 아니면 NORMAL로 정한다.
    if phase == BacktrackingPhase.HOP_REINITIALIZATION:

        if is_recruitment_eligible(
            information,
            max_hop,
        ):
            return RobotState.SHEPHERD.value

        return RobotState.NORMAL.value

    # 7. 실제 Backtracking 중 매 갱신마다 조건을 재평가한다. NORMAL이
    #    적격해지면 동적 모집하고, SHEPHERD가 조건을 잃으면 동적 해제한다.
    if phase == BacktrackingPhase.ACTIVE_BACKTRACKING:

        # NORMAL -> SHEPHERD
        if current_state == RobotState.NORMAL:

            if is_recruitment_eligible(
                information,
                max_hop,
            ):
                return RobotState.SHEPHERD.value

        # SHEPHERD -> NORMAL
        elif current_state == RobotState.SHEPHERD:

            if is_release_required(
                information,
                max_hop,
            ):
                return RobotState.NORMAL.value

    # 8. 전환 조건이 없으면 기존 역할 유지
    return current_state


# [UNVERIFIED] 아직 Robot이나 Main Loop에 연결되지 않은 Tree FSM 입력이다.
# 실제 승인·Child 의존 관계 확인은 향후 별도 프로토콜이 제공해야 한다.
@dataclass(frozen=True)
class TreeTransitionInformation:
    # DMLST 참여 여부. 비활성은 세션이 안전하게 종료된 입력이라고 가정한다.
    dmlst_active: bool = False
    # 올바른 세션의 Root Marker인지 여부; 역할과 Root ID는 호출자가 확인한다.
    is_root: bool = False
    # Recovery Hop의 유효성. 이 값만으로 Root 경로 연결이 증명되지는 않는다.
    recovery_hop_valid: bool = False
    # 선택한 Parent의 로컬 후보 유효성. 연결 승인을 의미하지 않는다.
    # Root의 로컬 검사 결과 None은 향후 연결 시 bool로 변환·구분해야 한다.
    selected_parent_locally_valid: bool = False
    # 별도 절차로 자신의 Parent 연결이 승인되었는지 여부; 현재 미구현이다.
    parent_connection_confirmed: bool = False
    # Child 의존 관계 확인 절차 완료 여부. 메시지 부재만으로 참이 되지 않는다.
    child_relationships_verified: bool = False
    # 자신을 선택한 유효 이웃 수; 기존 잠재적 Child 포함 점수와 다르다.
    selected_child_count: int = 0
    # 향후 연결 확인이 완료된 Child 수.
    confirmed_child_count: int = 0
    # 향후 연결 승인 또는 Parent 전환을 기다리는 Child 수.
    pending_child_count: int = 0
    # 수신 메시지가 없어도 남을 수 있는 미해제 Child 의존 관계.
    unresolved_child_dependency: bool = False


def check_tree_state_transition(
    current_state: TreeState,
    information: TreeTransitionInformation,
) -> TreeState:
    """검증된 입력으로 TreeState만 판단한다. 실제 승인이나 이동은 수행하지 않는다.

    현재 상태는 유효성만 확인한다. 의존 관계의 이력과 안전한 해제 여부는
    호출자가 입력으로 제공하므로 동일한 정보에는 동일한 상태를 반환한다.
    입력 오류 시 향후 호출자는 이동을 허용하지 않는 처리가 필요하다.
    """
    if not isinstance(current_state, TreeState):
        raise TypeError("current_state must be a TreeState")
    if not isinstance(information, TreeTransitionInformation):
        raise TypeError("information must be TreeTransitionInformation")
    for name in (
        "dmlst_active", "is_root", "recovery_hop_valid",
        "selected_parent_locally_valid", "parent_connection_confirmed",
        "child_relationships_verified", "unresolved_child_dependency",
    ):
        if type(getattr(information, name)) is not bool:
            raise TypeError(f"{name} must be bool")
    for name in ("selected_child_count", "confirmed_child_count", "pending_child_count"):
        value = getattr(information, name)
        if type(value) is not int:
            raise TypeError(f"{name} must be int")
        if value < 0:
            raise ValueError(f"{name} must be nonnegative")

    # 정상적인 세션 종료·비활성화에 대한 사전 안전 검증은 호출자가 담당한다.
    if not information.dmlst_active:
        return TreeState.INACTIVE
    if information.is_root:
        return TreeState.ROOT
    # Child 의존 관계는 자신의 Hop 또는 Parent가 무효해도 정지 정책을 우선한다.
    if (information.selected_child_count > 0 or information.confirmed_child_count > 0
            or information.pending_child_count > 0 or information.unresolved_child_dependency):
        return TreeState.INTERNAL
    if (not information.recovery_hop_valid or not information.selected_parent_locally_valid
            or not information.parent_connection_confirmed or not information.child_relationships_verified):
        return TreeState.UNDECIDED
    # LEAF는 향후 이동 후보일 뿐 실제 연결 유지·충돌 회피의 안전 승인이 아니다.
    return TreeState.LEAF
