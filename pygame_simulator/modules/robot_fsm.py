from enum import Enum
from dataclasses import dataclass


# =========================================================
# Robot Mode
# =========================================================

class RobotMode(str, Enum):

    EXPLORATION = "EXPLORATION"
    BACKTRACKING = "BACKTRACKING"


# =========================================================
# Robot State
# =========================================================

class RobotState(str, Enum):

    NORMAL = "NORMAL"
    SHEPHERD = "SHEPHERD"
    MARKER = "MARKER"


# =========================================================
# Backtracking Phase
# =========================================================

class BacktrackingPhase(str, Enum):

    INITIAL_RECRUITMENT = "INITIAL_RECRUITMENT"
    REPOSITIONING = "REPOSITIONING"
    HOP_REINITIALIZATION = "HOP_REINITIALIZATION"
    ACTIVE_BACKTRACKING = "ACTIVE_BACKTRACKING"
    RETURN_COMPLETE = "RETURN_COMPLETE"
    FAILED = "FAILED"



# =========================================================
# Recruitment Information
# =========================================================

@dataclass
class RecruitmentInformation:

    hop: float = float("inf")

    visible_from_anchor: bool = False

    # Anchor-relative pose may be measured directly or estimated through a
    # valid local neighbor message. ``visible_from_anchor`` remains for
    # compatibility with existing callers but is no longer a role criterion.
    relative_pose_valid: bool = False

    is_behind_anchor: bool = False

    is_valid: bool = False



# =========================================================
# Role Transition Conditions
# =========================================================

def is_recruitment_eligible(
    information,
    max_hop,
):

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

    return (
        not information.is_valid
        or not information.relative_pose_valid
        or not information.is_behind_anchor
        or not (1 <= information.hop <= max_hop)
    )


# =========================================================
# Individual State Transition
# =========================================================

def check_state_transition(
    current_state,
    mode,
    phase,
    information,
    max_hop,
):

    # 1. NORMAL과 SHEPHERD 이외의 기존 역할 보호
    if current_state not in (
        RobotState.NORMAL,
        RobotState.SHEPHERD,
    ):
        return current_state

    # 2. Backtracking 완료 시 NORMAL 복귀
    if phase == BacktrackingPhase.RETURN_COMPLETE:
        return RobotState.NORMAL.value

    # 3. Backtracking 모드에서만 역할 전환
    if mode != RobotMode.BACKTRACKING:
        return current_state

    # 4. Anchor 재배치 및 실패 단계에서는 역할 유지
    if phase in (
        BacktrackingPhase.REPOSITIONING,
        BacktrackingPhase.FAILED,
    ):
        return current_state

    # 5. 초기 Shepherd 모집
    if phase == BacktrackingPhase.INITIAL_RECRUITMENT:

        if current_state == RobotState.NORMAL:

            if is_recruitment_eligible(
                information,
                max_hop,
            ):
                return RobotState.SHEPHERD.value

        return current_state

    # 6. Anchor 재배치 후 Hop 재계산
    if phase == BacktrackingPhase.HOP_REINITIALIZATION:

        if is_recruitment_eligible(
            information,
            max_hop,
        ):
            return RobotState.SHEPHERD.value

        return RobotState.NORMAL.value

    # 7. 실제 Backtracking 중 동적 역할 전환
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
