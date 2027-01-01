"""Conservative target classification from explicit session-scoped evidence.

This policy selects direct RMM recipients from the bounded marking phase
and finalized Filter members. It does not establish physical Branch coverage.
"""
from dataclasses import dataclass
from enum import Enum


class RecoverySide(str, Enum):
    BRANCH = 'BRANCH'
    JUNCTION = 'JUNCTION'
    UNKNOWN = 'UNKNOWN'


@dataclass(frozen=True)
class RecoveryTargetEvidence:
    robot_id: int
    session_id: int
    branch_id: str
    root_id: int
    side: RecoverySide


@dataclass(frozen=True)
class RecoveryTargetDecision:
    target: bool
    basis: frozenset[str]
    reason: str


def classify_recovery_target(robot, context, filter_context, *, side_evidence=None):
    """Classify one node without changing its RMM, target, or motion state.

    Filter admission requires same-session, same-branch/root/epoch finalized
    membership and applied Formation Complete. RMM admission uses current-session
    receipt during the Anchor marking phase. side_evidence is retained for
    API compatibility but does not affect admission.
    """
    rid = robot.robot_id
    if (rid in (context.anchor_id, context.root_id)
            or getattr(robot, 'role', None) not in ('NORMAL', 'SHEPHERD')
            or getattr(robot, 'role_frozen', False)):
        return RecoveryTargetDecision(False, frozenset(), 'EXCLUDED_ROLE')
    if (filter_context is None or
            (filter_context.branch_id, filter_context.recovery_session_id,
             filter_context.root_marker_id, filter_context.anchor_id)
            != (context.branch_id, context.session_id, context.root_id, context.anchor_id)):
        return RecoveryTargetDecision(False, frozenset(), 'FILTER_CONTEXT_MISMATCH')
    in_filter = (
        getattr(robot, 'recovery_filter_active', False) is True
        and getattr(robot, 'recovery_filter_hop_valid', False) is True
        and type(getattr(robot, 'recovery_filter_hop', None)) is int
        and 1 <= robot.recovery_filter_hop <= 2
        and getattr(robot, 'recovery_filter_membership_finalized', False) is True
        and getattr(robot, 'recovery_filter_finalized_session_id', None) == context.session_id
        and getattr(robot, 'recovery_filter_formation_complete', False) is True
        and getattr(robot, 'recovery_filter_formation_session_id', None) == context.session_id
        and type(getattr(robot, 'recovery_filter_formation_attempt_id', None)) is int
        and robot.recovery_filter_formation_attempt_id > 0
        and (getattr(robot, 'recovery_filter_branch_id', None),
             getattr(robot, 'recovery_filter_session_id', None),
             getattr(robot, 'recovery_filter_root_marker_id', None),
             getattr(robot, 'recovery_filter_epoch', None))
        == (context.branch_id, context.session_id, context.root_id, filter_context.filter_epoch)
    )
    rmm = (getattr(robot, 'recovery_marked', False) is True
           and getattr(robot, 'recovery_marking_session_id', None) == context.session_id)
    basis = frozenset(name for name, selected in (
        ('FILTER', in_filter), ('BRANCH_RMM', rmm)) if selected)
    # Preserve Filter evidence, but a transferred mover is never a Filter-only
    # static guard. The old child ledger cannot certify its new arrival.
    if (getattr(robot, 'parent_link_session_id', None) == context.session_id
            and getattr(robot, 'recovery_recruitment_start_received', False)
            and robot.recovery_recruitment_start_session_id == context.session_id and not rmm):
        return RecoveryTargetDecision(True, basis | {'PARENT_LINK'}, 'PARENT_LINK_HANDOFF')
    if basis:
        return RecoveryTargetDecision(True, basis, 'EVIDENCED_TARGET')
    return RecoveryTargetDecision(False, basis, 'NO_CURRENT_RMM_OR_FINALIZED_FILTER')
