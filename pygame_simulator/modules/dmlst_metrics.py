"""Evaluation-only metrics for multi-seed DMLST experiments.

Nothing in this module is imported by recruitment, tree selection, navigation,
or physics control.  A harness may provide a simulator Ground Truth branch-ID
set here after a run; it must never pass that set to an individual Robot.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class DMLSTRecoveryMetrics:
    actual_branch_robot_count: int | None
    dmlst_participant_count: int
    true_positive: int | None
    false_positive: int | None
    false_negative: int | None
    recruitment_precision: float | None
    recruitment_recall: float | None
    marker_one_hop_external_participants: int | None
    root_connectivity_ratio: float
    internal_count: int
    leaf_count: int
    internal_ratio: float
    leaf_ratio: float
    recruitment_elapsed: float | None
    tree_elapsed: float | None
    recovery_elapsed: float | None
    broadcast_payload_bytes: int
    broadcasts_per_robot_per_time: float | None
    total_communication_bytes: int
    physical_collision_count: int
    physical_overlap_count: int

    def as_dict(self):
        return asdict(self)


def _state_name(value):
    return getattr(value, 'value', value)


def compute_dmlst_recovery_metrics(
        robots, *, ground_truth_branch_member_ids=None, marker_one_hop_ids=None,
        recruitment_elapsed=None, tree_elapsed=None, recovery_elapsed=None,
        broadcast_payload_bytes=0, broadcast_count=0,
        total_communication_bytes=0, physical_collision_count=0,
        physical_overlap_count=0):
    """Return metrics from a completed diagnostic snapshot.

    ``ground_truth_branch_member_ids`` is optional by design.  When omitted,
    accuracy and external-participant measures are ``None`` instead of being
    silently inferred from world coordinates or a central participant list.
    """
    robots = tuple(robots)
    participants = tuple(robot for robot in robots if getattr(robot, 'dmlst_active', False))
    participant_ids = {robot.robot_id for robot in participants}
    internal = sum(_state_name(getattr(robot, 'tree_state', None)) == 'INTERNAL'
                   for robot in participants)
    leaf = sum(_state_name(getattr(robot, 'tree_state', None)) == 'LEAF'
               for robot in participants)
    participant_count = len(participants)
    rooted = sum(bool(getattr(robot, 'dmlst_dynamic_path_valid', False))
                 or _state_name(getattr(robot, 'tree_state', None)) == 'ROOT'
                 for robot in participants)
    truth = None if ground_truth_branch_member_ids is None else set(ground_truth_branch_member_ids)
    if truth is None:
        tp = fp = fn = external = None
        precision = recall = None
    else:
        tp = len(participant_ids & truth)
        fp = len(participant_ids - truth)
        fn = len(truth - participant_ids)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        one_hop = set(marker_one_hop_ids or ())
        external = len((participant_ids & one_hop) - truth)
    duration = (recruitment_elapsed or 0.0) + (tree_elapsed or 0.0) + (recovery_elapsed or 0.0)
    message_rate = broadcast_count / (len(robots) * duration) if robots and duration > 0 else None
    return DMLSTRecoveryMetrics(
        actual_branch_robot_count=None if truth is None else len(truth),
        dmlst_participant_count=participant_count,
        true_positive=tp, false_positive=fp, false_negative=fn,
        recruitment_precision=precision, recruitment_recall=recall,
        marker_one_hop_external_participants=external,
        root_connectivity_ratio=rooted / participant_count if participant_count else 0.0,
        internal_count=internal, leaf_count=leaf,
        internal_ratio=internal / participant_count if participant_count else 0.0,
        leaf_ratio=leaf / participant_count if participant_count else 0.0,
        recruitment_elapsed=recruitment_elapsed, tree_elapsed=tree_elapsed,
        recovery_elapsed=recovery_elapsed,
        broadcast_payload_bytes=int(broadcast_payload_bytes),
        broadcasts_per_robot_per_time=message_rate,
        total_communication_bytes=int(total_communication_bytes),
        physical_collision_count=int(physical_collision_count),
        physical_overlap_count=int(physical_overlap_count),
    )
