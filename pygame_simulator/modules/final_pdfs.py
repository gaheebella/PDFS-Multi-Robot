# [CURRENT] 단일 Root Junction 중심의 물리 DFS 시뮬레이터 진입점 및 Main Loop.
# Anchor LiDAR 탐색, 초기 Guard·Marker, Branch 선택, 분산 Backtracking, SPH
# 물리와 출력의 호출 순서를 관리한다. config/map_geometry는 설정·맵, perception은
# LiDAR/관측, anchor_control은 Anchor 이동, communication/robot_fsm/relative_pose/
# following_control은 개별 분산 제어, swarm_control은 SPH, dfs_logic은 Branch
# 상태를 제공한다. 와일드카드 import 자체는 해당 함수의 실제 실행을 뜻하지 않는다.
#
# [CURRENT] Root 입구 감지 → 정지 scan Opening 지속성 → local 중심 추정·이동 →
# Branch 등록 → 초기 Guard 고정·Marker 생성 → UNVISITED 선택 및 Guard 해제 →
# Branch 진입/Free Gap 탐색 → Marker 또는 확정 Dead-end → 분산 초기 모집 →
# Flag=False: 기존 재배치 → Hop 재초기화 → ACTIVE_BACKTRACKING. Flag=True:
# 초기 Shepherd 정지 확인 → local multi-seed 모집 → 초기 Tree → dynamic DMLST
# (범위 미검증)이다. 현재 Filter Recovery의 Anchor는 RMM 중 Root Marker로
# 돌아가고, RSM ACK 이후 동일한 LiDAR 제어로 Junction 입구까지 이동한다.
# 입구 검출 뒤 중심 복귀·JAM은 별도 FSM이 맡는다. 아래에 남은 이전
# Shepherd 기반 복귀·방문 확정·Base 귀환 코드는 존재 자체만으로 현재
# 분산 경로에서 도달한다고 보장할 수 없다 [UNVERIFIED]. 발견된 하위 Junction은
# Anchor의 DFS 기록에 보존하며, 연결 Branch는 부모 복귀 확인까지 ACTIVE_CHILD다.
#
# [SHARED] 모듈별 공통 기하·관측·이동 함수는 여러 단계가 재사용한다.
# 기존 Coverage는 이 파일 일부 분기의 실행만 보여 주며, 함수/상태 전체의 모든
# 조건을 검증하지 않는다. 확인되지 않은 이전 분기를 삭제 가능하다고 단정하지 않는다.

from __future__ import annotations
from collections import Counter, defaultdict, deque

import argparse
import math
import os
import random
import sys
from dataclasses import replace
from pathlib import Path

def _parse_args(*, default_robot_count=300):
    parser = argparse.ArgumentParser(description="Physical DFS simulator")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--save-recovery-checkpoint", action="store_true",
                        help="Save at the Marker handoff before Formation, then exit")
    action.add_argument("--resume-recovery", action="store_true",
                        help="Continue the Main Loop from a trusted local checkpoint")
    action.add_argument("--save-backtracking-checkpoint", action="store_true",
                        help="Save before the first RMM after a Dead-end or Marker trigger, then exit")
    action.add_argument("--resume-backtracking", action="store_true",
                        help="Resume Backtracking from a trusted local checkpoint")
    action.add_argument("--save-filter-checkpoint", action="store_true")
    action.add_argument("--resume-filter", action="store_true")
    action.add_argument("--save-global-checkpoint", action="store_true")
    action.add_argument("--resume-global", action="store_true")
    action.add_argument("--save-before-j1-b2", action="store_true",
                        help="Save once before the Multi-Junction DFS opens J1:B2, then continue")
    action.add_argument("--resume-before-j1-b2", action="store_true",
                        help="Resume a trusted local checkpoint saved before J1:B2 opens")
    parser.add_argument("--filter-checkpoint-exploration-session", type=int,
                        help="Save at the Filter handoff for this exploration session (starting at 1)")
    parser.add_argument("--headless", action="store_true", help="Run without a visible window")
    parser.add_argument("--multi-junction", action="store_true", help="Use the physical two-Junction map")
    parser.add_argument("--robot-count", type=int, default=default_robot_count,
                        help="Initial robot count, including the Anchor (default: %(default)s)")
    parser.add_argument("--junction-approach-log-interval", type=float, metavar="SECONDS",
                        help="Sample per-robot Junction approach diagnostics in simulation seconds")
    parser.add_argument("--checkpoint-path", type=Path, help="Defaults to the selected checkpoint mode's filename")
    parser.add_argument("--recovery-seconds", type=float, help="Limit the resumed run to this many simulated seconds")
    args = parser.parse_args()
    if args.robot_count < 1:
        parser.error("--robot-count must be a positive integer")
    if args.junction_approach_log_interval is not None and (
            not math.isfinite(args.junction_approach_log_interval) or args.junction_approach_log_interval <= 0):
        parser.error("--junction-approach-log-interval must be positive and finite")
    if args.filter_checkpoint_exploration_session is not None and (
            not args.save_filter_checkpoint or args.filter_checkpoint_exploration_session < 1):
        parser.error("--filter-checkpoint-exploration-session requires --save-filter-checkpoint and a positive ID")
    if args.recovery_seconds is not None and (
            not (args.resume_recovery or args.resume_backtracking or args.resume_filter or args.resume_global
                 or args.resume_before_j1_b2) or not math.isfinite(args.recovery_seconds)
            or args.recovery_seconds <= 0):
        parser.error("--recovery-seconds requires a resume mode and a positive finite duration")
    return args


# SDL must be configured before pygame and the environment are imported.
_CLI = _parse_args() if __name__ == "__main__" else None
HEADLESS = os.environ.get("HEADLESS") == "1" or bool(_CLI and _CLI.headless)

if HEADLESS:
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["SDL_AUDIODRIVER"] = "dummy"

import pygame


# 기존 environment를 라이브러리로 import해 Robot 및 공통 SPH 기능을 재사용한다.
# 현재 Main Loop의 이동·제어는 swarm_control 등 여러 모듈에도 구현되어 있다.
# [CURRENT] environment를 라이브러리로 import해 해당 모듈의 독립 실행 루프를
# 실행하지 않도록 지정한다. import 시 초기화 부작용까지 없어진다는 뜻은 아니다.
os.environ["SPH_DFS_LIBRARY_MODE"] = "1"
import pygame_simulator.modules.single_junction_sph_dfs_environment as environment


# =========================================================
# Modularized Physical DFS components
# =========================================================
from pygame_simulator.modules.config import *
from pygame_simulator.modules.map_geometry import *
from pygame_simulator.modules.geometry import *
from pygame_simulator.modules.perception import *
from pygame_simulator.modules.anchor_control import *
from pygame_simulator.modules.initial_shepherd import *
from pygame_simulator.modules.backtracking_shepherd import *
from pygame_simulator.modules.dfs_logic import *
from pygame_simulator.modules.rendering import *

from pygame_simulator.modules.recovery_checkpoint import (
    DEFAULT_BACKTRACKING_CHECKPOINT, DEFAULT_CHECKPOINT, DEFAULT_FILTER_CHECKPOINT, backtracking_checkpoint_ready, filter_checkpoint_ready,
    DEFAULT_J1_BEFORE_B2_CHECKPOINT, J1_BEFORE_B2_ENTRY, load_checkpoint, new_motion_history, robot_state_digest, save_checkpoint,
)
from pygame_simulator.modules.recovery_junction import (
    BranchRecoverySession, DMLSTInitializationRuntime, JunctionHandoff,
    clear_finished_recovery, evaluate_witness_arrival,
    junction_interior_radius, observe_returned_cohort, reclosure_candidates, recovery_motion_owners,
    valid_witness_message,
)
from pygame_simulator.modules.recovery_run_metrics import RecoveryRunMetrics
from pygame_simulator.modules.parent_recovery import (
    prepare_parent_transfer, commit_parent_transfer, confirm_parent_paths, parent_event, parent_blocked,
)
from pygame_simulator.modules.global_recovery import GlobalRecovery, GlobalRecoveryContext, global_base_root_command
from pygame_simulator.modules.robot_fsm import GlobalRecoveryPhase
import pygame_simulator.modules.swarm_control as swarm_control

from pygame_simulator.modules.swarm_control import (
    create_staggered_grid_robots,
    compute_sph_only_forces,
    integrate_dmlst_local_command,
    integrate_sph_only_robot,
    preview_recovery_step_wall_risk,
)

from pygame_simulator.modules.utils import role_debug, simulation_event


# =====================================================
# Distributed Backtracking Controller
# =====================================================

from pygame_simulator.modules.robot_fsm import (
    RobotMode,
    RobotState,
    BacktrackingPhase,
    is_recruitment_eligible,
)

from pygame_simulator.modules.perception import (
    build_individual_observation,
    build_observation_grid,
    build_anchor_robot_observation,
)

from pygame_simulator.modules.communication import (
    build_anchor_broadcast,
    relay_broadcast_round,
    relay_neighbor_broadcast_round,
    is_message_valid,
)

from pygame_simulator.modules.repositioning_control import (
    evaluate_repositioning_status,
    update_anchor_repositioning,
)

from pygame_simulator.modules.swarm_control import (
    move_sph_by_axes,
)

from pygame_simulator.modules.dmlst import (
    run_dmlst_hop_round, run_dmlst_initial_tree_round,
    run_dmlst_initial_relationship_round, run_dmlst_tree_state_round,
)
from pygame_simulator.modules.dmlst_handover import run_initial_handover_round
from pygame_simulator.modules.robot_fsm import TreeState
from pygame_simulator.modules.robot_fsm import RecoveryNavigationPhase
from pygame_simulator.modules.robot_fsm import RecruitmentPhase
from pygame_simulator.modules.dmlst_dynamic import run_dynamic_dmlst_round
from pygame_simulator.modules.centralized_bfs_runtime import (
    CentralizedBFSRuntime, check_bfs_motion_eligibility,
)
from pygame_simulator.modules.centralized_bfs_recovery import (
    BFSNodeState, BFSRecoveryInput, build_bfs_tree,
    build_constraint_reparent_candidate, build_same_hop_reparent_candidate,
    validate_bfs_snapshot, validate_constraint_tree_snapshot,
)
from pygame_simulator.modules.centralized_bfs_navigation import (
    ParentObservation, combine_bfs_sph_velocity, compute_reconnection_target, couple_recovery_motion,
)
from pygame_simulator.modules.centralized_bfs_avoidance import (
    BFSLocalAvoidanceCommand, compute_bfs_local_avoidance,
)
from pygame_simulator.modules.dmlst_navigation import (
    DirectNavigationNeighbor,
    compute_mid_angle_navigation,
)
from pygame_simulator.modules.dmlst_collision_avoidance import (
    choose_local_avoidance_velocity,
)
from pygame_simulator.modules.dmlst_completion import (
    evaluate_local_marker_completion,
    evaluate_local_junction_arrival,
    RecoveryCompletionLedger,
    junction_return_progress,
    marker_completion_progress,
)
from pygame_simulator.modules.communication import (
    DMLSTRecruitmentEvidence, DMLSTRecruitmentSeedFlags,
    DMLSTRecruitmentState, DMLST_RECRUITMENT_BROADCAST_SIZE, build_dmlst_recruitment_broadcast,
    build_dmlst_recruitment_relay,
    build_dmlst_recruitment_session_announcement,
    is_dmlst_recruitment_message_valid,
    relay_dmlst_recruitment_broadcast_round,
    RecoveryMessageType,
    RecoveryFormationPhase,
    RecoveryRecruitmentPhaseCode,
    RecoveryStatusCode,
    RECOVERY_STATE_OUTSIDE_FILTER,
    build_recovery_broadcast,
    is_recovery_broadcast_message_valid,
    relay_recovery_broadcast_round,
)
from pygame_simulator.modules.recovery_filter import (
    RecoveryFilterContext,
    apply_filter_formation_control,
    build_filter_formation_control,
    bind_recovery_filter_recovery_session,
    build_recovery_filter_broadcast,
    finalize_recovery_filter_membership,
    start_filter_formation_attempt,
    update_recovery_filter_round,
)
from pygame_simulator.modules.recovery_filter_two_hop_scheduler import TwoHopFormationScheduler
from pygame_simulator.modules.recovery_target_evidence import classify_recovery_target
from pygame_simulator.modules.recovery_boundary import (
    RecoveryBoundaryContext,
    DirectRecoveryBoundaryNeighbor,
    DirectBoundaryNavigationNeighbor,
    can_enter_recovery_boundary_navigation,
    boundary_state_broadcast,
    compute_recovery_boundary_direction,
    compute_filter_target_jam_direction,
    finalized_filter_state_code,
    direct_outside_junction_direction,
    direct_outside_normal_reports,
    initial_static_boundary_candidate,
    refresh_static_boundary_guidance,
    relay_initial_boundary_activation,
    relay_static_boundary_guidance,
    static_boundary_navigation_direction,
    stop_static_boundary_motion,
    compute_recovery_gap_navigation,
    compute_recovery_boundary_navigation,
    evaluate_recovery_boundary,
    release_recovery_boundary_hold,
)
from pygame_simulator.modules.centralized_bfs_local_safety import (
    LocalSafetyObservation, bfs_risk_categories, local_wall_motion_risk,
    motion_safe_radio_graph, preserve_unresolved_joint_risks, recovery_motion_score,
    recovery_reparent_nodes, rotate_recovery_ids,
    search_feasible_joint_motion,
    validate_local_joint_commands,
    swept_link_risk,
)
from pygame_simulator.modules.dmlst_recruitment import (
    DirectRecruitmentNeighbor, LocalRecruitmentContext, RecruitmentPolicy,
    RecruitmentState, evaluate_local_multi_seed_recruitment,
    initialize_root_connected_local_member,
    is_recovery_eligible,
    evaluate_filter_based_recruitment,
    finalize_recovery_target_membership,
    initialize_filter_recovery_member,
    designate_initial_recovery_shepherd_seed,
    receive_recruitment_start_control,
    LocalDisplacementObservation,
    evaluate_terminal_seed_local,
    former_initial_shepherd_history_valid,
    invalidate_seed_motion,
    update_seed_motion_from_local_odometry,
    update_local_recruitment_hops,
    measure_recruitment_outcomes,
)


def _marker_sensor_line_of_sight(robot, marker):
    """Simulation sensor visibility: reject a Marker hidden by a map wall.

    World positions and the mask are used only to simulate visibility.
    Membership below is decided from relative observations.
    """
    offset = marker.position - robot.position
    steps = max(1, math.ceil(offset.length() * 2.0))
    mask = environment.walkable_mask
    width, height = mask.get_size()
    for step in range(steps + 1):
        point = robot.position + offset * (step / steps)
        x, y = round(point.x), round(point.y)
        if not (0 <= x < width and 0 <= y < height and mask.get_at((x, y))):
            return False
    return True


def diagnostic_finite_hop_bucket(hop, max_hop):
    """Return a diagnostic bucket without coercing unconfirmed float hops.

    Runtime BFS uses ``inf`` for an unknown path.  Diagnostics must preserve
    that fact rather than attempting ``int(inf)`` and terminating Main Loop.
    """
    if isinstance(hop, bool) or not isinstance(hop, (int, float)):
        return None, 'NONE_OR_NON_NUMERIC'
    if not math.isfinite(hop):
        return None, 'NAN' if math.isnan(hop) else 'INFINITE'
    if hop != int(hop):
        return None, 'NON_INTEGER'
    hop = int(hop)
    if not 1 <= hop <= max_hop:
        return None, 'OUT_OF_RANGE'
    return hop, 'FINITE'


def update_former_initial_shepherd_local_motion_evidence(
        robots, active_branch_id, exploration_session_id, current_time, dt):
    """Sensor-layer adapter: publish only local odometry to recruitment logic.

    ``observed_velocity`` and heading are simulator physics state.  They are
    converted here into a local displacement and heading delta; the recruitment
    module never receives a world position, world vector, or map reference.
    """
    if active_branch_id is None:
        return
    for robot in robots:
        if not getattr(robot, 'was_initial_shepherd', False):
            continue
        heading = getattr(robot, 'heading_deg', None)
        if not isinstance(heading, (int, float)) or not math.isfinite(heading):
            invalidate_seed_motion(robot, 'LOCAL_FRAME_UNAVAILABLE')
            continue
        previous_heading = getattr(robot, '_seed_motion_sensor_heading_deg', None)
        heading_delta = 0.0 if previous_heading is None else normalize_angle(heading - previous_heading)
        robot._seed_motion_sensor_heading_deg = heading
        # This is the simulator's local displacement sensor model.  The world
        # velocity is consumed at this boundary and not exposed downstream.
        local_delta = robot.observed_velocity.rotate(-heading) * dt
        observation = LocalDisplacementObservation(
            local_delta.x, local_delta.y, heading_delta, current_time,
        )
        was_valid = getattr(robot, 'seed_motion_valid', False)
        update_seed_motion_from_local_odometry(
            robot, observation, branch_id=active_branch_id,
            exploration_session_id=exploration_session_id,
        )
        if was_valid != getattr(robot, 'seed_motion_valid', False):
            if ENABLE_SIMULATION_VERBOSE_LOG:
                print(f'[SeedMotionEvidence] id={robot.robot_id} valid={robot.seed_motion_valid} '
                      f'evidence={robot.seed_exploration_evidence}')


def log_former_seed_diagnostic(robot, *, branch_id, exploration_session_id,
                               current_time, direct_neighbor_count,
                               former_seed_evidence_valid, reject_reason):
    """Emit diagnostics only; it does not alter recruitment state or control."""
    if not ENABLE_SIMULATION_VERBOSE_LOG:
        return
    motion_timestamp = getattr(robot, 'seed_motion_timestamp', None)
    history_timestamp = getattr(robot, 'seed_exploration_history_timestamp', None)
    motion_age = (current_time - motion_timestamp
                  if isinstance(motion_timestamp, (int, float)) else None)
    history_age = (current_time - history_timestamp
                   if isinstance(history_timestamp, (int, float)) else None)
    simulation_event('[FormerSeedDiagnostic] '
          f'id={robot.robot_id} branch={getattr(robot, "initial_shepherd_branch_id", None)} '
          f'exploration_session={getattr(robot, "initial_shepherd_session_id", None)} '
          f'expected_branch={branch_id} expected_exploration_session={exploration_session_id} '
          f'formation_direction_present={getattr(robot, "seed_formation_direction_valid", False)} '
          f'exploration_direction={getattr(robot, "seed_exploration_history_direction_local", None)} '
          f'current_motion_direction={getattr(robot, "seed_motion_direction_local", None)} '
          f'motion_timestamp={motion_timestamp} motion_age={motion_age} '
          f'motion_confidence={getattr(robot, "seed_motion_confidence", 0.0):.3f} '
          f'motion_valid={getattr(robot, "seed_motion_valid", False)} '
          f'history_timestamp={history_timestamp} history_age={history_age} '
          f'history_confidence={getattr(robot, "seed_exploration_history_confidence", 0.0):.3f} '
          f'history_valid={getattr(robot, "seed_exploration_history_valid", False)} '
          f'direct_neighbor_count={direct_neighbor_count} '
          f'former_seed_evidence_valid={former_seed_evidence_valid} '
          f'evidence_reject_reason={reject_reason}')


def run_local_dmlst_recruitment_round(anchor, swarm_robots, context, initial_terminal_ids,
                                      received_messages, sequence, current_time):
    """Schedule fixed-size broadcasts while each Robot evaluates only local input.

    The full inventory is used solely to emulate one-hop radio delivery and to
    invoke each Robot's local function.  No output set is selected centrally.
    """
    policy = RecruitmentPolicy(
        DMLST_RECRUITMENT_MOTION_MAX_AGE,
        DMLST_RECRUITMENT_MIN_MOTION_CONFIDENCE,
        DMLST_RECRUITMENT_FORMER_DIRECTION_DOT,
    )
    marker = next((robot for robot in swarm_robots if robot.robot_id == context.root_id), None)
    if marker is None:
        raise ValueError('DMLST_RECRUITMENT_ROOT_MISSING')
    nodes = (anchor, *swarm_robots)
    observation_grid = build_observation_grid(nodes)
    node_by_id = {robot.robot_id: robot for robot in nodes}
    outgoing = {
        anchor.robot_id: build_dmlst_recruitment_session_announcement(
            sender_id=anchor.robot_id, root_id=context.root_id, branch_id=context.branch_id,
            exploration_session_id=context.exploration_session_id,
            recovery_session_id=context.session_id, sequence=sequence, timestamp=current_time,
        )
    }
    state_code = {
        RecruitmentState.UNDECIDED: DMLSTRecruitmentState.UNDECIDED,
        RecruitmentState.CANDIDATE: DMLSTRecruitmentState.CANDIDATE,
        RecruitmentState.MEMBER: DMLSTRecruitmentState.MEMBER,
    }
    for robot in swarm_robots:
        inbox = received_messages.get(robot.robot_id, {})
        source = next((message for message in inbox.values()
                       if message.root_id == context.root_id and message.branch_id == context.branch_id
                       and message.exploration_session_id == context.exploration_session_id
                       and message.recovery_session_id == context.session_id
                       and is_dmlst_recruitment_message_valid(
                           message, current_time, DMLST_MESSAGE_TIMEOUT,
                           root_id=context.root_id, branch_id=context.branch_id,
                           exploration_session_id=context.exploration_session_id,
                           recovery_session_id=context.session_id)), None)
        if source is None:
            continue
        sender_observation = build_individual_observation(
            robot, nodes, anchor, ROBOT_SENSING_RANGE, spatial_grid=observation_grid)
        sender_root = next((item for item in sender_observation.neighbors
                            if item.robot_id == context.root_id), None)
        marker_one_hop = (
            robot.robot_id != context.root_id and sender_root is not None
            and _marker_sensor_line_of_sight(robot, marker)
        )
        robot.dmlst_marker_one_hop_seed = marker_one_hop
        former_direct = (former_initial_shepherd_history_valid(
                             robot, branch_id=context.branch_id,
                             exploration_session_id=context.exploration_session_id)
                         and robot.seed_exploration_history_confidence >= policy.min_motion_confidence)
        robot.dmlst_former_initial_shepherd_seed = former_direct
        flags = DMLSTRecruitmentSeedFlags.NONE
        if marker_one_hop:
            flags |= DMLSTRecruitmentSeedFlags.MARKER_ONE_HOP
        if former_direct:
            flags |= DMLSTRecruitmentSeedFlags.FORMER_INITIAL_SHEPHERD
        anchor_relative = sender_observation.anchor_relative_position
        stationary_verified = (getattr(robot, 'dmlst_recruitment_hold_stationary', False)
                               and robot.velocity.length_squared() <= 1.0e-12
                               and robot.acceleration.length_squared() <= 1.0e-12)
        terminal_evaluation = evaluate_terminal_seed_local(
            robot, branch_id=context.branch_id,
            exploration_session_id=context.exploration_session_id,
            recovery_session_id=context.session_id,
            initial_backtracking_candidate=robot.robot_id in initial_terminal_ids,
            stationary_verified=stationary_verified,
            anchor_directly_observed=sender_observation.anchor_visible,
            anchor_direct_communication=(anchor_relative is not None
                                         and anchor_relative.length() <= environment.COMM_RANGE),
            anchor_line_of_sight=(sender_observation.anchor_visible
                                  and _marker_sensor_line_of_sight(robot, anchor)),
            anchor_relative_x=(anchor_relative.x if anchor_relative is not None else None),
            anchor_relative_y=(anchor_relative.y if anchor_relative is not None else None),
            anchor_relative_heading_deg=sender_observation.anchor_relative_heading,
        )
        terminal_verified = terminal_evaluation.valid
        terminal_context_valid = (terminal_verified
                                  and robot.dmlst_terminal_seed_branch_id == context.branch_id
                                  and robot.dmlst_terminal_seed_exploration_session_id
                                  == context.exploration_session_id
                                  and robot.dmlst_terminal_seed_recovery_session_id
                                  == context.session_id
                                  and robot.dmlst_terminal_hop == 0)
        robot.dmlst_initial_backtracking_shepherd_seed = terminal_verified
        if robot.robot_id in initial_terminal_ids:
            if ENABLE_SIMULATION_VERBOSE_LOG:
                print(f'[DMLSTTerminalCandidate] id={robot.robot_id} '
                      f'stationary={stationary_verified} '
                      f'direct_observed={sender_observation.anchor_visible} '
                      f'direct_communication={anchor_relative is not None and anchor_relative.length() <= environment.COMM_RANGE} '
                      f'direct_los={sender_observation.anchor_visible and _marker_sensor_line_of_sight(robot, anchor)} '
                      f'rear_dot={terminal_evaluation.rear_dot} valid={terminal_verified} '
                      f'reason={terminal_evaluation.reason}')
        if terminal_verified:
            flags |= DMLSTRecruitmentSeedFlags.INITIAL_BACKTRACKING_SHEPHERD
        direction = (robot.seed_exploration_history_direction_local
                     if former_direct else (0.0, 0.0))
        is_root_marker = robot.robot_id == context.root_id
        advertised_marker_hop = (0 if is_root_marker else
                                 (1 if marker_one_hop else
                                  getattr(robot, 'dmlst_recruitment_marker_hop', None)))
        advertised_terminal_hop = (0 if terminal_verified else
                                   getattr(robot, 'dmlst_recruitment_terminal_hop', None))
        marker_origin = (current_time if is_root_marker or marker_one_hop else
                         getattr(robot, 'dmlst_recruitment_marker_hop_origin_timestamp', None))
        terminal_origin = (current_time if terminal_verified else
                           getattr(robot, 'dmlst_recruitment_terminal_hop_origin_timestamp', None))
        own_direct_seed = marker_one_hop or former_direct or terminal_verified or is_root_marker
        marker_source = inbox.get(getattr(robot, 'dmlst_recruitment_marker_hop_source_id', None), source)
        terminal_source = inbox.get(getattr(robot, 'dmlst_recruitment_terminal_hop_source_id', None), source)
        if not own_direct_seed and (advertised_marker_hop is not None or advertised_terminal_hop is not None):
            outgoing[robot.robot_id] = build_dmlst_recruitment_relay(
                sender_id=robot.robot_id, sequence=sequence, timestamp=current_time,
                received_message=source, marker_source_message=marker_source,
                terminal_source_message=terminal_source,
                recruitment_state=state_code.get(
                    getattr(robot, 'dmlst_recruitment_state', RecruitmentState.UNDECIDED),
                    DMLSTRecruitmentState.UNDECIDED),
            )
        else:
            outgoing[robot.robot_id] = build_dmlst_recruitment_broadcast(
            sender_id=robot.robot_id, root_id=context.root_id, branch_id=context.branch_id,
            exploration_session_id=context.exploration_session_id,
            recovery_session_id=context.session_id, sequence=sequence, timestamp=current_time,
            seed_flags=flags, marker_hop=advertised_marker_hop,
            terminal_hop=advertised_terminal_hop,
            marker_origin_timestamp=marker_origin,
            terminal_origin_timestamp=terminal_origin,
            exploration_evidence=(DMLSTRecruitmentEvidence.DIRECT_ANCHOR_OBSERVATION
                                  if terminal_verified else
                                  (DMLSTRecruitmentEvidence.DIRECT_LOCAL_MOTION
                                   if former_direct else DMLSTRecruitmentEvidence.RELAYED_SESSION)),
            motion_direction_local=direction, motion_valid=former_direct,
            motion_confidence=(robot.seed_exploration_history_confidence
                               if former_direct else 0.0),
            motion_age=max(0.0, current_time - robot.seed_exploration_history_timestamp)
            if former_direct else 0.0,
            recruitment_state=state_code.get(getattr(robot, 'dmlst_recruitment_state', RecruitmentState.UNDECIDED),
                                             DMLSTRecruitmentState.UNDECIDED),
            evidence_is_direct=former_direct or terminal_verified,
            )
    relay_dmlst_recruitment_broadcast_round(
        nodes, outgoing, environment.COMM_RANGE, current_time, DMLST_MESSAGE_TIMEOUT,
        line_of_sight=_marker_sensor_line_of_sight, root_id=context.root_id,
        branch_id=context.branch_id, exploration_session_id=context.exploration_session_id,
        recovery_session_id=context.session_id, received_messages_by_robot=received_messages,
        positions_stable=True,
    )

    def session_received(robot):
        return any(message.root_id == context.root_id and message.branch_id == context.branch_id
                   and message.exploration_session_id == context.exploration_session_id
                   and message.recovery_session_id == context.session_id
                   and is_dmlst_recruitment_message_valid(
                       message, current_time, DMLST_MESSAGE_TIMEOUT,
                       root_id=context.root_id, branch_id=context.branch_id,
                       exploration_session_id=context.exploration_session_id,
                       recovery_session_id=context.session_id)
                   for message in received_messages.get(robot.robot_id, {}).values())

    changed = 0
    # Root is deliberately evaluated first and cannot initialize until its own
    # radio inbox contains the Anchor's multi-hop announcement.
    ordered = [marker] + [robot for robot in swarm_robots if robot is not marker]
    for robot in ordered:
        if not session_received(robot):
            if getattr(robot, 'dmlst_recruitment_session_id', None) == context.session_id:
                robot.dmlst_recruitment_marker_hop = None
                robot.dmlst_recruitment_terminal_hop = None
                robot.dmlst_recruitment_marker_hop_source_id = None
                robot.dmlst_recruitment_terminal_hop_source_id = None
                robot.dmlst_recruitment_marker_hop_origin_timestamp = None
                robot.dmlst_recruitment_terminal_hop_origin_timestamp = None
                robot.dmlst_recruitment_hops_valid = False
                robot.dmlst_recruitment_session_id = None
            if getattr(robot, 'was_initial_shepherd', False):
                observation = build_individual_observation(
                    robot, nodes, anchor, ROBOT_SENSING_RANGE, spatial_grid=observation_grid)
                history_valid = (former_initial_shepherd_history_valid(
                    robot, branch_id=context.branch_id,
                    exploration_session_id=context.exploration_session_id)
                    and robot.seed_exploration_history_confidence >= policy.min_motion_confidence)
                log_former_seed_diagnostic(
                    robot, branch_id=context.branch_id,
                    exploration_session_id=context.exploration_session_id,
                    current_time=current_time, direct_neighbor_count=len(observation.neighbors),
                    former_seed_evidence_valid=history_valid,
                    reject_reason='SESSION_ANNOUNCEMENT_NOT_RECEIVED')
            continue
        observation = build_individual_observation(
            robot, nodes, anchor, ROBOT_SENSING_RANGE, spatial_grid=observation_grid)
        observed = {item.robot_id: item for item in observation.neighbors}
        neighbors = tuple(
            DirectRecruitmentNeighbor(
                message, observed[message.sender_id].relative_position.x,
                observed[message.sender_id].relative_position.y,
                observed[message.sender_id].relative_heading,
                _marker_sensor_line_of_sight(robot, node_by_id[message.sender_id]),
            )
            for message in received_messages.get(robot.robot_id, {}).values()
            if message.sender_id in observed and message.sender_id in node_by_id
        )
        root_seen = observed.get(context.root_id)
        direct_root = (root_seen is not None and _marker_sensor_line_of_sight(robot, marker))
        terminal_context_valid = (getattr(robot, 'dmlst_terminal_seed_valid', False)
                                  and getattr(robot, 'dmlst_terminal_seed_branch_id', None) == context.branch_id
                                  and getattr(robot, 'dmlst_terminal_seed_exploration_session_id', None)
                                  == context.exploration_session_id
                                  and getattr(robot, 'dmlst_terminal_seed_recovery_session_id', None)
                                  == context.session_id and getattr(robot, 'dmlst_terminal_hop', None) == 0)
        local_context = LocalRecruitmentContext(
            root_id=context.root_id, branch_id=context.branch_id,
            exploration_session_id=context.exploration_session_id,
            recovery_session_id=context.session_id, current_time=current_time,
            message_timeout=DMLST_MESSAGE_TIMEOUT, direct_root_marker_link=direct_root,
            self_is_anchor=robot.robot_id == anchor.robot_id,
            self_is_root_marker=robot.robot_id == context.root_id,
            self_is_other_marker=robot.role == 'MARKER' and robot.robot_id != context.root_id,
            self_is_frozen_guard=getattr(robot, 'role_frozen', False) and robot.robot_id != context.root_id,
            is_initial_backtracking_shepherd=terminal_context_valid,
            stationary_verified=(robot.velocity.length_squared() == 0 and
                                 robot.acceleration.length_squared() == 0),
            terminal_seed_constraints_verified=terminal_context_valid,
            neighbors=neighbors,
            initial_backtracking_candidate=robot.robot_id in initial_terminal_ids,
        )
        hop_update = update_local_recruitment_hops(
            robot, local_context, is_root_marker=robot.robot_id == context.root_id,
            is_terminal_seed=terminal_context_valid)
        if hop_update.changed:
            changed += 1
            if hop_update.marker_hop is not None:
                if ENABLE_SIMULATION_VERBOSE_LOG:
                    print(f'[DMLSTMarkerHopRelay] id={robot.robot_id} hop={hop_update.marker_hop} '
                          f'source={hop_update.marker_source_id}')
            if hop_update.terminal_hop is not None:
                if ENABLE_SIMULATION_VERBOSE_LOG:
                    print(f'[DMLSTTerminalHopRelay] id={robot.robot_id} hop={hop_update.terminal_hop} '
                          f'source={hop_update.terminal_source_id}')
            if hop_update.marker_hop is not None and hop_update.terminal_hop is not None:
                if ENABLE_SIMULATION_VERBOSE_LOG:
                    print(f'[DMLSTDualHopEvidence] id={robot.robot_id} '
                          f'marker_hop={hop_update.marker_hop} terminal_hop={hop_update.terminal_hop}')
        before = getattr(robot, 'dmlst_recruitment_state', RecruitmentState.UNDECIDED)
        state = evaluate_local_multi_seed_recruitment(robot, local_context, policy)
        if getattr(robot, 'was_initial_shepherd', False):
            log_former_seed_diagnostic(
                robot, branch_id=context.branch_id,
                exploration_session_id=context.exploration_session_id,
                current_time=current_time, direct_neighbor_count=len(neighbors),
                former_seed_evidence_valid=former_direct,
                reject_reason=getattr(robot, 'dmlst_recruitment_reason', 'UNKNOWN'))
        if state != before:
            changed += 1
            tag = '[DMLSTLocalJoin]' if state == RecruitmentState.MEMBER else '[DMLSTLocalReject]'
            if ENABLE_SIMULATION_VERBOSE_LOG:
                print(f'{tag} id={robot.robot_id} before={getattr(before, "value", before)} '
                      f'after={getattr(state, "value", state)} '
                      f'reason={getattr(robot, "dmlst_recruitment_reason", "UNKNOWN")}')
        # Root receipt is mandatory; other members wait until it has initialized.
        if state == RecruitmentState.MEMBER and (robot is marker or marker.dmlst_active):
            initialize_root_connected_local_member(robot, local_context)
    if ENABLE_SIMULATION_VERBOSE_LOG:
        relay_nodes = [robot for robot in swarm_robots
                       if getattr(robot, 'dmlst_recruitment_session_id', None) == context.session_id]
        marker_hops = [robot.dmlst_recruitment_marker_hop for robot in relay_nodes
                       if robot.dmlst_recruitment_marker_hop is not None]
        terminal_hops = [robot.dmlst_recruitment_terminal_hop for robot in relay_nodes
                         if robot.dmlst_recruitment_terminal_hop is not None]
        states = [getattr(robot, 'dmlst_recruitment_state', RecruitmentState.UNDECIDED)
                  for robot in swarm_robots]
        print(f'[DMLSTRecruitmentRound] marker_hop_valid={len(marker_hops)} '
              f'terminal_hop_valid={len(terminal_hops)} '
              f'dual_hop={sum(robot.dmlst_recruitment_marker_hop is not None and robot.dmlst_recruitment_terminal_hop is not None for robot in relay_nodes)} '
              f'marker_hop_max={max(marker_hops, default=None)} terminal_hop_max={max(terminal_hops, default=None)} '
              f'undecided={sum(state == RecruitmentState.UNDECIDED for state in states)} '
              f'candidate={sum(state == RecruitmentState.CANDIDATE for state in states)} '
              f'member={sum(state == RecruitmentState.MEMBER for state in states)} '
              f'hop_updates={changed} payload_bytes={DMLST_RECRUITMENT_BROADCAST_SIZE} '
              f'transmitted_bytes={len(outgoing) * DMLST_RECRUITMENT_BROADCAST_SIZE}')
        terminal_unrooted = [(robot.robot_id, getattr(robot, 'dmlst_recruitment_reason', 'UNKNOWN'))
                             for robot in swarm_robots if robot.robot_id in initial_terminal_ids
                             and getattr(robot, 'dmlst_recruitment_state', RecruitmentState.UNDECIDED)
                             != RecruitmentState.MEMBER]
        print(f'[DMLSTRecruitmentCoverage] terminal_candidates={len(initial_terminal_ids)} '
              f'terminal_unrooted={len(terminal_unrooted)} reasons={terminal_unrooted}')
    return changed


def broadcast_direct_recovery_marking(
        anchor, swarm_robots, recovery_context, filter_context, received_messages,
        *, sequence, current_time, seed_direct_receivers=False):
    """Send one direct Anchor RMM control packet and retain only local receipt.

    The first direct RMM emitted at the Dead-end may designate its actual
    NORMAL recipients as Recruitment Seeds.  It remains an ordinary RMM on
    the wire: normal robots never relay it.
    """
    if filter_context is None:
        raise ValueError('Recovery marking requires a Filter context')
    if (filter_context.branch_id, filter_context.exploration_session_id,
            filter_context.recovery_session_id, filter_context.root_marker_id,
            filter_context.anchor_id) != (
                recovery_context.branch_id, recovery_context.exploration_session_id,
                recovery_context.session_id, recovery_context.root_id, anchor.robot_id):
        raise ValueError('Filter and Recovery marking contexts are not linked')
    rmm = build_recovery_broadcast(
        sender_id=anchor.robot_id, anchor_id=anchor.robot_id,
        marker_id=recovery_context.root_id, branch_id=recovery_context.branch_id,
        exploration_session_id=recovery_context.exploration_session_id,
        recovery_session_id=recovery_context.session_id,
        filter_epoch=filter_context.filter_epoch, sequence=sequence,
        timestamp=current_time, message_type=RecoveryMessageType.RECOVERY_MARKING,
        filter_hop=None, recruitment_hop=None, recovery_hop=None,
        rmm_received=False,
    )
    deliveries = relay_recovery_broadcast_round(
        (anchor, *swarm_robots), {anchor.robot_id: rmm}, environment.COMM_RANGE,
        current_time, DMLST_MESSAGE_TIMEOUT, line_of_sight=_marker_sensor_line_of_sight,
        anchor_id=anchor.robot_id, marker_id=recovery_context.root_id,
        branch_id=recovery_context.branch_id, filter_epoch=filter_context.filter_epoch,
        exploration_session_id=recovery_context.exploration_session_id,
        recovery_session_id=recovery_context.session_id,
        received_messages_by_robot=received_messages,
        positions_stable=True,
    )
    for robot in swarm_robots:
        if not deliveries.get(robot.robot_id):
            continue
        if (getattr(robot, 'recovery_navigation_phase', None)
                is RecoveryNavigationPhase.RETURNED_TO_NORMAL
                and robot.recovery_target_session_id != recovery_context.session_id):
            # A robot may have returned while this Branch was already marking.
            # The earlier session has committed its arrival to the ledger.
            robot.reset_dmlst_recovery()
        robot.recovery_marking_active = True
        robot.recovery_marking_session_id = recovery_context.session_id
        robot.recovery_marked = True
        robot.recovery_marking_reason = 'DIRECT_RMM_RECEIVED'
        if seed_direct_receivers and getattr(robot, 'role', None) == 'NORMAL':
            robot.recovery_recruitment_seed = True
            robot.recovery_recruitment_session_id = recovery_context.session_id
    return rmm, deliveries


def run_filter_based_recovery_recruitment_round(
        anchor, swarm_robots, context, filter_context, received_messages,
        sequence, current_time):
    """Schedule Seed-based, phase-bounded local Recovery recruitment.

    The inventory is used only for radio delivery and invoking each Robot's
    local evaluator.  Legacy Marker/Former/Terminal seed, dual-hop, and motion
    evidence helpers are deliberately absent from this path.
    """
    marker = next((robot for robot in swarm_robots if robot.robot_id == context.root_id), None)
    if marker is None:
        raise ValueError('FILTER_RECOVERY_ROOT_MISSING')
    nodes = (anchor, *swarm_robots)
    # Recruitment-start control is relayed separately from RMM/RSM.  The Root
    # obtains authority from RSM; each RMM receiver can carry that immutable
    # Anchor-origin control one hop farther, without becoming a target itself.
    start_outgoing = {}
    for robot in swarm_robots:
        can_relay_start = (
            robot.robot_id == context.root_id
            and getattr(robot, 'recovery_recruitment_start_received', False)
            and getattr(robot, 'recovery_recruitment_start_session_id', None) == context.session_id
        ) or (
            robot.robot_id != context.root_id
            and getattr(robot, 'recovery_recruitment_start_received', False)
            and getattr(robot, 'recovery_recruitment_start_session_id', None) == context.session_id
            and ((getattr(robot, 'recovery_marked', False)
                  and getattr(robot, 'recovery_marking_session_id', None) == context.session_id)
                 or getattr(robot, 'parent_link_session_id', None) == context.session_id)
        )
        if not can_relay_start:
            continue
        start_outgoing[robot.robot_id] = build_recovery_broadcast(
            sender_id=robot.robot_id, anchor_id=anchor.robot_id,
            marker_id=context.root_id, branch_id=context.branch_id,
            exploration_session_id=context.exploration_session_id,
            recovery_session_id=context.session_id,
            filter_epoch=filter_context.filter_epoch, sequence=sequence,
            timestamp=current_time,
            message_type=RecoveryMessageType.RECRUITMENT_START_CONTROL,
            filter_hop=None, recruitment_hop=None, recovery_hop=None,
            rmm_received=False, origin_sender_id=anchor.robot_id,
        )
    start_deliveries = relay_recovery_broadcast_round(
        nodes, start_outgoing, environment.COMM_RANGE, current_time, DMLST_MESSAGE_TIMEOUT,
        line_of_sight=_marker_sensor_line_of_sight, anchor_id=anchor.robot_id,
        marker_id=context.root_id, branch_id=context.branch_id,
        filter_epoch=filter_context.filter_epoch,
        exploration_session_id=context.exploration_session_id,
        recovery_session_id=context.session_id,
        received_messages_by_robot=received_messages,
        positions_stable=True,
    )
    for robot in swarm_robots:
        receive_recruitment_start_control(
            robot, context, start_deliveries.get(robot.robot_id, ()),
            current_time=current_time, timeout=DMLST_MESSAGE_TIMEOUT,
            filter_epoch=filter_context.filter_epoch,
        )

    outgoing = {}
    for robot in swarm_robots:
        if not (getattr(robot, 'conditional_recruitment_active', False)
                and getattr(robot, 'conditional_recruitment_session_id', None) == context.session_id
                and getattr(robot, 'recovery_recruitment_hop_valid', False)):
            continue
        phase = getattr(robot, 'recovery_recruitment_phase', None)
        if getattr(phase, 'name', None) not in ('SEED', 'BEFORE_FILTER', 'INSIDE_FILTER'):
            continue
        outgoing[robot.robot_id] = build_recovery_broadcast(
            sender_id=robot.robot_id, anchor_id=anchor.robot_id,
            marker_id=context.root_id, branch_id=context.branch_id,
            exploration_session_id=context.exploration_session_id,
            recovery_session_id=context.session_id,
            filter_epoch=filter_context.filter_epoch, sequence=sequence,
            timestamp=current_time,
            message_type=RecoveryMessageType.RECOVERY_RECRUITMENT,
            filter_hop=None, recruitment_hop=robot.recovery_recruitment_hop,
            recovery_hop=None, rmm_received=False,
            recruitment_phase=RecoveryRecruitmentPhaseCode[phase.name],
        )
    deliveries = relay_recovery_broadcast_round(
        nodes, outgoing, environment.COMM_RANGE, current_time, DMLST_MESSAGE_TIMEOUT,
        line_of_sight=_marker_sensor_line_of_sight, anchor_id=anchor.robot_id,
        marker_id=context.root_id, branch_id=context.branch_id,
        filter_epoch=filter_context.filter_epoch,
        exploration_session_id=context.exploration_session_id,
        recovery_session_id=context.session_id,
        received_messages_by_robot=received_messages,
        positions_stable=True,
    )
    changed = 0
    for robot in swarm_robots:
        before = (getattr(robot, 'conditional_recruitment_active', False),
                  getattr(robot, 'recovery_recruitment_hop', float('inf')),
                  getattr(robot, 'dmlst_active', False))
        result = evaluate_filter_based_recruitment(
            robot, context, deliveries.get(robot.robot_id, ()),
            current_time=current_time, timeout=DMLST_MESSAGE_TIMEOUT,
            filter_epoch=filter_context.filter_epoch,
        )
        after = (getattr(robot, 'conditional_recruitment_active', False),
                 getattr(robot, 'recovery_recruitment_hop', float('inf')),
                 getattr(robot, 'dmlst_active', False))
        changed += before != after
    if ENABLE_SIMULATION_VERBOSE_LOG:
        active = sum(getattr(robot, 'conditional_recruitment_active', False)
                     and getattr(robot, 'conditional_recruitment_session_id', None) == context.session_id
                     for robot in swarm_robots)
        print(f'[FilterRecoveryRecruitmentRound] session={context.session_id} '
              f'active={active} start_relay={len(start_outgoing)} '
              f'transmitted={len(outgoing)} changed={changed} '
              'stabilization=LOCAL_BFS_ONLY branch_coverage=NOT_PROVEN')
    return changed


def log_recovery_recruitment_ground_truth(swarm_robots, context):
    """Emit evaluation-only recruitment metrics without feeding the controller.

    ``exploration_branch_id/session_id`` is the simulator's independent
    exploration-membership label.  It is intentionally read only here: none
    of the returned metrics is used for Filter membership, DMLST, scope
    verification, movement, or terminal state transitions.
    """
    truth_ids = {
        robot.robot_id for robot in swarm_robots
        if (getattr(robot, 'exploration_branch_id', None) == context.branch_id
            and getattr(robot, 'exploration_session_id', None) == context.exploration_session_id
            and robot.role in ('NORMAL', 'SHEPHERD')
            and not getattr(robot, 'role_frozen', False))
    }
    decisions = {
        robot.robot_id: (RecruitmentState.MEMBER
                         if (getattr(robot, 'recovery_target_member', False)
                             and getattr(robot, 'recovery_target_session_id', None)
                             == context.session_id)
                         else RecruitmentState.UNDECIDED)
        for robot in swarm_robots
        if robot.role in ('NORMAL', 'SHEPHERD')
    }
    metrics = measure_recruitment_outcomes(decisions, truth_ids)
    selected = sum(state is RecruitmentState.MEMBER for state in decisions.values())
    precision = metrics.true_positive / selected if selected else 0.0
    recall = metrics.true_positive / len(truth_ids) if truth_ids else 0.0
    rmm_receivers = sum(getattr(robot, 'recovery_marked', False)
                        and getattr(robot, 'recovery_marking_session_id', None) == context.session_id
                        for robot in swarm_robots)
    filter_robots = sum(getattr(robot, 'recovery_filter_active', False)
                         and getattr(robot, 'recovery_filter_session_id', None) == context.session_id
                         for robot in swarm_robots)
    filter_receivers = sum(getattr(robot, 'recovery_filter_and_receiver', False)
                           for robot in swarm_robots)
    bypass = any(getattr(robot, 'recovery_target_member', False)
                 and getattr(robot, 'recovery_target_session_id', None) == context.session_id
                 and not (getattr(robot, 'conditional_recruitment_active', False)
                          and getattr(robot, 'conditional_recruitment_session_id', None)
                          == context.session_id)
                 for robot in swarm_robots)
    print('[RecoveryRecruitmentGroundTruth] '
          f'session={context.session_id} branch={context.branch_id} '
          f'truth_targets={len(truth_ids)} rmm_receivers={rmm_receivers} '
          f'filter_robots={filter_robots} fr={filter_receivers} '
          f'final_targets={selected} TP={metrics.true_positive} FP={metrics.false_positive} '
          f'FN={metrics.false_negative} TN={metrics.true_negative} '
          f'precision={precision:.3f} recall={recall:.3f} filter_bypass={bypass}')
    return metrics


def run_recovery_state_and_boundary_round(
        anchor, swarm_robots, context, filter_context, received_messages, *,
        sequence, current_time, filter_attempt=None, foreign_recovery_ids=frozenset(),
        junction_guidance_relays=None):
    """Broadcast each Robot's own RMM receipt and update Boundary holds locally.

    The swarm inventory is used only to emulate fixed-size one-hop delivery and
    invoke each local calculation.  Each Boundary decision receives its own
    direct observations plus fresh ``RECOVERY_STATE`` packets; it never reads a
    neighbor Robot's Recovery fields.
    """
    boundary_context = RecoveryBoundaryContext(
        anchor_id=anchor.robot_id, root_marker_id=context.root_id,
        branch_id=context.branch_id, exploration_session_id=context.exploration_session_id,
        recovery_session_id=context.session_id, filter_epoch=filter_context.filter_epoch,
    )
    outgoing = {}
    for robot in swarm_robots:
        if ENABLE_CENTRALIZED_BFS_RECOVERY and robot.role == "MARKER":
            continue
        own_rmm = (getattr(robot, 'recovery_marked', False)
                   and getattr(robot, 'recovery_marking_session_id', None) == context.session_id)
        filter_code = (finalized_filter_state_code(robot, boundary_context, completed_attempt=filter_attempt)
                       if ENABLE_CENTRALIZED_BFS_RECOVERY else None)
        state = build_recovery_broadcast(
            sender_id=robot.robot_id, anchor_id=anchor.robot_id,
            marker_id=context.root_id, branch_id=context.branch_id,
            exploration_session_id=context.exploration_session_id,
            recovery_session_id=context.session_id,
            filter_epoch=filter_context.filter_epoch, sequence=sequence,
            timestamp=current_time, message_type=RecoveryMessageType.RECOVERY_STATE,
            filter_hop=filter_code,
            recruitment_hop=None, recovery_hop=None,
            rmm_received=own_rmm,
            outside_normal=(filter_code == RECOVERY_STATE_OUTSIDE_FILTER and not own_rmm
                            and robot.role == 'NORMAL'
                            and robot.robot_id not in foreign_recovery_ids
                            and not getattr(robot, 'recovery_boundary_static_hold', False)
                            and not getattr(robot, 'role_frozen', False)
                            and not (getattr(robot, 'recovery_target_member', False)
                                     and robot.recovery_target_session_id == context.session_id)),
        )
        boundary = (boundary_state_broadcast(robot, boundary_context, sequence=sequence,
                                             current_time=current_time, timeout=DMLST_MESSAGE_TIMEOUT)
                    if (ENABLE_CENTRALIZED_BFS_RECOVERY and ENABLE_RECOVERY_BOUNDARY_NAVIGATION
                        and getattr(robot, 'recovery_boundary_static_hold', False)) else None)
        guidance = junction_guidance_relays.get(robot.robot_id) if junction_guidance_relays else None
        relay = (relay_static_boundary_guidance(
            robot, guidance, sequence=sequence, current_time=current_time, timeout=DMLST_MESSAGE_TIMEOUT)
            if guidance is not None else None)
        outgoing[robot.robot_id] = tuple(packet for packet in (state, boundary, relay) if packet is not None)
    deliveries = relay_recovery_broadcast_round(
        (anchor, *swarm_robots), outgoing, environment.COMM_RANGE,
        current_time, DMLST_MESSAGE_TIMEOUT, line_of_sight=_marker_sensor_line_of_sight,
        anchor_id=anchor.robot_id, marker_id=context.root_id, branch_id=context.branch_id,
        filter_epoch=filter_context.filter_epoch,
        exploration_session_id=context.exploration_session_id,
        recovery_session_id=context.session_id,
        received_messages_by_robot=received_messages,
        positions_stable=True,
    )
    if ENABLE_CENTRALIZED_BFS_RECOVERY:
        return deliveries, boundary_context
    nodes = (anchor, *swarm_robots)
    observation_grid = build_observation_grid(nodes)
    for robot in swarm_robots:
        observation = build_individual_observation(
            robot, nodes, anchor, ROBOT_SENSING_RANGE, spatial_grid=observation_grid)
        direct_by_id = {neighbor.robot_id: neighbor for neighbor in observation.neighbors}
        local_neighbors = []
        for message in deliveries.get(robot.robot_id, ()):
            neighbor = direct_by_id.get(message.sender_id)
            if neighbor is None or neighbor.distance > environment.COMM_RANGE:
                continue
            local_neighbors.append(DirectRecoveryBoundaryNeighbor(
                message, neighbor.relative_position.x, neighbor.relative_position.y,
                math.degrees(math.atan2(neighbor.relative_position.y,
                                        neighbor.relative_position.x)),
                _marker_sensor_line_of_sight(robot, next(
                    item for item in swarm_robots if item.robot_id == message.sender_id)),
            ))
        direction = evaluate_recovery_boundary(
            robot, local_neighbors, boundary_context, current_time=current_time,
            timeout=DMLST_MESSAGE_TIMEOUT)
        if (getattr(robot, 'recovery_boundary_active', False)
                and not getattr(robot, 'recovery_boundary_release_requested', False)):
            # This is initial conservative hold.  Release has no automatic
            # timeout path and must use release_recovery_boundary_hold().
            robot.recovery_boundary_hold = True
            robot.recovery_navigation_phase = RecoveryNavigationPhase.BOUNDARY_HOLD
    return deliveries, boundary_context


def broadcast_due_recovery_state(session, anchor, swarm, *, current_time, foreign_recovery_ids):
    """Send at most one state round for the session's existing radio deadline."""
    filter_context = (session.live_recovery_filter_context if session.dmlst_recovery_runtime_active
                      else session.recovery_filter_context)
    marking_context = (session.live_recovery_marking_context if session.dmlst_recovery_runtime_active
                       else session.recovery_marking_context)
    deadline = session.recovery_state_next_broadcast_at
    if (not ENABLE_RECOVERY_FILTER or marking_context is None or filter_context is None
            or filter_context.recovery_session_id != marking_context.session_id
            or deadline is None or current_time < deadline):
        return None

    formation = session.two_hop_formation
    filter_attempt = (session.live_recovery_filter_attempt if session.dmlst_recovery_runtime_active
                      else formation.tracker.attempt
                      if formation is not None and session.recovery_filter_formation_complete else None)
    sequence = session.recovery_state_sequence
    session.recovery_state_deliveries, session.recovery_boundary_context = run_recovery_state_and_boundary_round(
        anchor, swarm, marking_context, filter_context, session.recovery_state_received,
        sequence=sequence, current_time=current_time, filter_attempt=filter_attempt,
        foreign_recovery_ids=foreign_recovery_ids,
        junction_guidance_relays=(session.bfs_runtime.junction_guidance_relays
                                  if session.dmlst_recovery_runtime_active and session.bfs_runtime is not None
                                  else None),
    )
    session.recovery_state_sequence += 1
    session.recovery_state_next_broadcast_at = current_time + RECOVERY_MARKING_BROADCAST_INTERVAL
    return sequence


def build_dmlst_mid_angle_command_factory(anchor, swarm_robots, context,
                                          recovery_state_deliveries=None,
                                          boundary_context=None):
    """Create local-guide commands without passing world coordinates to navigation."""
    nodes = (anchor, *swarm_robots)
    safety_range = environment.COMM_RANGE * DMLST_COMM_SAFETY_RATIO

    def command_for(robot, messages):
        observation = build_individual_observation(robot, nodes, anchor, ROBOT_SENSING_RANGE)
        seen = {neighbor.robot_id: neighbor for neighbor in observation.neighbors}
        direct = []
        for message in messages:
            neighbor = seen.get(message.sender_id)
            if neighbor is None or neighbor.distance > safety_range:
                continue
            other = next((item for item in nodes if item.robot_id == message.sender_id), None)
            if other is None or not _marker_sensor_line_of_sight(robot, other):
                continue
            direct.append(DirectNavigationNeighbor(
                message, relative_bearing_deg=math.degrees(math.atan2(
                    neighbor.relative_position.y, neighbor.relative_position.x)),
                directly_observed=True,
            ))

        def apply_local_avoidance(command, navigation_phase):
            """Apply only a local correction to an already-valid nominal command."""
            nominal_velocity = getattr(command, 'dmlst_command_velocity_local', (0.0, 0.0))
            if (not DMLST_COLLISION_AVOIDANCE_ENABLED
                    or robot.tree_state != TreeState.LEAF
                    or getattr(robot, 'recovery_filter_formation_hold', False)
                    or getattr(robot, 'recovery_initial_shepherd_hold', False)
                    or getattr(robot, 'recovery_boundary_hold', False)
                    or getattr(robot, 'dmlst_handover_motion_blocked', False)
                    or getattr(robot, 'dmlst_outgoing_transaction', None) is not None
                    or getattr(robot, 'dmlst_confirmed_child_ids', set())
                    or getattr(robot, 'dmlst_pending_child_ids', set())
                    or nominal_velocity == (0.0, 0.0)):
                return command

            # This builder is the simulator sensing boundary.  The avoidance
            # module itself receives only its returned robot-local data.
            obstacle_observation = build_local_obstacle_observation(
                robot, nodes, anchor)
            parent_id = getattr(robot, 'dmlst_parent_id', None)
            parent_neighbor = seen.get(parent_id)
            parent_robot = next((item for item in nodes if item.robot_id == parent_id), None)
            parent_link_valid = bool(
                parent_neighbor is not None and parent_robot is not None
                and getattr(robot, 'dmlst_parent_valid', False)
                and getattr(robot, 'dmlst_parent_confirmation', None) is not None
                and _marker_sensor_line_of_sight(robot, parent_robot)
            )
            if getattr(robot, 'dmlst_avoidance_session_id', None) != context.session_id:
                robot.dmlst_avoidance_session_id = context.session_id
                robot.dmlst_previous_avoidance_bearing = None
                robot.dmlst_avoidance_last_signature = None
            result = choose_local_avoidance_velocity(
                pygame.Vector2(nominal_velocity), obstacle_observation,
                robot_radius=robot.radius,
                # This path is leaf-only; no Parent observation is therefore
                # a failed link, never a root-style parent exemption.
                parent_relative_position=(parent_neighbor.relative_position
                                          if parent_neighbor is not None else pygame.Vector2()),
                parent_link_valid=parent_link_valid,
                communication_range=environment.COMM_RANGE,
                safe_communication_range=safety_range,
                previous_avoidance_bearing=getattr(
                    robot, 'dmlst_previous_avoidance_bearing', None),
            )
            robot.dmlst_avoidance_applied = result.avoidance_applied
            robot.dmlst_avoidance_stop_reason = result.stop_reason
            if result.avoidance_applied and result.movement_allowed:
                robot.dmlst_previous_avoidance_bearing = result.selected_bearing_degrees
            elif not result.avoidance_applied:
                robot.dmlst_previous_avoidance_bearing = None
            corrected = result.corrected_velocity_local
            signature = (navigation_phase, tuple(round(value, 4) for value in nominal_velocity),
                         tuple(round(value, 4) for value in corrected), result.stop_reason,
                         result.avoidance_applied)
            if signature != getattr(robot, 'dmlst_avoidance_last_signature', None):
                robot.dmlst_avoidance_last_signature = signature
                if ENABLE_SIMULATION_VERBOSE_LOG:
                    nominal_bearing = (math.degrees(math.atan2(nominal_velocity[1], nominal_velocity[0]))
                                       if pygame.Vector2(nominal_velocity).length_squared() else None)
                    nominal_speed = pygame.Vector2(nominal_velocity).length()
                    speed_ratio = (result.selected_speed / nominal_speed
                                   if nominal_speed > 1.0e-12 else 0.0)
                    print('[DMLSTAvoidance] '
                          f'id={robot.robot_id} session={context.session_id} phase={navigation_phase} '
                          f'nominal_bearing={nominal_bearing} nominal_velocity={nominal_velocity} '
                          f'corrected_bearing={result.selected_bearing_degrees} '
                          f'corrected_velocity={corrected} speed_ratio={speed_ratio:.4f} '
                          f'applied={result.avoidance_applied} clearance={result.minimum_clearance}')
                if not result.movement_allowed:
                    if ENABLE_SIMULATION_VERBOSE_LOG:
                        print('[DMLSTAvoidanceBlocked] '
                              f'id={robot.robot_id} session={context.session_id} '
                              f'reason={result.stop_reason}')
            return replace(command, dmlst_command_velocity_local=corrected,
                           target_bearing_deg=result.selected_bearing_degrees)
        # Boundary navigation uses this Robot's own direct Recovery-State
        # inbox.  No neighboring Robot instance's Boundary state or coordinate
        # frame is read here.
        filter_session = getattr(robot, 'conditional_recruitment_session_id', None)
        boundary_nav_ready = (
            ENABLE_RECOVERY_BOUNDARY_NAVIGATION
            and filter_session == context.session_id
            and getattr(robot, 'recovery_marked', False)
            and getattr(robot, 'recovery_marking_session_id', None) == context.session_id
            and robot.tree_state == TreeState.LEAF
            and not getattr(robot, 'recovery_boundary_hold', False)
            and not getattr(robot, 'dmlst_handover_motion_blocked', False)
            and not getattr(robot, 'dmlst_confirmed_child_ids', set())
            and not getattr(robot, 'dmlst_pending_child_ids', set())
            and getattr(robot, 'dmlst_outgoing_transaction', None) is None
        )
        if ENABLE_RECOVERY_BOUNDARY_NAVIGATION and getattr(robot, 'recovery_boundary_hold', False):
            return apply_local_avoidance(
                compute_recovery_boundary_navigation((), max_speed=DMLST_MAX_SPEED),
                'BOUNDARY_HOLD')
        if boundary_nav_ready:
            local_boundary_neighbors = []
            for state in (recovery_state_deliveries or {}).get(robot.robot_id, ()):
                neighbor = seen.get(state.sender_id)
                if (neighbor is None or neighbor.distance > safety_range
                        or boundary_context is None):
                    continue
                other = next((item for item in nodes if item.robot_id == state.sender_id), None)
                if other is None or not _marker_sensor_line_of_sight(robot, other):
                    continue
                local_boundary_neighbors.append(DirectRecoveryBoundaryNeighbor(
                    state, neighbor.relative_position.x, neighbor.relative_position.y,
                    math.degrees(math.atan2(neighbor.relative_position.y,
                                            neighbor.relative_position.x)), True,
                ))
            direction = compute_recovery_boundary_direction(
                local_boundary_neighbors, boundary_context,
                current_time=environment.simulation_time, timeout=DMLST_MESSAGE_TIMEOUT)
            marker_reached = bool(getattr(robot, 'dmlst_recovery_complete', False))
            boundary_reached = bool(getattr(robot, 'recovery_boundary_active', False))
            if can_enter_recovery_boundary_navigation(
                    robot, direction, marker_reached=marker_reached,
                    boundary_reached=boundary_reached):
                command = compute_recovery_gap_navigation(
                    direction, max_speed=DMLST_MAX_SPEED)
                if command.reason == 'RMM_GAP_JUNCTION_DIRECTION':
                    return apply_local_avoidance(command, 'BOUNDARY_NAVIGATION')
            if direction.valid:
                robot.recovery_navigation_phase = RecoveryNavigationPhase.BOUNDARY_HOLD
        return apply_local_avoidance(compute_mid_angle_navigation(
            robot.recovery_hop, tuple(direct), session_id=context.session_id,
            branch_id=context.branch_id, root_id=context.root_id,
            current_time=environment.simulation_time, timeout=DMLST_MESSAGE_TIMEOUT,
            local_heading_deg=robot.heading_deg, max_speed=DMLST_MAX_SPEED,
        ), 'MID_ANGLE')
    return command_for


def broadcast_junction_witness(session, robots, robots_by_id):
    handoff = session.junction_handoff
    witness = robots_by_id.get(handoff.robot_id)
    if (witness is None or not handoff.held(witness)
            or environment.simulation_time < handoff.next_broadcast_at):
        return None
    scope = junction_witness_scope(session)
    packet = build_recovery_broadcast(
        **scope, sender_id=witness.robot_id, origin_sender_id=scope['anchor_id'],
        sequence=handoff.sequence, timestamp=environment.simulation_time,
        message_type=RecoveryMessageType.JUNCTION_WITNESS, filter_hop=None,
        recruitment_hop=None, recovery_hop=None, rmm_received=False,
        junction_arrival_radius=handoff.arrival_radius)
    deliveries = relay_recovery_broadcast_round(
        robots, {witness.robot_id: packet}, environment.COMM_RANGE,
        environment.simulation_time, DMLST_MESSAGE_TIMEOUT,
        line_of_sight=_marker_sensor_line_of_sight, **scope,
        received_messages_by_robot=session.recovery_jam_received, positions_stable=True)
    handoff.next_broadcast_at = environment.simulation_time + RECOVERY_MARKING_BROADCAST_INTERVAL
    handoff.sequence += 1
    return packet, deliveries


def junction_witness_scope(session):
    context = session.dmlst_runtime.context
    return dict(
        anchor_id=context.anchor_id, marker_id=context.root_id, branch_id=context.branch_id,
        exploration_session_id=context.exploration_session_id,
        recovery_session_id=context.session_id,
        filter_epoch=session.live_recovery_filter_context.filter_epoch,
    )


def open_next_recovery_branch(next_id, branch_states, robots_by_id, runtime, next_exploration_session,
                              *, protected_ids=frozenset()):
    """Release the selected Branch after the Junction handoff."""
    context = runtime.context
    protected_ids = protected_ids | runtime.active_ids | runtime.junction_approach_ids | {context.root_id, context.anchor_id}
    if branch_states[next_id]['opened'] or not open_selected_branch(
            next_id, branch_states, robots_by_id,
            exploration_session_id=next_exploration_session, protected_ids=protected_ids):
        return False
    simulation_event(f'[RecoveryNextBranchOpened] branch={next_id} recovery_session={context.session_id} '
          f't={environment.simulation_time:.3f}')
    return True


def apply_base_map_geometry(*, base_end_wall_removed):
    """Publish the floor and collision geometry for the current Base outlet."""
    boundary = current_floor_boundary(base_end_wall_removed=base_end_wall_removed,
                                      multi_junction=environment.multi_junction_map_enabled)
    floor = environment.floor_surface
    floor.fill((0, 0, 0, 0))
    pygame.draw.polygon(floor, (255, 255, 255, 255), boundary)
    obstacle = current_obstacle_rect(multi_junction=environment.multi_junction_map_enabled)
    pygame.draw.rect(floor, (0, 0, 0, 0), obstacle)

    environment.walkable_mask = pygame.mask.from_surface(floor)
    environment.cross_points = list(boundary)
    environment.bottom_rect = BASE_CORRIDOR_RECT.copy()
    if base_end_wall_removed:
        environment.bottom_rect.height = BASE_OUTLET_RECT.bottom - BASE_CORRIDOR_RECT.top
    environment.base_end_wall_removed = base_end_wall_removed


def prepare_swarm_sph(robots, reference_density, *, static_passage=None):
    grid = environment.build_physics_grid(robots)
    environment.compute_densities(robots, grid)
    environment.compute_pressures(robots, reference_density)
    compute_sph_only_forces(robots, grid, reference_density, static_passage=static_passage)


def recovery_sph_metrics(swarm, target_ids, tracking_accelerations):
    """Measure crowding for pairs involving a recovery target, without steering."""
    targets = [robot for robot in swarm if robot.robot_id in target_ids]
    if not targets:
        return {}
    closest = []
    overlaps = []
    for robot in targets:
        nearest = float('inf')
        for peer in swarm:
            if peer is robot:
                continue
            distance = robot.position.distance_to(peer.position)
            nearest = min(nearest, distance)
            if peer.robot_id in target_ids and peer.robot_id < robot.robot_id:
                continue
            depth = robot.radius + peer.radius - distance
            if depth > 0:
                overlaps.append(depth)
        if math.isfinite(nearest):
            closest.append(nearest)

    def average(values):
        return sum(values) / len(values) if values else 0.0

    return dict(
        min_center=min(closest, default=0.0), mean_nearest=average(closest),
        overlap_pairs=len(overlaps), mean_depth=average(overlaps), max_depth=max(overlaps, default=0.0),
        mean_density=average([r.density for r in targets]),
        mean_pressure_accel=average([getattr(r, 'last_sph_pressure_force', 0.0) for r in targets]),
        mean_viscosity_accel=average([getattr(r, 'last_sph_viscosity_force', 0.0) for r in targets]),
        mean_candidate_tracking_accel=average(list(tracking_accelerations.values())),
    )


def bfs_max_step_distance():
    return max(environment.EPSILON, (1.0 - DMLST_COMM_SAFETY_RATIO) * environment.COMM_RANGE)


def bfs_recovery_speed(runtime, robot_id=None):
    if runtime.moving_root and robot_id == runtime.context.root_id:
        return GLOBAL_RECOVERY_ANCHOR_MAX_SPEED
    return RECOVERY_MAX_SPEED if runtime.uses_constraint_tree else DMLST_MAX_SPEED


def apply_reclosure_slot_motion(robot, correction, junction_yaw, dt):
    """Actuate a slot correction relative to the held Junction reference."""
    local_error = correction.rotate(junction_yaw - robot.heading_deg)
    velocity = environment.limit_vector(local_error / dt, DMLST_MAX_SPEED)
    return integrate_dmlst_local_command(robot, velocity, dt, (), DMLST_MAX_SPEED)


def boundary_context_matches_recovery(boundary_context, recovery_context):
    return (boundary_context is not None
            and (boundary_context.recovery_session_id, boundary_context.branch_id,
                 boundary_context.root_marker_id, boundary_context.anchor_id,
                 boundary_context.exploration_session_id)
            == (recovery_context.session_id, recovery_context.branch_id, recovery_context.root_id,
                recovery_context.anchor_id, recovery_context.exploration_session_id))


def log_initial_recruitment_observations(swarm, recovery, candidate_ids, *,
                                         current_time, message_timeout, backtrack_session_id,
                                         backtrack_broadcast_sequence, verbose, summary):
    """Sample diagnostics separately from the recruitment round and cohort decisions."""
    hop_summary = {
        hop: {'candidates': 0, 'valid_pose': 0, 'behind': 0,
              'eligible': 0, 'recruited': 0}
        for hop in range(1, BACKTRACK_FIXED_HOPS + 1)
    }
    unconfirmed_hops = {'INFINITE': 0, 'NAN': 0,
                        'NONE_OR_NON_NUMERIC': 0,
                        'NON_INTEGER': 0, 'OUT_OF_RANGE': 0}
    rejection_counts = Counter()
    for candidate in swarm:
        if candidate.role not in ('NORMAL', 'SHEPHERD'):
            continue
        anchor_message_valid = is_message_valid(
            getattr(candidate, 'latest_anchor_message', None),
            current_time, message_timeout,
            session_id=backtrack_session_id,
            sequence=backtrack_broadcast_sequence)
        info = candidate.recruitment_info
        hop = candidate.anchor_hop
        finite_hop, hop_diagnostic = diagnostic_finite_hop_bucket(
            hop, BACKTRACK_FIXED_HOPS)
        eligible = is_recruitment_eligible(info, BACKTRACK_FIXED_HOPS)
        if not anchor_message_valid:
            reason = 'ANCHOR_MESSAGE_INVALID'
        elif getattr(candidate, 'role_frozen', False):
            reason = 'ROLE_FROZEN'
        elif finite_hop is None:
            reason = f'HOP_{hop_diagnostic}'
        elif not candidate.relative_pose_valid:
            reason = 'RELATIVE_POSE_INVALID'
        elif not candidate.is_behind_anchor:
            reason = 'NOT_BEHIND_ANCHOR'
        elif candidate.role != 'NORMAL':
            reason = 'ALREADY_SHEPHERD'
        else:
            reason = 'ELIGIBLE' if eligible else 'RECRUITMENT_INELIGIBLE'
        if not eligible:
            rejection_counts[reason] += 1
        if finite_hop is not None:
            bucket = hop_summary[finite_hop]
            bucket['candidates'] += 1
            bucket['valid_pose'] += int(bool(candidate.relative_pose_valid))
            bucket['behind'] += int(bool(candidate.is_behind_anchor))
            bucket['eligible'] += int(bool(eligible))
            bucket['recruited'] += int(candidate.robot_id in candidate_ids)
        elif hop_diagnostic in unconfirmed_hops:
            unconfirmed_hops[hop_diagnostic] += 1
        if verbose and (anchor_message_valid or hop is not None):
            role_debug(f'initial-recruitment-{backtrack_session_id}-{candidate.robot_id}',
                  '[RecoveryInitialRecruitmentCandidate] '
                  f'id={candidate.robot_id} role={candidate.role} hop={hop} '
                  f'anchor_message_valid={anchor_message_valid} '
                  f'pose_valid={candidate.relative_pose_valid} '
                  f'behind={candidate.is_behind_anchor} '
                  f'frozen={getattr(candidate, "role_frozen", False)} '
                  f'eligible={eligible} hop_diagnostic={hop_diagnostic} '
                  f'rejection={reason}')
    if summary:
        print('[RecoveryInitialRecruitmentHopSummary] '
              f't={current_time:.3f} junction={recovery.junction_id} branch={recovery.branch_geometry["id"]} '
              f'session={recovery.session_id} broadcast_session={backtrack_session_id} '
              f'round={backtrack_broadcast_sequence} recruited={len(candidate_ids)} '
              f'stable={recovery.recovery_initial_recruitment_stable_rounds}/'
              f'{recovery.recovery_initial_recruitment_required_rounds} '
              f'hops={hop_summary} unconfirmed={unconfirmed_hops} '
              f'rejections={dict(rejection_counts.most_common())}')


def log_simulation_summary(current_time, junction_id, branch_id, anchor_mode,
                           dfs_branches, active_sessions, completed_sessions, global_recovery):
    visit_counts = Counter(state['visit_state'] for _, states in dfs_branches.junctions.values()
                           for state in states.values())
    session_progress = []
    for session in active_sessions.values():
        ledger, runtime = session.recovery_completion_ledger, session.bfs_runtime
        tree = runtime.tree.snapshot if runtime is not None else None
        fields = [
            f'junction={session.junction_id}', f'branch={session.branch_geometry.get("id")}',
            f'session={session.session_id}', f'motion={session.dmlst_recovery_runtime_active}',
            f'initial_boundary_created={session.initial_boundary_created}',
            f'static_boundary_count={len(session.static_boundary_ids)}',
        ]
        if ledger is not None:
            fields.append(f'recovery_targets={len(ledger.target_ids)} recovery_completed={len(ledger.arrived_ids)}')
        if tree is not None:
            fields.append(f'connected={len(tree.connected_ids) - int(tree.root_id in tree.connected_ids)} '
                          f'disconnected={len(tree.disconnected_ids)} parent_switches={runtime.parent_switches}')
        if session.metrics is not None:
            fields.append(f'tree_repairs={session.metrics.tree_repair["parent_links_repaired"]}')
        elif runtime is not None and hasattr(runtime, 'repaired_parent_ids'):
            fields.append(f'latest_refresh_repaired_links={len(runtime.repaired_parent_ids)}')
        session_progress.append('(' + ' '.join(fields) + ')')

    global_progress = 'PENDING'
    if global_recovery is not None:
        global_progress = f'session={global_recovery.context.session_id} phase={global_recovery.phase.value}'
        if global_recovery.target_return is not None:
            global_progress += (f' arrived={len(global_recovery.target_return.arrived_ids)}/'
                                f'{len(global_recovery.target_ids)} unknown={len(global_recovery.unknown_ids)}')
        if global_recovery.anchor_return is not None:
            global_progress += f' anchor_arrived={global_recovery.anchor_return.complete}'
        if global_recovery.owns_motion and global_recovery.runtime is not None:
            tree = global_recovery.runtime.tree.snapshot
            if tree is not None:
                global_progress += (f' connected={len(tree.connected_ids) - int(tree.root_id in tree.connected_ids)}'
                                    f' disconnected={len(tree.disconnected_ids)}'
                                    f' parent_switches={global_recovery.runtime.parent_switches}')

    print(f'[SimulationSummary] time={current_time:.3f} junction={junction_id} branch={branch_id} '
          f'anchor_mode={anchor_mode} active_recovery_sessions={len(active_sessions)} '
          f'completed_sessions={len(completed_sessions)} visited_branches={visit_counts["VISITED"]} '
          f'unvisited_branches={visit_counts["UNVISITED"]} '
          f'sessions=[{", ".join(session_progress)}] global_recovery_progress=({global_progress})')


def log_branch_recovery_event(session, current_time, event, *, state, details=''):
    if not ENABLE_SIMULATION_EVENT_LOG:
        return
    context = session.recovery_marking_context
    branch_id = context.branch_id if context is not None else session.branch_geometry.get('id')
    simulation_event(f'[{event}] junction={session.junction_id} branch={branch_id} session={session.session_id} '
          f't={current_time:.6f} state={state}' + (f' {details}' if details else ''))


def observed_junction_marker_matches(dfs_branches, anchor, robots_by_id, yaw, *, departure_marker_id):
    """Associate a centered LiDAR observation using identified, locally visible Markers."""
    matches = {}
    marker_range = min(ANCHOR_ROBOT_SENSING_RANGE, 1.5 * KNOWN_CORRIDOR_WIDTH)
    for junction_id, (branches, states) in dfs_branches.junctions.items():
        setup = dfs_branches.junction_setups[junction_id]
        markers = {
            states[branch['id']]['marker_id']: branch
            for branch in branches
            if states[branch['id']]['marker_id'] not in (None, departure_marker_id)
            and not states[branch['id']].get('marker_released')
        }
        observation = build_individual_observation(
            anchor, (robots_by_id[rid] for rid in markers if rid in robots_by_id), anchor, marker_range)
        for peer in observation.neighbors:
            marker = robots_by_id[peer.robot_id]
            if marker.role != 'MARKER' or not _marker_sensor_line_of_sight(anchor, marker):
                continue
            branch = markers[peer.robot_id]
            observed_angle = math.degrees(math.atan2(peer.relative_position.y, peer.relative_position.x))
            expected_angle = setup.reference_yaw_deg + branch['center_angle'] - yaw
            observed_branches = matches.setdefault(junction_id, set())
            if abs(normalize_angle(observed_angle - expected_angle)) <= 60.0:
                observed_branches.add(branch['id'])
    return matches


def record_observed_opposite_mouth(dfs_branches, recovery, marker, approach_yaw):
    """Use Marker identity and the reciprocal approach bearing to associate an edge."""
    for junction_id, (descriptors, states) in dfs_branches.junctions.items():
        branch_id = find_branch_id_by_marker(marker.robot_id, states)
        if branch_id is None or states[branch_id] is recovery.branch_state:
            continue
        branch = next(descriptor for descriptor in descriptors if descriptor['id'] == branch_id)
        reference = dfs_branches.junction_setups[junction_id].reference_yaw_deg
        if abs(normalize_angle(reference + branch['center_angle'] - approach_yaw - 180.0)) > 45.0:
            continue
        state = states[branch_id]
        if state['visit_state'] == 'UNVISITED' and state['initial_sealed'] and not state['opened']:
            mark_branch_visited(
                branch_id, states, reason='OBSERVED_OPPOSITE_MOUTH', from_opposite_side=True,
                opposite_entry_of=(recovery.junction_id, recovery.branch_geometry['id']))
        recovery.branch_geometry['connected_junction_id'] = junction_id
        return


def observe_direct_boundary_neighbors(robot, robots_by_id, observed, messages, *,
                                      root_id, foreign_recovery_ids, line_of_sight):
    neighbors = []
    for message in messages:
        item = observed.get(message.sender_id)
        sender = robots_by_id.get(message.sender_id)
        if (item is None or sender is None or sender.robot_id == root_id
                or item.distance > environment.COMM_RANGE
                or (message.outside_normal and (sender.robot_id in foreign_recovery_ids
                                                or sender.role != 'NORMAL'
                                                or getattr(sender, 'role_frozen', False)
                                                or getattr(sender, 'recovery_boundary_static_hold', False)))):
            continue
        x, y = item.relative_position
        neighbors.append(DirectRecoveryBoundaryNeighbor(
            message, x, y, math.degrees(math.atan2(y, x)),
            line_of_sight(sender, robot) and line_of_sight(robot, sender),
            item.relative_heading))
    return neighbors


def advance_static_boundary_formation(session, anchor, swarm, robots_by_id, *,
                                      current_time, foreign_recovery_ids):
    """Evaluate one fresh state round and retain the first valid Boundary cohort."""
    runtime = session.bfs_runtime
    formation = session.two_hop_formation
    context = session.recovery_boundary_context
    filter_context = session.recovery_filter_context
    if (not ENABLE_RECOVERY_BOUNDARY_NAVIGATION or not session.recovery_start_acknowledged
            or not session.recovery_filter_formation_complete or formation is None
            or formation.tracker.stage != 'COMPLETE' or filter_context is None
            or formation.context != filter_context or runtime is None
            or session.dmlst_runtime is None or session.dmlst_runtime.failure
            or session.dmlst_runtime.context != runtime.context
            or session.recovery_marking_context != runtime.context
            or not runtime.matches_completion_ledger(session.recovery_completion_ledger)
            or not boundary_context_matches_recovery(context, runtime.context)
            or (context.branch_id, context.exploration_session_id, context.recovery_session_id,
                context.filter_epoch, context.root_marker_id, context.anchor_id)
            != (filter_context.branch_id, filter_context.exploration_session_id,
                filter_context.recovery_session_id, filter_context.filter_epoch,
                filter_context.root_marker_id, filter_context.anchor_id)):
        return

    if not runtime.initial_boundary_created and session.static_boundary_formation_started_at is None:
        session.static_boundary_formation_started_at = current_time
        log_branch_recovery_event(session, current_time, 'StaticBoundaryFormationStart', state='EVALUATING')

    initial_candidates = {}
    candidate_ids = (runtime.static_boundary_ids if runtime.initial_boundary_created
                     else {rid for rid in runtime.active_ids | runtime.junction_approach_ids
                           if session.target_membership.get(rid) == {'FILTER'}})
    nodes = (anchor, *swarm)
    observation_grid = build_observation_grid(nodes) if len(candidate_ids) > 1 else None
    for rid in sorted(candidate_ids):
        if rid in foreign_recovery_ids:
            continue
        robot = robots_by_id[rid]
        local = build_individual_observation(
            robot, nodes, anchor, ROBOT_SENSING_RANGE, spatial_grid=observation_grid)
        neighbors = observe_direct_boundary_neighbors(
            robot, robots_by_id, {peer.robot_id: peer for peer in local.neighbors},
            session.recovery_state_deliveries.get(rid, ()), root_id=context.root_marker_id,
            foreign_recovery_ids=foreign_recovery_ids, line_of_sight=_marker_sensor_line_of_sight)
        reports = direct_outside_normal_reports(
            neighbors, context, current_time=current_time, timeout=DMLST_MESSAGE_TIMEOUT)
        if rid not in runtime.static_boundary_ids and not initial_static_boundary_candidate(
                robot, context, completed_attempt=formation.tracker.attempt,
                outside_reports=reports, allow_completed_filter_hold=True):
            continue
        direction = direct_outside_junction_direction(
            neighbors, context, current_time=current_time, timeout=DMLST_MESSAGE_TIMEOUT,
            outside_reports=reports)
        if rid in runtime.static_boundary_ids:
            was_valid = getattr(robot, 'recovery_boundary_direction_valid', False)
            refresh_static_boundary_guidance(robot, direction, outside_observed=bool(reports))
            if ENABLE_SIMULATION_EVENT_LOG and was_valid != robot.recovery_boundary_direction_valid:
                log_branch_recovery_event(
                    session, current_time, 'StaticBoundaryDirectionChanged',
                    state='VALID' if robot.recovery_boundary_direction_valid else 'UNAVAILABLE',
                    details=f'id={rid} reason={robot.recovery_boundary_reason}')
        else:
            initial_candidates[rid] = direction

    if initial_candidates:
        runtime.commit_initial_boundary(initial_candidates, robots_by_id, context, current_time=current_time)
        # Transfer only committed robots after the permanent hold owns their motion.
        for rid in runtime.static_boundary_ids:
            robot = robots_by_id[rid]
            if (not robot.recovery_boundary_static_hold
                    or robot.recovery_boundary_session_id != context.recovery_session_id):
                continue
            robot.recovery_filter_formation_hold = False
            if (robot.recovery_initial_shepherd_hold
                    and robot.recovery_initial_shepherd_session_id == context.recovery_session_id):
                robot.recovery_initial_shepherd_hold = False
                robot.recovery_initial_shepherd_session_id = None
                robot.recovery_initial_shepherd_hold_position = None
        log_branch_recovery_event(
            session, current_time, 'StaticBoundaryCreated', state='STATIC_HOLD',
            details=f'ids={sorted(runtime.initial_boundary_ids)}')


def run_centralized_bfs_recovery_round(runtime, robots, anchor, swarm_robots, *,
                                       boundary_context, state_deliveries, current_time, dt,
                                       jam_deliveries=None, filter_attempt=None,
                                       sph_accelerations=None, metrics=None, witness_id=None,
                                       completion_ledger=None, foreign_recovery_ids=frozenset(),
                                       root_command=(0.0, 0.0), global_recovery=None, measured_tree=None,
                                       sensor_line_of_sight=_marker_sensor_line_of_sight, approach_diagnostics=None):
    """Build one physics-substep BFS snapshot and independent local commands."""
    context = runtime.context
    constraint_mode = runtime.uses_constraint_tree
    moving_root = runtime.moving_root
    ranked_parent_selection = constraint_mode and not moving_root and ENABLE_HOP_DISTANCE_PARENT_SELECTION
    recovery_speed = bfs_recovery_speed(runtime)
    if completion_ledger is not None and not runtime.matches_completion_ledger(completion_ledger):
        raise ValueError("BFS completion ledger does not match the frozen Recovery targets")
    by_id = {robot.robot_id: robot for robot in robots}
    root = by_id.get(context.root_id)
    if ranked_parent_selection and not hasattr(runtime, 'pending_parent_reviews'):
        runtime.queue_parent_review(runtime.active_ids - runtime.static_boundary_ids, 'INITIAL')
    tree = measured_tree if measured_tree is not None else runtime.refresh(
        robots, root=root, anchor_id=anchor.robot_id, comm_range=environment.COMM_RANGE,
        line_of_sight=sensor_line_of_sight, review_parent_changes=ranked_parent_selection)
    live_edges = runtime.graph_input.connectivity_graph
    detached_links = runtime.detached_links if constraint_mode else ()
    if ENABLE_SIMULATION_EVENT_LOG and constraint_mode and (runtime.repaired_parent_ids or runtime.rejoined_ids or runtime.newly_detached_ids):
        simulation_event(f'[RecoveryTreeRepair] session={context.session_id} generation={tree.generation} '
              f'link_repaired={sorted(runtime.repaired_parent_ids)} '
              f'detached={sorted(runtime.newly_detached_ids)} rejoined={sorted(runtime.rejoined_ids)} '
              f'branch={context.branch_id} t={current_time:.6f}')
        if runtime.newly_detached_ids:
            simulation_event(f'[RecoveryDisconnected] session={context.session_id} branch={context.branch_id} '
                             f'ids={sorted(runtime.newly_detached_ids)} t={current_time:.6f}')
    directed_visibility = {}

    def line_of_sight(first, second):
        # This round does not advance physics. A live edge verified both directions.
        if second.robot_id in live_edges.get(first.robot_id, ()):
            return True
        key = (first.robot_id, second.robot_id, tuple(first.position), tuple(second.position))
        if key not in directed_visibility:
            directed_visibility[key] = sensor_line_of_sight(first, second)
        return directed_visibility[key]

    nodes = (anchor, *swarm_robots)
    jam_deliveries = jam_deliveries or {}
    # Each sensor adapter exposes only observer-local information to the
    # centralized safety calculation. The graph remains a separate input.
    local_observations = {}
    observed_ids = runtime.active_ids | runtime.boundary_ids | {context.root_id}
    observation_grid = build_observation_grid(nodes) if len(observed_ids) > 1 else None
    for node in nodes:
        if node.robot_id not in observed_ids:
            continue
        sensing_range = max(ROBOT_SENSING_RANGE, environment.COMM_RANGE) if moving_root else ROBOT_SENSING_RANGE
        individual = build_individual_observation(
            node, nodes, anchor, sensing_range, include_anchor_as_neighbor=moving_root,
            spatial_grid=observation_grid)
        # Cover a full radio link and one possible endpoint displacement.
        obstacles = build_local_obstacle_observation(
            node, nodes, anchor, sensing_range=environment.COMM_RANGE + dt * recovery_speed,
            include_robot_neighbors=False)
        if moving_root and global_recovery is not None:
            obstacles = replace(obstacles, robot_neighbors=tuple(
                peer for peer in individual.neighbors
                if peer.robot_id not in runtime.target_ids and peer.robot_id != context.root_id))
        neighbors = {item.robot_id: item for item in individual.neighbors}
        own_velocity = node.velocity.rotate(-node.heading_deg)
        local_observations[node.robot_id] = (individual, LocalSafetyObservation(
            node.robot_id, node.radius, neighbors, obstacles, tuple(own_velocity)))

    base_directions = {}
    junction_directions = {}
    if moving_root and global_recovery is not None:
        known_base_routes = dict(global_recovery.base_route_bearings)
        for rid in runtime.active_ids:
            _, local = local_observations[rid]
            robot = by_id[rid]
            packet = global_recovery.grm_received.get(rid)
            if (rid not in known_base_routes and packet is not None
                    and 0 <= current_time - packet.timestamp <= DMLST_MESSAGE_TIMEOUT):
                base_axis = pygame.Vector2(1, 0).rotate(packet.base_bearing_deg - robot.heading_deg)
                anchor_peer = local.neighbors.get(context.root_id)
                directly_on_route = (packet.sender_id == context.root_id and packet.timestamp == current_time
                    and anchor_peer is not None
                    and abs(base_axis.cross(anchor_peer.relative_position)) <= KNOWN_CORRIDOR_WIDTH / 2
                    and packet.anchor_progress - anchor_peer.relative_position.dot(base_axis) >= -robot.radius)
                # A live peer on the same axis can establish the downstream side of the corridor.
                if directly_on_route or any(
                    known_base_routes.get(peer.robot_id) == packet.base_bearing_deg
                    and peer.robot_id in live_edges[rid]
                    and abs(base_axis.cross(peer.relative_position)) <= KNOWN_CORRIDOR_WIDTH / 2
                    and peer.relative_position.dot(base_axis) <= 0
                    for peer in local.neighbors.values()
                ):
                    global_recovery.base_route_bearings[rid] = packet.base_bearing_deg
            if rid in global_recovery.base_route_bearings:
                # Keep the established corridor axis when the Anchor goes out of radio range.
                base_directions[rid] = tuple(pygame.Vector2(1, 0).rotate(
                    global_recovery.base_route_bearings[rid] - robot.heading_deg))
            elif (evidence := global_recovery.junction_route_bearings.get(rid)) is not None:
                bearing, observed_at, max_age = evidence
                if 0 <= current_time - observed_at <= max_age:
                    junction_directions[rid] = tuple(pygame.Vector2(bearing).rotate(-robot.heading_deg))
    boundary_enabled = (ENABLE_RECOVERY_BOUNDARY_NAVIGATION
                        and boundary_context_matches_recovery(boundary_context, context))
    for rid in sorted(runtime.active_ids | runtime.junction_approach_ids):
        robot = by_id[rid]
        was_in_tree = rid in runtime.active_ids
        if runtime.exit_arrived(robot, review_parent_changes=ranked_parent_selection):
            robot.recovery_boundary_direction_local = None
            robot.recovery_boundary_direction_valid = False
            robot.recovery_boundary_hold = False
            if was_in_tree:
                simulation_event(f'[BFSTreeRelease] id={rid} session={context.session_id} source=JUNCTION_ARRIVAL')
            if robot.role == 'SHEPHERD':
                release_robot_to_normal(robot)
                if sph_accelerations is not None:
                    robot.acceleration.update(sph_accelerations[rid])
            robot.mode = RobotMode.EXPLORATION
            robot.dmlst_active = False
            robot.tree_state = TreeState.INACTIVE
            robot.recovery_boundary_navigation_active = False
            robot.recovery_boundary_release_requested = False
            robot.recovery_navigation_phase = RecoveryNavigationPhase.RETURNED_TO_NORMAL
            robot.dmlst_recovery_complete = True
            robot.dmlst_completion_reason = 'JUNCTION_ARRIVED'
            robot.dmlst_command_velocity_local.update(0, 0)
            robot.following_velocity_local.update(0, 0)
            robot.following_type = 'STOP'
            if completion_ledger is not None:
                completion_ledger.record(rid, session_id=context.session_id, junction_arrived=True)
            simulation_event(f'[RecoveryRobotReturnedToNormal] id={rid} session={context.session_id}')
    tree = runtime.tree.snapshot

    reconnection_targets = {}
    if constraint_mode and runtime.detached_components:
        max_bearing_age = environment.COMM_RANGE / recovery_speed
        for component in runtime.detached_components:
            visible = {}
            for rid in component.members:
                robot = by_id[rid]
                observed = local_observations[rid][1].neighbors.values()
                rooted = min((peer for peer in observed if peer.robot_id in tree.connected_ids
                              and peer.distance > environment.EPSILON
                              and line_of_sight(robot, by_id[peer.robot_id])
                              and line_of_sight(by_id[peer.robot_id], robot)),
                             key=lambda peer: (peer.distance, peer.robot_id), default=None)
                if rooted is not None:
                    visible[rid] = rooted
            if visible:
                guide_id = min(visible, key=lambda rid: (visible[rid].distance, rid))
                shared_bearing = tuple(visible[guide_id].relative_position.rotate(by_id[guide_id].heading_deg))
            else:
                shared_bearing = next((bearing for rid in sorted(component.members)
                                       if (bearing := runtime.reconnection_bearing(
                                           rid, current_time, max_age=max_bearing_age)) is not None), None)
            for rid in component.members:
                local = local_observations[rid][1]
                navigation_bearing = shared_bearing
                if moving_root and navigation_bearing is None:
                    evidence = runtime.route_bearings.get(rid)
                    if evidence is not None:
                        bearing, observed_at, max_age = evidence
                        if 0 <= current_time - observed_at <= max_age:
                            navigation_bearing = bearing
                nearest_wall = min(local.obstacles.static_obstacles, key=lambda wall: wall.distance, default=None)
                axis = (tuple(nearest_wall.segment_end_local - nearest_wall.segment_start_local)
                        if nearest_wall is not None else None)
                reconnection_targets[rid] = compute_reconnection_target(
                    visible_direction=tuple(visible[rid].relative_position) if rid in visible else None,
                    remembered_direction=(tuple(pygame.Vector2(navigation_bearing).rotate(-by_id[rid].heading_deg))
                                          if navigation_bearing is not None else None),
                    corridor_axis=axis, speed=recovery_speed)

    directions = {}
    direction_diagnostics = {} if approach_diagnostics is not None else None
    runtime.junction_guidance_relays.clear()
    if boundary_enabled:
        navigation_ids = (runtime.active_ids | runtime.junction_approach_ids) - runtime.static_boundary_ids
        for rid in sorted(navigation_ids):
            robot = by_id[rid]
            local, local_safety = local_observations[rid]
            neighbors = observe_direct_boundary_neighbors(
                robot, by_id, local_safety.neighbors, state_deliveries.get(rid, ()),
                root_id=context.root_id, foreign_recovery_ids=foreign_recovery_ids,
                line_of_sight=line_of_sight)
            outside_direction = direct_outside_junction_direction(
                neighbors, boundary_context, current_time=current_time, timeout=DMLST_MESSAGE_TIMEOUT)
            marker = local_safety.neighbors.get(context.root_id)
            marker_observed = marker is not None and line_of_sight(robot, root)
            marker_goal_radius = DMLST_MARKER_GOAL_RADIUS_FACTOR * environment.ROBOT_RADIUS
            if marker_observed and marker.distance <= marker_goal_radius:
                robot.dmlst_marker_goal_reached = True
            navigation_radius = min(
                ROBOT_SENSING_RANGE, environment.COMM_RANGE * DMLST_COMM_SAFETY_RATIO,
                max(marker_goal_radius, KNOWN_CORRIDOR_WIDTH / 4,
                    robot.radius + root.radius + environment.ROBOT_RADIUS))
            filter_only = getattr(robot, 'recovery_target_basis', ()) == {'FILTER'}
            guidance_rejections = set() if direction_diagnostics is not None else None
            guidance = static_boundary_navigation_direction(
                neighbors, boundary_context, robot_id=rid, direct=outside_direction,
                current_time=current_time, timeout=DMLST_MESSAGE_TIMEOUT, rejections=guidance_rejections)
            near_boundary = any(
                peer_id in local_safety.neighbors
                and local_safety.neighbors[peer_id].distance <= navigation_radius
                and line_of_sight(robot, by_id[peer_id]) and line_of_sight(by_id[peer_id], robot)
                for peer_id in runtime.static_boundary_ids
            )
            can_navigate = (
                rid in runtime.boundary_ids
                or (rid in tree.connected_ids
                    and (filter_only or near_boundary or (marker_observed and marker.distance <= navigation_radius))
                    and not (getattr(robot, 'recovery_boundary_hold', False)
                             or getattr(robot, 'recovery_initial_shepherd_hold', False)
                             or getattr(robot, 'recovery_filter_formation_hold', False)
                             or getattr(robot, 'role_frozen', False)
                             or getattr(robot, 'dmlst_recovery_complete', False)))
            )

            jam_direction = None
            junction_messages = jam_deliveries.get(rid, ())
            if junction_messages:
                if witness_id is None:
                    junction_position = (local.anchor_relative_position if local.anchor_visible
                                         and line_of_sight(robot, anchor) else None)
                else:
                    witness = local_safety.neighbors.get(witness_id)
                    junction_position = (witness.relative_position if witness is not None
                                         and line_of_sight(robot, by_id[witness_id]) else None)
                jam_direction = compute_filter_target_jam_direction(
                    robot, boundary_context, junction_messages,
                    anchor_relative_position=tuple(junction_position) if junction_position is not None else None,
                    current_time=current_time, timeout=DMLST_MESSAGE_TIMEOUT, expected_attempt=filter_attempt,
                    witness_id=witness_id)
            if guidance is not None:
                runtime.junction_guidance_relays[rid] = guidance
            direction = (guidance[0] if guidance is not None else
                         jam_direction if jam_direction is not None and jam_direction.valid else
                         outside_direction if outside_direction.valid else None)
            if direction_diagnostics is not None:
                direction_sender = None
                if guidance is not None:
                    direction_sender = guidance[1].sender_id
                elif direction is not None and direction is jam_direction:
                    direction_sender = anchor.robot_id if witness_id is None else witness_id
                direction_diagnostics[rid] = dict(
                    direction_valid=direction is not None,
                    direction_source=direction.reason if direction is not None else None,
                    direction_sender=direction_sender,
                    direction_evidence_at=direction.evidence_at if direction is not None else None,
                    static_guidance_rejections=sorted(guidance_rejections),
                    outside_direction_reason=outside_direction.reason,
                    direct_junction_reason=jam_direction.reason if jam_direction is not None else 'NO_JUNCTION_PACKET')
            if direction is None:
                continue
            directions[rid] = direction
            if can_navigate and rid not in runtime.boundary_ids and runtime.enter_boundary(rid):
                robot.recovery_navigation_phase = RecoveryNavigationPhase.BOUNDARY_NAVIGATION
                robot.recovery_boundary_navigation_active = True
                if metrics is not None:
                    trigger = 'FILTER_ONLY_IMMEDIATE' if filter_only else 'MARKER_RANGE'
                    metrics.boundary_entry_roles[tree.node_state_by_id[rid].name] += 1
                    metrics.boundary_entry_triggers[trigger] += 1

    tracking_accelerations = {}
    tracking_vectors = {}
    passage = runtime.static_passage(by_id)

    def command_velocity(robot, target, parent=None, *, motion_risk=None, record=True,
                         tracking_output=None, suppress_sph=False):
        if sph_accelerations is None:
            return tuple(target), None
        current = robot.velocity.rotate(-robot.heading_deg)
        acceleration = ((0.0, 0.0) if suppress_sph
                        else sph_accelerations[robot.robot_id].rotate(-robot.heading_deg))
        limits = dict(dt=dt, max_speed=recovery_speed, max_acceleration=environment.MAX_ACCELERATION,
                      parent=parent, robot_radius=robot.radius)
        if motion_risk is None:
            velocity, tracking = combine_bfs_sph_velocity(current, target, acceleration, **limits)
            note = None
        else:
            velocity, tracking, note = couple_recovery_motion(
                current, target, acceleration, motion_risk=motion_risk, **limits)
        if record:
            accelerations, vectors = ((tracking_accelerations, tracking_vectors)
                                      if tracking_output is None else tracking_output)
            accelerations[robot.robot_id] = tracking
            if metrics is not None:
                vectors[robot.robot_id] = tuple(
                    (goal - speed) * environment.MAX_ACCELERATION / recovery_speed
                    for goal, speed in zip(target, current))
        return velocity, note

    validated_snapshots = {}

    def validate_plan_snapshot(graph_input, candidate):
        # Both objects are immutable. Keep references so IDs cannot be reused.
        key = (id(graph_input), id(candidate))
        if key not in validated_snapshots:
            if constraint_mode:
                validate_constraint_tree_snapshot(graph_input, candidate, anchor_id=runtime.excluded_anchor_id)
            else:
                validate_bfs_snapshot(graph_input, candidate)
            validated_snapshots[key] = (graph_input, candidate)

    def recovery_wall_risk(rid, velocity):
        obstacles = local_observations[rid][1].obstacles
        return local_wall_motion_risk(
            tuple(component * dt for component in velocity), obstacles.static_obstacles,
            by_id[rid].radius + DMLST_AVOIDANCE_COLLISION_MARGIN, allow_contact_release=True,
        ) or physical_wall_risk(rid, velocity)

    def reconnection_plan(rid, *, collect_alternatives, tracking_output):
        target, reason = reconnection_targets[rid]
        zero = (0.0, 0.0)
        base_direction = base_directions.get(rid)
        if base_direction is not None and sum(v * d for v, d in zip(target, base_direction)) < 0:
            target, reason = zero, 'GLOBAL_WAIT_FOR_ROUTE_LINK'
        if target == zero:
            return BFSLocalAvoidanceCommand(zero, zero, None, reason, None)
        if dt > DMLST_AVOIDANCE_PREDICTION_TIME:
            return BFSLocalAvoidanceCommand(zero, target, None, 'TIMESTEP_EXCEEDS_PREDICTION', None)
        robot = by_id[rid]
        obstacles = local_observations[rid][1].obstacles

        def wall_risk(velocity):
            if base_direction is not None and sum(v * d for v, d in zip(velocity, base_direction)) < 0:
                return 'GLOBAL_ROUTE_NO_PROGRESS'
            return recovery_wall_risk(rid, velocity)

        candidates = []
        result = choose_local_avoidance_velocity(
            pygame.Vector2(target), obstacles, robot_radius=robot.radius,
            communication_range=environment.COMM_RANGE,
            safe_communication_range=environment.COMM_RANGE * DMLST_COMM_SAFETY_RATIO,
            candidate_risk=wall_risk, collect_candidate=candidates.append if collect_alternatives else None)
        if not result.movement_allowed:
            return BFSLocalAvoidanceCommand(zero, target, None, result.stop_reason, result, reason)
        velocity, note = command_velocity(
            robot, result.corrected_velocity_local, motion_risk=wall_risk, record=not collect_alternatives,
            tracking_output=tracking_output)
        alternatives = tuple(command_velocity(robot, candidate, motion_risk=wall_risk, record=False)[0]
                             for candidate in candidates)
        return BFSLocalAvoidanceCommand(velocity, target, None, reason, result, note, alternatives)

    def build_plan(rid, tree, graph_input, *, collect_alternatives=False, tracking_output=None):
        if moving_root and rid == context.root_id:
            return BFSLocalAvoidanceCommand(
                root_command, root_command, None, 'GLOBAL_ROOT_LIDAR', None,
                alternatives=tuple(tuple(scale * v for v in root_command) for scale in (0.5, 0.25)))
        if rid in runtime.static_boundary_ids or rid in runtime.stationary_ids:
            return None
        robot = by_id[rid]
        parent_id = tree.parent_by_id.get(rid)
        parent = by_id.get(parent_id)
        link = bool(parent is not None and parent_id in graph_input.connectivity_graph[rid])
        eligible = check_bfs_motion_eligibility(robot, root, context, runtime.target_ids,
                                                graph_input, tree, link_valid=link,
                                                leaf_only=CENTRALIZED_BFS_LEAF_ONLY and not constraint_mode,
                                                moving_root=moving_root, filter_context=boundary_context,
                                                snapshot_validator=validate_plan_snapshot)
        approaching = rid in runtime.junction_approach_ids
        if not (eligible.allowed or approaching):
            if (constraint_mode and rid in tree.disconnected_ids and rid not in runtime.boundary_ids
                    and eligible.reason == 'NOT_ELIGIBLE_TREE_NODE'):
                return reconnection_plan(rid, collect_alternatives=collect_alternatives, tracking_output=tracking_output)
            if constraint_mode and eligible.reason == 'INVALID_PARENT_LINK':
                return BFSLocalAvoidanceCommand((0.0, 0.0), (0.0, 0.0), parent_id, eligible.reason, None)
            return None
        direction = directions.get(rid)
        # A navigator still in the Tree can follow its Parent when guidance expires.
        if rid in runtime.boundary_ids and (not constraint_mode or approaching or direction is not None):
            if approaching and (getattr(robot, 'role_frozen', False) or robot.recovery_junction_return_complete):
                return None
            if direction is None:
                return BFSLocalAvoidanceCommand(
                    (0.0, 0.0), (0.0, 0.0), parent_id, 'NO_JUNCTION_DIRECTION', None)
            target = pygame.Vector2(direction.direction_local) * recovery_speed
            if dt > DMLST_AVOIDANCE_PREDICTION_TIME:
                return BFSLocalAvoidanceCommand((0.0, 0.0), tuple(target), parent_id,
                                                'TIMESTEP_EXCEEDS_PREDICTION', None)
            result = choose_local_avoidance_velocity(
                target, local_observations[rid][1].obstacles, robot_radius=robot.radius,
                communication_range=environment.COMM_RANGE,
                safe_communication_range=environment.COMM_RANGE * DMLST_COMM_SAFETY_RATIO)
            velocity, _ = (command_velocity(robot, result.corrected_velocity_local, tracking_output=tracking_output)
                           if result.movement_allowed else ((0.0, 0.0), None))
            return BFSLocalAvoidanceCommand(velocity, tuple(target), parent_id,
                                            result.stop_reason or 'BOUNDARY_NAVIGATION', result)
        observed = local_observations[rid][1].neighbors.get(parent_id)
        if observed is None:
            return BFSLocalAvoidanceCommand((0.0, 0.0), (0.0, 0.0), parent_id,
                                            'PARENT_OBSERVATION_INVALID', None)
        parent_observation = ParentObservation(
            parent_id, (observed.relative_position.x, observed.relative_position.y),
            parent.radius, tree.generation, link, tree.revision if constraint_mode else None,
            allow_overlap=rid in directions and parent_id in passage.get(rid, ()))
        obstacles = local_observations[rid][1].obstacles
        navigation_direction = base_directions.get(rid, junction_directions.get(rid))
        contact_directions = []
        if constraint_mode and observed.distance <= robot.radius + parent.radius + recovery_speed * dt:
            own_velocity = robot.velocity.rotate(-robot.heading_deg)
            contact_directions.append(tuple(observed.relative_velocity + own_velocity))
            recent = getattr(runtime, 'parent_motion_history', {}).get(rid)
            if recent is not None:
                previous_parent, previous_time, previous_velocity = recent
                if previous_parent == parent_id and current_time - previous_time <= DMLST_MESSAGE_TIMEOUT:
                    contact_directions.append(tuple(previous_velocity.rotate(-robot.heading_deg)))
            neighbors = local_observations[rid][1].neighbors
            upstream = min((peer for pid, peer in neighbors.items()
                            if pid != parent_id and pid in graph_input.connectivity_graph[rid]
                            and tree.tree_depth_by_id[pid] < tree.tree_depth_by_id[rid]),
                           key=lambda peer: (peer.distance, peer.robot_id), default=None)
            if upstream is not None:
                contact_directions.append(tuple(upstream.relative_position))

        def coupled_wall_risk(velocity):
            if navigation_direction is not None and sum(v * d for v, d in zip(velocity, navigation_direction)) < 0:
                return 'GLOBAL_ROUTE_NO_PROGRESS'
            return recovery_wall_risk(rid, velocity)

        command = compute_bfs_local_avoidance(
            tree, graph_input, rid, parent_observation, obstacles,
            observation_generation=tree.generation, robot_radius=robot.radius,
            recovery_speed=recovery_speed, dt=dt, communication_range=environment.COMM_RANGE,
            safe_communication_range=environment.COMM_RANGE * DMLST_COMM_SAFETY_RATIO,
            contact_directions=contact_directions,
            physical_wall_risk=(lambda velocity: physical_wall_risk(rid, velocity)) if constraint_mode else None,
            collect_alternatives=collect_alternatives, navigation_direction=navigation_direction)
        target = command.velocity_local
        if target != (0, 0) or (not constraint_mode and command.reason in (
                'PARENT_STOP_DISTANCE', 'ZERO_PARENT_DIRECTION')):
            target, note = command_velocity(
                robot, target, parent_observation, motion_risk=coupled_wall_risk if constraint_mode else None,
                record=not collect_alternatives, tracking_output=tracking_output)
            alternatives = tuple(command_velocity(
                robot, candidate, parent_observation, motion_risk=coupled_wall_risk, record=False,
            )[0] for candidate in command.alternatives)
            if (collect_alternatives and constraint_mode and not moving_root
                    and sph_accelerations is not None and note is None):
                # The coupled velocity passed the local checks but may fail the joint
                # link sweep. Let the existing joint search test tracking alone too.
                guided, _ = command_velocity(
                    robot, command.velocity_local, parent_observation,
                    motion_risk=coupled_wall_risk, record=False, suppress_sph=True)
                if guided != (0, 0) and guided != target:
                    alternatives = (guided, *alternatives)
            return replace(command, velocity_local=target, motion_note=note or command.motion_note,
                           alternatives=alternatives)
        return command

    tracking_by_plan = {}

    def follow(rid, tree, graph_input, *, tracking_output=None):
        vectors = tracking_vectors if tracking_output is None else tracking_output[1]
        vectors.pop(rid, None)
        plan = build_plan(rid, tree, graph_input, tracking_output=tracking_output)
        if tracking_output is None and metrics is not None and plan is not None:
            tracking_by_plan[id(plan)] = vectors.get(rid)
        return plan

    def follow_all(candidate, graph_input, previous=None, *, replan_ids=(), tracking_output=None):
        if previous is not None:
            validate_plan_snapshot(graph_input, candidate)
        result = {}
        planned_ids = runtime.active_ids | runtime.junction_approach_ids
        if moving_root:
            planned_ids = planned_ids | {context.root_id}
        for rid in sorted(planned_ids):
            if (previous is not None
                    and rid not in replan_ids
                    and candidate.parent_by_id.get(rid) == previous.parent_by_id.get(rid)
                    and candidate.node_state_by_id.get(rid) == previous.node_state_by_id.get(rid)
                    and (not constraint_mode
                         or candidate.tree_depth_by_id.get(rid) == previous.tree_depth_by_id.get(rid))):
                # Same observer, Parent, and eligibility in this validated tree.
                plan = plans.get(rid)
            else:
                plan = follow(rid, candidate, graph_input, tracking_output=tracking_output)
            if plan is not None:
                result[rid] = plan
        return result

    def commit_plan_tracking(selected_plans, trial_tracking):
        trial_accelerations, trial_vectors = trial_tracking
        for node, plan in plans.items():
            if selected_plans.get(node) is not plan:
                tracking_accelerations.pop(node, None)
        tracking_accelerations.update(trial_accelerations)
        if metrics is not None:
            for node, plan in selected_plans.items():
                if plan is not plans.get(node):
                    tracking_by_plan[id(plan)] = trial_vectors.get(node)

    observations = {rid: item[1] for rid, item in local_observations.items()}
    max_step_distance = bfs_max_step_distance()
    wall_previews = {}
    swept_links = {}
    joint_checks = {}

    def link_risk(child, parent, observations, velocities, dt, comm_range, safe_comm_range):
        child_velocity = velocities.get(child, (0, 0))
        parent_velocity = velocities.get(parent, (0, 0))
        if child_velocity == parent_velocity == (0, 0):
            return None  # Already verified by the live graph.
        # Observations and timestep are fixed for this planning round.
        key = (child, parent, child_velocity, parent_velocity, comm_range, safe_comm_range)
        if key not in swept_links:
            swept_links[key] = swept_link_risk(
                child, parent, observations, velocities, dt, comm_range, safe_comm_range)
        return swept_links[key]

    def physical_wall_risk(rid, velocity):
        key = (rid, velocity)
        if key not in wall_previews:
            wall_previews[key] = preview_recovery_step_wall_risk(
                by_id[rid], velocity, dt, bfs_recovery_speed(runtime, rid), max_step_distance,
                alternate_axes=constraint_mode)
        return wall_previews[key]

    def check(candidate, velocities, *, allow_radio_margin=False):
        # The observation snapshot may predate the first stop. Every joint
        # trial must predict the newly held endpoints as stationary.
        velocities = {**velocities, **dict.fromkeys(runtime.static_boundary_ids, (0.0, 0.0))}
        if constraint_mode:
            # The joint sweep and physical integrator must use the same endpoint displacements.
            step_speed_limit = max_step_distance / dt
            for rid, velocity in velocities.items():
                limit = min(bfs_recovery_speed(runtime, rid), step_speed_limit)
                speed = math.hypot(*velocity)
                if speed > limit:
                    velocities[rid] = tuple(component * (limit / speed) for component in velocity)
        comm_range = environment.COMM_RANGE
        safe_range = comm_range if allow_radio_margin else comm_range * DMLST_COMM_SAFETY_RATIO
        key = (candidate.root_id, candidate.connected_ids, tuple(candidate.parent_by_id.items()),
               tuple(velocities.items()), safe_range)
        if key not in joint_checks:
            joint_checks[key] = validate_local_joint_commands(
                candidate, observations, velocities, dt=dt, comm_range=comm_range,
                safe_comm_range=safe_range, collision_margin=DMLST_AVOIDANCE_COLLISION_MARGIN,
                physical_wall_risk=physical_wall_risk, link_risk=link_risk,
                allow_wall_contact_release=constraint_mode, protected_links=detached_links)
        return joint_checks[key]

    sample_diagnostics = ENABLE_SIMULATION_VERBOSE_LOG and tree.generation % 60 == 1
    candidate_log_count = 0

    def log_candidate(source, rid, old, pid, candidate, plan, checked, outcome):
        nonlocal candidate_log_count
        if metrics is not None:
            metrics.candidate(source, outcome, plan,
                              checked.reasons_by_id.get(rid, ()) if checked is not None else ())
        if not sample_diagnostics or candidate_log_count >= 24:
            return
        candidate_log_count += 1
        affected = {rid, pid} | candidate.children_by_id[rid]
        if checked is not None:
            affected |= checked.blocked_ids - joint.blocked_ids
        joint_reasons = {node: sorted(checked.reasons_by_id[node])
                         for node in sorted(affected) if node in checked.reasons_by_id} if checked else {}
        nominal = plan.nominal_velocity_local if plan else None
        coupled = plan.velocity_local if plan else None
        pixel = wall_previews.get((rid, coupled))
        print(f'[BFSParentCandidate] session={context.session_id} generation={tree.generation} '
              f'source={source} robot={rid} old={old} candidate={pid} '
              f'hop={candidate.bfs_hop_by_id[rid]} parent_hop={candidate.bfs_hop_by_id[pid]} '
              f'nominal={nominal} coupled={coupled} pixel_wall={pixel} '
              f'local_reason={plan.reason if plan else None} joint_reasons={joint_reasons} '
              f'selected={outcome == "SELECTED"} outcome={outcome}')

    runtime.last_bfs_tracking_acceleration = tracking_accelerations
    live = runtime.graph_input
    previous_live = getattr(runtime, 'last_planning_live_graph', None)
    runtime.last_planning_live_graph = live
    plans = follow_all(tree, live)
    commands = {rid: plan.velocity_local for rid, plan in plans.items()}
    joint = check(tree, commands)
    if moving_root and context.root_id in joint.blocked_ids:
        for scale in (0.5, 0.25, 0.0):
            trial = dict(commands)
            trial[context.root_id] = tuple(scale * v for v in root_command)
            candidate = check(tree, trial)
            if context.root_id not in candidate.blocked_ids:
                commands, joint = trial, candidate
                break
    if metrics is not None:
        metrics.risks(joint, plans)
    def reparent_reasons(rid):
        reasons = set(joint.reasons_by_id.get(rid, ()))
        parent = tree.parent_by_id[rid]
        if parent in joint.blocked_ids:
            reasons.add('UPSTREAM_BLOCKED')
        if rid in getattr(runtime, 'physical_blocked_ids', ()):
            reasons.add('PREVIOUS_PHYSICAL_BLOCK')
        plan = plans.get(rid)
        if plan is not None:
            _, _, rejections = plan.reason.partition(':')
            if rejections:
                reasons.update(reason for reason in rejections.replace('|', ',').replace(':', ',').split(',')
                               if reason not in ('NO_CONTACT_GUIDANCE', 'PARENT_CONTACT_INWARD'))
            elif bfs_risk_categories({plan.reason}) or plan.reason in (
                    'NO_SAFE_CANDIDATE', 'ZERO_PARENT_DIRECTION'):
                reasons.add(plan.reason)
            elif not reasons and plan.reason in ('AVOIDANCE_TURN', 'AVOIDANCE_SLOW', 'FOLLOW_PARENT'):
                velocity = joint.commands.get(rid, (0, 0))
                neighbor = observations[rid].neighbors.get(parent)
                if neighbor is None or neighbor.relative_position.dot(velocity) <= 0:
                    reasons.add('NO_PARENT_PROGRESS')
            if plan.motion_note and plan.motion_note.startswith('RECOVERY_STEP_BLOCKED:'):
                reasons.add(plan.motion_note.partition(':')[2])
        return reasons

    allow_radio_margin = False
    edge_rejections = {}
    if constraint_mode:
        # Budget joint searches and Tree proposals independently each physics round.
        motion_budget = 32
        parent_budget = 12
        goals = {rid: plan.nominal_velocity_local for rid, plan in plans.items()}
        junction_motion_ids = runtime.boundary_ids & directions.keys()

        def loses_checked_motion(checked):
            return any(velocity != (0, 0) and checked.commands.get(node, (0, 0)) == (0, 0)
                       for node, velocity in joint.commands.items())

        def stalled_nodes():
            return {rid for rid in tree.connected_ids & runtime.active_ids
                    if rid in plans and joint.commands.get(rid) == (0, 0)
                    and (reparent_reasons(rid) or plans[rid].reason.startswith((
                        'PARENT_STOP_DISTANCE', 'ZERO_PARENT_DIRECTION')))}

        def motion_options(rid):
            if rid in junction_motion_ids:
                return ()  # Boundary guidance remains the only heading source for this role.
            expanded = build_plan(rid, tree, live, collect_alternatives=True)
            if expanded is None:
                return ()
            if goals[rid] == (0, 0):
                goals[rid] = expanded.nominal_velocity_local
            return (expanded.velocity_local, *expanded.alternatives)

        if not hasattr(runtime, 'joint_motion_option_offsets'):
            runtime.joint_motion_option_offsets = {}
        search = search_feasible_joint_motion(
            tree, observations, commands, joint, focus_ids=stalled_nodes(), options_for=motion_options,
            goals=goals, check=check, dt=dt, comm_range=environment.COMM_RANGE,
            budget=motion_budget, cursor=getattr(runtime, 'joint_motion_cursor', None),
            option_offsets=runtime.joint_motion_option_offsets,
            protected_links=detached_links,
        )
        joint = search.joint
        runtime.joint_motion_cursor = search.cursor
        if metrics is not None:
            metrics.joint_motion_search(search)
        if sample_diagnostics and (search.evaluated or search.deferred):
            print(f'[RecoveryJointSearch] session={context.session_id} generation={tree.generation} '
                  f'trials={search.evaluated} cooperative={search.cooperative_evaluated} '
                  f'resumed={len(search.resumed_ids)} deferred={search.deferred}')

        last_switch = getattr(runtime, 'last_constraint_parent_switch', {})
        parent_cursor = getattr(runtime, 'constraint_reparent_cursor', None)
        at_risk = stalled_nodes()
        if not hasattr(runtime, 'constraint_neighbor_cursor'):
            runtime.constraint_neighbor_cursor = {}
            runtime.constraint_child_cursor = {}
        parent_evaluations = 0
        best = None
        if ranked_parent_selection:
            motion_budget -= search.evaluated
            deferred_parent = object()
            score_args = dict(dt=dt, comm_range=environment.COMM_RANGE, baseline=joint.commands,
                              protected_links=detached_links)
            reviews = runtime.pending_parent_reviews
            for rid in tuple(reviews):
                if rid not in runtime.active_ids or rid in runtime.static_boundary_ids:
                    del reviews[rid]
            if not hasattr(runtime, 'constraint_neighbor_evaluated'):
                runtime.constraint_neighbor_evaluated = {}
            evaluated_neighbors = runtime.constraint_neighbor_evaluated
            for key in tuple(evaluated_neighbors):
                if not isinstance(key, tuple) or key[0] not in at_risk or key[1] not in runtime.active_ids:
                    del evaluated_neighbors[key]

            def ranked_peers(rid):
                local = observations[rid].neighbors
                subtree = {rid}
                pending = [rid]
                while pending:
                    children = tree.children_by_id[pending.pop()]
                    subtree.update(children)
                    pending.extend(children)
                peers = []
                for pid in (live.connectivity_graph[rid] & tree.connected_ids) - subtree:
                    observed = local.get(pid)
                    if (observed is None or not 0 <= observed.distance <= environment.COMM_RANGE
                            or not math.isfinite(observed.relative_heading)
                            or not all(math.isfinite(value) for value in observed.relative_position)):
                        continue
                    peers.append((tree.bfs_hop_by_id[pid], observed.distance, pid))
                return sorted(peers)

            def assess_ranked_parent(focus, rid, old, pid, source):
                nonlocal motion_budget
                try:
                    proposal = build_constraint_reparent_candidate(
                        live, tree, rid, pid, anchor_id=runtime.excluded_anchor_id)
                except ValueError as error:
                    if metrics is not None:
                        metrics.parent_outcomes[f'{source}/INVALID_TREE'] += 1
                        metrics.parent_outcomes[f'constraint_rejected/{error}'] += 1
                    return None
                candidate = proposal.snapshot
                if candidate.connected_ids != tree.connected_ids:
                    return None
                affected_plans = {focus, rid, old, pid} | tree.children_by_id[rid]
                trial_tracking = ({}, {})
                replans = follow_all(candidate, live, previous=tree, replan_ids=affected_plans,
                                     tracking_output=trial_tracking)
                velocities = {node: joint.commands.get(node, (0, 0)) for node in replans}
                for node, replan in replans.items():
                    if node == rid or (velocities[node] == (0, 0)
                                       and (node == focus or replan is not plans.get(node))):
                        velocities[node] = replan.velocity_local
                trial_goals = {node: (replan.nominal_velocity_local if replan is not plans.get(node)
                                      else goals[node])
                               for node, replan in replans.items()}

                def rejection(checked):
                    if (focus in checked.blocked_ids or checked.blocked_ids - joint.blocked_ids
                            or checked.blocked_links - joint.blocked_links
                            or loses_checked_motion(checked)):
                        return 'JOINT_REJECTED'
                    # Local avoidance can legitimately select a lateral step.
                    if any(checked.commands.get(node, (0, 0)) == (0, 0) for node in {rid, focus}):
                        return 'NO_GUIDED_MOTION'
                    return None

                def trial_options(node):
                    if node in junction_motion_ids:
                        return ()
                    expanded = build_plan(node, candidate, live, collect_alternatives=True,
                                          tracking_output=trial_tracking)
                    if expanded is None:
                        return ()
                    if trial_goals[node] == (0, 0):
                        trial_goals[node] = expanded.nominal_velocity_local
                    return (expanded.velocity_local, *expanded.alternatives)

                checked = check(candidate, velocities)
                outcome = rejection(checked)
                if outcome is not None and motion_budget:
                    # The live Tree has already used its share of this round's search budget.
                    trial_search = search_feasible_joint_motion(
                        candidate, observations, velocities, checked, focus_ids={focus, rid},
                        options_for=trial_options, goals=trial_goals, check=check, dt=dt,
                        comm_range=environment.COMM_RANGE, budget=motion_budget, cursor=search.cursor,
                        option_offsets=runtime.joint_motion_option_offsets.copy(), protected_links=detached_links,
                    )
                    motion_budget -= trial_search.evaluated
                    if metrics is not None:
                        metrics.joint_motion_search(trial_search)
                    checked = check(candidate, trial_search.joint.commands)
                    outcome = rejection(checked)
                if outcome is not None:
                    log_candidate(source, rid, old, pid, candidate, replans.get(rid), checked,
                                  outcome if motion_budget else 'MOTION_BUDGET_DEFERRED')
                    return None if motion_budget else deferred_parent

                affected = {node for node in commands.keys() | velocities.keys()
                            if joint.commands.get(node, (0, 0)) != checked.commands.get(node, (0, 0))}
                affected.update((focus, rid))
                before = recovery_motion_score(tree, observations, joint.commands, goals, affected, **score_args)
                after = recovery_motion_score(candidate, observations, checked.commands, trial_goals, affected, **score_args)
                improvement = after[0] - before[0]
                log_candidate(source, rid, old, pid, candidate, replans.get(rid), checked, 'FEASIBLE')
                return proposal, replans, checked, source, rid, old, pid, improvement, focus, trial_tracking

            review_focuses = reviews.keys() & plans.keys() & tree.connected_ids
            for focus in rotate_recovery_ids(at_risk | review_focuses, parent_cursor)[:parent_budget]:
                if parent_evaluations >= parent_budget:
                    break
                runtime.constraint_reparent_cursor = focus
                review = reviews.get(focus)
                children = ([focus] if review is not None else rotate_recovery_ids(
                    recovery_reparent_nodes(focus, joint.blocked_links), runtime.constraint_child_cursor.get(focus)))
                focus_budget = parent_budget if review is not None else min(parent_budget, parent_evaluations + 2)
                for rid in children:
                    if parent_evaluations >= focus_budget:
                        break
                    if rid not in plans or rid not in tree.connected_ids or rid == context.root_id:
                        continue
                    if rid in last_switch and current_time - last_switch[rid] < DMLST_MESSAGE_TIMEOUT:
                        if metrics is not None:
                            metrics.reparent_budget['hysteresis_deferred'] += 1
                        continue
                    old = tree.parent_by_id[rid]
                    source = (review[0].lower() if review is not None else
                              'limiting_child' if rid != focus else 'alternative')
                    ordered = ranked_peers(rid)
                    incumbent_moves = all(joint.commands.get(node, (0, 0)) != (0, 0)
                                          for node in {rid, focus})
                    sweep = (focus, rid)
                    visited = review[1] if review is not None else evaluated_neighbors.setdefault(sweep, set())
                    visited.intersection_update((hop, pid) for hop, _, pid in ordered if pid != old)
                    # Visit in Hop, distance, ID order. A deferred higher-priority
                    # trial leaves the incumbent command in place for this substep.
                    for hop, _, pid in ordered:
                        if pid == old and incumbent_moves:
                            if review is not None:
                                reviews.pop(rid, None)
                            evaluated_neighbors.pop(sweep, None)
                            break
                        if pid == old or (hop, pid) in visited:
                            continue
                        if parent_evaluations >= focus_budget:
                            break
                        parent_evaluations += 1
                        runtime.constraint_child_cursor[focus] = rid
                        result = assess_ranked_parent(focus, rid, old, pid, source)
                        if result is deferred_parent:
                            break
                        if result is not None:
                            best = result
                            break
                        visited.add((hop, pid))
                    else:
                        if review is not None:
                            reviews.pop(rid, None)
                        evaluated_neighbors.pop(sweep, None)
                    if best is not None:
                        break
                if best is not None:
                    break
        else:
            for focus in rotate_recovery_ids(at_risk, parent_cursor)[:parent_budget]:
                if parent_evaluations >= parent_budget:
                    break
                runtime.constraint_reparent_cursor = focus
                reparent_ids = rotate_recovery_ids(recovery_reparent_nodes(focus, joint.blocked_links),
                                                  runtime.constraint_child_cursor.get(focus))
                # Rotate among a mover and its limiting children, then among live
                # neighbors. A dense neighborhood cannot consume the round.
                attempts = []
                for rid in reparent_ids:
                    if rid in last_switch and current_time - last_switch[rid] < DMLST_MESSAGE_TIMEOUT:
                        if metrics is not None:
                            metrics.reparent_budget['hysteresis_deferred'] += 1
                        continue
                    old = tree.parent_by_id[rid]
                    peers = rotate_recovery_ids(live.connectivity_graph[rid] - {old},
                                                runtime.constraint_neighbor_cursor.get(rid))
                    if peers:
                        attempts.append((rid, old, peers[0]))
                    if len(attempts) == 2:
                        break
                for rid, old, pid in attempts[:parent_budget - parent_evaluations]:
                    parent_evaluations += 1
                    runtime.constraint_neighbor_cursor[rid] = pid
                    runtime.constraint_child_cursor[focus] = rid
                    source = 'limiting_child' if rid != focus else 'alternative'
                    try:
                        proposal = build_constraint_reparent_candidate(
                            live, tree, rid, pid, anchor_id=runtime.excluded_anchor_id)
                    except ValueError as error:
                        if metrics is not None:
                            metrics.parent_outcomes[f'{source}/INVALID_TREE'] += 1
                            metrics.parent_outcomes[f'constraint_rejected/{error}'] += 1
                        continue
                    candidate = proposal.snapshot
                    trial_tracking = ({}, {})
                    replans = follow_all(candidate, live, previous=tree, tracking_output=trial_tracking)
                    velocities = {node: (replan.velocity_local if node == focus or replan is not plans.get(node)
                                         else joint.commands.get(node, (0, 0)))
                                  for node, replan in replans.items()}
                    checked = check(candidate, velocities)
                    if (checked.blocked_ids - joint.blocked_ids
                            or (not moving_root and loses_checked_motion(checked))
                            or checked.commands.get(focus, (0, 0)) == (0, 0)):
                        log_candidate(source, rid, old, pid, candidate, replans.get(rid), checked, 'JOINT_REJECTED')
                        continue
                    affected = {node for node in commands.keys() | velocities.keys()
                                if joint.commands.get(node, (0, 0)) != checked.commands.get(node, (0, 0))}
                    trial_goals = dict(goals)
                    for node in affected & replans.keys():
                        if node == rid or trial_goals.get(node, (0, 0)) == (0, 0):
                            trial_goals[node] = replans[node].nominal_velocity_local
                    score_args = dict(dt=dt, comm_range=environment.COMM_RANGE, baseline=joint.commands,
                                      protected_links=detached_links)
                    before = recovery_motion_score(tree, observations, joint.commands, goals, affected, **score_args)
                    after = recovery_motion_score(candidate, observations, checked.commands, trial_goals, affected, **score_args)
                    extra_depth = max(0, candidate.tree_depth_by_id[rid] - tree.tree_depth_by_id[rid])
                    gain = tuple(a - b for a, b in zip(after, before)) + (-extra_depth,)
                    minimum_gain = 0.025 * DMLST_MAX_SPEED * dt
                    if gain[0] <= minimum_gain:
                        log_candidate(source, rid, old, pid, candidate, replans.get(rid), checked, 'NO_MOTION_GAIN')
                        continue
                    log_candidate(source, rid, old, pid, candidate, replans.get(rid), checked, 'FEASIBLE')
                    if best is None or gain > best[0]:
                        best = gain, proposal, replans, checked, source, rid, old, pid, trial_tracking
        if metrics is not None:
            metrics.reparent_budget['constraint_trials'] += parent_evaluations
        if ranked_parent_selection and best is not None:
            old_tree = tree
            (proposal, selected_plans, checked, source, rid, old, pid, improvement,
             focus, trial_tracking) = best
            try:
                tree = runtime.tree.publish_reparent(proposal)
            except ValueError:
                log_candidate(source, rid, old, pid, proposal.snapshot, selected_plans.get(rid),
                              checked, 'PUBLICATION_REJECTED')
                if source in ('initial', 'repair'):
                    runtime.queue_parent_review({rid}, source.upper())
                if runtime.tree.snapshot is not old_tree:
                    tree = runtime.tree.snapshot
                    replans = follow_all(tree, runtime.tree_graph_input, previous=old_tree)
                    commands = {node: (joint.commands.get(node, (0, 0)) if plan is plans.get(node)
                                       else plan.velocity_local) for node, plan in replans.items()}
                    plans, joint = replans, check(tree, commands)
            else:
                last_switch[rid] = current_time
                runtime.last_constraint_parent_switch = last_switch
                runtime.parent_switches += 1
                reviews.pop(rid, None)
                for sweep in tuple(evaluated_neighbors):
                    if sweep[1] == rid:
                        del evaluated_neighbors[sweep]
                log_candidate(source, rid, old, pid, tree, selected_plans.get(rid), checked, 'SELECTED')
                if ENABLE_SIMULATION_EVENT_LOG:
                    old_observation = observations[rid].neighbors.get(old)
                    trigger = (plans[focus].reason if source in ('alternative', 'limiting_child')
                               else source.upper())
                    simulation_event(
                        f'[RecoveryParentSelection] session={context.session_id} branch={context.branch_id} '
                        f'robot={rid} old={old} new={pid} t={current_time:.6f} '
                        f'old_parent_hop={old_tree.bfs_hop_by_id[old]} new_parent_hop={tree.bfs_hop_by_id[pid]} '
                        f'old_depth={old_tree.tree_depth_by_id[rid]} new_depth={tree.tree_depth_by_id[rid]} '
                        f'old_distance={getattr(old_observation, "distance", None)} '
                        f'new_distance={observations[rid].neighbors[pid].distance:.6f} '
                        f'improvement={improvement:.9f} reason={source} focus={focus} prior_motion={trigger}')
                commit_plan_tracking(selected_plans, trial_tracking)
                plans = selected_plans
                commands = checked.commands
                joint = preserve_unresolved_joint_risks(tree, joint, checked, protected_links=detached_links)
            best = None
        if best is not None:
            _, proposal, selected_plans, checked, source, rid, old, pid, trial_tracking = best
            tree = runtime.tree.publish_reparent(proposal)
            commit_plan_tracking(selected_plans, trial_tracking)
            plans = selected_plans
            last_switch[rid] = current_time
            runtime.last_constraint_parent_switch = last_switch
            runtime.parent_switches += 1
            log_candidate(source, rid, old, pid, tree, plans.get(rid), checked, 'SELECTED')
            simulation_event(f'[BFSParentChanged] session={context.session_id} branch={context.branch_id} '
                             f'robot={rid} old={old} new={pid} source={source} t={current_time:.6f}')
            commands = checked.commands
            joint = preserve_unresolved_joint_risks(tree, joint, checked, protected_links=detached_links)
    else:
        # The live graph and current tree links have already been checked. A
        # speculative scan of alternative links is needed only on a graph change
        # or when current recovery motion needs a replacement route.
        needs_radio_trial = (previous_live != live or joint.blocked_ids
                             or any(reparent_reasons(rid)
                                    for rid in tree.connected_ids & runtime.active_ids))
        edge_rejections = {}
        if needs_radio_trial:
            safe_edges, edge_rejections = motion_safe_radio_graph(
                live.connectivity_graph, observations, commands, dt=dt, comm_range=environment.COMM_RANGE,
                link_risk=link_risk)
        if metrics is not None:
            metrics.radio_edge_rejections.update(edge_rejections)

        # Trial edges predict motion safety for one set of commands. Restore the
        # original Tree links needed to offer a route to disconnected portions.
        def build_radio_trial():
            if safe_edges == live.connectivity_graph:
                return live, tree
            proposed = BFSRecoveryInput(context.session_id, context.branch_id, tree.root_id,
                                        live.recovery_target_ids, safe_edges)
            if all(parent in safe_edges[rid] for rid, parent in tree.parent_by_id.items()
                   if parent is not None):
                # Removing non-tree edges cannot shorten a hop or invalidate an
                # existing root path. Keep the filtered graph for later checks.
                return proposed, tree
            return proposed, build_bfs_tree(proposed, generation=tree.generation,
                                            preferred_parents=tree.parent_by_id)

        proposed, trial = build_radio_trial() if needs_radio_trial else (live, tree)
        if trial.connected_ids != tree.connected_ids:
            outside = tree.connected_ids - trial.connected_ids
            for rid in tree.connected_ids - {tree.root_id}:
                parent = tree.parent_by_id[rid]
                if rid in outside or parent in outside:
                    safe_edges[rid].add(parent)
                    safe_edges[parent].add(rid)
            proposed, trial = build_radio_trial()

        def moving(result):
            return sum(v != (0, 0) for rid, v in result.commands.items() if rid in runtime.active_ids)

        changes = sorted(rid for rid in runtime.active_ids
                         if trial.parent_by_id[rid] != tree.parent_by_id[rid])
        if trial.connected_ids == tree.connected_ids and (changes or joint.blocked_ids):
            replans = follow_all(trial, proposed, previous=tree)
            replanned = {rid: plan.velocity_local for rid, plan in replans.items()}
            # The configured margin guides candidate selection. The physical
            # radio range is the hard bound, including every sequential substep.
            checked = check(trial, replanned, allow_radio_margin=True)
            blocked_changes = checked.blocked_ids.intersection(changes)
            outcome = ('JOINT_REJECTED' if blocked_changes else
                       'SELECTED' if moving(checked) > moving(joint) else 'NO_MOTION_GAIN')
            for rid in changes:
                log_candidate('graph', rid, tree.parent_by_id[rid], trial.parent_by_id[rid],
                              trial, replans.get(rid), checked, outcome)
            if outcome == 'SELECTED':
                runtime.publish_bfs_reparent(proposed, trial)
                runtime.parent_switches += len(changes)
                if ENABLE_SIMULATION_EVENT_LOG and changes:
                    parent_changes = [(rid, tree.parent_by_id[rid], trial.parent_by_id[rid]) for rid in changes]
                    simulation_event(f'[BFSGraphReplanned] session={context.session_id} branch={context.branch_id} '
                                     f't={current_time:.6f} changes={len(changes)} parents={parent_changes}')
                tree, plans, commands, joint = trial, replans, replanned, checked
                allow_radio_margin = True

        at_risk = [rid for rid in sorted(tree.connected_ids & runtime.active_ids) if reparent_reasons(rid)]
        if metrics is not None:
            metrics.reparent_budget['at_risk_robot_substeps'] += len(at_risk)
            metrics.reparent_budget['deferred_by_cap'] += max(0, len(at_risk) - 12)
        if len(at_risk) > 12:
            # Rotate the existing per-step budget so higher IDs can also try a Parent.
            offset = (tree.generation - 1) * 12 % len(at_risk)
            at_risk = (at_risk[offset:] + at_risk[:offset])[:12]
        for rid in at_risk:
            reasons = reparent_reasons(rid)
            if not reasons:
                continue
            risks = sorted(bfs_risk_categories(reasons))
            old = tree.parent_by_id[rid]
            neighbors = observations[rid].neighbors
            candidate_graph = runtime.tree_graph_input
            candidates = sorted((pid for pid in candidate_graph.connectivity_graph[rid]
                                 if pid != old and
                                 tree.bfs_hop_by_id[pid] == tree.bfs_hop_by_id[rid] - 1),
                                key=lambda pid: (neighbors[pid].distance if pid in neighbors else math.inf, pid))
            if metrics is not None:
                metrics.reparent_budget['evaluated'] += 1
                if not candidates:
                    metrics.reparent_budget['no_lower_hop_alternative'] += 1
                    metrics.reparent_budget['other_neighbors_available'] += any(
                        pid != old for pid in candidate_graph.connectivity_graph[rid])
            for pid in candidates:
                trial = build_same_hop_reparent_candidate(tree, rid, pid)
                plan = follow(rid, trial, candidate_graph)
                if not plan or plan.velocity_local == (0, 0):
                    log_candidate('alternative', rid, old, pid, trial, plan, None, 'NO_MOTION')
                    continue
                if (joint.commands.get(rid, (0, 0)) != (0, 0)
                        and plan.reason not in ('FOLLOW_PARENT', 'BOUNDARY_NAVIGATION')):
                    log_candidate('alternative', rid, old, pid, trial, plan, None, 'EXISTING_MOTION')
                    continue
                velocities = dict(commands)
                velocities[rid] = plan.velocity_local
                checked = check(trial, velocities, allow_radio_margin=allow_radio_margin)
                if rid in checked.blocked_ids or checked.blocked_ids - joint.blocked_ids:
                    log_candidate('alternative', rid, old, pid, trial, plan, checked, 'JOINT_REJECTED')
                    continue
                log_candidate('alternative', rid, old, pid, trial, plan, checked, 'SELECTED')
                runtime.publish_bfs_reparent(candidate_graph, trial)
                plans[rid] = plan
                runtime.parent_switches += 1
                tree, commands, joint = trial, velocities, checked
                simulation_event(f'[BFSAlternativeParentSelected] [BFSParentChanged] [BFSMotionRecomputed] '
                      f'session={context.session_id} branch={context.branch_id} t={current_time:.6f} '
                      f'robot={rid} old={old} new={pid} '
                      f'risks={risks} reasons={sorted(reasons)}')
                break
            else:
                if sample_diagnostics:
                    print(f'[BFSNoSafeParent] session={context.session_id} robot={rid} '
                          f'risks={risks} reasons={sorted(reasons)}')
        if joint.blocked_ids:
            reducible = {rid for rid in joint.blocked_ids if tree.children_by_id.get(rid)
                         or 'WallRisk' in bfs_risk_categories(joint.reasons_by_id[rid])}
            for ratio in (0.5, 0.25):
                slower = dict(commands)
                for rid in reducible:
                    # A smaller step can preserve a link or stay on the walkable pixels.
                    slower[rid] = tuple(v * ratio for v in commands[rid])
                checked = check(tree, slower, allow_radio_margin=allow_radio_margin)
                if checked.blocked_ids < joint.blocked_ids:
                    if sample_diagnostics:
                        resumed = sorted(joint.blocked_ids - checked.blocked_ids)
                        print(f'[BFSSpeedReduced] session={context.session_id} ratio={ratio} resumed={resumed} '
                              f'reasons={sorted(joint.reasons)}')
                    joint = checked
                    break
    # A moving Junction navigator can exit only through the existing safe
    # Tree update. Static Boundary relays remain in the Tree.
    release_ready = (runtime.boundary_ids & directions.keys()) - runtime.static_boundary_ids
    link_limited = {rid for rid in joint.blocked_ids & release_ready
                    if bfs_risk_categories(joint.reasons_by_id[rid]) == {'LinkRisk'}}
    for rid in sorted(link_limited):
        if runtime.release_boundary(by_id[rid], review_parent_changes=ranked_parent_selection):
            by_id[rid].recovery_navigation_phase = RecoveryNavigationPhase.JUNCTION_APPROACH
            simulation_event(f'[BFSTreeRelease] id={rid} session={context.session_id} '
                  f'source={directions[rid].reason}')
            tree = runtime.tree.snapshot
            trial_tracking = ({}, {})
            replans = follow_all(tree, runtime.tree_graph_input, tracking_output=trial_tracking)
            commands = {node: joint.commands[node]
                        if constraint_mode and plan == plans.get(node) and joint.commands.get(node, (0, 0)) != (0, 0)
                        else plan.velocity_local for node, plan in replans.items()}
            commit_plan_tracking(replans, trial_tracking)
            plans, joint = replans, check(tree, commands, allow_radio_margin=allow_radio_margin)
            break
    if joint.blocked_ids and sample_diagnostics:
        print(f'[BFSJointSafety] blocked={sorted(joint.blocked_ids)} '
              f'risks={sorted(bfs_risk_categories(joint.reasons))} reasons={sorted(joint.reasons)}')
    if constraint_mode:
        for rid, parent_id in tree.parent_by_id.items():
            observed = local_observations[rid][1].neighbors.get(parent_id) if parent_id is not None else None
            if observed is not None and observed.distance > environment.EPSILON:
                bearing = tuple(observed.relative_position.rotate(by_id[rid].heading_deg))
                runtime.remember_parent_bearing(rid, parent_id, bearing, current_time)
        for rid in tree.disconnected_ids:
            if joint.commands.get(rid, (0, 0)) != (0, 0):
                runtime.reconnection_states[rid] = 'RECONNECTING'
            elif rid in joint.blocked_ids:
                runtime.reconnection_states[rid] = 'WAITING_FOR_SAFE_COMPONENT_MOTION'
            else:
                plan = plans.get(rid)
                runtime.reconnection_states[rid] = (
                    f'WAITING:{plan.reason}' if plan is not None else 'WAITING_FOR_RECOVERY_HOLD')
        if sample_diagnostics and runtime.reconnection_states:
            counts = Counter(runtime.reconnection_states.values())
            print(f'[RecoveryDisconnectedDetail] session={context.session_id} generation={tree.generation} '
                  f'components={len(runtime.detached_components)} states={dict(sorted(counts.items()))}')
    risks = [bfs_risk_categories(reasons) for reasons in joint.reasons_by_id.values()]
    runtime.last_motion_diagnostics = (
        len(joint.blocked_ids), sorted(joint.reasons), edge_rejections,
        sum('WallRisk' in categories for categories in risks),
        sum('LinkRisk' in categories for categories in risks),
    )
    if sample_diagnostics and constraint_mode:
        reasons = Counter(plan.reason for plan in plans.values() if plan.velocity_local == (0, 0))
        reasons.update(plan.motion_note for plan in plans.values() if plan.motion_note is not None)
        if reasons:
            print(f'[RecoveryParentMotion] session={context.session_id} generation={tree.generation} '
                  f'reasons={dict(sorted(reasons.items()))}')
    runtime.boundary_link_blocks = sum(
        'LinkRisk' in bfs_risk_categories(reasons) for reasons in joint.reasons_by_id.values())
    if metrics is not None:
        metrics.risks(joint, plans, final=True)
        metrics.plan(runtime, tree, plans, joint, by_id, tracking_by_plan, sph_accelerations)
    if approach_diagnostics is not None:
        for rid in sorted(runtime.junction_approach_ids):
            plan = plans.get(rid)
            avoidance = plan.avoidance_result if plan is not None else None
            approach_diagnostics[rid] = dict(
                generation=tree.generation, tree_exited=rid in runtime.exited_ids,
                parent=plan.parent_id if plan is not None else None,
                plan_reason=plan.reason if plan is not None else 'NO_PLAN',
                target_velocity_local=plan.nominal_velocity_local if plan is not None else None,
                avoidance_velocity_local=tuple(avoidance.corrected_velocity_local) if avoidance is not None else None,
                avoidance_reason=avoidance.stop_reason if avoidance is not None else None,
                coupled_velocity_local=plan.velocity_local if plan is not None else None,
                joint_blocked=rid in joint.blocked_ids, joint_reasons=sorted(joint.reasons_by_id.get(rid, ())),
                final_velocity_local=joint.commands.get(rid, (0.0, 0.0)),
                **direction_diagnostics.get(rid, {'direction_valid': False, 'direction_source': None}))
    return tree, joint.commands


def report_static_boundary_progress(runtime, ledger, *, sequence, ordinary_complete):
    """Report stationary roles separately from moving Junction navigators."""
    if getattr(runtime, 'boundary_report_sequence', None) == sequence:
        return
    runtime.boundary_report_sequence = sequence
    if ENABLE_SIMULATION_VERBOSE_LOG:
        ordinary_targets = runtime.target_ids - runtime.static_boundary_ids
        print(
            f'[StaticRecoveryBoundary] session={runtime.context.session_id} '
            f'branch={runtime.context.branch_id} initial={sorted(runtime.initial_boundary_ids)} '
            f'held={sorted(runtime.static_boundary_ids)} '
            f'navigating={len(runtime.boundary_ids - runtime.static_boundary_ids)} '
            f'ordinary_unrecovered={len(ordinary_targets - ledger.arrived_ids)} '
            f'ordinary_complete={ordinary_complete}'
        )


def finalize_two_hop_filter_targets(swarm, context, filter_context, formation, *, bfs_enabled):
    """Freeze the union of confirmed Filter members and current-session RMM recipients.

    RMM transmission ends at Marker detection. Receipt is not proof of
    physical Branch coverage. Preserve the legacy non-BFS path.
    """
    if (formation is None or formation.context != filter_context
            or formation.tracker.stage != 'COMPLETE'):
        raise ValueError('two-hop Filter completion is not verified')
    index = {robot.robot_id: robot for robot in swarm}
    expected = formation.tracker.expected
    if len(index) != len(swarm) or not expected <= index.keys() or not expected:
        raise ValueError('missing or empty confirmed Filter')
    decisions = {}
    for rid in expected:
        robot = index[rid]
        decision = classify_recovery_target(robot, context, filter_context)
        if ('FILTER' not in decision.basis
                or getattr(robot, 'recovery_filter_formation_attempt_id', None) != formation.tracker.attempt
                or not getattr(robot, 'recovery_filter_formation_hold', False)
                or not getattr(robot, 'recovery_filter_hold_ready', False)):
            raise ValueError('confirmed Filter state or physical hold is missing')
        if not bfs_enabled and not (getattr(robot, 'recovery_marked', False)
                                    and getattr(robot, 'recovery_marking_session_id', None) == context.session_id):
            raise ValueError('DMLST does not support Filter-only targets')
        decisions[rid] = decision
    if bfs_enabled:
        for rid, robot in index.items():
            if rid in decisions:
                continue
            decision = classify_recovery_target(robot, context, filter_context)
            # Only the tracker-confirmed set may contribute Filter membership.
            # An unconfirmed Filter flag must not expand the finalized set.
            if 'BRANCH_RMM' in decision.basis:
                decisions[rid] = replace(decision, basis=frozenset({'BRANCH_RMM'}))
            elif 'PARENT_LINK' in decision.basis:
                decisions[rid] = decision
    for robot in swarm:
        if robot.robot_id in decisions:
            robot.recovery_target_member = True
            robot.recovery_target_session_id = context.session_id
            robot.recovery_target_basis = decisions[robot.robot_id].basis
            robot.recovery_recruitment_phase = RecruitmentPhase.RECRUITED
    return [index[rid] for rid in sorted(decisions)]


def apply_centralized_bfs_physics(robot, runtime, commands, robots_by_id, anchor, swarm_robots, dt, metrics=None):
    """Apply one BFS-owned substep through the existing collision integrator."""
    if getattr(robot, 'recovery_boundary_static_hold', False):
        stop_static_boundary_motion(robot)
        return {'moved': False, 'reasons': frozenset(), 'realized_velocity': pygame.Vector2()}, False
    rid = robot.robot_id
    moving_root = runtime.moving_root and rid == runtime.context.root_id
    if not hasattr(runtime, 'physical_blocked_ids'):
        runtime.physical_blocked_ids = set()
    runtime.physical_blocked_ids.discard(rid)
    velocity = commands.get(rid, (0.0, 0.0))
    if ((not runtime.moving_root and (getattr(robot, 'dmlst_recovery_complete', False)
                                     or getattr(robot, 'recovery_junction_return_complete', False)))
            or rid in runtime.stationary_ids
            or getattr(robot, 'recovery_boundary_hold', False)
            or getattr(robot, 'recovery_initial_shepherd_hold', False)
            or getattr(robot, 'recovery_filter_formation_hold', False)
            or getattr(robot, 'role_frozen', False)):
        velocity = (0.0, 0.0)
    snapshot = runtime.tree.snapshot
    reconnecting = (runtime.uses_constraint_tree and rid in snapshot.disconnected_ids
                    and getattr(runtime, 'reconnection_states', {}).get(rid) == 'RECONNECTING')
    member = (getattr(robot, 'global_recovery_session_id', None) == runtime.context.session_id
              if runtime.moving_root else getattr(robot, 'recovery_target_member', False)
              and getattr(robot, 'recovery_target_session_id', None) == runtime.context.session_id)
    if not moving_root and (rid not in runtime.target_ids
            or (rid in runtime.active_ids and not reconnecting and snapshot.node_state_by_id.get(rid) not in
                ((BFSNodeState.LEAF,) if CENTRALIZED_BFS_LEAF_ONLY and not runtime.uses_constraint_tree else
                 (BFSNodeState.LEAF, BFSNodeState.INTERNAL)))
            or (rid not in runtime.active_ids and rid not in runtime.junction_approach_ids)
            or not member):
        velocity = (0.0, 0.0)
    parent_id = snapshot.parent_by_id.get(rid) if rid in runtime.active_ids else None
    linked_ids = set(snapshot.children_by_id.get(rid, ()))
    if reconnecting:
        linked_ids.update(runtime.detached_neighbors[rid])
    elif parent_id is not None:
        linked_ids.add(parent_id)
    if linked_ids and velocity != (0.0, 0.0):
        # Only these neighbors are consumed. Reobserve them at every tentative pose.
        linked_robots = tuple(robots_by_id[peer_id] for peer_id in linked_ids)

    def observed_tree_links():
        sensing_range = max(ROBOT_SENSING_RANGE, environment.COMM_RANGE) if runtime.moving_root else ROBOT_SENSING_RANGE
        observation = build_individual_observation(
            robot, linked_robots, anchor, sensing_range, include_anchor_as_neighbor=runtime.moving_root)
        seen = {item.robot_id: item for item in observation.neighbors}
        for linked_id in linked_ids:
            peer, neighbor = robots_by_id.get(linked_id), seen.get(linked_id)
            if (peer is None or neighbor is None or neighbor.distance > environment.COMM_RANGE
                    or not _marker_sensor_line_of_sight(robot, peer)
                    or not _marker_sensor_line_of_sight(peer, robot)):
                return False
        return True
    check_links = observed_tree_links if linked_ids and velocity != (0.0, 0.0) else None
    already_lost = False
    if check_links is not None and velocity != (0.0, 0.0) and not check_links():
        already_lost = True
        runtime.physical_blocked_ids.add(rid)
        velocity = (0.0, 0.0)
    robot.following_velocity_local.update(0.0, 0.0)
    robot.following_type = 'STOP'
    if velocity != (0.0, 0.0):
        speed_limit = bfs_recovery_speed(runtime, rid)
        retried = False
        for scale in (1.0, 0.5, 0.25):
            result = integrate_dmlst_local_command(
                robot, tuple(component * scale for component in velocity), dt, (), speed_limit,
                max_step_distance=bfs_max_step_distance(),
                accept_position=check_links, alternate_wall_axes=runtime.uses_constraint_tree)
            if metrics is not None:
                metrics.integration_attempt(result)
            if 'RADIO_LINK_ROLLBACK' not in result['reasons']:
                if 'WALL' in result['reasons']:
                    runtime.physical_blocked_ids.add(rid)
                if retried:
                    result['link_step_reduced'] = True
                if (runtime.uses_constraint_tree and result['moved'] and parent_id is not None
                        and rid not in runtime.boundary_ids):
                    if not hasattr(runtime, 'parent_motion_history'):
                        runtime.parent_motion_history = {}
                    runtime.parent_motion_history[rid] = (
                        parent_id, environment.simulation_time, result['realized_velocity'].copy())
                return result, False
            retried = True
        runtime.physical_blocked_ids.add(rid)
        return result, False
    robot.previous_position.update(robot.position)
    robot.velocity.update(0.0, 0.0)
    robot.acceleration.update(0.0, 0.0)
    robot.filtered_acceleration.update(0.0, 0.0)
    robot.commanded_velocity.update(0.0, 0.0)
    robot.observed_velocity.update(0.0, 0.0)
    return {'moved': False, 'reasons': frozenset({'TREE_LINK_ALREADY_LOST'} if already_lost else ()),
            'realized_velocity': pygame.Vector2()}, already_lost


def carry_global_route_evidence(global_recovery, sessions, robots_by_id, ids, *, line_of_sight):
    """Carry measured local bearings into the disconnected navigation fallback."""
    if not ids:
        return
    now = environment.simulation_time
    runtime = global_recovery.runtime
    routes = runtime.route_bearings
    parent_bearing_max_age = environment.COMM_RANGE / bfs_recovery_speed(runtime)

    def remember(rid, direction, observed_at, max_age, *, local=False, junction=False):
        if rid not in ids or observed_at is None or not 0 <= now - observed_at <= max_age:
            return
        bearing = pygame.Vector2(direction)
        if local:
            bearing = bearing.rotate(robots_by_id[rid].heading_deg)
        evidence = (tuple(bearing), observed_at, max_age)
        if rid not in routes or routes[rid][1] <= observed_at:
            routes[rid] = evidence
        junction_routes = global_recovery.junction_route_bearings
        if junction and (rid not in junction_routes or junction_routes[rid][1] <= observed_at):
            junction_routes[rid] = evidence

    for branch in sessions:
        bfs = branch.bfs_runtime
        if bfs is None:
            continue
        parent_bearings = getattr(bfs, 'last_parent_bearing', {})
        for rid in ids & parent_bearings.keys():
            _, bearing, observed_at = parent_bearings[rid]
            remember(rid, bearing, observed_at, parent_bearing_max_age)

        scope = branch.recovery_boundary_context
        if not boundary_context_matches_recovery(scope, bfs.context):
            continue
        for rid in ids & bfs.junction_guidance_relays.keys():
            direction, packet = bfs.junction_guidance_relays[rid]
            if direction.valid and is_recovery_broadcast_message_valid(
                    packet, now, DMLST_MESSAGE_TIMEOUT, anchor_id=scope.anchor_id, marker_id=scope.root_marker_id,
                    branch_id=scope.branch_id, filter_epoch=scope.filter_epoch,
                    exploration_session_id=scope.exploration_session_id,
                    recovery_session_id=scope.recovery_session_id):
                remember(rid, direction.direction_local, direction.evidence_at,
                         DMLST_MESSAGE_TIMEOUT, local=True, junction=True)
        for rid in bfs.static_boundary_ids & ids:
            robot = robots_by_id[rid]
            guidance = robot.recovery_static_boundary_guidance
            if (robot.recovery_boundary_static_hold and robot.recovery_boundary_direction_valid
                    and guidance is not None and guidance.context == scope):
                remember(rid, robot.recovery_boundary_direction_local, guidance.evidence_at,
                         DMLST_MESSAGE_TIMEOUT, local=True, junction=True)

        marker = robots_by_id.get(bfs.context.root_id)
        if marker is None or marker.robot_id not in ids or marker.role != 'MARKER':
            continue
        incoming = branch.recovery_state_deliveries.get(marker.robot_id, ())
        anchor = robots_by_id[bfs.context.anchor_id]
        local = build_individual_observation(
            marker, (robots_by_id[packet.sender_id] for packet in incoming if packet.sender_id in robots_by_id),
            anchor, min(ROBOT_SENSING_RANGE, environment.COMM_RANGE))
        observations = observe_direct_boundary_neighbors(
            marker, robots_by_id, {peer.robot_id: peer for peer in local.neighbors}, incoming,
            root_id=marker.robot_id, foreign_recovery_ids=frozenset(),
            line_of_sight=line_of_sight)
        direct = direct_outside_junction_direction(
            observations, scope, current_time=now, timeout=DMLST_MESSAGE_TIMEOUT)
        received = static_boundary_navigation_direction(
            observations, scope, robot_id=marker.robot_id, direct=direct,
            current_time=now, timeout=DMLST_MESSAGE_TIMEOUT)
        direction = received[0] if received is not None else direct
        if direction.valid:
            remember(marker.robot_id, direction.direction_local, direction.evidence_at,
                     DMLST_MESSAGE_TIMEOUT, local=True, junction=True)


def global_substep_line_of_sight():
    """Share directed sensor queries while a Global substep's positions are fixed."""
    measured = {}

    def line_of_sight(sender, receiver):
        key = sender.robot_id, receiver.robot_id
        if key not in measured:
            measured[key] = _marker_sensor_line_of_sight(sender, receiver)
        return measured[key]

    return line_of_sight


def initialize_global_tree_and_transfer(global_recovery, robots, robots_by_id, anchor, swarm, dfs_branches,
                                        branch_history, active_sessions, branch_owners, *, line_of_sight):
    global_recovery.capture_deployment(swarm, dfs_branches, branch_history)
    deliveries = global_recovery.broadcast_due(
        anchor, swarm, now=environment.simulation_time, timeout=DMLST_MESSAGE_TIMEOUT,
        line_of_sight=line_of_sight)
    global_recovery.collect_targets(swarm, active_sessions.values(), deliveries)
    # The measured graph uses current positions. Validate it before releasing roles.
    tree = global_recovery.runtime.refresh_measured_graph(
        robots, comm_range=environment.COMM_RANGE, line_of_sight=line_of_sight)
    carry_global_route_evidence(global_recovery, branch_history, robots_by_id,
                                global_recovery.target_ids, line_of_sight=line_of_sight)
    global_recovery.transfer_motion(anchor, robots_by_id, global_recovery.target_ids,
                                    active_sessions=active_sessions, branch_owners=branch_owners)
    simulation_event(f'[GlobalTreeInitialized] session={global_recovery.context.session_id} '
          f'root={tree.root_id} connected={len(tree.connected_ids) - 1} '
          f'disconnected={len(tree.disconnected_ids)}')
    return tree


def run_global_recovery_substep(global_recovery, robots, robots_by_id, anchor, swarm_robots, scan, dt, *,
                                reference_density, branch_history, line_of_sight, measured_tree=None):
    """Advance the shared planner and integrate each Global-owned robot once."""
    if global_recovery.phase is GlobalRecoveryPhase.COMPLETE:
        stop_anchor(anchor)
        return
    if measured_tree is None:
        deliveries = global_recovery.broadcast_due(
            anchor, swarm_robots, now=environment.simulation_time, timeout=DMLST_MESSAGE_TIMEOUT,
            line_of_sight=line_of_sight)
        added = global_recovery.add_grm_targets(deliveries)
        if added:
            carry_global_route_evidence(global_recovery, branch_history, robots_by_id, added,
                                        line_of_sight=line_of_sight)
            global_recovery.transfer_motion(anchor, robots_by_id, added)
    runtime = global_recovery.runtime
    root_command = global_base_root_command(anchor, scan, dt)
    prepare_swarm_sph(swarm_robots, reference_density)
    _, commands = run_centralized_bfs_recovery_round(
        runtime, robots, anchor, swarm_robots, boundary_context=None, state_deliveries={},
        current_time=environment.simulation_time, dt=dt,
        sph_accelerations={robot.robot_id: robot.acceleration.copy() for robot in swarm_robots},
        root_command=root_command, global_recovery=global_recovery, measured_tree=measured_tree,
        sensor_line_of_sight=line_of_sight)
    # The shared joint preview checks all endpoint fractions. The physical
    # integrator also checks the live links before and after each committed pose.
    for rid in (anchor.robot_id, *sorted(global_recovery.target_ids)):
        result, link_lost = apply_centralized_bfs_physics(
            robots_by_id[rid], runtime, commands, robots_by_id, anchor, swarm_robots, dt)
        if rid == anchor.robot_id:
            global_recovery.anchor_progress += result['realized_velocity'].rotate(-anchor.heading_deg).x * dt
        if link_lost:
            commands = {}
    for robot in swarm_robots:
        if robot.robot_id in global_recovery.target_ids:
            continue
        if (robot.role == 'NORMAL' and not robot.role_frozen
                and not robot.recovery_boundary_static_hold and not robot.recovery_boundary_hold
                and not robot.recovery_initial_shepherd_hold and not robot.recovery_filter_formation_hold
                and robot.robot_id not in global_recovery.pending_hold_ids):
            integrate_sph_only_robot(robot, dt)
        else:
            stop_static_boundary_motion(robot)
    global_recovery.observe_returns(anchor, robots_by_id, commands)


def register_marker_crossings(robots, anchor, marker, branch_id, exploration_session_id,
                              marker_axis_offset, previous_offsets, sensing_range, half_width,
                              *, mouth_offset_local=None):
    """Register local evidence of entry or repeated observations inside the mouth.

    The Marker is not necessarily at the entrance centre. When available, the
    calibrated entrance offset comes from the Anchor's existing local Branch
    geometry and Marker observation. No global region membership is assigned.
    Robots beyond reliable local evidence remain unknown; this is not a complete
    distributed membership/exit detection protocol.
    """
    crossed = []
    visible = set()
    margin = max(float(environment.ROBOT_RADIUS), 1.0e-6)
    for robot in robots:
        if (robot is anchor or robot.robot_id == anchor.robot_id
                or robot.role not in ('NORMAL', 'SHEPHERD')
                or getattr(robot, 'role_frozen', False) or robot.dmlst_active):
            continue
        membership = (robot.exploration_branch_id, robot.exploration_session_id)
        if membership != (None, None):
            continue
        observation = build_individual_observation(robot, (marker,), anchor, sensing_range)
        seen = next((item for item in observation.neighbors if item.robot_id == marker.robot_id), None)
        if seen is None or not _marker_sensor_line_of_sight(robot, marker):
            continue
        visible.add(robot.robot_id)
        local = (-seen.relative_position).rotate(-seen.relative_heading - marker_axis_offset)
        if mouth_offset_local is not None:
            local = local - mouth_offset_local
        previous = previous_offsets.get(robot.robot_id)
        previous_offsets[robot.robot_id] = (local.x, local.y)
        crossing = (previous is not None and previous[0] < 0 <= local.x
                    and abs(previous[1]) <= half_width and abs(local.y) <= half_width)
        # Recover missed crossings only from consecutive, direct, unobstructed
        # observations in a bounded entrance strip with calibrated geometry.
        inside = (mouth_offset_local is not None and previous is not None
                  and margin <= previous[0] <= sensing_range
                  and margin <= local.x <= sensing_range
                  and abs(previous[1]) <= half_width - margin
                  and abs(local.y) <= half_width - margin)
        if crossing or inside:
            crossed.append(robot.robot_id)
    for rid in set(previous_offsets) - visible:
        del previous_offsets[rid]
    if crossed:
        register_exploration_membership(robots, crossed, branch_id, exploration_session_id, anchor.robot_id)
    return crossed


def discover_dmlst_recovery_cohort(robots, anchor, marker, marker_axis_offset,
                                    mouth_offset_local, sensing_range, comm_range,
                                    initial_shepherd_ids, anchor_heading_deg):
    """Simulated synchronous recovery-discovery flood using local relative poses.

    The entrance's outward half-plane is a provisional branch boundary. The
    current map can have loop connections, so this is not general topological
    branch identification. No world-position classification or old crossing
    history is used. The simulator orchestrates rounds; no discovery wire
    protocol is implemented here. LOS is a sensor simulation restriction.
    The marker plane is evaluated in the relayed marker frame, so a valid path
    around a corner is retained.  The Shepherd plane is only evaluated while an
    edge is at the Anchor-local terminal corridor; this is simulator geometry
    used to model a communication boundary, not robot-side global-map control.
    Returns inside IDs, outside IDs, unreachable IDs, and diagnostics.
    """
    if marker is None or marker is anchor or marker.role != 'MARKER':
        raise ValueError('RECOVERY_DISCOVERY_ROOT_INVALID')
    if marker_axis_offset is None or mouth_offset_local is None:
        raise ValueError('RECOVERY_DISCOVERY_MOUTH_NOT_CALIBRATED')
    link_range = min(float(sensing_range), float(comm_range))
    if not math.isfinite(link_range) or link_range <= 0:
        raise ValueError('RECOVERY_DISCOVERY_RANGE_INVALID')
    mobile = {r.robot_id: r for r in robots
              if r is not anchor and r.robot_id != anchor.robot_id
              and r.role in ('NORMAL', 'SHEPHERD')
              and not getattr(r, 'role_frozen', False)}
    shepherd_ids = set(initial_shepherd_ids)
    if not shepherd_ids or not shepherd_ids <= set(mobile):
        raise ValueError('RECOVERY_DISCOVERY_INITIAL_SHEPHERDS_INVALID')
    # The recruited group occupies the terminal cross-section.  Its most
    # Anchor-side projection is the conservative exit plane: every recruited
    # Shepherd remains eligible; a relay may not jump past it toward Anchor.
    def anchor_local_x(robot):
        return (robot.position - anchor.position).rotate(-anchor_heading_deg).x
    shepherd_exit_x = max(anchor_local_x(mobile[rid]) for rid in shepherd_ids)
    terminal_half_width = 0.5 * float(KNOWN_CORRIDOR_WIDTH) + float(environment.ROBOT_RADIUS)
    blocked_start = blocked_end = 0
    boundary_outside_ids = set()
    nodes = {**mobile, marker.robot_id: marker}
    # Pose expressed in the entrance frame: x outward, y transverse.
    poses = {
    marker.robot_id: (
        pygame.Vector2(0.0, 0.0),
        -marker_axis_offset
    )}
    frontier = {marker.robot_id}
    while frontier:
        pending = {}
        for sender_id in sorted(frontier):
            sender = nodes[sender_id]
            position, heading = poses[sender_id]
            observation = build_individual_observation(
                sender, tuple(nodes.values()), anchor, link_range)
            for neighbor in sorted(observation.neighbors, key=lambda n: n.robot_id):
                rid = neighbor.robot_id
                if rid not in mobile or rid in poses or rid in pending:
                    continue
                if not _marker_sensor_line_of_sight(sender, mobile[rid]):
                    continue
                if neighbor.relative_heading is None:
                    continue
                candidate_position = position + neighbor.relative_position.rotate(heading)
                # Do not let a radio edge cross from the current branch through
                # the Marker mouth toward the Junction.  This is an edge test,
                # rather than a global marker-x classification.
                if position.x >= 0.0 and candidate_position.x < 0.0:
                    blocked_start += 1
                    boundary_outside_ids.add(rid)
                    continue
                sender_x = anchor_local_x(sender)
                candidate_x = anchor_local_x(mobile[rid])
                terminal_edge = (abs((sender.position - anchor.position).rotate(-anchor_heading_deg).y) <= terminal_half_width
                                 and abs((mobile[rid].position - anchor.position).rotate(-anchor_heading_deg).y) <= terminal_half_width)
                if terminal_edge and sender_x <= shepherd_exit_x < candidate_x:
                    blocked_end += 1
                    boundary_outside_ids.add(rid)
                    continue
                pending[rid] = (
                    candidate_position,
                    normalize_angle(heading + neighbor.relative_heading),
                )
        poses.update(pending)
        frontier = set(pending)
    # This is a geometric entrance-side rule, not a complete branch map.
    # Disconnected/unknown nodes cannot be silently declared outside.
    inside = set(poses) - {marker.robot_id}
    outside = boundary_outside_ids - inside
    unknown = set(mobile) - inside - outside
    disconnected_shepherds = shepherd_ids - inside
    return inside, outside, unknown, {
        'blocked_start_edges': blocked_start,
        'blocked_end_edges': blocked_end,
        'disconnected_shepherd_ids': disconnected_shepherds,
        'shepherd_exit_x': shepherd_exit_x,
    }


def advance_centralized_bfs_initialization(runtime, bfs_runtime, robots, robots_by_id,
                                           anchor, stationary, *, start_acknowledged):
    """Initialize only after the existing ACK and finalized target ledger."""
    if (bfs_runtime is None or start_acknowledged is not True
            or bfs_runtime.context != runtime.context):
        raise ValueError('BFS requires finalized targets and Recovery Start ACK')
    if not all(stationary.get(rid) is True for rid in
               bfs_runtime.target_ids | {runtime.context.root_id}):
        return {'stage': 'BFS_WAIT', 'waiting': 'physical_stop'}
    first_tree = ENABLE_SIMULATION_EVENT_LOG and bfs_runtime.tree.snapshot is None
    tree = bfs_runtime.refresh(
        robots, root=robots_by_id.get(runtime.context.root_id), anchor_id=anchor.robot_id,
        comm_range=environment.COMM_RANGE, line_of_sight=_marker_sensor_line_of_sight)
    if first_tree:
        simulation_event(f'[RecoveryTreeInitialized] session={runtime.context.session_id} '
                         f'branch={runtime.context.branch_id} root={tree.root_id} '
                         f'connected={len(tree.connected_ids) - 1} disconnected={len(tree.disconnected_ids)} '
                         f't={environment.simulation_time:.6f}')
    ready = bool(runtime.participant_scope_verified or runtime.allow_unverified_scope_recovery)
    runtime.stage = ('READY' if runtime.participant_scope_verified else
                     'READY_UNVERIFIED_EXPERIMENT' if ready else 'TREE_READY_SCOPE_UNVERIFIED')
    return {'stage': runtime.stage, 'tree_ready': True, 'ready': ready, 'root_count': 1,
            'internal_count': sum(s is BFSNodeState.INTERNAL for s in tree.node_state_by_id.values()),
            'leaf_count': sum(s is BFSNodeState.LEAF for s in tree.node_state_by_id.values()),
            'undecided_count': len(tree.disconnected_ids)}


def advance_dmlst_initialization(runtime, robots, current_time, comm_range, stationary, rng):
    """고정 그래프의 기존 분산 round를 단계별로 호출한다. 완료 판정은 중앙 진단이다."""
    ctx = runtime.context
    args = (robots, comm_range, current_time, DMLST_MESSAGE_TIMEOUT,
            ctx.session_id, ctx.branch_id, ctx.root_id, ctx.anchor_id)
    # Active IDs are a simulator scheduling inventory only.  They are never
    # passed back to a Robot as a recruitment decision input.
    participants = [r for r in robots if r.dmlst_active and
                    (r.dmlst_session_id, r.dmlst_branch_id, r.dmlst_root_id) ==
                    (ctx.session_id, ctx.branch_id, ctx.root_id)]
    # 통합 검증용 임시 대기 한도(시뮬레이션 초), 실제 통신 최적값이 아니다.
    if current_time - runtime.started_at >= 30.0 and runtime.stage != 'TREE_READY_SCOPE_UNVERIFIED':
        runtime.failure = 'INITIALIZATION_TIMEOUT'
        return {'stage': runtime.stage, 'failure': runtime.failure}
    if not participants or not all(stationary.get(r.robot_id) is True for r in participants):
        for robot in participants:
            robot.dmlst_stationary = False
        return {'stage': runtime.stage, 'waiting': 'physical_stop'}
    # 실제 정지 확인은 호출자의 이전 물리 substep 위치·속도·가속도 검사다.
    for robot in participants:
        robot.dmlst_stationary = True
    if runtime.stage == 'BFS':
        status = run_dmlst_hop_round(*args)
        runtime.stable_rounds = runtime.stable_rounds + 1 if status['valid_hops'] == len(participants) and status['changed'] == 0 else 0
        if runtime.stable_rounds >= 2:
            runtime.stage = 'PARENT_SELECTION'
        return {'stage': 'BFS', **status}
    if runtime.stage == 'PARENT_SELECTION':
        status = run_dmlst_initial_tree_round(*args, DMLST_TIE_BREAK_PROBABILITY, rng)
        if status['parents']['undecided'] == 0:
            runtime.stage = 'CONFIRMATION'
        return {'stage': 'PARENT_SELECTION', **status['parents']}
    if runtime.stage == 'CONFIRMATION':
        # 다음 재시도·timeout 값도 통합 검증용 임시값이다.
        status = run_initial_handover_round(*args, stationary_verified_by_robot=stationary,
                    retry_interval=0.25, transaction_timeout=10.0, max_total_retries=10)
        if status['failed_outgoing']:
            runtime.failure = 'HANDOVER_FAILED'
        elif status['approved_parents'] == len(participants) - 1 and status['active_outgoing'] == 0 and status['pending_children'] == 0:
            runtime.stage = 'RELATIONSHIPS'
        return {'stage': 'CONFIRMATION', **status}
    relationships = run_dmlst_initial_relationship_round(*args)
    verification = {}
    ready = True
    for robot in participants:
        relation = relationships[robot.robot_id]
        confirmation = robot.dmlst_parent_confirmation
        parent_ok = (robot.robot_id == ctx.root_id or (confirmation is not None and robot.dmlst_parent_valid is True
                     and (confirmation.session_id, confirmation.branch_id, confirmation.root_id,
                          confirmation.child_id, confirmation.parent_id) ==
                         (ctx.session_id, ctx.branch_id, ctx.root_id, robot.robot_id, robot.dmlst_parent_id)))
        dependencies = [d for d in robot.dmlst_child_dependency_records.values() if d.unresolved]
        child_ok = (not robot.dmlst_pending_child_ids and relation.selected_child_ids == robot.dmlst_confirmed_child_ids
                    and {d.child_id for d in dependencies if d.connection_confirmed} == robot.dmlst_confirmed_child_ids
                    and all(d.connection_confirmed and
                            (d.session_id, d.branch_id, d.root_id, d.new_parent_id) ==
                            (ctx.session_id, ctx.branch_id, ctx.root_id, robot.robot_id)
                            for d in dependencies))
        robot.dmlst_child_relationships_verified = child_ok
        robot.dmlst_unresolved_child_dependency = bool(dependencies)
        ready = ready and parent_ok and child_ok and (robot.robot_id == ctx.root_id or relation.selected_parent_locally_valid is True)
        verification[robot.robot_id] = {'parent_confirmation_verified': parent_ok,
            'child_relationships_verified': child_ok, 'unresolved_child_dependency': bool(dependencies)}
    status = run_dmlst_tree_state_round(*args, verification_by_robot=verification)
    tree_ready = (ready and len(participants) > 1
             and status['root_count'] == 1 and status['undecided_count'] == 0
             and all(r.dmlst_outgoing_transaction is None and r.recovery_hop_valid is True
                     and r.dmlst_active is True and (r.dmlst_session_id, r.dmlst_branch_id, r.dmlst_root_id)
                     == (ctx.session_id, ctx.branch_id, ctx.root_id) for r in participants))
    if tree_ready and runtime.participant_scope_verified:
        runtime.stage = 'READY'
    elif tree_ready and runtime.allow_unverified_scope_recovery:
        # The Tree invariants above are satisfied for the locally recruited
        # set, while Branch-wide coverage remains explicitly unverified.
        runtime.stage = 'READY_UNVERIFIED_EXPERIMENT'
    elif tree_ready:
        runtime.stage = 'TREE_READY_SCOPE_UNVERIFIED'
    return {'stage': runtime.stage, 'tree_ready': tree_ready,
            'participant_scope_verified': runtime.participant_scope_verified,
            'ready': runtime.stage in ('READY', 'READY_UNVERIFIED_EXPERIMENT'), **status}




# =========================================================
# 전체 실행 흐름 [CURRENT: 현재 Main Loop의 정적 경로]
# =========================================================
# 1. 초기화: 환경·맵 mask·SPH 파라미터를 설정하고 staggered grid에서
#    Anchor와 swarm을 만든다. Root Junction의 Branch 상태와 분산 통신
#    session/sequence, 로봇별 제어 상태를 초기화한다.
# 2. Root Junction: Anchor가 좌우 LiDAR 기반 corridor centering으로 접근한다.
#    양측 거리 변화로 입구를 검출해 정지하고 threshold를 고정한다.
#    정지 scan의 지속 Opening을 확인하고 네 corner의 대각선 교점으로
#    Anchor-local 중심을 추정·이동한 뒤 outgoing Branch를 등록한다.
# 3. 초기 Guard/Marker: 입구에 자연 유입된 NORMAL을 seed 기준 제한 Hop으로
#    모으고 전체 cohort의 횡방향 투영 최대 gap이 허용 범위이면 현재 위치에
#    고정한다. 이는 실제 2차원 비관통 봉쇄를 보장하는 검사는 아니다.
#    모든 Branch가 준비되면 각 집단에서 Marker를 만들고 Branch 순서를 정한다.
# 4. Branch 탐색: 첫 UNVISITED를 ACTIVE로 정하고 해당 Guard만 해제한다.
#    입구 통과 후 Free Gap 방향으로 이동하며 NORMAL 선두 기반 속도 상한을
#    적용한다. 자기 Marker를 일정 조건까지 무시하고 전방 Marker 또는
#    연속된 Free Gap 부재를 확인하면 새로운 분산 Backtracking을 시작한다.
# 5. 분산 Backtracking: 매 physics substep의 공통 Anchor broadcast와
#    동기식 Neighbor 교환 후 개별 Hop·상대 자세·모집 정보 및 FSM을 갱신한다.
#    INITIAL_RECRUITMENT: 적격 Shepherd가 있으면 Anchor heading을 180도 바꾼다.
#    REPOSITIONING: 초기 Shepherd 후방 통과 및 전방 NORMAL 접근 조건을 확인한다.
#    HOP_REINITIALIZATION: 현재 위치에서 Hop·자세와 역할을 재평가한다.
#    ACTIVE_BACKTRACKING: Anchor는 Free Gap을 따르고 Shepherd는 직접 Anchor
#    또는 lower-hop 이웃을 추종하며 과밀할 때 Local SPH 보정을 결합한다.
#    계산 완료 플래그는 고정 통신 round 뒤 True이며 전역 수렴의 증거가 아니다.
# 6. 물리: 각 substep에서 Anchor 제외 swarm의 SPH 밀도·압력·점성 가속도를
#    계산한 뒤 역할별로 적용한다. 고정 Guard/Marker와 준비 단계 Shepherd는
#    정지하고, 활성 Shepherd는 별도 속도 명령, 나머지는 일반 SPH 적분을 쓴다.
#    Anchor Free Gap 이동에는 좌우 거리차 기반 corridor centering이 결합되지
#    않으며, 기본 축별 이동은 벽을 검사하지만 로봇 간 비관통을 보장하지 않는다.
#
# [UNVERIFIED: 기존 경로] 이전 BACKTRACK_WAIT_SHEPHERD의 중앙 모집과
# heading alignment·Pressure Push·Flow Backtracking·코너/연결성 보호 및
# Junction/Swarm 복귀·재봉쇄·Base 복귀 분기는 아래에 남아 있다. 현재 분산
# ACTIVE_BACKTRACKING에서 그 분기나 RETURN_COMPLETE/FAILED로 전환하는
# 코드는 확인되지 않았다. 기존 재봉쇄 호출은 필수 인자가 빠져 있어 도달 시
# TypeError가 발생한다. Junction stack 및 Child Junction 전환도 확인되지 않았다.
# 따라서 위 흐름은 ACTIVE_BACKTRACKING 이후 전체 DFS 완료를 주장하지 않는다.
# =========================================================



# [UNVERIFIED: 기존 heading alignment] 현재 관측과 대상 ID의 모의 보고를 수집해
# 목표 world yaw와의 각도 차이를 ALIGN_HEADING으로 relay한다. 순번이 일치하고
# 완료 보고·각도 오차가 허용치 이내인 로봇만 ready에 넣는다. 입력 집합/dict를
# 갱신하고 다음 명령 순번을 반환한다. 기존 mode에서 호출되며 해당 Coverage의
# 본문은 미실행이다. 실제 RF 전송이나 센서 오차는 이 함수에서 모사하지 않는다.
def update_heading_alignment_session(
    observation,
    robots_by_id,
    branch_id,
    formation_ids,
    pending_ids,
    commanded_ids,
    ready_ids,
    seq_by_id,
    target_by_id,
    target_yaw_deg,
    next_command_seq,
    timestamp,
):
    """Simulated multi-hop initial-heading and completion-report handshake.

    All reported angles use the simulator's common world yaw convention.
    This is an ideal sensor/instantaneous-message simulation, not a ROS or RF
    transport implementation. Ready is recorded ONLY after a report is seen.
    """
    pending_ids.intersection_update(formation_ids)
    commanded_ids.intersection_update(formation_ids)
    ready_ids.intersection_update(formation_ids)
    for rid in list(seq_by_id):
        if rid not in formation_ids:
            seq_by_id.pop(rid, None)
            target_by_id.pop(rid, None)

    # Before sending a relative turn, obtain the robot's current reported yaw.
    uncommanded = pending_ids - commanded_ids - ready_ids
    reports = relay_shepherd_heading_reports(
        observation, robots_by_id, uncommanded, timestamp,
        completed_only=False,
    ) if uncommanded else {}
    relative_by_id = {}
    for rid, report in reports.items():
        angle = report.get("heading_deg")
        if isinstance(angle, (int, float)) and math.isfinite(angle):
            relative_by_id[rid] = calculate_shepherd_turn_deg(target_yaw_deg, angle)

    if relative_by_id:
        next_command_seq += 1
        delivered = relay_backtracking_shepherd_command(
            observation=observation,
            robots_by_id=robots_by_id,
            seed_id=None,
            formation_ids=set(formation_ids),
            branch_id=branch_id,
            command="ALIGN_HEADING",
            target_ids=set(relative_by_id),
            turn_yaw_by_id=relative_by_id,
            command_seq=next_command_seq,
        )
        for rid in delivered & set(relative_by_id):
            robot = robots_by_id[rid]
            if (robot.shepherd_control_state == "ALIGNING"
                    and robot.heading_command_seq == next_command_seq):
                commanded_ids.add(rid)
                seq_by_id[rid] = next_command_seq
                target_by_id[rid] = target_yaw_deg

    completions = relay_shepherd_heading_reports(
        observation, robots_by_id, commanded_ids - ready_ids, timestamp,
        completed_only=True,
    ) if commanded_ids - ready_ids else {}
    for rid, report in completions.items():
        angle = report.get("heading_deg")
        if (report.get("robot_id") == rid
                and report.get("command_seq") == seq_by_id.get(rid)
                and report.get("turn_finished") is True
                and isinstance(angle, (int, float))
                and math.isfinite(angle)
                and abs(calculate_shepherd_turn_deg(target_by_id[rid], angle))
                    <= HEADING_ALIGN_TOLERANCE_DEG):
            ready_ids.add(rid)
            robot = robots_by_id[rid]
            robot.shepherd_heading_ready = True
            robot.shepherd_heading_report_time = timestamp
            robot.shepherd_heading_report_seq = report["command_seq"]
            # No translational motion until Anchor explicitly sends PUSH/RESUME.
    return next_command_seq


# [UNVERIFIED: 기존 PUSH 복구] 모의 telemetry에서 명령 대비 관측속도 5% 미만이
# 2초 지속되면 LOCAL_SPH_RECOVERY를 relay한다. 복구 3초 이상이면 FAULT,
# 속도 회복이면 RESUME_PUSH를 보낸다. 상태를 직접 갱신하고 반환값은 없다.
# 기존 PUSH/corner 분기에서 호출되며 현재 분산 Following의 Local SPH와 별개다.
def update_local_recovery_from_simulated_reports(
    observation, robots_by_id, shepherd_ids, branch_id, dt, timestamp,
):
    """Experimental Anchor-triggered recovery based on multi-hop simulated reports.

    Values 5%, 2 seconds and 3 seconds are provisional test parameters.
    Packet delay, sensor noise and true distributed execution are NOT modeled.
    """
    if dt <= 0.0 or not shepherd_ids:
        return
    reports = relay_shepherd_motion_reports(
        observation, robots_by_id, set(shepherd_ids), timestamp,
    )
    to_recover, to_resume = set(), set()
    for rid, report in reports.items():
        robot = robots_by_id[rid]
        state = report["control_state"]
        if state == "PUSH":
            commanded = report["commanded_speed"]
            observed = report["observed_speed"]
            jammed = commanded > 1e-6 and observed < 0.05 * commanded
            robot.shepherd_jam_duration = (
                robot.shepherd_jam_duration + dt if jammed else 0.0
            )
            if robot.shepherd_jam_duration >= 2.0:
                to_recover.add(rid)
        elif state == "LOCAL_SPH_RECOVERY":
            if report["recovery_duration"] >= 3.0:
                # Local fail-safe ends the unsuccessful recovery; never re-PUSH.
                robot.shepherd_control_state = "FAULT"
                robot.shepherd_recovery_active = False
                print(f"[LocalSPHRecoveryFailed] robot={rid} elapsed={report['recovery_duration']:.2f}")
            elif report["observed_speed"] > 0.05 * environment.INITIAL_SAFE_MAX_SPEED:
                to_resume.add(rid)
        else:
            # HOLD and ALIGNING are intentional stops, not jam candidates.
            robot.shepherd_jam_duration = 0.0
    if to_recover:
        received = relay_backtracking_shepherd_command(
            observation=observation, robots_by_id=robots_by_id,
            seed_id=None, formation_ids=set(shepherd_ids), branch_id=branch_id,
            command="LOCAL_SPH_RECOVERY", target_ids=to_recover,
        )
        for rid in received & to_recover:
            if robots_by_id[rid].shepherd_control_state == "LOCAL_SPH_RECOVERY":
                robots_by_id[rid].shepherd_jam_duration = 0.0
                simulation_event(f"[LocalSPHRecoveryStarted] robot={rid}")
    if to_resume:
        received = relay_backtracking_shepherd_command(
            observation=observation, robots_by_id=robots_by_id,
            seed_id=None, formation_ids=set(shepherd_ids), branch_id=branch_id,
            command="RESUME_PUSH", target_ids=to_resume,
        )
        for rid in received & to_resume:
            if robots_by_id[rid].shepherd_control_state == "PUSH":
                simulation_event(f"[LocalSPHRecoveryResumed] robot={rid}")




# =====================================================
# Distributed Backtracking State Update
# =====================================================

# [CURRENT] DISTRIBUTED_BACKTRACKING의 매 physics substep에서 phase별 이동보다
# 먼저 호출한다. Anchor·swarm 인스턴스, phase, session/sequence, 최대 Hop,
# simulation 시간과 timeout(초)을 입력받아 (Anchor 로봇 관측, 완료 플래그)를 반환.
# 중앙 Main Loop가 모든 Robot의 위치·round와 전달을 조정하는 시뮬레이션이며,
# 실제 네트워크의 지연·손실이나 비동기 수렴을 보장하는 구현은 아니다.
def update_distributed_backtracking_states(
    anchor,
    swarm_robots,
    phase,
    session_id,
    sequence,
    max_hop,
    current_time,
    timeout,
):
    # ① Anchor 기준 반경 내 이웃의 world 위치 차이를 local로 바꾼 관측을 만든다.
    # 이 관측은 재배치·진단용이며 개별 분산 Hop 계산의 입력이 아니다.
    # Anchor-local observation remains available for repositioning and
    # diagnostics; it is not used to compute distributed recruitment Hops.
    anchor_observation = build_anchor_robot_observation(
        anchor=anchor,
        robots=swarm_robots,
        sensing_range=ANCHOR_ROBOT_SENSING_RANGE,
    )

    # ② Anchor 공통 메시지에는 session, sequence, timestamp, mode, phase,
    # max_hop만 넣는다. 로봇별 Hop/위치 목록은 전달하지 않는다.
    # 1. Anchor broadcasts only the common task state.
    message = build_anchor_broadcast(
        observation=anchor_observation,
        hops={},
        session_id=session_id,
        sequence=sequence,
        current_time=current_time,
        mode=RobotMode.BACKTRACKING,
        phase=phase,
        max_hop=max_hop,
    )

    # ③ 거리 기반 공통 메시지 relay를 최대 swarm 수 round 반복하고 신규 수신이
    # 없으면 종료한다. relay 대상은 여기서 전체 swarm이며 뒤의 FSM 참여 목록과 다르다.
    # 2. Relay the common Anchor state independently from local Hop messages.
    for _ in range(len(swarm_robots)):

        received_ids = relay_broadcast_round(
            anchor=anchor,
            robots=swarm_robots,
            anchor_message=message,
            comm_range=environment.COMM_RANGE,
            current_time=current_time,
            timeout=timeout,
            positions_stable=True,
        )

        # 새로운 메시지 수신자가 없으면 종료
        if not received_ids:
            break

    # 3. Individual sensing includes the Anchor.
    all_robots = [anchor, *swarm_robots]

    # ④ NORMAL/SHEPHERD 중 role_frozen이 아닌 Robot만 분산 Hop·FSM에 참여한다.
    # MARKER 등은 제외된다. 시뮬레이터의 world 위치로 거리 이내 관측과 직접
    # 통신 여부를 모사하며 개별 센싱은 벽 LOS를 검사하지 않는다.
    # Every role-switching participant senses locally and records whether it
    # can directly communicate with the Anchor. Roles are not changed here.
    participants = [
        robot
        for robot in swarm_robots
        if (
            robot.role in ("NORMAL", "SHEPHERD")
            and not getattr(robot, "role_frozen", False)
        )
    ]
    observation_grid = build_observation_grid(all_robots) if len(participants) > 1 else None
    for robot in participants:
        robot.local_observation = (
            build_individual_observation(
                robot=robot,
                robots=all_robots,
                anchor=anchor,
                # A direct radio link cannot establish a pose if the local
                # observation adapter truncates the Anchor sooner than the
                # configured communication range.  Use the larger range only
                # for this existing distributed-hop input; relay validity is
                # still enforced independently below.
                sensing_range=max(ROBOT_SENSING_RANGE, environment.COMM_RANGE),
                spatial_grid=observation_grid,
            )
        )
        robot.anchor_directly_connected = (
            (anchor.position - robot.position).length()
            <= environment.COMM_RANGE
        )

        # ⑤ 이전 sequence의 이웃 메시지·Hop·상대 자세를 비우고 유효 Anchor
        # 메시지가 있으면 Robot.update_communication()으로 직접 연결 Hop/자세를
        # 초기화한다. 역할·following·물리 상태는 여기서 바꾸지 않는다.
        # A new Anchor sequence must not inherit a prior Hop or pose estimate.
        # Following state and physical state intentionally remain unchanged.
        robot.neighbor_messages.clear()
        robot.anchor_hop = float("inf")
        robot.hop_parent_id = None
        robot.anchor_relative_position = None
        robot.anchor_relative_heading = None
        robot.relative_pose_valid = False
        robot.is_behind_anchor = False

        # Direct links provide the initial one-hop state for this round.
        robot.update_communication(
            current_time=current_time,
            timeout=timeout,
            session_id=session_id,
            sequence=sequence,
        )

    # ⑥ 최대 max(1,max_hop)회: 모든 발신 메시지를 먼저 스냅샷으로 만든 뒤
    # 거리·session·sequence·timeout 조건으로 delivery를 계산한다. 수신 집합을
    # 교체한 다음 모든 Robot을 갱신하므로 같은 round 내 순서 의존을 줄인다.
    # Robot은 직접 통신이면 Hop 1, 아니면 유효 이웃 최소 Hop+1을 계산하고,
    # Anchor 직접 관측 우선 또는 관측된 lower-hop 이웃 메시지의 상대 자세를
    # 합성한다. 자세로 Anchor 후방 여부를 판단해 RecruitmentInformation을 만든다.
    # 4. Synchronous local communication rounds propagate Hop information.
    # A fresh per-round receive set permits state refinement within the same
    # Anchor sequence without retaining an obsolete path from a prior round.
    for _ in range(max(1, max_hop)):
        outgoing_messages = {
            robot.robot_id: robot.build_neighbor_broadcast(
                current_time=current_time,
                sequence=sequence,
            )
            for robot in participants
        }
        deliveries = relay_neighbor_broadcast_round(
            robots=participants,
            outgoing_messages=outgoing_messages,
            comm_range=environment.COMM_RANGE,
            current_time=current_time,
            timeout=timeout,
            session_id=session_id,
            sequence=sequence,
            positions_stable=True,
        )

        for robot in participants:
            robot.neighbor_messages.clear()
            for neighbor_message in deliveries[robot.robot_id]:
                robot.receive_neighbor_broadcast(
                    neighbor_message,
                    current_time=current_time,
                    timeout=timeout,
                )

        # Apply the received snapshot only after every receiver has completed
        # the round, avoiding list-order bias in Hop propagation.
        for robot in participants:
            robot.update_communication(
                current_time=current_time,
                timeout=timeout,
                session_id=session_id,
                sequence=sequence,
            )

    if ENABLE_SIMULATION_VERBOSE_LOG and sequence % 60 == 0:
        within_hop_robots = [
            robot
            for robot in participants
            if 1 <= robot.anchor_hop <= max_hop
        ]
        valid_pose_robots = [
            robot
            for robot in within_hop_robots
            if robot.relative_pose_valid
        ]
        invalid_pose_ids = [
            robot.robot_id
            for robot in within_hop_robots
            if not robot.relative_pose_valid
        ]
        print(
            "[DistributedCalculationDebug] "
            f"sequence={sequence} "
            f"within_hop={len(within_hop_robots)} "
            f"valid_pose={len(valid_pose_robots)} "
            f"invalid_pose_ids={invalid_pose_ids}"
        )

    # ⑦ 이 값은 고정 round를 마친 뒤 무조건 True다. 전원 도달, 유효 자세,
    # 최단 Hop 확정 또는 전체 통신 그래프 수렴을 검사하는 완료 신호가 아니다.
    distributed_calculation_complete = True

    # ⑧ 각 참여 Robot.update_state() → check_state_transition(). 초기 모집은
    # 유효 정보·자세·Anchor 후방·1<=Hop<=max_hop인 NORMAL을 모집하고,
    # 재배치는 역할 유지, Hop 재초기화는 전원 재평가, ACTIVE에서는 조건 변화에
    # 따라 동적 모집/해제한다. 고정 Guard/Marker는 참여 목록 밖이다.
    # 5. Individual FSM updates protect fixed roles and use only local state.
    for robot in participants:
        previous_role = robot.role if ENABLE_SIMULATION_VERBOSE_LOG else None
        # 자신의 역할 결정
        robot.update_state(
            max_hop=max_hop
        )

        # 실제 역할이 변경된 경우만 로그 출력

        if ENABLE_SIMULATION_VERBOSE_LOG and previous_role != robot.role:
            print(
                f"[DistributedRoleTransition] "
                f"id={robot.robot_id} "
                f"{previous_role}->{robot.role} "
                f"hop={robot.anchor_hop} "
                f"behind="
                f"{robot.recruitment_info.is_behind_anchor}"
            )

    if ENABLE_SIMULATION_VERBOSE_LOG:
        # DEBUG: Shepherd 모집 수 확인
        normal_count = sum(
            robot.role == "NORMAL"
            for robot in swarm_robots
        )

        shepherd_count = sum(
            robot.role == "SHEPHERD"
            and not getattr(robot, "role_frozen", False)
            for robot in swarm_robots
        )

        role_debug(
            f"backtracking-recruitment-{session_id}",
            "[RecruitmentDebug] "
            f"phase={phase} "
            f"max_hop={max_hop} "
            f"normal={normal_count} "
            f"shepherd={shepherd_count}"
        )

    return anchor_observation, distributed_calculation_complete




# [CURRENT] Pygame·맵·Robot/SPH·Anchor와 중앙 DFS 상태를 초기화한 뒤 frame
# 및 physics substep을 수행한다. 아래 상태 이름은 중앙 anchor_motion_mode,
# BacktrackingPhase는 개별 메시지에 전파되는 별도 진행 단계다.
def main(*, save_recovery_checkpoint=False, resume_recovery=False,
         save_backtracking_checkpoint=False, resume_backtracking=False,
         checkpoint_path=None, recovery_seconds=None,
         save_filter_checkpoint=False, resume_filter=False,
         filter_checkpoint_exploration_session=None, save_global_checkpoint=False, resume_global=False,
         save_before_j1_b2=False, resume_before_j1_b2=False,
         multi_junction=False, robot_count=300, junction_approach_log_interval=None) -> None:
    if type(robot_count) is not int or robot_count < 1:
        raise ValueError("Robot count must be a positive integer")
    if junction_approach_log_interval is not None and (
            not math.isfinite(junction_approach_log_interval) or junction_approach_log_interval <= 0):
        raise ValueError("Junction approach log interval must be positive and finite")
    next_junction_approach_log_at = 0.0
    backtracking_checkpoint = save_backtracking_checkpoint or resume_backtracking
    filter_checkpoint = save_filter_checkpoint or resume_filter
    j1_before_b2_checkpoint = save_before_j1_b2 or resume_before_j1_b2
    resume_checkpoint = resume_recovery or resume_backtracking or resume_filter or resume_global or resume_before_j1_b2
    if j1_before_b2_checkpoint and not multi_junction:
        raise ValueError('The J1:B2 checkpoint requires the Multi-Junction map')
    if filter_checkpoint and RECOVERY_FILTER_MAX_HOPS != 2:
        raise ValueError("Filter checkpoint requires the two-hop Filter configuration")
    if checkpoint_path is None:
        checkpoint_path = (DEFAULT_J1_BEFORE_B2_CHECKPOINT if j1_before_b2_checkpoint else
                           Path("global_recovery_checkpoint.pkl") if save_global_checkpoint or resume_global else
                           DEFAULT_FILTER_CHECKPOINT if filter_checkpoint else
                           DEFAULT_BACKTRACKING_CHECKPOINT if backtracking_checkpoint else DEFAULT_CHECKPOINT)
    else:
        checkpoint_path = Path(checkpoint_path)
    checkpoint_label = ('J1BeforeB2Checkpoint' if j1_before_b2_checkpoint else
                        'GlobalCheckpoint' if save_global_checkpoint or resume_global else
                        'FilterCheckpoint' if filter_checkpoint else
                        'BacktrackingCheckpoint' if backtracking_checkpoint else 'RecoveryCheckpoint')
    if ENABLE_CENTRALIZED_BFS_RECOVERY and (not ENABLE_DMLST_BACKTRACKING or not ENABLE_RECOVERY_FILTER):
        raise ValueError('Centralized BFS requires the existing backtracking and Recovery Filter start/ACK path')
    use_global_recovery = ENABLE_CENTRALIZED_BFS_RECOVERY and ENABLE_RECOVERY_BOUNDARY_NAVIGATION
    use_boundary_motion_start = (use_global_recovery and ENABLE_DYNAMIC_SPANNING_TREE_RECOVERY
                                 and RECOVERY_FILTER_MAX_HOPS == 2)
    dfs_branches = DiscoveredDFSBranches()
    global_recovery = None
    environment.CURRENT_JUNCTION_ID = dfs_branches.root_junction_id
    environment.multi_junction_map_enabled = multi_junction
    multi_junction_layout_id = current_multi_junction_layout_id()
    if multi_junction and not use_boundary_motion_start:
        raise ValueError('Multi-Junction recovery requires the two-hop Dynamic Spanning Tree and Static Boundary path')
    if (save_global_checkpoint or resume_global) and not use_global_recovery:
        raise ValueError('Global checkpoints require the centralized Static Boundary recovery path')

    # =========================================================
    # Pygame Simulation Initialization
    # Pygame 실행 환경과 화면, 시간 제어, 출력용 Font를 초기화한다.
    # HEADLESS 모드에서는 화면 대기 없이 FPS 기준 고정 timestep을 사용한다.
    # =========================================================

    pygame.init()

    # HEADLESS 실행 여부 출력
    if HEADLESS:
        simulation_event(f"[HeadlessMode] enabled=True timestep={'checkpoint' if resume_checkpoint else '1/FPS'}")

    # 시뮬레이션 화면 초기화
    pygame.display.set_caption("Physical DFS | SPH Base Ingress")
    screen = pygame.display.set_mode(WINDOW_SIZE)

    # FPS 제어용 Clock 및 화면 출력용 Font 생성
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 22)


    # =====================================================
    # Environment / Map Setup [CURRENT]
    # 시뮬레이션에서 사용할 십자가형 Junction 환경의 크기와 물리 영역을 설정한다.
    # 실제 탐색 알고리즘이 환경의 절대 위치를 사용하는 것이 아니라, 시뮬레이션 map 자체를 구성하기 위한 설정이다.
    # =====================================================

    # map_geometry의 MAP_SCALE/폴리곤/장애물로 world map 및 walkable mask를
    # 구성한다. LiDAR는 별도의 정적 벽 선분과 교차하며 mask는 이동 검사에 쓴다.
    environment.MAP_SCALE = MAP_SCALE

    # Base corridor를 기준으로 map 중심, 통로 폭, 길이 계산
    environment.center_x = (BASE_CORRIDOR_RECT.left + BASE_CORRIDOR_RECT.right) / 2.0
    environment.center_y = BASE_CORRIDOR_RECT.top - BASE_CORRIDOR_RECT.width / 2.0
    environment.corridor_width = BASE_CORRIDOR_RECT.width
    environment.half_width = BASE_CORRIDOR_RECT.width // 2
    environment.normal_length = scale_point((208, 253))[1] - scale_point((208, 39))[1]
    environment.right_length = scale_point((524, 253))[0] - scale_point((302, 253))[0]
    environment.base_length = BASE_CORRIDOR_RECT.height

    # Junction 및 UP / LEFT / RIGHT / BASE corridor의 물리 영역 정의
    environment.junction_rect = pygame.Rect(scale_point((208, 253)), (BASE_CORRIDOR_RECT.width, BASE_CORRIDOR_RECT.width))
    environment.up_rect = pygame.Rect(scale_point((208, 39)), (BASE_CORRIDOR_RECT.width, environment.normal_length))
    environment.left_rect = pygame.Rect(scale_point((-52, 253)), (scale_point((208, 253))[0] - scale_point((-52, 253))[0], BASE_CORRIDOR_RECT.width))
    environment.right_rect = pygame.Rect(scale_point((302, 253)), (environment.right_length, BASE_CORRIDOR_RECT.width))

    # 시뮬레이션 map의 각 Branch 길이 저장
    environment.BRANCH_LENGTHS.update(UP=float(environment.normal_length), LEFT=float(environment.left_rect.width), RIGHT=float(environment.right_length))

    # 초기 swarm 위치 및 Junction 진입 관련 시뮬레이션 기준점 설정
    environment.BASE_POSITION = BASE_POSITION.copy()
    environment.BASE_COMPRESSION_CENTER = BASE_POSITION.copy()
    environment.JUNCTION_STAGING_POSITION = pygame.Vector2(environment.junction_rect.center)
    environment.INITIAL_INGRESS_TARGET_Y = environment.junction_rect.top - 18.0 * environment.MAP_SCALE

    environment.floor_surface = pygame.Surface(
        (environment.SCREEN_WIDTH, environment.SCREEN_HEIGHT), pygame.SRCALPHA)
    apply_base_map_geometry(base_end_wall_removed=False)

    # =====================================================
    # Robot / SPH Parameters [CURRENT]
    # 로봇의 물리 크기와 초기 배치, SPH 상호작용, 이동 제한 및 통신 범위를 설정하고 swarm을 생성한다.
    # =====================================================

    # 로봇 수와 물리 크기 및 초기 staggered-grid 배치 간격
    # config에서 import한 값과 별도로 Main Loop가 environment 값을 덮어쓴다.
    # 현재 S=0.576일 때 반경 0.4608, smoothing h=10.368, 통신 범위 13.824,
    # reference_density=0.025; 위치/속도는 시뮬레이터 단위이며 SI 변환은 미확인.
    # 초기 배치 create_staggered_grid_robots()가 초기 Anchor ID를 고른다.
    environment.ROBOT_COUNT = robot_count
    environment.ROBOT_RADIUS = 0.8 * SIMULATION_LENGTH_SCALE
    environment.GRID_SPACING = 2.4 * SIMULATION_LENGTH_SCALE
    environment.GRID_ROW_SPACING = environment.GRID_SPACING
    environment.INITIAL_GRID_SIDE_MARGIN = 2.0 * SIMULATION_LENGTH_SCALE

    # SPH 이웃 탐색 반경과 spatial grid 크기 설정
    environment.SMOOTHING_LENGTH = 18.0 * SIMULATION_LENGTH_SCALE
    environment.SAFE_RADIUS = 7.5 * MAP_SCALE
    environment.SPH_CELL_SIZE = environment.SMOOTHING_LENGTH

    # SPH 기준 밀도 rho_0 직접 지정 -> 핵심 파라미터값
    REFERENCE_DENSITY = 0.025

    # 기존 spacing 관련 로직을 위해 유지하며 reference density 계산에는 사용하지 않음
    environment.REFERENCE_EQUILIBRIUM_SPACING = 5.0 * SIMULATION_LENGTH_SCALE

    # 벽 충돌 반사 계수 및 SPH pressure / viscosity 계수
    environment.INITIAL_WALL_RESTITUTION = 0.20
    environment.PRESSURE_GAIN = 750.0 * SIMULATION_LENGTH_SCALE**2
    environment.VISCOSITY_XI1 = 0.7
    environment.VISCOSITY_XI2 = 0.7

    # Pressure와 viscosity force의 최대 크기 및 최종 가속도 saturation 설정
    environment.SPH_PRESSURE_FORCE_LIMIT = 100.0 * SIMULATION_LENGTH_SCALE
    environment.SPH_VISCOSITY_FORCE_LIMIT = 45.0 * SIMULATION_LENGTH_SCALE
    environment.MAX_ACCELERATION = 110.0 * SIMULATION_LENGTH_SCALE

    # 일반 swarm 및 Junction 진입 시 최대 이동 속도
    environment.INITIAL_SAFE_MAX_SPEED = 11.0 * SIMULATION_LENGTH_SCALE
    environment.INITIAL_JUNCTION_MAX_SPEED = 8.0 * SIMULATION_LENGTH_SCALE

    # 로봇 간 통신 가능 거리와 통신 유지 관련 거리 기준
    environment.COMM_RANGE = 24.0 * SIMULATION_LENGTH_SCALE
    environment.COMM_SAFE_DISTANCE = 15.0 * SIMULATION_LENGTH_SCALE
    environment.COMM_BARRIER_START = 15.0 * SIMULATION_LENGTH_SCALE
    environment.COMM_GUARD_START = 12.0 * SIMULATION_LENGTH_SCALE
    environment.COMM_GUARD_HARD_LIMIT = float("inf")

    # SPH 이웃 탐색과 통신 탐색을 모두 포함할 수 있도록 spatial grid cell 크기 설정
    environment.CELL_SIZE = max(environment.SMOOTHING_LENGTH, environment.COMM_RANGE)

    # staggered-grid 방식으로 초기 robot swarm 생성
    environment.create_grid_robots = swarm_control.create_staggered_grid_robots
    robots, spacing_based_reference_density, color_reference_density = environment.initialize_simulation()
    if len(robots) != robot_count:
        raise ValueError(f"Requested {robot_count} robots, but only {len(robots)} fit in the Base")

    # 실제 SPH 계산에서 사용할 HydroSwarm 기준 밀도 rho_0
    reference_density = REFERENCE_DENSITY

    # 자동 계산된 밀도와 실제 적용되는 기준 밀도 출력
    print("[SPHReferenceDensity] " f"spacing_based={spacing_based_reference_density:.6f} " f"effective={reference_density:.6f}")

    

    
    # =====================================================
    # Anchor Initialization [CURRENT]
    # 초기 Anchor를 확인하고 전체 robot swarm에서 Anchor와 일반 swarm을 분리한 뒤 LiDAR를 생성한다.
    # =====================================================

    # 초기 배치 과정에서 Anchor가 지정되지 않았으면 실행 중단
    if swarm_control.INITIAL_ANCHOR_ID is None:
        raise RuntimeError("Initial Anchor was not assigned.")

    # Robot ID 기반 접근을 위한 dictionary 생성
    robots_by_id = {robot.robot_id: robot for robot in robots}

    # 지정된 로봇을 Mobile LiDAR Anchor로 설정하고 나머지를 swarm으로 분리
    anchor = robots_by_id[swarm_control.INITIAL_ANCHOR_ID]
    swarm_robots = [robot for robot in robots if robot is not anchor]

    # Anchor의 360° LiDAR 생성
    anchor_lidar = AnchorLidar()

    # =====================================================
    # Runtime State
    # Junction 검출 및 Anchor의 Junction entrance 정지/center 이동 과정을 관리하는 상태 변수
    # =====================================================

    # Junction 검출 및 entrance 정지 상태
    junction_detected = False
    junction_entrance_stopped = False

    # 중앙 DFS context: confirmed_branches의 local geometry, branch_states의
    # Guard/Marker/visit 상태, branch_order, active_branch_id와 기준 yaw를 보관한다.
    # Child Junction stack/parent context는 이 코드에서 확인되지 않는다.
    # 최초 Base 진입의 중앙 도달 및 안정화 상태
    base_entry_complete = False
    anchor_center_stable_count = 0

    # LiDAR로 추정한 Junction center 후보와 최종 고정된 Anchor-local center target
    entrance_target_samples: list[pygame.Vector2] = []
    locked_center_target_local: pygame.Vector2 | None = None

    # Junction center로 이동하는 동안 Anchor가 이동한 local displacement 누적
    anchor_center_traveled_local = pygame.Vector2()

    # LiDAR로 추출한 Base entrance의 두 corner
    base_entrance_corners_local: tuple[pygame.Vector2, pygame.Vector2] | None = None

    # 검출·등록된 Branch 정보와 각 Branch의 DFS 상태 저장
    confirmed_branches: list[dict] = []
    branch_states: dict = {}

    # =====================================================
    # Initial Junction Formation State
    # 모든 Branch 입구의 Initial Shepherd 형성이 완료되었는지 관리
    # =====================================================

    initial_shepherds_ready = False



    # =====================================================
    # Initial Junction Broadcast State
    # Junction 확정 후 Initial Shepherd formation이 완료될 때까지 Anchor의 Junction message broadcast와 수신 상태를 관리한다.
    # =====================================================

    # Junction message broadcast 활성 여부와 직접 수신한 robot ID 저장
    junction_broadcast_active = False
    junction_message_received_ids: set[int] = set()

    # Initial Marker 생성 및 DFS Branch 순서/현재 탐색 Branch 상태
    markers_ready = False
    branch_order: list[str] = []
    active_branch_id: str | None = None
    current_junction_id = dfs_branches.root_junction_id
    junction_approach: ObservedJunctionApproach | None = None
    # Allocator는 전체 시뮬레이션 수명 동안 유지한다. 소속 미확인은 완료가 아니다.
    dmlst_allocator = DMLSTSessionAllocator()
    dmlst_exploration_session_id = 0
    last_exploration_session_id = 0
    dmlst_marker_axis_offset = None
    dmlst_mouth_offset_local = None
    dmlst_marker_offsets = {}
    recovery = BranchRecoverySession(current_junction_id)
    recovery_filter_epoch = 0
    active_recovery_sessions = {}
    completed_recovery_sessions = {}
    robot_recovery_owners = {}

    # =====================================================
    # Runtime Anchor Heading / Branch Exploration
    # Anchor의 현재 heading과 Physical DFS 탐색 state machine 및 이동 odometry를 관리한다.
    # =====================================================

    anchor_yaw_deg = ANCHOR_YAW_DEG

    # 기존 Anchor yaw와 개별 Robot heading 동기화
    anchor.heading_deg = anchor_yaw_deg

    # 로봇별 최근 이동 벡터 기록
    robot_motion_history = defaultdict(new_motion_history)

    # 물리 프레임 시작 시 로봇 위치
    frame_start_positions = {}

    # Backtracking 발생 시점의 이동 이력 보존
    backtrack_motion_snapshot = {}

    # LiDAR 벽 관측점 시각화용
    debug_wall_world = {
        "left": [],
        "right": [],
    }

    # 현재 Junction에서 Branch local angle을 정의하는 기준 heading
    junction_reference_yaw_deg: float | None = None

    # [CURRENT] 초기 ROOT_SETUP → JUNCTION_SETUP → SELECT_NEXT_BRANCH → BRANCH_ENTRY →
    # BRANCH_EXPLORE → DISTRIBUTED_BACKTRACKING. 분산 ACTIVE_BACKTRACKING에서
    # Junction 복귀나 다음 Branch로 전환하는 코드는 확인되지 않았다.
    # [UNVERIFIED: 기존 경로] BACKTRACK_WAIT_SHEPHERD → BACKTRACK_HEADING_ALIGN
    # → PRESSURE_PUSH/FLOW_BACKTRACK → 코너 처리 또는 RETURN_JUNCTION_ENTRANCE는
    # 아래 별도 분기로 남아 있으나 현재 분산 경로로부터의 진입은 확인되지 않았다.
    anchor_motion_mode = "ROOT_SETUP"


    # 동일 상태의 반복 로그를 방지하고 실제 state transition만 기록
    last_logged_anchor_motion_mode: str | None = None

    # [UNVERIFIED: 기존 최종 복귀] Base 복귀 분기에서 사용할 Shepherd/Branch 상태
    final_push_branch_id: str | None = None
    final_push_ids: set[int] = set()
    final_side_branch_ids: set[str] = set()
    final_side_merge_stable_count = 0
    final_base_return_stable_count = 0
    final_anchor_return_traveled = 0.0

    # Junction center → 선택 Branch mouth 통과까지의 목표 거리와 이동 거리
    anchor_branch_entry_target = 0.0
    anchor_branch_entry_traveled = 0.0

    # Branch 입구 통과 후 실제 Branch exploration 동안의 Anchor 이동 거리
    branch_explore_traveled = 0.0

    # =====================================================
    # Backtracking Runtime State
    # Branch 탐색 중 동일한 LiDAR 끝 벽 관측이 연속되는지 확인한다.
    # 아래 별도 분산 상태 외의 Pressure Push·Flow·Junction 복귀 변수는 이전 경로용이다.
    # =====================================================

    # Dead-end가 일시적인 LiDAR 관측이 아닌지 확인하기 위한 연속 검출 횟수
    dead_end_stable_count = 0
    dead_end_wall_reference = None
    dead_end_diagnostic_state = None
    # Immutable diagnostic snapshots while the Dead-end recovery gate is
    # active.  They are never used to restore position/heading; violations
    # identify an unintended command path instead of hiding it.
    recovery_initial_anchor_stop_position = None
    recovery_initial_anchor_stop_heading = None
    recovery_render_trace_by_id = {}

    # =====================================================
    # Distributed Backtracking Runtime State [CURRENT]
    # =====================================================

    # 새로운 Backtracking 진행 단계
    # session/sequence는 공통 메시지의 세션·갱신 구분이며 최대 Hop과 timeout은
    # 뒤에서 각각 BACKTRACK_FIXED_HOPS, 0.5초로 설정한다. phase=None은 아직
    # 분산 복귀가 시작되지 않은 상태이지 복귀 성공을 나타내지 않는다.
    distributed_backtracking_phase = None

    # Backtracking 세션 및 Broadcast 메시지 관리
    backtrack_session_id = 0
    backtrack_broadcast_sequence = 0

    # 초기 모집된 Shepherd ID

    # 최대 Shepherd 모집 Hop
    distributed_max_hop = BACKTRACK_FIXED_HOPS

    # Broadcast 정보 유효시간
    distributed_message_timeout = 0.5

    # Repositioning 완료 판단 파라미터
    repositioning_normal_approach_distance = (
        3.0 * environment.ROBOT_RADIUS
    )

    repositioning_rear_clearance = (
        2.0 * environment.ROBOT_RADIUS
    )

    # Repositioning 이동 속도
    repositioning_forward_speed = (
        ANCHOR_FORWARD_SPEED
    )


    # Backtracking Shepherd formation에 필요한 corridor width와 탐색 종료 원인
    backtrack_required_width = KNOWN_CORRIDOR_WIDTH
    backtrack_trigger_reason: str | None = None

    # [UNVERIFIED: 기존 PUSH] 시작 시 heading을 고정하여 Anchor 회전과 push 방향을 분리한다.
    backtrack_push_yaw_deg: float | None = None

    # Wall detach 완료 후 복귀할 Backtracking state
    # 최초 충돌: WALL_DETACH → PRESSURE_PUSH / Flow 중 재충돌: WALL_DETACH → FLOW_BACKTRACK
    backtrack_wall_detach_resume_mode = "PRESSURE_PUSH"

    # 한 번 선택된 wall-detach 방향을 해당 detach episode 동안 고정
    backtrack_wall_detach_direction: str | None = None

    # Flow Backtracking을 통해 Parent Junction entrance에 실제 도달했는지 저장
    return_junction_entrance_reached = False



    # =====================================================
    # Parent Junction Return / Backtracking State
    # Backtracking 후 Parent Junction entrance와 center로 복귀하는 과정 및 Backtracking Shepherd formation 상태를 관리한다.
    # =====================================================

    # 복귀 시 LiDAR로 다시 추출한 Parent Junction의 Base-side entrance corner
    return_base_entrance_corners_local: tuple[pygame.Vector2, pygame.Vector2] | None = None

    # Parent Junction center 후보를 누적하고 최종 local center target을 고정
    return_center_target_samples: list[pygame.Vector2] = []
    return_locked_center_target_local: pygame.Vector2 | None = None

    # Parent Junction center까지의 Anchor local 이동량과 center 도달 안정성 관리
    return_center_traveled_local = pygame.Vector2()
    return_center_stable_count = 0

    # Swarm 전체가 Parent Junction으로 충분히 복귀했는지 확인하기 위한 안정화 count
    swarm_return_stable_count = 0

    # Marker 또는 Dead-end에 의해 유효한 Backtracking event가 발생했는지 저장
    backtrack_event_valid = False
    detected_marker_id: int | None = None
    origin_marker_cleared = False

    # Backtracking Shepherd 형성에 필요한 수와 Anchor-rooted cohort 정보
    backtrack_required_count = 0
    backtrack_formation_ids: set[int] = set()
    backtrack_chain_order: list[int] = []
    # Backtracking 세션 동안 Hop 역할 갱신 사용. 이동 모드와는 독립.
    backtrack_roles_active = False

    # Shepherd formation과 NORMAL reverse flow가 안정적으로 형성되었는지 확인하는 count
    backtrack_formation_stable_count = 0
    backtrack_reverse_stable_count = 0

    # Corner turn 후 새로운 corridor에 정상적으로 진입했는지 연속 확인
    backtrack_corner_exit_stable_count = 0

    # Backtracking 중 통과한 corner 수를 기록하는 diagnostic 값
    backtrack_corner_count = 0
    backtrack_corner_plan = None  # frozen Anchor-local corner reference

    # 코너 제어 대상 집합
    corner_cohort_ids: set[int] = set()

    # Anchor가 코너 도착을 확인한 로봇
    corner_arrived_ids: set[int] = set()

    # HOLD 명령을 수신한 로봇
    corner_hold_ids: set[int] = set()

    # Heading 정렬이 완료된 로봇
    corner_heading_ready_ids: set[int] = set()

    # 동일 코너에서 명령 중복 실행 방지
    corner_align_command_sent = False
    corner_staging_order: list[int] = []

    # Heading synchronization runtime
    heading_reports: dict[int, dict] = {}
    heading_pending_ids: set[int] = set()
    heading_ready_ids: set[int] = set()

    # Anchor가 발행하는 명령 순번
    heading_command_seq = 0

    # 현재 진행 중인 Heading 정렬 명령
    heading_align_command_sent = False

    # 로봇별로 현재 발행된 회전 명령의 순번 기록
    heading_command_seq_by_id: dict[int, int] = {}

    # 로봇별로 마지막으로 명령한 목표 Heading 기록
    heading_target_by_id: dict[int, float] = {}

    # 이미 회전 명령을 발행했으나 완료 보고를 기다리는 대상
    heading_commanded_ids: set[int] = set()


    # 시뮬레이션 시작 시 Anchor의 초기 360° LiDAR scan 수행
    anchor_lidar.scan(anchor.position, anchor_yaw_deg)

    # 시뮬레이션 실행 및 화면 표시 상태 초기화
    paused = False
    show_comm_links = True
    running = True






    # =====================================================
    # =====================================================
    # Main loop
    # =====================================================
    # =====================================================

    # [CURRENT] frame마다 event→dt→최대 8 physics substep→이력/렌더용 scan→
    # 기존 Base 통신 갱신→상태 진단→렌더링 순서다. pause면 substep과 기존
    # 통신 갱신을 생략한다. 종료 상태 SYSTEM_COMPLETE 자체는 Anchor를 정지할 뿐
    # while을 종료하지 않으며 창 종료/ESC 등이 running을 바꾼다.
    resume_substep = None
    checkpoint_time = None
    recovery_metrics = RecoveryRunMetrics() if resume_checkpoint else None
    last_metrics_report_time = None

    def ready_to_select_next_branch():
        return (anchor_motion_mode == 'SELECT_NEXT_BRANCH'
                and (recovery.recovery_anchor_return_phase == 'INACTIVE'
                     or (recovery.recovery_anchor_return_phase == 'JUNCTION_CENTERED'
                         and ((recovery.junction_handoff.acknowledged
                               and recovery.junction_handoff.held(robots_by_id[recovery.junction_handoff.robot_id]))
                              or (use_boundary_motion_start and recovery.recovery_jam_sequence
                                  and find_next_recovery_exploration_branch(branch_order, branch_states) is None)))))

    def selected_next_branch():
        if recovery.junction_handoff.acknowledged:
            return recovery.recovery_selected_branch_id
        if ENABLE_CENTRALIZED_BFS_RECOVERY:
            return find_next_recovery_exploration_branch(branch_order, branch_states)
        return find_next_unvisited_branch(branch_order, branch_states)

    def j1_before_b2_marker(owners):
        junction_id, branch_id = J1_BEFORE_B2_ENTRY
        if (current_junction_id != junction_id or not initial_shepherds_ready or not markers_ready
                or not ready_to_select_next_branch() or selected_next_branch() != branch_id):
            return None
        frame = dfs_branches.current_descent(junction_id)
        state = branch_states.get(branch_id, {})
        if (frame is None or frame.returning or frame.edge.source_junction_id != dfs_branches.root_junction_id
                or state.get('visit_state') != 'UNVISITED' or not state.get('initial_sealed') or state.get('opened')):
            return None
        marker = robots_by_id.get(state.get('marker_id'))
        if marker is None or marker.role != 'MARKER' or marker.role_branch != branch_id or not marker.role_frozen:
            return None
        guards = state['initial_shepherd_ids']
        if not guards or guards & owners.keys() or any(
                (guard := robots_by_id.get(rid)) is None or guard.role != 'SHEPHERD'
                or guard.role_branch != branch_id or not guard.role_frozen for rid in guards):
            return None
        return marker

    if resume_checkpoint:
        saved = load_checkpoint(checkpoint_path, backtracking=resume_backtracking, filter_checkpoint=resume_filter)
        if saved.get('branch_entry_checkpoint') != (J1_BEFORE_B2_ENTRY if resume_before_j1_b2 else None):
            raise ValueError('Checkpoint was not saved before J1:B2' if resume_before_j1_b2
                             else 'J1:B2 checkpoints require --resume-before-j1-b2')
        if (saved.get('multi_junction_layout_id') != multi_junction_layout_id
                or (multi_junction_layout_id is not None and not saved.get('multi_junction_map', False))):
            raise ValueError('Checkpoint map layout does not match this simulator entry point')
        # The layout is shared with the save point at the end of the substep.
        (
            robots, color_reference_density, reference_density, robots_by_id, anchor, swarm_robots,
            anchor_lidar, junction_detected, junction_entrance_stopped, base_entry_complete,
            anchor_center_stable_count, entrance_target_samples, locked_center_target_local,
            anchor_center_traveled_local, base_entrance_corners_local, confirmed_branches, branch_states,
            initial_shepherds_ready, junction_broadcast_active, junction_message_received_ids, markers_ready,
            branch_order, active_branch_id, _legacy_branch_cycle_started, dmlst_allocator, dmlst_exploration_session_id,
            dmlst_marker_axis_offset, dmlst_mouth_offset_local, dmlst_marker_offsets, recovery_filter_epoch,
            anchor_yaw_deg, robot_motion_history, frame_start_positions, backtrack_motion_snapshot,
            debug_wall_world, junction_reference_yaw_deg, anchor_motion_mode, last_logged_anchor_motion_mode,
            final_push_branch_id, final_push_ids, final_side_branch_ids, final_side_merge_stable_count,
            final_base_return_stable_count, final_anchor_return_traveled, anchor_branch_entry_target,
            anchor_branch_entry_traveled, branch_explore_traveled, dead_end_stable_count,
            recovery_initial_anchor_stop_position, recovery_initial_anchor_stop_heading,
            recovery_render_trace_by_id, distributed_backtracking_phase, backtrack_session_id,
            backtrack_broadcast_sequence, distributed_max_hop, distributed_message_timeout,
            repositioning_normal_approach_distance, repositioning_rear_clearance, repositioning_forward_speed,
            backtrack_required_width, backtrack_trigger_reason, backtrack_push_yaw_deg,
            backtrack_wall_detach_resume_mode, backtrack_wall_detach_direction,
            return_junction_entrance_reached, return_base_entrance_corners_local, return_center_target_samples,
            return_locked_center_target_local, return_center_traveled_local, return_center_stable_count,
            swarm_return_stable_count, backtrack_event_valid, detected_marker_id, origin_marker_cleared,
            backtrack_required_count, backtrack_formation_ids, backtrack_chain_order, backtrack_roles_active,
            backtrack_formation_stable_count, backtrack_reverse_stable_count,
            backtrack_corner_exit_stable_count, backtrack_corner_count, backtrack_corner_plan,
            corner_cohort_ids, corner_arrived_ids, corner_hold_ids, corner_heading_ready_ids,
            corner_align_command_sent, corner_staging_order, heading_reports, heading_pending_ids,
            heading_ready_ids, heading_command_seq, heading_align_command_sent, heading_command_seq_by_id,
            heading_target_by_id, heading_commanded_ids, substep_dt, recovery,
        ) = saved['state']
        environment.simulation_time = checkpoint_time = saved['time']
        environment.base_station = saved['base_station']
        environment.last_message_signature = saved['last_message_signature']
        for name, value in saved.get('base_communication', {}).items():
            setattr(environment, name, value)
        active_recovery_sessions = saved['active_recovery_sessions']
        completed_recovery_sessions = saved['completed_recovery_sessions']
        robot_recovery_owners = saved['robot_recovery_owners']
        dfs_branches = saved['dfs_branches']
        current_junction_id = saved.get('current_junction_id', current_junction_id)
        dfs_branches.validate_restored_descent(current_junction_id)
        environment.CURRENT_JUNCTION_ID = current_junction_id
        environment.multi_junction_map_enabled = saved.get('multi_junction_map', False)
        if environment.multi_junction_map_enabled and not use_boundary_motion_start:
            raise ValueError('Multi-Junction checkpoint requires the two-hop Dynamic Spanning Tree and Static Boundary path')
        junction_approach = saved.get('junction_approach')
        last_exploration_session_id = saved.get('last_exploration_session_id', dmlst_exploration_session_id)
        if current_junction_id in dfs_branches.junctions and junction_reference_yaw_deg is not None:
            dfs_branches.junction_setups.setdefault(
                current_junction_id, JunctionSetup(junction_reference_yaw_deg, tuple(branch_order)))
        if anchor_motion_mode == 'ROOT_SETUP' and base_entry_complete:
            anchor_motion_mode = 'JUNCTION_SETUP'
        global_recovery = saved['global_recovery']
        apply_base_map_geometry(base_end_wall_removed=dfs_branches.gate_open_emitted)
        if resume_global:
            phase_matches = (
                global_recovery is not None and global_recovery.owns_motion and not active_recovery_sessions
                and dfs_branches.gate_open_emitted
                and current_junction_id == dfs_branches.root_junction_id
                and not dfs_branches.descent_stack
                and global_recovery.context.anchor_id == anchor.robot_id
                and global_recovery.runtime is not None
                and global_recovery.runtime.tree.snapshot is not None
                and saved['global_motion_owners'] == global_recovery.motion_owners()
                and all(getattr(robots_by_id.get(rid), 'global_recovery_session_id', None) == owner_id
                        for rid, owner_id in global_recovery.motion_owners().items())
            )
        else:
            if global_recovery is not None:
                raise ValueError('Use --resume-global for a Global Recovery checkpoint')
            if (any(session.key != key or session.retired
                           for key, session in active_recovery_sessions.items())
                    or any(session.key != key or not session.retired
                           for key, session in completed_recovery_sessions.items())
                    or (recovery.recovery_marking_context is not None
                        and active_recovery_sessions.get(recovery.key) is not recovery)
                    or (not resume_before_j1_b2 and recovery.recovery_marking_context is None)
                    or robot_recovery_owners != recovery_motion_owners(active_recovery_sessions, swarm_robots)):
                raise ValueError('Checkpoint Recovery registry or motion ownership is inconsistent')
            if resume_before_j1_b2:
                entry_marker = j1_before_b2_marker(robot_recovery_owners)
                phase_matches = entry_marker is not None
            elif resume_backtracking or resume_filter:
                phase_matches = filter_checkpoint_ready(
                    mode=anchor_motion_mode, formation_complete=recovery.recovery_filter_formation_complete,
                    scheduler=recovery.two_hop_formation, marking_context=recovery.recovery_marking_context,
                    filter_context=recovery.recovery_filter_context, rmm_terminated=recovery.recovery_marking_rmm_terminated,
                    start_sequence=recovery.recovery_start_sequence, start_sent_count=recovery.recovery_start_sent_count,
                    start_acknowledged=recovery.recovery_start_acknowledged, return_phase=recovery.recovery_anchor_return_phase,
                    recovery_runtime_active=recovery.dmlst_recovery_runtime_active, bfs_runtime=recovery.bfs_runtime,
                ) if resume_filter else backtracking_checkpoint_ready(
                    mode=anchor_motion_mode, reason=backtrack_trigger_reason,
                    event_valid=backtrack_event_valid, marking_context=recovery.recovery_marking_context,
                    hold_ready_session_id=recovery.recovery_initial_hold_ready_session_id,
                    rmm_sequence=recovery.recovery_marking_sequence, rmm_received=recovery.recovery_marking_received,
                    rmm_terminated=recovery.recovery_marking_rmm_terminated,
                    recovery_runtime_active=recovery.dmlst_recovery_runtime_active,
                )
            else:
                phase_matches = (
                    anchor_motion_mode == 'RECOVERY_FILTER_FORMATION' and recovery.recovery_marking_rmm_terminated
                    and recovery.two_hop_formation is None and recovery.bfs_runtime is None
                    and recovery.recovery_filter_formation_started_at == checkpoint_time
                )
        if (not phase_matches
                or len(robots) != environment.ROBOT_COUNT
                or anchor is not robots_by_id.get(anchor.robot_id)
                or any(robots_by_id.get(robot.robot_id) is not robot for robot in robots)
                or any(robots_by_id.get(robot.robot_id) is not robot for robot in swarm_robots)
                or (not resume_global and not resume_before_j1_b2 and getattr(
                    robots_by_id.get(recovery.recovery_marking_context.root_id), 'role', None) != 'MARKER')):
            raise ValueError("Checkpoint is not a consistent simulator state for this resume mode")
        robot_digest = robot_state_digest(robots)
        if robot_digest != saved.get('robot_digest', robot_digest):
            raise ValueError("Restored robot positions, velocities, roles or RMM state differ")
        if resume_global:
            if not saved['dynamic_global']:
                branch_history = (*global_recovery.transferred_sessions.values(),
                                  *completed_recovery_sessions.values())
                previous_runtime = global_recovery.runtime
                global_recovery.upgrade_checkpoint(swarm_robots, dfs_branches, branch_history)
                if (previous_runtime.target_ids != global_recovery.target_ids
                        or previous_runtime.active_ids != global_recovery.target_ids):
                    # Older staged checkpoints can have a Tree scope different from saved ownership.
                    runtime = CentralizedBFSRuntime(global_recovery.context, global_recovery.target_ids,
                                                    start_acknowledged=True, use_constraint_tree=True, moving_root=True)
                    for attr in ('route_bearings', 'last_parent_bearing'):
                        setattr(runtime, attr, {rid: evidence for rid, evidence in
                                               getattr(previous_runtime, attr, {}).items()
                                               if rid in runtime.target_ids})
                    runtime.refresh_measured_graph(
                        robots, comm_range=environment.COMM_RANGE, line_of_sight=_marker_sensor_line_of_sight)
                    global_recovery.runtime = runtime
                anchor_motion_mode = global_recovery.phase.value
            global_recovery.validate_tree()
            global_recovery.validate_checkpoint_membership(robots_by_id)
            if saved['dynamic_global'] and robot_recovery_owners != global_recovery.pending_branch_owners:
                raise ValueError('Global checkpoint retained Branch ownership is inconsistent')
            robot_recovery_owners = dict(global_recovery.pending_branch_owners)
        swarm_control.INITIAL_ANCHOR_ID = anchor.robot_id
        random.setstate(saved['random'])
        resume_substep = saved['next_substep']
        last_metrics_report_time = checkpoint_time
        phase_detail = (
            f" branch={active_branch_id} mode={anchor_motion_mode} "
            f"phase={getattr(distributed_backtracking_phase, 'name', None)} "
            f"reason={backtrack_trigger_reason}"
            if resume_backtracking else ""
        )
        root_id = (anchor.robot_id if resume_global else entry_marker.robot_id if resume_before_j1_b2
                   else recovery.recovery_marking_context.root_id)
        print(f"[{checkpoint_label}Restored] path={checkpoint_path.resolve()} "
              f"sha256={saved['digest']} time={checkpoint_time:.9f} robots={len(robots)} "
              f"anchor={anchor.robot_id} root={root_id} "
              f"next_substep={resume_substep} robot_sha256={robot_digest}{phase_detail}")

    def simulation_checkpoint(next_substep, robot_digest):
        state = (
            robots, color_reference_density, reference_density, robots_by_id, anchor, swarm_robots,
            anchor_lidar, junction_detected, junction_entrance_stopped, base_entry_complete,
            anchor_center_stable_count, entrance_target_samples, locked_center_target_local,
            anchor_center_traveled_local, base_entrance_corners_local, confirmed_branches,
            branch_states, initial_shepherds_ready, junction_broadcast_active,
            junction_message_received_ids, markers_ready, branch_order, active_branch_id,
            None, dmlst_allocator, dmlst_exploration_session_id,  # Retired v7 Branch-cycle flag slot.
            dmlst_marker_axis_offset, dmlst_mouth_offset_local, dmlst_marker_offsets,
            recovery_filter_epoch, anchor_yaw_deg, robot_motion_history, frame_start_positions,
            backtrack_motion_snapshot, debug_wall_world, junction_reference_yaw_deg,
            anchor_motion_mode, last_logged_anchor_motion_mode, final_push_branch_id, final_push_ids,
            final_side_branch_ids, final_side_merge_stable_count, final_base_return_stable_count,
            final_anchor_return_traveled, anchor_branch_entry_target, anchor_branch_entry_traveled,
            branch_explore_traveled, dead_end_stable_count, recovery_initial_anchor_stop_position,
            recovery_initial_anchor_stop_heading, recovery_render_trace_by_id,
            distributed_backtracking_phase, backtrack_session_id, backtrack_broadcast_sequence,
            distributed_max_hop, distributed_message_timeout, repositioning_normal_approach_distance,
            repositioning_rear_clearance, repositioning_forward_speed, backtrack_required_width,
            backtrack_trigger_reason, backtrack_push_yaw_deg, backtrack_wall_detach_resume_mode,
            backtrack_wall_detach_direction, return_junction_entrance_reached,
            return_base_entrance_corners_local, return_center_target_samples,
            return_locked_center_target_local, return_center_traveled_local,
            return_center_stable_count, swarm_return_stable_count, backtrack_event_valid,
            detected_marker_id, origin_marker_cleared, backtrack_required_count,
            backtrack_formation_ids, backtrack_chain_order, backtrack_roles_active,
            backtrack_formation_stable_count, backtrack_reverse_stable_count,
            backtrack_corner_exit_stable_count, backtrack_corner_count, backtrack_corner_plan,
            corner_cohort_ids, corner_arrived_ids, corner_hold_ids, corner_heading_ready_ids,
            corner_align_command_sent, corner_staging_order, heading_reports, heading_pending_ids,
            heading_ready_ids, heading_command_seq, heading_align_command_sent,
            heading_command_seq_by_id, heading_target_by_id, heading_commanded_ids, substep_dt,
            recovery,
        )
        return {
            'state': state,
            'active_recovery_sessions': active_recovery_sessions,
            'completed_recovery_sessions': completed_recovery_sessions,
            'robot_recovery_owners': robot_recovery_owners,
            'dfs_branches': dfs_branches,
            'current_junction_id': current_junction_id,
            'multi_junction_map': environment.multi_junction_map_enabled,
            **({'multi_junction_layout_id': multi_junction_layout_id} if multi_junction_layout_id is not None else {}),
            'junction_approach': junction_approach,
            'last_exploration_session_id': last_exploration_session_id,
            'global_recovery': global_recovery,
            'global_motion_owners': global_recovery.motion_owners() if global_recovery else {},
            'robot_digest': robot_digest,
            'time': environment.simulation_time,
            'next_substep': next_substep,
            'base_station': environment.base_station,
            'last_message_signature': environment.last_message_signature,
            'base_communication': {
                'communication_sequence': environment.communication_sequence,
                'pebble_rx_logged': environment.pebble_rx_logged,
            },
            'random': random.getstate(),
        }

    def begin_branch_backtracking(reason, *, transfer=None):
        nonlocal anchor_motion_mode, backtrack_trigger_reason, backtrack_required_width
        nonlocal backtrack_event_valid, dead_end_stable_count, backtrack_motion_snapshot
        nonlocal backtrack_session_id, backtrack_broadcast_sequence, distributed_backtracking_phase
        nonlocal exploration_swarm

        stop_anchor(anchor)
        backtrack_trigger_reason = reason
        backtrack_required_width = estimate_current_corridor_width(anchor_lidar.last_scan)
        backtrack_event_valid = True
        dead_end_stable_count = 0
        backtrack_motion_snapshot = {
            rid: tuple(delta.copy() for delta in history)
            for rid, history in robot_motion_history.items()
        }
        backtrack_session_id += 1
        backtrack_broadcast_sequence = 0
        distributed_backtracking_phase = BacktrackingPhase.INITIAL_RECRUITMENT
        if ENABLE_RECOVERY_FILTER:
            parent_link = reason == 'PARENT_LINK'
            if parent_link:
                dfs_branches.validate_parent_link_recovery(
                    current_junction_id, recovery, active_branch_id, dmlst_exploration_session_id, anchor.robot_id)
            # Decentralized context contains only the current
            # Branch, Marker Root, and Recovery Session identity;
            # it never creates a central participant-ID snapshot.
            recovery.recovery_marking_context = build_dmlst_recovery_context(
                dfs_branches.junctions[recovery.junction_id][1], active_branch_id, robots,
                dmlst_exploration_session_id, anchor.robot_id,
                dmlst_allocator, decentralized_recruitment=True, parent_link=parent_link,
            )
            if recovery.recovery_filter_context is None:
                raise RuntimeError('RECOVERY_MARKING requires an active Filter context')
            if parent_link:
                recovery.parent_link_child = current_junction_id
                commit_parent_transfer(recovery, branch_states, *transfer, active_recovery_sessions,
                                       completed_recovery_sessions, robots_by_id)
            owners = recovery_motion_owners(active_recovery_sessions, swarm_robots)
            exploration_swarm = [robot for robot in swarm_robots
                                 if owners.get(robot.robot_id) in (None, recovery.session_id)]
            recovery.recovery_filter_context = bind_recovery_filter_recovery_session(
                exploration_swarm, recovery.recovery_filter_context,
                exploration_session_id=recovery.recovery_marking_context.exploration_session_id,
                recovery_session_id=recovery.recovery_marking_context.session_id,
            )
            active_recovery_sessions[recovery.key] = recovery
            # Formation packets from the exploratory provisional
            # session cannot enter this Recovery session.
            recovery.recovery_filter_received.clear()
            recovery.recovery_marking_sequence = 0
            recovery.recovery_marking_next_broadcast_at = environment.simulation_time
            recovery.recovery_marking_received.clear()
            recovery.recovery_state_sequence = 0
            recovery.recovery_state_next_broadcast_at = environment.simulation_time
            recovery.recovery_state_received.clear()
            recovery.recovery_state_deliveries = {}
            recovery.recovery_boundary_context = None
            recovery.recovery_marking_rmm_terminated = False
            # A new Recovery session starts with no DMLST Tree.
            # Old INTERNAL/LEAF state must not leak into Initial
            # Shepherd Recruitment or alter its physical hold.
            recovery.dmlst_recovery_runtime_active = False
            recovery.dmlst_recovery_motion_decisions.clear()
            recovery.dmlst_runtime = None
            for robot in exploration_swarm:
                if (parent_link and robot.robot_id not in recovery.parent_link_ids
                        and robot.robot_id != recovery.recovery_marking_context.root_id):
                    continue
                if (getattr(robot, 'role_frozen', False)
                        and robot.robot_id != recovery.recovery_marking_context.root_id
                        and robot.robot_id not in recovery.parent_link_relay_ids):
                    continue
                robot.reset_dmlst_recovery()
                if robot.role in ('NORMAL', 'SHEPHERD'):
                    robot.mode = RobotMode.EXPLORATION
                    robot.phase = None
                    robot.latest_anchor_message = None
                    robot.neighbor_messages.clear()
            # Both terminal events use the same recruitment and physical hold gate.
            recovery.recovery_initial_recruitment_started_at = environment.simulation_time
            recovery.recovery_initial_recruitment_deadline = (
                environment.simulation_time + recovery.dmlst_initial_hold_timeout)
            recovery.recovery_initial_recruitment_last_ids = frozenset()
            recovery.recovery_initial_recruitment_stable_rounds = 0
            recovery.recovery_initial_hold_ready_session_id = None
            stop_anchor(anchor)
            anchor.heading_deg = anchor_yaw_deg
            anchor_motion_mode = 'RECOVERY_INITIAL_RECRUITMENT'
            log_branch_recovery_event(
                recovery, environment.simulation_time, 'RecoveryInitialRecruitmentStart',
                state=anchor_motion_mode,
                details=f'reason={backtrack_trigger_reason} recruitment_session={backtrack_session_id} '
                        f'max_hops={BACKTRACK_FIXED_HOPS} heading={anchor_yaw_deg:.2f}')
        else:
            # 기존 Distributed Backtracking 경로는 feature flag가
            # 꺼진 비교 실행에서 변경 없이 유지한다.
            anchor_motion_mode = "DISTRIBUTED_BACKTRACKING"


    trace_rendered_robots = (
        ENABLE_SIMULATION_VERBOSE_LOG or resume_checkpoint or save_recovery_checkpoint
        or save_backtracking_checkpoint or save_filter_checkpoint or save_global_checkpoint
    )
    next_simulation_summary_at = environment.simulation_time + SIMULATION_SUMMARY_INTERVAL
    next_recruitment_summary_at = environment.simulation_time
    last_recruitment_summary = None
    reported_filter_timeouts = set()
    if not resume_checkpoint:
        simulation_event(f'[BaseDeparture] t={environment.simulation_time:.6f} anchor={anchor.robot_id} '
                         f'junction={current_junction_id} state={anchor_motion_mode}')
    while running:

        # =====================================================
        # Event Handling / Time Step
        # 사용자 입력을 처리하고 각 simulation frame에서 사용할 물리 timestep을 계산한다.
        # =====================================================

        # Pygame event 처리
        for event in (() if resume_substep is not None else pygame.event.get()):

            # 창을 닫으면 simulation 종료
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:

                # SPACE: simulation 일시정지 / 재개
                if event.key == pygame.K_SPACE:
                    paused = not paused
                    simulation_event("[Pause] " f"paused={paused}")

                # C: robot 간 communication link 시각화 ON / OFF
                elif event.key == pygame.K_c:
                    show_comm_links = not show_comm_links
                    simulation_event("[CommunicationView] " f"visible={show_comm_links}")

                # R: 현재 Python process를 다시 실행하여 simulation 전체 초기화
                elif event.key == pygame.K_r:
                    simulation_event("[SimulationReset]")
                    pygame.quit()
                    restart_module = ('pygame_simulator.modules.final_pdfs_multi' if multi_junction_layout_id is not None
                                      else 'pygame_simulator.modules.final_pdfs')
                    os.execv(sys.executable, [
                        sys.executable, "-m", restart_module, *sys.argv[1:]
                    ])

                # ESC: simulation 종료
                elif event.key == pygame.K_ESCAPE:
                    running = False

        # =====================================================
        # Time Step
        # HEADLESS 여부에 따라 frame timestep을 계산하고, 물리 계산 안정성을 위해 8개의 substep으로 분할한다.
        # =====================================================

        # HEADLESS에서는 실시간 대기 없이 FPS 기준의 고정 timestep 사용
        if resume_checkpoint:
            # Keep the saved frame's timestep after the handoff in both backends.
            frame_dt = substep_dt * 8.0
        elif HEADLESS:
            frame_dt = 1.0 / environment.FPS
        else:
            # 일반 실행에서는 실제 frame 시간을 사용하되 지나치게 작은 dt를 방지
            frame_dt = max(clock.tick(environment.FPS) / 1000.0, 1.0 / 240.0)

        # 지나치게 큰 timestep으로 인한 물리 simulation 불안정 방지
        frame_dt = min(frame_dt, environment.INITIAL_INGRESS_MAX_DT)

        # 한 frame을 8개의 작은 물리 timestep으로 나누어 계산
        if resume_substep is None:
            substep_dt = frame_dt / 8.0

        # 화면 프레임 시작 시 NORMAL 로봇의 위치 저장
        if not paused and resume_substep is None:
            frame_start_positions = {
                robot.robot_id: robot.position.copy()
                for robot in swarm_robots
                if robot.role == "NORMAL"
            }



        # =====================================================
        # Physics Substep / Fresh Local Sensing
        # 각 frame을 8개의 physics substep으로 나누어 SPH, sensing, communication 및 물리 상호작용을 갱신한다.
        # Pause 상태에서는 substep을 실행하지 않는다.
        # =====================================================
        # [CURRENT] substep 순서: simulation 시간/기존 heading 정렬 → LiDAR scan과
        # local 관측 → 기존 동적 역할 분기 → Junction/DFS 및 Anchor 이동 →
        # 분산 mode에서는 메시지 round와 Robot FSM → SPH grid/밀도/압력/가속도 →
        # 역할별 물리 이동 → 역류/초기 Guard·Marker/DFS 준비. 실제로 Anchor 제어와
        # 분산 FSM은 SPH 계산보다 앞서며, LiDAR와 분산 통신은 각 substep에 수행된다.
        # 모든 SPH 가속도는 위치 적분 전에 계산하지만, 로봇의 실제 이동 적용은
        # swarm_robots 순서로 수행된다. 특정 초기/이전 mode의 직접 이동 및 다음
        # 고정 처리 등은 별도 경로이므로 모든 역할의 물리 갱신이 동시라고 보장하지 않는다.
        first_substep = resume_substep or 0
        resume_substep = None
        for substep_index in range(first_substep, 0 if paused else 8):
            swarm_sph_prepared = False
            legacy_recovery_to_start = None
            departing_recovery = None
            robot_recovery_owners = (dict(global_recovery.pending_branch_owners)
                                     if global_recovery is not None and global_recovery.owns_motion else
                                     recovery_motion_owners(active_recovery_sessions, swarm_robots))
            exploration_swarm = [
                robot for robot in swarm_robots
                if robot_recovery_owners.get(robot.robot_id) in (None, recovery.session_id)
            ]
            marker_handoff = False

            if use_global_recovery and dfs_branches.gate_open_emitted:
                if global_recovery is None:
                    global_recovery = GlobalRecovery(
                        GlobalRecoveryContext(dmlst_allocator.next_session_id, anchor.robot_id))
                    dmlst_allocator.next_session_id += 1
                    simulation_event(f'[GlobalRecoveryStart] session={global_recovery.context.session_id} '
                          f't={environment.simulation_time:.6f}')
                anchor_at_junction = (
                    current_junction_id == dfs_branches.root_junction_id
                    and not dfs_branches.descent_stack
                    and junction_reference_yaw_deg is not None
                    and anchor_motion_mode in ('RECOVERY_ANCHOR_RETURN', 'DMLST_RECOVERY',
                                               'SELECT_NEXT_BRANCH', 'ROOT_WAIT_INITIAL_BOUNDARIES')
                    and (recovery.recovery_anchor_return_phase == 'JUNCTION_CENTERED'
                         or anchor_motion_mode in ('SELECT_NEXT_BRANCH', 'ROOT_WAIT_INITIAL_BOUNDARIES'))
                ) if not global_recovery.owns_motion else False
                if anchor_at_junction or global_recovery.owns_motion:
                    environment.simulation_time += substep_dt
                    line_of_sight = global_substep_line_of_sight()
                    branch_history = (*active_recovery_sessions.values(),
                                      *(s for s in completed_recovery_sessions.values()
                                        if s.transferred_to_parent_session_id is None),
                                      *global_recovery.transferred_sessions.values())
                    measured_tree = None
                    if anchor_at_junction:
                        stop_anchor(anchor)
                        root_setup = dfs_branches.junction_setups[dfs_branches.root_junction_id]
                        anchor_yaw_deg = (root_setup.return_yaw_deg if root_setup.return_yaw_deg is not None
                                          else normalize_angle(root_setup.reference_yaw_deg + 180.0))
                        anchor.heading_deg = anchor_yaw_deg
                        measured_tree = initialize_global_tree_and_transfer(
                            global_recovery, robots, robots_by_id, anchor, swarm_robots, dfs_branches,
                            branch_history, active_recovery_sessions, robot_recovery_owners,
                            line_of_sight=line_of_sight)
                    anchor.heading_deg = anchor_yaw_deg
                    scan = anchor_lidar.scan(anchor.position, anchor_yaw_deg)
                    run_global_recovery_substep(
                        global_recovery, robots, robots_by_id, anchor, swarm_robots, scan, substep_dt,
                        reference_density=reference_density, branch_history=branch_history, measured_tree=measured_tree,
                        line_of_sight=line_of_sight)
                    robot_recovery_owners = dict(global_recovery.pending_branch_owners)
                    anchor_motion_mode = global_recovery.phase.value
                    if save_global_checkpoint:
                        digest = save_checkpoint(
                            checkpoint_path, simulation_checkpoint(substep_index + 1, robot_state_digest(robots)))
                        simulation_event(f'[GlobalCheckpointSaved] path={checkpoint_path.resolve()} sha256={digest}')
                        pygame.quit()
                        return
                    if resume_checkpoint and recovery_seconds is not None and (
                            environment.simulation_time - checkpoint_time >= recovery_seconds
                            or global_recovery.phase is GlobalRecoveryPhase.COMPLETE):
                        pygame.quit()
                        return
                    continue

            # 이번 substep에서 Backtracking Shepherd가 NORMAL과 접촉하여 전달한 물리적 가속도를 저장
            backtrack_contact_accelerations: dict[int, pygame.Vector2] = {}

        

            # simulation 시간 갱신
            environment.simulation_time += substep_dt
            junction_approach_samples = None
            if (junction_approach_log_interval is not None
                    and environment.simulation_time >= next_junction_approach_log_at):
                junction_approach_samples = {}
                next_junction_approach_log_at = environment.simulation_time + junction_approach_log_interval
            anchor_substep_start_position = anchor.position.copy()
            anchor_substep_start_heading = anchor_yaw_deg
            recovery_initial_shepherd_substep_positions = {
                robot.robot_id: robot.position.copy()
                for robot in swarm_robots
                if getattr(robot, 'recovery_initial_shepherd_hold', False)
            }


            for robot in swarm_robots:
                if (
                    distributed_backtracking_phase is None
                    and robot.role == "SHEPHERD"
                    and robot.shepherd_control_state == "ALIGNING"
                    and robot.robot_id not in robot_recovery_owners
                    and not robot.recovery_boundary_static_hold
                ):
                    environment.integrate_shepherd_heading(
                        robot,
                        substep_dt,
                        SHEPHERD_MAX_TURN_RATE_DEG,
                        HEADING_ALIGN_TOLERANCE_DEG,
                    )

            # 기존 Anchor yaw와 Robot heading 동기화
            anchor.heading_deg = anchor_yaw_deg

            # 현재 Anchor 위치/방향에서 새로운 360° LiDAR scan 수행
            anchor_lidar.scan(anchor.position, anchor_yaw_deg)

            # LiDAR와 로봇 간 상대 위치/속도를 이용해 현재 Anchor-local observation 생성
            observation = LocalObservationBuilder.build(anchor, robots, anchor_lidar, anchor_yaw_deg)
            if multi_junction and substep_index == 0 and (
                    (anchor_motion_mode == 'BRANCH_EXPLORE' and origin_marker_cleared)
                    or anchor_motion_mode == 'JUNCTION_APPROACH'
                    or (current_junction_id != dfs_branches.root_junction_id
                        and anchor_motion_mode in ('BRANCH_ENTRY', 'SELECT_NEXT_BRANCH', 'JUNCTION_SETUP'))):
                # Retain only actual local contacts along this DFS edge. The
                # parent frame survives while a child runs its own sessions.
                observed_ids = frozenset(
                    rid for rid, local in zip(observation.robot_ids, observation.relative_positions)
                    if rid != anchor.robot_id and local.length() <= environment.COMM_RANGE
                    and rid not in robot_recovery_owners
                    and _marker_sensor_line_of_sight(anchor, robots_by_id[rid]))
                recovery.observed_branch_ids |= observed_ids
                frame = dfs_branches.current_descent(current_junction_id)
                if frame is not None and not frame.returning:
                    frame.parent_recovery.observed_branch_ids |= observed_ids

            # DMLST participant discovery is deferred until the initial
            # Shepherd hold completes. Historical marker crossing is disabled.

            # ==========================================
            # Dynamic Shepherd Role Switching
            # ==========================================
            if (
                distributed_backtracking_phase is None
                and ENABLE_DYNAMIC_RECRUITMENT
                and backtrack_roles_active
                and active_branch_id is not None
                and anchor_motion_mode not in (
                    "BACKTRACK_HEADING_ALIGN",
                    "BACKTRACK_CORNER_GATHER",
                    "BACKTRACK_CORNER_HEADING_ALIGN",
                )
            ):
                # 1. 최신 Anchor-local 관측
                dynamic_observation = observation

                # 2. Hop 기준 FORM / RELEASE 명령 실행
                switch_result = apply_dynamic_shepherd_role_switching(
                    observation=dynamic_observation,
                    robots_by_id=robots_by_id,
                    active_branch_id=active_branch_id,
                    max_hops=BACKTRACK_FIXED_HOPS,
                )

                # 3. 새로 모집된 FORM Shepherd 확인
                form_ids = {
                    rid
                    for rid, robot in robots_by_id.items()
                    if (
                        robot.role == "SHEPHERD"
                        and robot.role_branch == active_branch_id
                        and getattr(robot, "shepherd_mode", None) == "FORM"
                    )
                }
      
                
                # 신규 FORM Shepherd를 Heading 정렬 대상으로 등록
                if form_ids:
                    heading_pending_ids.update(form_ids)


                # 5. 실제 PUSH 상태인 Shepherd 확인
                active_push_ids = {
                    rid
                    for rid, robot in robots_by_id.items()
                    if (
                        robot.role == "SHEPHERD"
                        and robot.role_branch == active_branch_id
                        and getattr(robot, "shepherd_mode", None) == "PUSH"
                    )
                }

                # 현재 Branch에 속한 전체 Shepherd
                # FORM, ALIGNING, PUSH, HOLD, Recovery를 모두 포함
                all_shepherd_ids = {
                    rid
                    for rid, robot in robots_by_id.items()
                    if (
                        robot.role == "SHEPHERD"
                        and robot.role_branch == active_branch_id
                    )
                }

                # 기존 순서는 가능한 한 유지
                backtrack_chain_order = [
                    rid
                    for rid in backtrack_chain_order
                    if rid in all_shepherd_ids
                ]

                existing_ids = set(backtrack_chain_order)

                backtrack_chain_order.extend(
                    sorted(all_shepherd_ids - existing_ids)
                )

                # 이동 상태와 무관하게 Shepherd 소속 집합 유지
                backtrack_formation_ids = set(all_shepherd_ids)
                heading_pending_ids.intersection_update(all_shepherd_ids)
                heading_ready_ids.intersection_update(all_shepherd_ids)
                heading_commanded_ids.intersection_update(all_shepherd_ids)

                # 새 Shepherd는 FORM/PUSH 중 방향이 초기화되므로
                # 이동하기 전에 Anchor가 현재 코너/직선 방향을 다시 전파한다.

                # 기존 PUSH 로봇은 현재 승인된 이동 방향을 유지한다.
                # 신규 FORM 로봇은 Heading 동기화가 끝날 때까지 이동하지 않는다.
                # 방향 변경은 Heading 완료 처리에서 별도로 수행한다.

                branch_states[active_branch_id][
                    "backtrack_shepherd_ids"
                ] = set(all_shepherd_ids)

                # 7. 실행 결과 로그
                if ENABLE_SIMULATION_VERBOSE_LOG:
                    print(
                        "[DynamicRoleSwitchingApplied] "
                        f"timeout_released={sorted(switch_result['timeout_released'])} "
                        f"branch={active_branch_id} "
                        f"recruited={sorted(switch_result['recruited'])} "
                        f"released={sorted(switch_result['released'])} "
                        f"pending_release={sorted(switch_result['pending_release'])} "
                        f"active_push_count={len(active_push_ids)}"
                    )
                    current_hops = compute_runtime_anchor_hops(
                        dynamic_observation,
                        robots_by_id,
                        active_branch_id,
                    )

                    # 현재 Shepherd와 이번에 해제된 로봇을 모두 확인
                    debug_ids = (
                        set(backtrack_formation_ids)
                        | set(switch_result["released"])
                        | set(switch_result["pending_release"])
                    )

                    hop_info = {
                        rid: current_hops.get(rid)
                        for rid in sorted(debug_ids)
                    }

                    print(
                        "[CurrentShepherdHops] "
                        f"branch={active_branch_id} "
                        f"hops={hop_info}"
                    )




            # New FORM robots align independently while existing PUSH robots move.
            if (backtrack_roles_active and active_branch_id is not None
                    and backtrack_push_yaw_deg is not None
                    and anchor_motion_mode in ("PRESSURE_PUSH", "FLOW_BACKTRACK")):
                current_shepherd_ids = {
                    rid for rid in backtrack_formation_ids
                    if (rid in robots_by_id
                        and robots_by_id[rid].role == "SHEPHERD"
                        and robots_by_id[rid].role_branch == active_branch_id)
                }
                heading_command_seq = update_heading_alignment_session(
                    observation, robots_by_id, active_branch_id,
                    current_shepherd_ids, heading_pending_ids,
                    heading_commanded_ids, heading_ready_ids,
                    heading_command_seq_by_id, heading_target_by_id,
                    backtrack_push_yaw_deg, heading_command_seq,
                    environment.simulation_time,
                )
                joining = heading_pending_ids & heading_ready_ids
                if joining:
                    delivered = relay_backtracking_shepherd_command(
                        observation=observation, robots_by_id=robots_by_id,
                        seed_id=None, formation_ids=current_shepherd_ids,
                        branch_id=active_branch_id, command="PUSH",
                        target_ids=set(joining),
                    )
                    accepted = {
                        rid for rid in delivered & joining
                        if robots_by_id[rid].shepherd_control_state == "PUSH"
                    }
                    if accepted:
                        relay_backtracking_shepherd_command(
                            observation=observation, robots_by_id=robots_by_id,
                            seed_id=None, formation_ids=current_shepherd_ids,
                            branch_id=active_branch_id,
                            command="SET_TURN_DIRECTIONS", target_ids=set(accepted),
                            turn_yaw_by_id={rid: backtrack_push_yaw_deg for rid in accepted},
                        )
                        heading_pending_ids.difference_update(accepted)
                        if ENABLE_SIMULATION_VERBOSE_LOG:
                            print(f"[DynamicHeadingJoined] branch={active_branch_id} ids={sorted(accepted)}")

            # =====================================================
            # Junction Message Broadcast [CURRENT: 거리 기반 수신 모사]
            # Junction 확정 후 Initial Shepherd formation이 끝날 때까지
            # 통신거리 기준 수신 가능 로봇 ID를 누적하는 모사다. 실제 패킷 전송이나
            # 이 ID 집합에 따른 Initial Guard 후보 필터는 이 경로에 없다.
            # =====================================================

            if junction_broadcast_active:

                # 현재 substep에서 Junction message를 수신할 수 있는 robot 확인
                received_now = update_junction_broadcast_receivers(observation, robots_by_id)

                # 이전까지 수신하지 않았던 새 robot만 추출하여 누적
                newly_received = received_now - junction_message_received_ids
                junction_message_received_ids.update(received_now)

                # 새롭게 message를 수신한 robot이 있을 때만 diagnostic 출력
                if newly_received:
                    if ENABLE_SIMULATION_VERBOSE_LOG:
                        print("[JunctionMessageReceived] " f"new_ids={sorted(newly_received)} " f"total={len(junction_message_received_ids)}")



            # =================================================
            # 1. Anchor Approaches Junction [CURRENT]
            # Anchor가 통로를 따라 이동하면서 LiDAR의 좌·우 wall range 변화를 이용해 Junction entrance 도달 여부를 판단한다.
            # =================================================

            # ROOT_SETUP 초기 접근에서는 좌우 LiDAR 거리차로 횡속도를 계산한다.
            # frame 첫 substep에서 입구 detector의 양측 jump를 검사해
            # 도달하면 stop_anchor() 및 freeze_stationary_threshold()를 수행한다.
            entering_from_base = anchor_motion_mode == "ROOT_SETUP" and not base_entry_complete
            if entering_from_base and not junction_entrance_stopped:

                entrance_reached = False

                # 한 frame의 첫 substep에서만 Junction entrance detection 수행
                if substep_index == 0:
                    entrance_reached, _, _, _, _ = update_junction_entrance_detector(anchor_lidar)

                if entrance_reached:

                    # Junction entrance가 검출되면 Anchor를 즉시 정지
                    junction_entrance_stopped = True
                    stop_anchor(anchor)

                    # 이동 중 계산된 adaptive threshold를 고정하여 stationary Junction detection에 사용
                    freeze_stationary_threshold(anchor_lidar)

                    # Junction 진입 직전 Base corridor에서 측정한 좌·우 wall range 확보
                    left_wall = anchor_lidar.lateral_baseline_left
                    right_wall = anchor_lidar.lateral_baseline_right

                    if left_wall is None or right_wall is None:
                        raise RuntimeError("No valid Base corridor wall calibration before Junction.")

                    # Junction center 추정을 위한 runtime 상태 초기화
                    entrance_target_samples.clear()
                    locked_center_target_local = None

                    # 진입 직전 좌·우 wall range로 Base entrance의 두 corner를 Anchor-local 좌표에 설정
                    base_entrance_corners_local = (pygame.Vector2(0.0, -left_wall), pygame.Vector2(0.0, right_wall))

                    # Junction center까지의 Anchor 이동량 및 안정화 count 초기화
                    anchor_center_traveled_local.update(0.0, 0.0)
                    anchor_center_stable_count = 0

                    simulation_event("[JunctionEntranceDetected] " f"W={anchor_lidar.locked_adaptive_w:.2f} " f"T={anchor_lidar.locked_w_tau_threshold:.2f} " f"BL=(0.00,{-left_wall:.2f}) " f"BR=(0.00,{right_wall:.2f})")

                else:
                    # Junction이 아직 검출되지 않았으면 local sensing만으로 corridor를 따라 계속 전진
                    follow_corridor_locally(
                        anchor, observation, anchor_yaw_deg, substep_dt,
                        base_approach=True,
                    )



            # =================================================
            # 2. Stationary Junction Confirmation
            # Junction entrance에서 Anchor를 정지시킨 상태로 LiDAR opening이 지속적으로 관측되는지 확인하여 실제 Junction인지 검증한다.
            # =================================================

            # 정지 중 frame 첫 substep의 Opening track 지속성이 충분하면 확정한다.
            elif entering_from_base and not junction_detected:

                # Stationary confirmation 동안 Anchor 정지 유지
                stop_anchor(anchor)

                # 한 frame의 첫 substep에서만 stationary Junction confirmation 수행
                if substep_index == 0 and update_stationary_junction_confirmation(anchor_lidar):

                    # 지속적인 opening 관측이 확인되면 Junction을 최종 확정
                    junction_detected = True

                    # Junction 확정 후 Initial Shepherd formation을 위해 Anchor의 JUNCTION_CONFIRMED broadcast 시작
                    junction_broadcast_active = True
                    junction_message_received_ids.clear()

                    simulation_event("[JunctionConfirmed]")
                    simulation_event("[AnchorBroadcast] command=JUNCTION_CONFIRMED active=True")


            # =================================================
            # 3. Estimate Junction Center
            # 정지 상태의 Anchor LiDAR로 Base 입구와 정면 Branch 입구의 네 corner를 구하고, 대각선 교점을 이용해 Junction center를 Anchor-local 좌표에서 추정한다.
            # 여러 scan에서 안정적으로 같은 center가 관측되면 평균값을 최종 이동 target으로 고정한다.
            # =================================================

            # 입구 baseline으로 만든 Base corner와 scan의 front corner를 대각선
            # 교차시켜 local 중심을 반복 추정하고 안정 표본 평균을 목표로 잠근다.
            elif entering_from_base and locked_center_target_local is None:

                # Junction center 추정 동안 Anchor 정지 유지
                stop_anchor(anchor)

                if substep_index == 0 and base_entrance_corners_local is not None:

                    candidate, _ = observe_junction_center(anchor_lidar, base_entrance_corners_local)

                    # 유효한 center를 구하지 못하면 누적 sample 초기화
                    if candidate is None:
                        entrance_target_samples.clear()
                        if ENABLE_SIMULATION_VERBOSE_LOG:
                            print("[EntranceStationaryScan] diagonal_center=NOT_AVAILABLE")

                    else:
                        # 이전 center 후보와 차이가 너무 크면 안정적인 연속 관측이 아니므로 다시 누적
                        if entrance_target_samples:
                            previous = entrance_target_samples[-1]
                            if (candidate - previous).length() > ANCHOR_TARGET_SAMPLE_TOLERANCE:
                                entrance_target_samples.clear()

                        # 안정적으로 관측된 Junction center 후보 누적
                        entrance_target_samples.append(candidate.copy())

                        if ENABLE_SIMULATION_VERBOSE_LOG:
                            print("[EntranceStationaryScan] " f"center_candidate=({candidate.x:.2f},{candidate.y:.2f}) " f"samples={len(entrance_target_samples)}/{ANCHOR_ENTRANCE_STATIONARY_SCANS}")

                        # 필요한 횟수만큼 안정적으로 관측되면 평균 center를 최종 target으로 고정
                        if len(entrance_target_samples) >= ANCHOR_ENTRANCE_STATIONARY_SCANS:
                            total = pygame.Vector2()
                            for sample in entrance_target_samples:
                                total += sample

                            locked_center_target_local = total / len(entrance_target_samples)

                            # 이후 center까지 실제 이동할 local odometry 초기화
                            anchor_center_traveled_local.update(0.0, 0.0)

                            simulation_event("[JunctionCenterTargetLocked] " f"target=({locked_center_target_local.x:.2f},{locked_center_target_local.y:.2f})")


            # =================================================
            # 4. Anchor Moves to Local Junction Center
            # 고정된 Anchor-local Junction center target까지 Anchor를 이동시키고,
            # 연속적으로 center 도달이 확인되면 정지하여 Root Junction setup 단계로 전환한다.
            # =================================================

            elif entering_from_base:

                # 현재까지의 local odometry를 기준으로 Junction center 방향으로 Anchor 이동
                centered_now, local_delta = move_anchor_to_locked_center(
                    anchor, locked_center_target_local, anchor_center_traveled_local,
                    anchor_yaw_deg, substep_dt
                )

                # 이번 substep에서 실제 이동한 Anchor-local displacement 누적
                anchor_center_traveled_local += local_delta

                # center 도달 상태가 연속적으로 유지되는지 확인
                if centered_now:
                    if substep_index == 0:
                        anchor_center_stable_count += 1
                else:
                    anchor_center_stable_count = 0

                # 필요한 횟수만큼 center 도달이 유지되면 Junction center 도착 확정
                if anchor_center_stable_count >= ANCHOR_CENTER_STABLE_SCANS:
                    base_entry_complete = True
                    anchor_motion_mode = "JUNCTION_SETUP"
                    stop_anchor(anchor)

                    simulation_event("[AnchorLocallyCentered] "
                        f"target=({locked_center_target_local.x:.2f},{locked_center_target_local.y:.2f}) "
                        f"travel=({anchor_center_traveled_local.x:.2f},{anchor_center_traveled_local.y:.2f}) "
                        f"sim_t={environment.simulation_time:.6f}")

            # =================================================
            # 5. Junction Setup at the confirmed center
            # =================================================
            if anchor_motion_mode == "JUNCTION_SETUP":
                stop_anchor(anchor)
                registered = dfs_branches.junctions.get(current_junction_id)
                if registered is not None:
                    confirmed_branches, branch_states = registered
                    setup = dfs_branches.junction_setups[current_junction_id]
                    junction_reference_yaw_deg = setup.reference_yaw_deg
                    if setup.branch_order:
                        initial_shepherds_ready = markers_ready = True
                        branch_order = list(setup.branch_order)
                        junction_broadcast_active = False
                        anchor_motion_mode = "SELECT_NEXT_BRANCH"
                else:
                    confirmed_branches = register_outgoing_branches(
                        anchor_lidar, junction_id=current_junction_id
                        if current_junction_id != dfs_branches.root_junction_id else None,
                        require_parent_opening=current_junction_id != dfs_branches.root_junction_id)
                    if confirmed_branches:
                        confirmed_branches, branch_states = dfs_branches.register_junction(
                            current_junction_id, confirmed_branches,
                            initialize_runtime_branch_states(confirmed_branches),
                            reference_yaw_deg=anchor_yaw_deg)
                        junction_reference_yaw_deg = anchor_yaw_deg
                        setup = dfs_branches.junction_setups[current_junction_id]
                        setup.return_yaw_deg = normalize_angle(anchor_yaw_deg + 180.0)
                        if dfs_branches.descent_stack:
                            setup.parent_edge = dfs_branches.descent_stack[-1].edge
                        initial_shepherds_ready = markers_ready = False
                        branch_order = []
                        if not junction_broadcast_active:
                            junction_broadcast_active = True
                            junction_message_received_ids.clear()
                            simulation_event("[AnchorBroadcast] command=JUNCTION_CONFIRMED active=True")
                        simulation_event("[JunctionReferenceHeading] " f"yaw={junction_reference_yaw_deg:.2f}")
                        simulation_event(
                            "[BranchSectorsRegistered] "
                            + " ".join(
                                f'{branch["id"]}:{branch["start_angle"]:.1f}~{branch["end_angle"]:.1f}'
                                for branch in confirmed_branches
                            )
                        )

            # =================================================
            # 6. Independent Anchor Branch exploration
            # =================================================
            if (use_boundary_motion_start and anchor_motion_mode == "BRANCH_EXPLORE"
                    and origin_marker_cleared and branch_explore_traveled >= KNOWN_JUNCTION_DEPTH
                    and substep_index == 0):
                reached, *_ = update_junction_entrance_detector(anchor_lidar)
                if reached:
                    stop_anchor(anchor)
                    junction_approach = ObservedJunctionApproach.from_entrance(anchor_lidar)
                    anchor_lidar.scan(anchor.position, anchor_yaw_deg)
                    anchor_motion_mode = "JUNCTION_APPROACH"

            # =================================================
            # 6-1. Branch Entry
            # DFS에서 선택된 Branch 방향으로 Anchor가 Junction을 빠져나간다.
            # 좌우 벽이 유효한 직선 통로로 관측되면 횡방향 보정을 함께 적용한다.
            # =================================================
            # [CURRENT] 선택 Branch 방향으로 local 전진하고 실제 odometry가 목표
            # 입구 거리 이상이면 BRANCH_EXPLORE. 벽 검사 이후 이동량을 누적한다.
            if anchor_motion_mode == "BRANCH_ENTRY":

                local_delta = follow_corridor_locally(
                    anchor, observation, anchor_yaw_deg, substep_dt,
                )

                # 실제 전진한 Anchor-local 거리만 odometry에 누적
                anchor_branch_entry_traveled += max(0.0, local_delta.x)

                # Branch 입구 통과 진행 상태 출력
                if ENABLE_SIMULATION_VERBOSE_LOG:
                    role_debug(
                        "anchor-branch-entry",
                        "[AnchorBranchEntry] "
                        f"branch={active_branch_id} "
                        f"travel={anchor_branch_entry_traveled:.2f}/{anchor_branch_entry_target:.2f}",
                    )

                # 목표 진입 거리만큼 이동하면 Branch corridor 진입 완료 → 실제 탐색 시작
                if anchor_branch_entry_traveled >= anchor_branch_entry_target:
                    origin_marker_cleared = False
                    anchor_motion_mode = "BRANCH_EXPLORE"
                    simulation_event(
                        "[AnchorBranchEntryComplete] "
                        f"branch={active_branch_id} "
                        f"travel={anchor_branch_entry_traveled:.2f}"
                    )


            # =================================================
            # 6-2. Branch Exploration
            # Anchor가 LiDAR free gap을 따라 Branch를 탐색한다.
            # Marker 또는 Dead-end 발견 시 탐색을 종료하고 Backtracking 단계로 전환한다.
            # =================================================
            # [CURRENT] 자기 Marker를 일시 무시하고 활성 거리 이후 전방 Marker를
            # 거리·각도·LOS로 검사한다. 다른 등록 Branch Marker면 그 Branch를
            # VISITED로 표시한다. Marker 감지 또는 gap 없음이 연속 확인되면
            # 새 session/sequence의 INITIAL_RECRUITMENT로 전환한다. 새 Junction을
            # Child context로 등록하는 분기는 이 탐색 경로에 없다.
            # 그 외에는 find_branch_free_gap()과 NORMAL 선두 속도 상한을 사용한다.
            elif anchor_motion_mode == "BRANCH_EXPLORE":

                # 6-2-1. 현재 ACTIVE Branch 상태 확인
                if active_branch_id is None:
                    raise RuntimeError("BRANCH_EXPLORE without active branch.")

                active_state = branch_states[active_branch_id]
                origin_marker_id = active_state["marker_id"]

                # 6-2-2. 탐색 시작 시 출발 Branch의 자기 Marker는 일시적으로 무시
                # Anchor가 Marker를 지나 Marker가 뒤쪽으로 넘어가면 ignore를 해제한다.
                if not origin_marker_cleared and origin_marker_id is not None:
                    origin_marker_local = next(
                        (local_position for robot_id, local_position in zip(observation.robot_ids, observation.relative_positions)
                        if robot_id == origin_marker_id), None
                    )

                    if origin_marker_local is not None and origin_marker_local.x < -2.0:
                        origin_marker_cleared = True
                        simulation_event("[OriginMarkerCleared] " f"branch={active_branch_id} " f"marker_id={origin_marker_id}")

                marker_to_ignore = None if origin_marker_cleared else origin_marker_id

                # 6-2-3. Branch를 충분히 전진하기 전에는 Junction 주변 Marker 오검출 방지
                # 절대 map 위치가 아닌 Branch 탐색 이후 누적된 local odometry만 사용한다.
                if branch_explore_traveled < MARKER_ACTIVATION_DISTANCE:
                    visible_marker_id = None
                else:
                    visible_marker_id = detect_visible_marker_ahead(
                        observation, robots_by_id, anchor_lidar, ignore_marker_id=marker_to_ignore
                    )

                terminal_reached = visible_marker_id is not None
                detected_marker_branch = None
                if visible_marker_id is not None:
                    stop_anchor(anchor)
                    detected_marker_branch = find_branch_id_by_marker(visible_marker_id, branch_states)
                    detected_marker_id = visible_marker_id
                    if ENABLE_SIMULATION_VERBOSE_LOG:
                        print('[RecoveryMarkerTriggerDiagnostic] '
                              f'detected_marker={visible_marker_id} '
                              f'detected_branch={detected_marker_branch} '
                              f'origin_marker={origin_marker_id} '
                              f'active_branch={active_branch_id} '
                              f'is_origin={visible_marker_id == origin_marker_id} '
                              f'origin_cleared={origin_marker_cleared} '
                              f'heading={anchor_yaw_deg:.3f} '
                              f'local={next((tuple(local) for rid, local in zip(observation.robot_ids, observation.relative_positions) if rid == visible_marker_id), None)}')

                else:
                    # Keep the existing steering gap separate from the geometric terminal evidence.
                    scan = observation.lidar_scan
                    target_gap_angle = find_branch_free_gap(scan)
                    geometry = detect_lidar_dead_end(scan, robot_radius=anchor.radius)
                    if geometry.classification == 'DEAD_END':
                        stop_anchor(anchor)
                        distance, wall_angle = geometry.wall_signature
                        if (dead_end_wall_reference is None
                                or abs(distance - dead_end_wall_reference[0]) > DEAD_END_LINE_TOLERANCE
                                or abs(normalize_angle(wall_angle - dead_end_wall_reference[1]))
                                > DEAD_END_SAME_WALL_HEADING_TOLERANCE_DEG):
                            dead_end_wall_reference = geometry.wall_signature
                            dead_end_stable_count = 0
                            recovery_initial_anchor_stop_position = anchor.position.copy()
                            recovery_initial_anchor_stop_heading = anchor_yaw_deg
                        if substep_index == 0:
                            dead_end_stable_count += 1
                        terminal_reached = dead_end_stable_count >= DEAD_END_CONFIRM_FRAMES
                    else:
                        dead_end_wall_reference = None
                        dead_end_stable_count = 0
                        recovery_initial_anchor_stop_position = None
                        recovery_initial_anchor_stop_heading = None
                        if target_gap_angle is None:
                            stop_anchor(anchor)

                    if ENABLE_SIMULATION_EVENT_LOG and substep_index == 0:
                        diagnostic_state = (
                            current_junction_id, active_branch_id, geometry.classification,
                            geometry.rejection_reason, geometry.left_corner_connected,
                            geometry.right_corner_connected, dead_end_stable_count, target_gap_angle is None,
                        )
                        if diagnostic_state != dead_end_diagnostic_state:
                            dead_end_diagnostic_state = diagnostic_state
                            simulation_event('[LiDARDeadEndGeometry] '
                                  f'front_range={geometry.front_range} left_range={geometry.left_range} '
                                  f'right_range={geometry.right_range} '
                                  f'estimated_corridor_width={geometry.estimated_corridor_width} '
                                  f'front_wall_valid={geometry.front_wall_valid} '
                                  f'front_wall_coverage={geometry.front_wall_coverage:.3f} '
                                  f'left_corner_connected={geometry.left_corner_connected} '
                                  f'right_corner_connected={geometry.right_corner_connected} '
                                  f'traversable_opening_exists={geometry.traversable_opening_exists} '
                                  f'target_gap_angle={target_gap_angle} classification={geometry.classification} '
                                  f'dead_end_stable_count={dead_end_stable_count}/{DEAD_END_CONFIRM_FRAMES} '
                                  f'rejection_reason={geometry.rejection_reason}')

                    if geometry.classification != 'DEAD_END' and target_gap_angle is not None:
                        # Swarm에서 가장 앞선 NORMAL을 기준으로 Anchor가 너무 멀리 앞서지 않도록 속도 제한
                        anchor_front_speed_cap, front_robot_id, front_gap, front_robot_speed = (
                            compute_branch_explore_anchor_speed_cap(
                                observation, robots_by_id, KNOWN_CORRIDOR_WIDTH,
                                excluded_robot_ids=robot_recovery_owners.keys(),
                            )
                        )

                        if ENABLE_SIMULATION_VERBOSE_LOG:
                            if front_robot_id is None:
                                role_debug(
                                    "branch-anchor-front-follow",
                                    "[BranchAnchorFrontFollow] "
                                    f"branch={active_branch_id} front_robot=None "
                                    "anchor_speed_cap=0.000 action=WAIT_FOR_SWARM",
                                )
                            else:
                                target_gap = max(
                                    3.0 * environment.ROBOT_RADIUS,
                                    ANCHOR_FRONT_TARGET_GAP_ROWS * environment.GRID_SPACING,
                                )
                                role_debug(
                                    "branch-anchor-front-follow",
                                    "[BranchAnchorFrontFollow] "
                                    f"branch={active_branch_id} front_robot={front_robot_id} "
                                    f"front_gap={front_gap:.3f} target_gap={target_gap:.3f} "
                                    f"front_speed={front_robot_speed:.3f} anchor_speed_cap={anchor_front_speed_cap:.3f}",
                                )

                        # 6-2-8. LiDAR free-gap 방향으로 이동하되 swarm front 상태에 따라 전진 속도를 제한
                        anchor_yaw_deg, explore_delta = move_anchor_through_free_gap(
                            anchor, observation.lidar_scan, anchor_yaw_deg,
                            target_gap_angle, substep_dt,
                            max_forward_speed=anchor_front_speed_cap,
                        )

                        # 절대 위치 대신 실제 Anchor-local 이동량을 Branch exploration odometry에 누적
                        branch_explore_traveled += explore_delta.length()

                if terminal_reached:
                    reason = "MARKER" if visible_marker_id is not None else "DEAD_END"
                    if ENABLE_CENTRALIZED_BFS_RECOVERY:
                        dfs_branches.record_branch_terminal(
                            recovery.junction_id, active_branch_id, branch_states,
                            reason=f'EXPLORATION_COMPLETE_{reason}')
                    if (use_boundary_motion_start and visible_marker_id is not None
                            and _marker_sensor_line_of_sight(anchor, robots_by_id[visible_marker_id])):
                        record_observed_opposite_mouth(
                            dfs_branches, recovery, robots_by_id[visible_marker_id], anchor_yaw_deg)
                    elif (detected_marker_branch is not None and detected_marker_branch != active_branch_id
                          and (not ENABLE_CENTRALIZED_BFS_RECOVERY or not ENABLE_DYNAMIC_SPANNING_TREE_RECOVERY
                               or (branch_states[detected_marker_branch]['initial_sealed']
                                   and not branch_states[detected_marker_branch]['opened']))):
                        mark_branch_visited(
                            detected_marker_branch, branch_states,
                            reason="MARKER_REACHED_FROM_OPPOSITE_SIDE", from_opposite_side=True,
                            opposite_entry_of=(recovery.junction_id, active_branch_id),
                        )
                    begin_branch_backtracking(reason)

                    simulation_event(f'[BacktrackTrigger] reason={backtrack_trigger_reason} '
                          f'active_branch={active_branch_id} marker_id={visible_marker_id} '
                          f'junction={recovery.junction_id} session={recovery.session_id} '
                          f't={environment.simulation_time:.6f} corridor_width={backtrack_required_width:.2f}')

            elif anchor_motion_mode == "JUNCTION_APPROACH":
                status = junction_approach.advance(
                    anchor, anchor_lidar, anchor_yaw_deg, substep_dt, sample=substep_index == 0)
                if status == 'REJECTED':
                    junction_approach = None
                    reset_junction_entrance_detector(anchor_lidar)
                    anchor_lidar.threshold_locked = False
                    anchor_motion_mode = "BRANCH_EXPLORE"
                elif status == 'UNSUPPORTED':
                    anchor_motion_mode = "JUNCTION_DISCOVERY_FAILED"
                    print('[JunctionDiscoveryFailed] reason=INSUFFICIENT_CENTER_GEOMETRY')
                elif status == 'CENTERED':
                    matches = observed_junction_marker_matches(
                        dfs_branches, anchor, robots_by_id, anchor_yaw_deg,
                        departure_marker_id=recovery.branch_state['marker_id'])
                    if multi_junction and not matches:
                        # A retired Marker ID may now belong to a mobile robot.
                        # Match only at a LiDAR-confirmed center, by accumulated
                        # Anchor displacement and the recorded incoming bearing.
                        for jid, known in dfs_branches.junction_setups.items():
                            if (known.departure_offset is None or not known.locally_explored
                                    or (known.departure_offset + anchor.position
                                        - anchor_substep_start_position).length() > KNOWN_JUNCTION_DEPTH / 2):
                                continue
                            matches[jid] = {
                                desc['id'] for desc in dfs_branches.junctions[jid][0]
                                if abs(normalize_angle(known.reference_yaw_deg + desc['center_angle']
                                                       - anchor_yaw_deg - 180)) <= 45}
                    if len(matches) > 1 or (matches and not any(matches.values())):
                        anchor_motion_mode = "JUNCTION_DISCOVERY_FAILED"
                        print(f'[JunctionDiscoveryFailed] reason=AMBIGUOUS_MARKERS junctions={sorted(matches)}')
                    elif matches:
                        matched_id, observed_branches = next(iter(matches.items()))
                        recovery.branch_geometry['connected_junction_id'] = matched_id
                        target_branches, target_states = dfs_branches.junctions[matched_id]
                        target_setup = dfs_branches.junction_setups[matched_id]
                        for descriptor in target_branches:
                            opposite_id = descriptor['id']
                            opposite = target_states[opposite_id]
                            incoming_angle = normalize_angle(
                                target_setup.reference_yaw_deg + descriptor['center_angle'] - anchor_yaw_deg - 180)
                            if (opposite_id in observed_branches and abs(incoming_angle) <= 45.0
                                    and opposite['visit_state'] == 'UNVISITED' and not opposite['opened']):
                                mark_branch_visited(
                                    opposite_id, target_states, reason='OBSERVED_OPPOSITE_MOUTH',
                                    from_opposite_side=True, opposite_entry_of=(current_junction_id, active_branch_id))
                                break
                        dfs_branches.record_branch_terminal(
                            current_junction_id, active_branch_id, branch_states, reason='KNOWN_JUNCTION_REACHED')
                        junction_approach = None
                        begin_branch_backtracking('MARKER')
                    else:
                        current_junction_id = dfs_branches.descend(
                            recovery, dmlst_exploration_session_id, anchor_yaw_deg,
                            anchor_branch_entry_traveled + branch_explore_traveled + junction_approach.traveled.length())
                        environment.CURRENT_JUNCTION_ID = current_junction_id
                        recovery = BranchRecoverySession(current_junction_id)
                        active_branch_id = None
                        confirmed_branches, branch_states, branch_order = [], {}, []
                        initial_shepherds_ready = markers_ready = junction_broadcast_active = False
                        junction_message_received_ids.clear()
                        junction_approach = None
                        anchor_motion_mode = "JUNCTION_SETUP"
                        simulation_event(f'[ChildJunctionDiscovered] junction={current_junction_id} '
                              f'parent={dfs_branches.descent_stack[-1].edge.source_junction_id}')

            elif anchor_motion_mode == "JUNCTION_DISCOVERY_FAILED":
                stop_anchor(anchor)

            # =================================================
            # Recovery Initial Backtracking Shepherd Recruitment
            # =================================================
            elif anchor_motion_mode == 'RECOVERY_INITIAL_RECRUITMENT':
                # Reuse the legacy distributed hop/relative-pose calculation,
                # but do not enter repositioning, pressure-push, or parent
                # following.  The Anchor keeps its exploration heading until
                # this cohort has been selected and physically latched.
                stop_anchor(anchor)
                anchor.heading_deg = anchor_yaw_deg
                backtrack_broadcast_sequence += 1
                (_anchor_observation, communication_round_completed) = (
                    update_distributed_backtracking_states(
                        anchor=anchor,
                        swarm_robots=exploration_swarm,
                        phase=BacktrackingPhase.INITIAL_RECRUITMENT,
                        session_id=backtrack_session_id,
                        sequence=backtrack_broadcast_sequence,
                        max_hop=distributed_max_hop,
                        current_time=environment.simulation_time,
                        timeout=distributed_message_timeout,
                    )
                )
                new_diagnostic_round = (
                    recovery.recovery_initial_recruitment_last_diagnostic_sequence
                    != backtrack_broadcast_sequence
                )
                if new_diagnostic_round:
                    recovery.recovery_initial_recruitment_last_diagnostic_sequence = backtrack_broadcast_sequence
                recovery.initial_backtracking_shepherd_ids = {
                    robot.robot_id for robot in exploration_swarm
                    if (robot.role == 'SHEPHERD'
                        and not getattr(robot, 'role_frozen', False)
                        and robot.mode == RobotMode.BACKTRACKING
                        and robot.phase == BacktrackingPhase.INITIAL_RECRUITMENT
                        and is_message_valid(
                            robot.latest_anchor_message, environment.simulation_time,
                            distributed_message_timeout, session_id=backtrack_session_id))
                }
                candidate_ids = frozenset(recovery.initial_backtracking_shepherd_ids)
                # ``distributed_calculation_complete`` means only that this
                # simulation communication round returned.  It does not prove
                # that selection has converged, so compare the actual cohort
                # across several completed rounds.
                if communication_round_completed and candidate_ids:
                    if recovery.recovery_marking_context is None:
                        raise RuntimeError('RECOVERY_INITIAL_RECRUITMENT requires a Recovery context')
                    for robot_id in candidate_ids:
                        robot = robots_by_id[robot_id]
                        robot.recovery_initial_shepherd_hold = True
                        robot.recovery_initial_shepherd_session_id = (
                            recovery.recovery_marking_context.session_id
                        )
                        robot.recovery_initial_shepherd_hold_position = robot.position.copy()
                        robot.velocity.update(0.0, 0.0)
                        robot.acceleration.update(0.0, 0.0)
                        robot.filtered_acceleration.update(0.0, 0.0)
                        robot.commanded_velocity.update(0.0, 0.0)
                        robot.observed_velocity.update(0.0, 0.0)
                        if not designate_initial_recovery_shepherd_seed(
                                robot, recovery.recovery_marking_context):
                            raise RuntimeError('RECOVERY_INITIAL_SHEPHERD_SEED_DESIGNATION_FAILED')
                    if candidate_ids == recovery.recovery_initial_recruitment_last_ids:
                        recovery.recovery_initial_recruitment_stable_rounds += 1
                    else:
                        recovery.recovery_initial_recruitment_last_ids = candidate_ids
                        recovery.recovery_initial_recruitment_stable_rounds = 1
                        log_branch_recovery_event(
                            recovery, environment.simulation_time, 'RecoveryRecruitmentRound',
                            state='COHORT_CHANGED', details=f'round={backtrack_broadcast_sequence} '
                              f'count={len(candidate_ids)} ids={sorted(candidate_ids)}')
                    if (recovery.recovery_initial_recruitment_stable_rounds
                            >= recovery.recovery_initial_recruitment_required_rounds):
                        recovery.recovery_initial_hold_positions = {
                            robot_id: robots_by_id[robot_id].position.copy()
                            for robot_id in candidate_ids
                        }
                        recovery.recovery_initial_hold_started_at = None
                        recovery.recovery_initial_hold_physics_observed = False
                        recovery.recovery_initial_hold_deadline = (
                            environment.simulation_time + recovery.dmlst_initial_hold_timeout
                        )
                        anchor_motion_mode = 'RECOVERY_INITIAL_HOLD'
                        log_branch_recovery_event(
                            recovery, environment.simulation_time, 'RecoveryInitialHoldStart',
                            state=anchor_motion_mode,
                            details=f'ids={sorted(candidate_ids)} duration={recovery.dmlst_initial_hold_duration:.3f}')
                verbose_recruitment = ENABLE_SIMULATION_VERBOSE_LOG and new_diagnostic_round
                summary_recruitment = ENABLE_SIMULATION_SUMMARY_LOG and (
                    last_recruitment_summary != (backtrack_session_id, candidate_ids)
                    or environment.simulation_time >= next_recruitment_summary_at
                )
                if verbose_recruitment or summary_recruitment:
                    log_initial_recruitment_observations(
                        exploration_swarm, recovery, candidate_ids,
                        current_time=environment.simulation_time,
                        message_timeout=distributed_message_timeout,
                        backtrack_session_id=backtrack_session_id,
                        backtrack_broadcast_sequence=backtrack_broadcast_sequence,
                        verbose=verbose_recruitment, summary=summary_recruitment,
                    )
                    if summary_recruitment:
                        last_recruitment_summary = (backtrack_session_id, candidate_ids)
                        next_recruitment_summary_at = environment.simulation_time + SIMULATION_SUMMARY_INTERVAL
                if (anchor_motion_mode == 'RECOVERY_INITIAL_RECRUITMENT'
                      and recovery.recovery_initial_recruitment_deadline is not None
                      and environment.simulation_time >= recovery.recovery_initial_recruitment_deadline):
                    anchor_motion_mode = 'RECOVERY_INITIAL_RECRUITMENT_FAILED'
                    print('[RecoveryInitialRecruitmentFailed] reason=NO_STABLE_SHEPHERD_COHORT')

            elif anchor_motion_mode == 'RECOVERY_INITIAL_HOLD':
                stop_anchor(anchor)
                # At least one physics substep after the latch is required;
                # this prevents a pre-integration zero vector from counting
                # as a verified physical stop.
                if substep_index == 0 and recovery.initial_backtracking_shepherd_ids:
                    stationary = all(
                        robot_id in recovery.recovery_initial_hold_positions
                        and robots_by_id[robot_id].recovery_initial_shepherd_hold
                        and robots_by_id[robot_id].recovery_initial_shepherd_session_id == recovery.session_id
                        and robots_by_id[robot_id].position.distance_to(
                            recovery.recovery_initial_hold_positions[robot_id]) <= 1.0e-6
                        and robots_by_id[robot_id].velocity.length_squared() <= 1.0e-12
                        and robots_by_id[robot_id].acceleration.length_squared() <= 1.0e-12
                        for robot_id in recovery.initial_backtracking_shepherd_ids
                    )
                    if not recovery.recovery_initial_hold_physics_observed:
                        recovery.recovery_initial_hold_physics_observed = True
                        recovery.recovery_initial_hold_started_at = environment.simulation_time
                    elif not stationary:
                        recovery.recovery_initial_hold_started_at = environment.simulation_time
                        recovery.recovery_initial_hold_positions = {
                            robot_id: robots_by_id[robot_id].position.copy()
                            for robot_id in recovery.initial_backtracking_shepherd_ids
                        }
                    elif (recovery.recovery_initial_hold_started_at is not None
                          and environment.simulation_time - recovery.recovery_initial_hold_started_at
                          >= recovery.dmlst_initial_hold_duration):
                        recovery.recovery_initial_hold_ready_session_id = recovery.recovery_marking_context.session_id
                        anchor_motion_mode = ('PARENT_LINK_CONFIRM_PATHS' if recovery.parent_link_child is not None
                                              else 'RECOVERY_MARKING_START')
                        log_branch_recovery_event(
                            recovery, environment.simulation_time, 'RecoveryInitialHoldReady',
                            state='FORMATION_COMPLETE',
                            details=f'elapsed={environment.simulation_time - recovery.recovery_initial_hold_started_at:.3f}')
                if (recovery.recovery_initial_hold_deadline is not None
                        and environment.simulation_time >= recovery.recovery_initial_hold_deadline
                        and anchor_motion_mode == 'RECOVERY_INITIAL_HOLD'):
                    anchor_motion_mode = 'RECOVERY_INITIAL_HOLD_FAILED'
                    print('[RecoveryInitialHoldFailed] reason=PHYSICAL_STOP_TIMEOUT')

            elif anchor_motion_mode == 'PARENT_LINK_CONFIRM_PATHS':
                stop_anchor(anchor)
                if substep_index == 0:
                    try:
                        confirm_parent_paths(
                            recovery, robots_by_id, now=environment.simulation_time,
                            comm_range=environment.COMM_RANGE, timeout=DMLST_MESSAGE_TIMEOUT,
                            line_of_sight=_marker_sensor_line_of_sight)
                    except ValueError as exc:
                        parent_blocked(recovery, str(exc))
                    else:
                        for rid in recovery.parent_link_relay_ids:
                            relay = robots_by_id[rid]
                            relay.mode = RobotMode.EXPLORATION
                            relay.phase = None
                            relay.latest_anchor_message = None
                            relay.neighbor_messages.clear()
                        recovery.parent_link_blocked = None
                        anchor_motion_mode = 'RECOVERY_MARKING_START'

            elif anchor_motion_mode == 'RECOVERY_MARKING_START':
                # The first direct RMM is emitted while the Anchor remains at
                # the exploration stop. Only a real delivery updates local
                # RMM receipt; Initial Shepherd designation never does.
                stop_anchor(anchor)
                if (recovery.recovery_marking_context is None
                        or recovery.recovery_initial_hold_ready_session_id
                        != recovery.recovery_marking_context.session_id):
                    anchor_motion_mode = 'RECOVERY_INITIAL_HOLD_FAILED'
                    print('[RecoveryMarkingBlocked] reason=INITIAL_HOLD_NOT_READY '
                          f'expected_session={getattr(recovery.recovery_marking_context, "session_id", None)} '
                          f'actual_session={recovery.recovery_initial_hold_ready_session_id}')
                else:
                    if recovery.parent_link_child is not None:
                        parent_event(recovery, 'ParentRecoveryReady', count=len(recovery.parent_link_ids),
                                     state='HANDOFF_HELD')
                    dfs_branches.record_backtracking_start(
                        recovery.junction_id, recovery.recovery_marking_context,
                        recovery.recovery_filter_context.filter_epoch, environment.simulation_time)
                    recovery.recovery_marking_return_yaw_deg = normalize_angle(anchor_yaw_deg + 180.0)
                    recovery.recovery_anchor_motion = RecoveryAnchorMotion()
                    anchor_yaw_deg = recovery.recovery_marking_return_yaw_deg
                    anchor.heading_deg = anchor_yaw_deg
                    _rmm, deliveries = broadcast_direct_recovery_marking(
                        anchor, exploration_swarm, recovery.recovery_marking_context,
                        recovery.recovery_filter_context, recovery.recovery_marking_received,
                        sequence=recovery.recovery_marking_sequence,
                        current_time=environment.simulation_time,
                        seed_direct_receivers=True,
                    )
                    recovery.recovery_marking_sequence += 1
                    recovery.recovery_marking_next_broadcast_at = (
                        environment.simulation_time + RECOVERY_MARKING_BROADCAST_INTERVAL
                    )
                    rmm_receivers = sum(bool(messages) for messages in deliveries.values())
                    anchor_motion_mode = 'RECOVERY_MARKING'
                    simulation_event('[RecoveryMarkingStart] '
                          f'rmm_receivers={rmm_receivers} sequence={recovery.recovery_marking_sequence - 1} '
                          'anchor_return=AUTHORIZED')

            elif anchor_motion_mode in ('RECOVERY_INITIAL_RECRUITMENT_FAILED',
                                        'RECOVERY_INITIAL_HOLD_FAILED',
                                        'RECOVERY_FILTER_FORMATION_FAILED'):
                stop_anchor(anchor)

            elif anchor_motion_mode == 'RECOVERY_FILTER_FORMATION' and RECOVERY_FILTER_MAX_HOPS == 2:
                stop_anchor(anchor)
                if recovery.recovery_filter_context is None or recovery.recovery_marking_context is None:
                    raise RuntimeError('FILTER_FORMATION requires Recovery contexts')
                if recovery.two_hop_formation is None or recovery.two_hop_formation.context != recovery.recovery_filter_context:
                    recovery.two_hop_formation = TwoHopFormationScheduler(
                        recovery.recovery_filter_context, started_at=environment.simulation_time,
                        timeout=RECOVERY_FILTER_FORMATION_TIMEOUT, message_timeout=DMLST_MESSAGE_TIMEOUT,
                        stable_rounds=RECOVERY_FILTER_STABLE_ROUNDS,
                        max_retries=RECOVERY_FILTER_FORMATION_MAX_RETRIES)
                formation_state = recovery.two_hop_formation.step(
                    anchor, exploration_swarm, now=environment.simulation_time,
                    comm_range=environment.COMM_RANGE, line_of_sight=_marker_sensor_line_of_sight,
                    positions_stable=True)
                if formation_state == 'COMPLETE':
                    recovery.recovery_filter_formation_complete = True
                    recovery.recovery_start_sequence = 0
                    recovery.recovery_start_sent_count = 0
                    recovery.recovery_start_next_broadcast_at = environment.simulation_time
                    recovery.recovery_start_received.clear()
                    recovery.recovery_start_ack_received.clear()
                    recovery.recovery_start_acknowledged = False
                    recovery.recovery_anchor_return_phase = 'WAIT_RSM_ACK'
                    anchor_motion_mode = 'RECOVERY_START'
                    simulation_event(f'[TwoHopFilterComplete] observed={sorted(recovery.two_hop_formation.tracker.expected)} '
                          'coverage=UNVERIFIED anchor_received=True')
                elif formation_state == 'FAILED':
                    anchor_motion_mode = 'RECOVERY_FILTER_FORMATION_FAILED'
                    print('[TwoHopFilterFailed] reason=TIMEOUT_OR_RELEASE_ACK_MISSING')

            elif anchor_motion_mode == 'RECOVERY_FILTER_FORMATION':
                # Formation control is a Marker-local protocol.  The loop
                # below only simulates one-hop packet delivery; membership,
                # completion and ACK decisions use the Marker inbox, never a
                # swarm-wide Robot scan.
                stop_anchor(anchor)
                if recovery.recovery_filter_context is None or recovery.recovery_marking_context is None:
                    raise RuntimeError('FILTER_FORMATION requires Recovery contexts')
                root_marker = robots_by_id.get(recovery.recovery_filter_context.root_marker_id)
                if root_marker is None:
                    anchor_motion_mode = 'RECOVERY_FILTER_FORMATION_FAILED'
                    print('[RecoveryFilterFormationFailed] reason=MISSING_MARKER')
                else:
                    # A transmitter may send a control and its formation
                    # advertisement in the same round.  Always use lists;
                    # relay_recovery_broadcast_round accepts this fixed-size
                    # packet sequence without overwriting either message.
                    outgoing = defaultdict(list)
                    # Anchor repeats START until the root has accepted it;
                    # packet de-duplication is scoped to attempt/sequence.
                    if getattr(root_marker, 'recovery_filter_formation_attempt_id', 0) != recovery.recovery_filter_formation_attempt_id:
                        outgoing[anchor.robot_id].append(build_filter_formation_control(
                            anchor, recovery.recovery_filter_context,
                            attempt_id=recovery.recovery_filter_formation_attempt_id,
                            phase=RecoveryFormationPhase.FORMATION_START,
                            sequence=recovery.recovery_filter_formation_control_sequence,
                            timestamp=environment.simulation_time))
                    elif recovery.recovery_filter_formation_hold_sent:
                        outgoing[root_marker.robot_id].append(build_filter_formation_control(
                            root_marker, recovery.recovery_filter_context,
                            attempt_id=recovery.recovery_filter_formation_attempt_id,
                            phase=RecoveryFormationPhase.HOLD_COMMAND,
                            sequence=recovery.recovery_filter_formation_control_sequence,
                            timestamp=environment.simulation_time))
                    for robot in exploration_swarm:
                        advertisement = build_recovery_filter_broadcast(
                            robot, recovery.recovery_filter_context,
                            sequence=recovery.recovery_filter_sequence,
                            timestamp=environment.simulation_time,
                            attempt_id=recovery.recovery_filter_formation_attempt_id)
                        if advertisement is not None:
                            outgoing[robot.robot_id].append(advertisement)
                    deliveries = relay_recovery_broadcast_round(
                        (anchor, *exploration_swarm), outgoing, environment.COMM_RANGE,
                        environment.simulation_time, DMLST_MESSAGE_TIMEOUT,
                        line_of_sight=_marker_sensor_line_of_sight,
                        anchor_id=recovery.recovery_filter_context.anchor_id,
                        marker_id=recovery.recovery_filter_context.root_marker_id,
                        branch_id=recovery.recovery_filter_context.branch_id,
                        filter_epoch=recovery.recovery_filter_context.filter_epoch,
                        exploration_session_id=recovery.recovery_filter_context.exploration_session_id,
                        recovery_session_id=recovery.recovery_filter_context.recovery_session_id,
                        received_messages_by_robot=recovery.recovery_filter_received, positions_stable=True)
                    for robot in (anchor, *exploration_swarm):
                        apply_filter_formation_control(
                            robot, deliveries.get(robot.robot_id, ()), recovery.recovery_filter_context,
                            attempt_id=recovery.recovery_filter_formation_attempt_id,
                            current_time=environment.simulation_time,
                            timeout=DMLST_MESSAGE_TIMEOUT)
                    # Each robot derives its own hop from received one-hop
                    # advertisements.  This iteration is simulation delivery,
                    # not a central membership/completion decision.
                    update_recovery_filter_round(
                        exploration_swarm, deliveries, recovery.recovery_filter_context,
                        current_time=environment.simulation_time,
                        timeout=DMLST_MESSAGE_TIMEOUT,
                        max_hops=RECOVERY_FILTER_MAX_HOPS,
                        attempt_id=recovery.recovery_filter_formation_attempt_id)
                    marker_inbox = deliveries.get(root_marker.robot_id, ())
                    ready = {(message.sender_id, message.filter_hop)
                             for message in marker_inbox
                             if (message.message_type is RecoveryMessageType.FILTER_FORMATION
                                 and message.formation_attempt_id == recovery.recovery_filter_formation_attempt_id
                                 and message.filter_hop == 1
                                 and message.formation_phase in (
                                     RecoveryFormationPhase.FORMATION_READY,
                                     RecoveryFormationPhase.HOLD_READY))}
                    if ready and not recovery.recovery_filter_formation_hold_sent:
                        snapshot = frozenset(ready)
                        if snapshot == recovery.recovery_filter_formation_last_membership:
                            recovery.recovery_filter_formation_stable_rounds += 1
                        else:
                            recovery.recovery_filter_formation_last_membership = snapshot
                            recovery.recovery_filter_formation_stable_rounds = 1
                        if ENABLE_SIMULATION_VERBOSE_LOG:
                            print('[RecoveryFilterFormationRound] '
                                  f'attempt={recovery.recovery_filter_formation_attempt_id} '
                                  f'stable_rounds={recovery.recovery_filter_formation_stable_rounds} '
                                  f'neighbors={len(snapshot)}')
                        if recovery.recovery_filter_formation_stable_rounds >= RECOVERY_FILTER_STABLE_ROUNDS:
                            recovery.recovery_filter_formation_expected_ids = frozenset(sender for sender, _ in snapshot)
                            recovery.recovery_filter_formation_hold_sent = True
                            if ENABLE_SIMULATION_VERBOSE_LOG:
                                print('[RecoveryFilterHoldCommand] '
                                      f'attempt={recovery.recovery_filter_formation_attempt_id} '
                                      f'neighbors={len(recovery.recovery_filter_formation_expected_ids)}')
                    if recovery.recovery_filter_formation_hold_sent:
                        held = {message.sender_id for message in marker_inbox
                                if (message.message_type is RecoveryMessageType.FILTER_FORMATION
                                    and message.formation_attempt_id == recovery.recovery_filter_formation_attempt_id
                                    and message.formation_phase is RecoveryFormationPhase.HOLD_READY)}
                        hold_command_received = {
                            robot.robot_id for robot in exploration_swarm
                            if any(message.message_type is RecoveryMessageType.FILTER_FORMATION_CONTROL
                                   and message.formation_attempt_id
                                   == recovery.recovery_filter_formation_attempt_id
                                   and message.formation_phase is RecoveryFormationPhase.HOLD_COMMAND
                                   for message in deliveries.get(robot.robot_id, ()))
                        }
                        hold_applied = {
                            robot.robot_id for robot in exploration_swarm
                            if (getattr(robot, 'recovery_filter_formation_hold', False)
                                and getattr(robot, 'recovery_filter_formation_attempt_id', 0)
                                == recovery.recovery_filter_formation_attempt_id)
                        }
                        missing = recovery.recovery_filter_formation_expected_ids - held
                        hold_diagnostic = (recovery.recovery_filter_formation_attempt_id,
                                           tuple(sorted(held)), tuple(sorted(missing)),
                                           tuple(sorted(hold_command_received)),
                                           tuple(sorted(hold_applied)))
                        if hold_diagnostic != recovery.recovery_filter_formation_last_hold_diagnostic:
                            recovery.recovery_filter_formation_last_hold_diagnostic = hold_diagnostic
                            if ENABLE_SIMULATION_VERBOSE_LOG:
                                print('[RecoveryFilterHoldStatus] '
                                      f'attempt={recovery.recovery_filter_formation_attempt_id} '
                                      f'expected={sorted(recovery.recovery_filter_formation_expected_ids)} '
                                      f'ready={sorted(held)} missing={sorted(missing)} '
                                      f'hold_command_received={sorted(hold_command_received)} '
                                      f'hold_applied={sorted(hold_applied)}')
                            # This is diagnostic-only.  Marker completion
                            # remains solely the packet-derived ``held`` set.
                            if ENABLE_SIMULATION_VERBOSE_LOG:
                                for robot_id in sorted(missing):
                                    robot = robots_by_id.get(robot_id)
                                    if robot is None:
                                        continue
                                    hold_position = getattr(robot, 'recovery_filter_hold_position', None)
                                    displacement = (None if hold_position is None else
                                                    robot.position.distance_to(hold_position))
                                    print('[RecoveryFilterHoldMissing] '
                                          f'id={robot_id} role={robot.role} '
                                          f'role_frozen={getattr(robot, "role_frozen", False)} '
                                          f'initial_hold={getattr(robot, "recovery_initial_shepherd_hold", False)} '
                                          f'filter_hold={getattr(robot, "recovery_filter_formation_hold", False)} '
                                          f'physics_observed={getattr(robot, "recovery_filter_hold_physics_observed", False)} '
                                          f'hold_ready={getattr(robot, "recovery_filter_hold_ready", False)} '
                                          f'phase={getattr(robot, "recovery_filter_formation_phase", None)} '
                                          f'session={getattr(robot, "recovery_filter_formation_session_id", None)} '
                                          f'attempt={getattr(robot, "recovery_filter_formation_attempt_id", None)} '
                                          f'displacement={displacement} '
                                          f'velocity={robot.velocity.length():.6f} '
                                          f'acceleration={robot.acceleration.length():.6f}')
                        if (recovery.recovery_filter_formation_expected_ids
                                and recovery.recovery_filter_formation_expected_ids.issubset(held)):
                            outgoing_complete = build_filter_formation_control(
                                root_marker, recovery.recovery_filter_context,
                                attempt_id=recovery.recovery_filter_formation_attempt_id,
                                phase=RecoveryFormationPhase.FORMATION_COMPLETE,
                                sequence=recovery.recovery_filter_formation_control_sequence + 1,
                                timestamp=environment.simulation_time)
                            complete_deliveries = relay_recovery_broadcast_round(
                                (anchor, *exploration_swarm), {root_marker.robot_id: outgoing_complete},
                                environment.COMM_RANGE, environment.simulation_time,
                                DMLST_MESSAGE_TIMEOUT, line_of_sight=_marker_sensor_line_of_sight,
                                anchor_id=recovery.recovery_filter_context.anchor_id,
                                marker_id=recovery.recovery_filter_context.root_marker_id,
                                branch_id=recovery.recovery_filter_context.branch_id,
                                filter_epoch=recovery.recovery_filter_context.filter_epoch,
                                exploration_session_id=recovery.recovery_filter_context.exploration_session_id,
                                recovery_session_id=recovery.recovery_filter_context.recovery_session_id,
                                received_messages_by_robot=recovery.recovery_filter_received, positions_stable=True)
                            for robot in (anchor, *exploration_swarm):
                                apply_filter_formation_control(
                                    robot, complete_deliveries.get(robot.robot_id, ()),
                                    recovery.recovery_filter_context,
                                    attempt_id=recovery.recovery_filter_formation_attempt_id,
                                    current_time=environment.simulation_time,
                                    timeout=DMLST_MESSAGE_TIMEOUT)
                            # Do not authorize RSM from the Marker-local
                            # decision alone.  The Anchor must receive this
                            # same fixed-size COMPLETE packet directly.
                            recovery.recovery_filter_formation_complete = True
                            anchor_motion_mode = 'RECOVERY_FILTER_COMPLETE_WAIT'
                            simulation_event('[RecoveryFilterFormationComplete] '
                                  f'attempt={recovery.recovery_filter_formation_attempt_id} '
                                  'marker_local=TRUE awaiting_anchor_delivery=TRUE')
                    if (anchor_motion_mode == 'RECOVERY_FILTER_FORMATION'
                            and recovery.recovery_filter_formation_started_at is not None
                            and environment.simulation_time - recovery.recovery_filter_formation_started_at
                            >= RECOVERY_FILTER_FORMATION_TIMEOUT):
                        abort = build_filter_formation_control(
                            root_marker, recovery.recovery_filter_context,
                            attempt_id=recovery.recovery_filter_formation_attempt_id,
                            phase=RecoveryFormationPhase.FORMATION_ABORT,
                            sequence=recovery.recovery_filter_formation_control_sequence + 1,
                            timestamp=environment.simulation_time)
                        # The Marker is also a local protocol participant and
                        # applies its own abort without waiting for a loopback
                        # radio delivery.
                        apply_filter_formation_control(
                            root_marker, (abort,), recovery.recovery_filter_context,
                            attempt_id=recovery.recovery_filter_formation_attempt_id,
                            current_time=environment.simulation_time,
                            timeout=DMLST_MESSAGE_TIMEOUT)
                        abort_deliveries = relay_recovery_broadcast_round(
                            exploration_swarm, {root_marker.robot_id: abort}, environment.COMM_RANGE,
                            environment.simulation_time, DMLST_MESSAGE_TIMEOUT,
                            line_of_sight=_marker_sensor_line_of_sight,
                            anchor_id=recovery.recovery_filter_context.anchor_id,
                            marker_id=recovery.recovery_filter_context.root_marker_id,
                            branch_id=recovery.recovery_filter_context.branch_id,
                            filter_epoch=recovery.recovery_filter_context.filter_epoch,
                            exploration_session_id=recovery.recovery_filter_context.exploration_session_id,
                            recovery_session_id=recovery.recovery_filter_context.recovery_session_id,
                            received_messages_by_robot=recovery.recovery_filter_received, positions_stable=True)
                        for robot in exploration_swarm:
                            apply_filter_formation_control(
                                robot, abort_deliveries.get(robot.robot_id, ()),
                                recovery.recovery_filter_context,
                                attempt_id=recovery.recovery_filter_formation_attempt_id,
                                current_time=environment.simulation_time,
                                timeout=DMLST_MESSAGE_TIMEOUT)
                        recovery.recovery_filter_formation_release_expected_ids = recovery.recovery_filter_formation_expected_ids
                        recovery.recovery_filter_formation_release_started_at = environment.simulation_time
                        anchor_motion_mode = 'RECOVERY_FILTER_RELEASE_WAIT'
                        simulation_event('[RecoveryFilterFormationTimeout] '
                              f'attempt={recovery.recovery_filter_formation_attempt_id} reason=LOCAL_READY_OR_HOLD_MISSING')
                    recovery.recovery_filter_sequence += 1
                    recovery.recovery_filter_formation_control_sequence += 1

            elif anchor_motion_mode == 'RECOVERY_FILTER_COMPLETE_WAIT':
                stop_anchor(anchor)
                root_marker = robots_by_id.get(recovery.recovery_filter_context.root_marker_id)
                complete = build_filter_formation_control(
                    root_marker, recovery.recovery_filter_context,
                    attempt_id=recovery.recovery_filter_formation_attempt_id,
                    phase=RecoveryFormationPhase.FORMATION_COMPLETE,
                    sequence=recovery.recovery_filter_formation_control_sequence,
                    timestamp=environment.simulation_time)
                complete_deliveries = relay_recovery_broadcast_round(
                    (anchor, *exploration_swarm), {root_marker.robot_id: complete}, environment.COMM_RANGE,
                    environment.simulation_time, DMLST_MESSAGE_TIMEOUT,
                    line_of_sight=_marker_sensor_line_of_sight,
                    anchor_id=recovery.recovery_filter_context.anchor_id,
                    marker_id=recovery.recovery_filter_context.root_marker_id,
                    branch_id=recovery.recovery_filter_context.branch_id,
                    filter_epoch=recovery.recovery_filter_context.filter_epoch,
                    exploration_session_id=recovery.recovery_filter_context.exploration_session_id,
                    recovery_session_id=recovery.recovery_filter_context.recovery_session_id,
                    received_messages_by_robot=recovery.recovery_filter_received, positions_stable=True)
                for robot in (anchor, *exploration_swarm):
                    apply_filter_formation_control(
                        robot, complete_deliveries.get(robot.robot_id, ()), recovery.recovery_filter_context,
                        attempt_id=recovery.recovery_filter_formation_attempt_id,
                        current_time=environment.simulation_time, timeout=DMLST_MESSAGE_TIMEOUT)
                if (getattr(anchor, 'recovery_filter_formation_complete', False)
                        and getattr(anchor, 'recovery_filter_formation_attempt_id', 0)
                        == recovery.recovery_filter_formation_attempt_id):
                    recovery.recovery_start_sequence = 0
                    recovery.recovery_start_sent_count = 0
                    recovery.recovery_start_next_broadcast_at = environment.simulation_time
                    recovery.recovery_start_received.clear()
                    recovery.recovery_start_ack_received.clear()
                    recovery.recovery_start_acknowledged = False
                    recovery.recovery_anchor_return_phase = 'WAIT_RSM_ACK'
                    anchor_motion_mode = 'RECOVERY_START'
                    simulation_event('[RecoveryStart] formation_complete_directly_received=TRUE '
                          f'attempt={recovery.recovery_filter_formation_attempt_id}')
                elif (recovery.recovery_filter_formation_started_at is not None
                      and environment.simulation_time - recovery.recovery_filter_formation_started_at
                      >= RECOVERY_FILTER_FORMATION_TIMEOUT):
                    anchor_motion_mode = 'RECOVERY_FILTER_FORMATION_FAILED'
                    print('[RecoveryFilterFormationFailed] reason=COMPLETE_DELIVERY_TIMEOUT')
                recovery.recovery_filter_formation_control_sequence += 1

            elif anchor_motion_mode == 'RECOVERY_FILTER_RELEASE_WAIT':
                stop_anchor(anchor)
                root_marker = robots_by_id.get(recovery.recovery_filter_context.root_marker_id)
                # Release ACK is a participant's fixed-size local broadcast.
                outgoing = {}
                for robot in exploration_swarm:
                    message = build_recovery_filter_broadcast(
                        robot, recovery.recovery_filter_context, sequence=recovery.recovery_filter_sequence,
                        timestamp=environment.simulation_time,
                        attempt_id=recovery.recovery_filter_formation_attempt_id)
                    if message is not None:
                        outgoing[robot.robot_id] = message
                deliveries = relay_recovery_broadcast_round(
                    exploration_swarm, outgoing, environment.COMM_RANGE,
                    environment.simulation_time, DMLST_MESSAGE_TIMEOUT,
                    line_of_sight=_marker_sensor_line_of_sight,
                    anchor_id=recovery.recovery_filter_context.anchor_id,
                    marker_id=recovery.recovery_filter_context.root_marker_id,
                    branch_id=recovery.recovery_filter_context.branch_id,
                    filter_epoch=recovery.recovery_filter_context.filter_epoch,
                    exploration_session_id=recovery.recovery_filter_context.exploration_session_id,
                    recovery_session_id=recovery.recovery_filter_context.recovery_session_id,
                    received_messages_by_robot=recovery.recovery_filter_received, positions_stable=True)
                released = {message.sender_id for message in deliveries.get(root_marker.robot_id, ())
                            if (message.message_type is RecoveryMessageType.FILTER_FORMATION
                                and message.formation_attempt_id == recovery.recovery_filter_formation_attempt_id
                                and message.formation_phase is RecoveryFormationPhase.RELEASE_ACK)}
                if recovery.recovery_filter_formation_release_expected_ids.issubset(released):
                    if recovery.recovery_filter_formation_retry_count >= RECOVERY_FILTER_FORMATION_MAX_RETRIES:
                        anchor_motion_mode = 'RECOVERY_FILTER_FORMATION_FAILED'
                        print('[RecoveryFilterFormationFailed] reason=MAX_RETRIES')
                    else:
                        recovery.recovery_filter_formation_retry_count += 1
                        recovery.recovery_filter_formation_attempt_id += 1
                        recovery.recovery_filter_formation_started_at = environment.simulation_time
                        recovery.recovery_filter_formation_last_membership = None
                        recovery.recovery_filter_formation_stable_rounds = 0
                        recovery.recovery_filter_formation_expected_ids = frozenset()
                        recovery.recovery_filter_formation_hold_sent = False
                        recovery.recovery_filter_formation_last_hold_diagnostic = None
                        recovery.recovery_filter_received.clear()
                        anchor_motion_mode = 'RECOVERY_FILTER_FORMATION'
                        simulation_event('[RecoveryFilterFormationRetry] '
                              f'attempt={recovery.recovery_filter_formation_attempt_id} '
                              f'retry={recovery.recovery_filter_formation_retry_count}')
                elif (recovery.recovery_filter_formation_release_started_at is not None
                      and environment.simulation_time - recovery.recovery_filter_formation_release_started_at
                      >= RECOVERY_FILTER_FORMATION_TIMEOUT):
                    anchor_motion_mode = 'RECOVERY_FILTER_FORMATION_FAILED'
                    print('[RecoveryFilterFormationFailed] reason=RELEASE_ACK_TIMEOUT')
                recovery.recovery_filter_sequence += 1

            # =================================================
            # Recovery Marking (optional Filter path)
            # =================================================
            elif anchor_motion_mode == "RECOVERY_MARKING":
                if recovery.recovery_marking_context is None:
                    raise RuntimeError('RECOVERY_MARKING requires a recovery context')

                # Check the selected Root before issuing any motion command.
                # Use the Anchor's own observation, not the nearest arbitrary Marker.
                root_marker = robots_by_id.get(recovery.recovery_marking_context.root_id)
                root_local = next((local for rid, local in zip(
                    observation.robot_ids, observation.relative_positions)
                    if rid == recovery.recovery_marking_context.root_id), None)
                root_directly_reachable = (
                    root_marker is not None and root_marker.role == 'MARKER'
                    and root_local is not None
                    and root_local.length() <= environment.COMM_RANGE
                    and _marker_sensor_line_of_sight(anchor, root_marker)
                )
                if recovery.parent_link_child is not None and (
                        root_marker is None or root_marker.role != 'MARKER' or not root_marker.role_frozen
                        or root_marker.role_branch != recovery.recovery_marking_context.branch_id):
                    stop_anchor(anchor)
                    parent_blocked(recovery, 'PARENT_MARKER_UNAVAILABLE')
                elif root_directly_reachable:
                    simulation_event(f'[RecoveryMarkerStop] marker={root_marker.robot_id} '
                          f'distance={root_local.length():.3f}')
                    stop_anchor(anchor)
                    recovery.recovery_marking_rmm_terminated = True
                    # RSM is gated by the Marker-local Formation protocol.
                    # The Anchor issues only a fixed-size START and stays
                    # stopped until this Marker later broadcasts COMPLETE.
                    recovery.recovery_filter_formation_attempt_id = 1
                    recovery.two_hop_formation = None
                    recovery.recovery_filter_formation_started_at = environment.simulation_time
                    recovery.recovery_filter_formation_control_sequence = 0
                    recovery.recovery_filter_formation_expected_ids = frozenset()
                    recovery.recovery_filter_formation_hold_sent = False
                    recovery.recovery_filter_formation_abort_sent = False
                    recovery.recovery_filter_formation_last_hold_diagnostic = None
                    recovery.recovery_filter_formation_retry_count = 0
                    recovery.recovery_filter_formation_complete = False
                    recovery.recovery_filter_received.clear()
                    anchor_motion_mode = 'RECOVERY_FILTER_FORMATION'
                    marker_handoff = True
                    simulation_event('[RecoveryFilterFormationStart] '
                          f'attempt=1 marker={root_marker.robot_id}')
                else:
                    if recovery.parent_link_child is not None and not recovery.parent_link_departed:
                        recovery.parent_link_departed = True
                        parent_event(recovery, 'ParentRecoveryAnchorDeparted', state='RECOVERY_MARKING')
                    anchor_yaw_deg = recovery.recovery_anchor_motion.step(
                        anchor, anchor_lidar, anchor_yaw_deg, substep_dt,
                        sample=substep_index == 0, phase='MARKING')

                # RMM is a direct Anchor packet.  The one-hop helper does not
                # construct relays, and only robots that receive this direct
                # packet retain marking state for its Recovery Session.
                if (anchor_motion_mode == 'RECOVERY_MARKING'
                        and not recovery.recovery_marking_rmm_terminated
                        and environment.simulation_time >= recovery.recovery_marking_next_broadcast_at):
                    _rmm, _deliveries = broadcast_direct_recovery_marking(
                        anchor, exploration_swarm, recovery.recovery_marking_context,
                        recovery.recovery_filter_context, recovery.recovery_marking_received,
                        sequence=recovery.recovery_marking_sequence,
                        current_time=environment.simulation_time,
                    )
                    recovery.recovery_marking_sequence += 1
                    recovery.recovery_marking_next_broadcast_at = (
                        environment.simulation_time + RECOVERY_MARKING_BROADCAST_INTERVAL
                    )

            # =================================================
            # Recovery Start (optional Filter path)
            # =================================================
            elif anchor_motion_mode == 'RECOVERY_START':
                if recovery.recovery_marking_context is None:
                    raise RuntimeError('RECOVERY_START requires a recovery context')
                stop_anchor(anchor)

                # The RSM is idempotent at the Root and is retried only a
                # bounded number of times.  No recipient relays it.
                if (not recovery.recovery_start_acknowledged
                        and recovery.recovery_start_sent_count < RECOVERY_START_MAX_RETRANSMISSIONS
                        and environment.simulation_time >= recovery.recovery_start_next_broadcast_at):
                    filter_epoch = (recovery.recovery_filter_context.filter_epoch
                                    if recovery.recovery_filter_context is not None else 0)
                    rsm = build_recovery_broadcast(
                        sender_id=anchor.robot_id, anchor_id=anchor.robot_id,
                        marker_id=recovery.recovery_marking_context.root_id,
                        branch_id=recovery.recovery_marking_context.branch_id,
                        exploration_session_id=recovery.recovery_marking_context.exploration_session_id,
                        recovery_session_id=recovery.recovery_marking_context.session_id,
                        filter_epoch=filter_epoch,
                        sequence=recovery.recovery_start_sequence,
                        timestamp=environment.simulation_time,
                        message_type=RecoveryMessageType.RECOVERY_START,
                        filter_hop=None, recruitment_hop=None, recovery_hop=None,
                        rmm_received=False,
                    )
                    marking_nodes = (anchor, *exploration_swarm)
                    deliveries = relay_recovery_broadcast_round(
                        marking_nodes, {anchor.robot_id: rsm}, environment.COMM_RANGE,
                        environment.simulation_time, DMLST_MESSAGE_TIMEOUT,
                        line_of_sight=_marker_sensor_line_of_sight,
                        anchor_id=anchor.robot_id,
                        marker_id=recovery.recovery_marking_context.root_id,
                        branch_id=recovery.recovery_marking_context.branch_id,
                        filter_epoch=filter_epoch,
                        exploration_session_id=recovery.recovery_marking_context.exploration_session_id,
                        recovery_session_id=recovery.recovery_marking_context.session_id,
                        received_messages_by_robot=recovery.recovery_start_received,
                        positions_stable=True,
                    )
                    root_marker = robots_by_id.get(recovery.recovery_marking_context.root_id)
                    root_messages = () if root_marker is None else deliveries.get(root_marker.robot_id, ())
                    for received in root_messages:
                        valid_root_start = (
                            received.message_type is RecoveryMessageType.RECOVERY_START
                            and received.sender_id == anchor.robot_id
                            and is_recovery_broadcast_message_valid(
                                received, environment.simulation_time, DMLST_MESSAGE_TIMEOUT,
                                anchor_id=anchor.robot_id,
                                marker_id=recovery.recovery_marking_context.root_id,
                                branch_id=recovery.recovery_marking_context.branch_id,
                                filter_epoch=filter_epoch,
                                exploration_session_id=recovery.recovery_marking_context.exploration_session_id,
                                recovery_session_id=recovery.recovery_marking_context.session_id,
                            )
                        )
                        if valid_root_start:
                            # Repeated RSMs retain the same verified Root state;
                            # neither NORMAL nor non-root MARKER is modified.
                            if not (root_marker.recovery_start_received
                                    and root_marker.recovery_start_session_id
                                    == recovery.recovery_marking_context.session_id):
                                root_marker.recovery_start_received = True
                                root_marker.recovery_start_session_id = recovery.recovery_marking_context.session_id
                                root_marker.recovery_start_sequence = received.sequence
                                # The Root is a control relay, not a moving
                                # Recovery target.  Seed-based recruitment
                                # begins only after its separate start control
                                # reaches a Dead-end Seed.
                                root_marker.recovery_recruitment_start_received = True
                                root_marker.recovery_recruitment_start_session_id = (
                                    recovery.recovery_marking_context.session_id
                                )
                                root_marker.recovery_recruitment_start_sequence = received.sequence
                                root_marker.conditional_recruitment_active = False
                                root_marker.conditional_recruitment_session_id = None
                                root_marker.conditional_recruitment_eligible = False
                                root_marker.conditional_recruitment_reason = 'ROOT_START_CONTROL_RELAY_READY'
                            # Receipt alone is not an ACK.  Emit a Marker-
                            # originated packet and make the Anchor validate
                            # its return path below.  Duplicate RSM packets
                            # simply cause an idempotent duplicate ACK.
                            ack = build_recovery_broadcast(
                                sender_id=root_marker.robot_id,
                                anchor_id=anchor.robot_id,
                                marker_id=recovery.recovery_marking_context.root_id,
                                branch_id=recovery.recovery_marking_context.branch_id,
                                exploration_session_id=recovery.recovery_marking_context.exploration_session_id,
                                recovery_session_id=recovery.recovery_marking_context.session_id,
                                filter_epoch=filter_epoch,
                                sequence=received.sequence,
                                timestamp=environment.simulation_time,
                                message_type=RecoveryMessageType.RECOVERY_START_ACK,
                                filter_hop=None, recruitment_hop=None, recovery_hop=None,
                                rmm_received=False,
                            )
                            ack_deliveries = relay_recovery_broadcast_round(
                                marking_nodes, {root_marker.robot_id: ack}, environment.COMM_RANGE,
                                environment.simulation_time, DMLST_MESSAGE_TIMEOUT,
                                line_of_sight=_marker_sensor_line_of_sight,
                                anchor_id=anchor.robot_id,
                                marker_id=recovery.recovery_marking_context.root_id,
                                branch_id=recovery.recovery_marking_context.branch_id,
                                filter_epoch=filter_epoch,
                                exploration_session_id=recovery.recovery_marking_context.exploration_session_id,
                                recovery_session_id=recovery.recovery_marking_context.session_id,
                                received_messages_by_robot=recovery.recovery_start_ack_received,
                                positions_stable=True,
                            )
                            for received_ack in ack_deliveries.get(anchor.robot_id, ()):
                                if (received_ack.message_type is RecoveryMessageType.RECOVERY_START_ACK
                                        and received_ack.sender_id == recovery.recovery_marking_context.root_id
                                        and received_ack.sequence == received.sequence
                                        and is_recovery_broadcast_message_valid(
                                            received_ack, environment.simulation_time,
                                            DMLST_MESSAGE_TIMEOUT, anchor_id=anchor.robot_id,
                                            marker_id=recovery.recovery_marking_context.root_id,
                                            branch_id=recovery.recovery_marking_context.branch_id,
                                            filter_epoch=filter_epoch,
                                            exploration_session_id=recovery.recovery_marking_context.exploration_session_id,
                                            recovery_session_id=recovery.recovery_marking_context.session_id)):
                                    recovery.recovery_start_acknowledged = True
                                    # The Marker ACK authorizes Anchor return
                                    # and the existing target recruitment phase.
                                    recovery.recovery_anchor_return_phase = 'RETURN_TO_ENTRANCE'
                                    recovery.recovery_selected_branch_id = None
                                    recovery.recovery_next_opened_branch = None
                                    recovery.recovery_center_corners = None
                                    recovery.recovery_center_arrival_radius = 0.0
                                    recovery.recovery_jam_sequence = 0
                                    recovery.recovery_jam_next_broadcast_at = None
                                    log_branch_recovery_event(
                                        recovery, environment.simulation_time, 'RecoveryStartAck',
                                        state='RETURN_TO_JUNCTION', details=f'marker={root_marker.robot_id}')
                                    # Continue from the Marker approach heading.
                                    recovery.recovery_anchor_motion = RecoveryAnchorMotion()
                                    reset_junction_entrance_detector(anchor_lidar)
                                    return_base_entrance_corners_local = None
                                    return_center_target_samples.clear()
                                    return_locked_center_target_local = None
                                    return_center_traveled_local.update(0.0, 0.0)
                                    return_center_stable_count = 0
                                    # Start the swarm runtime only after the
                                    # actual Marker-to-Anchor ACK round-trip.
                                    recovery.dmlst_recruitment_context = recovery.recovery_marking_context
                                    recovery.filter_recruitment_received.clear()
                                    recovery.filter_recruitment_sequence = 0
                                    recovery.filter_recruitment_started_at = environment.simulation_time
                                    recovery.filter_recruitment_last_change_at = environment.simulation_time
                                    anchor_motion_mode = 'FILTER_RECOVERY_RECRUITMENT'
                                    break
                            if recovery.recovery_start_acknowledged:
                                break
                    recovery.recovery_start_sequence += 1
                    recovery.recovery_start_sent_count += 1
                    recovery.recovery_start_next_broadcast_at = (
                        environment.simulation_time + RECOVERY_START_BROADCAST_INTERVAL
                    )
                elif (not recovery.recovery_start_acknowledged
                      and recovery.recovery_start_sent_count >= RECOVERY_START_MAX_RETRANSMISSIONS
                      and environment.simulation_time >= recovery.recovery_start_next_broadcast_at):
                    # Exhausting the retry budget is a visible failure state,
                    # never implicit confirmation or permission to return.
                    recovery.recovery_anchor_return_phase = 'RSM_ACK_FAILED'
                    anchor_motion_mode = 'RECOVERY_START_FAILED'
                    print('[RecoveryStartFailed] result=ACK_TIMEOUT')

            elif anchor_motion_mode == 'RECOVERY_START_FAILED':
                stop_anchor(anchor)

            # =================================================
            # Filter/RMM conditional Recovery recruitment
            # =================================================
            elif anchor_motion_mode == 'FILTER_RECOVERY_RECRUITMENT':
                if recovery.dmlst_recruitment_context is None or recovery.recovery_filter_context is None:
                    raise RuntimeError('FILTER_RECOVERY_RECRUITMENT requires Recovery and Filter contexts')
                stop_anchor(anchor)
                if substep_index == 0:
                    recovery.filter_recruitment_sequence += 1
                    changed = run_filter_based_recovery_recruitment_round(
                        anchor, exploration_swarm, recovery.dmlst_recruitment_context,
                        recovery.recovery_filter_context, recovery.filter_recruitment_received,
                        recovery.filter_recruitment_sequence, environment.simulation_time,
                    )
                    if changed:
                        recovery.filter_recruitment_last_change_at = environment.simulation_time
                    active = [robot for robot in exploration_swarm
                              if robot.robot_id != recovery.dmlst_recruitment_context.root_id
                              and getattr(robot, 'conditional_recruitment_active', False)
                              and getattr(robot, 'conditional_recruitment_session_id', None)
                              == recovery.dmlst_recruitment_context.session_id
                              and getattr(robot, 'recovery_recruitment_hop_valid', False)]
                    elapsed = environment.simulation_time - recovery.filter_recruitment_started_at
                    stable = environment.simulation_time - recovery.filter_recruitment_last_change_at
                    if ENABLE_SIMULATION_VERBOSE_LOG:
                        print(f'[FilterRecoveryRecruitmentProgress] '
                              f'session={recovery.dmlst_recruitment_context.session_id} '
                              f'active={len(active)} changed={changed} '
                              f'elapsed={elapsed:.3f} stable={stable:.3f} '
                              'stabilization=LOCAL_BFS_ONLY branch_coverage=NOT_PROVEN')
                    # Local BFS stabilization only provides an input set for
                    # the unchanged DMLST initializer; it never proves full
                    # physical Branch coverage.
                    # A window expiry is a failure/diagnostic, never evidence
                    # that recruitment or Branch coverage succeeded.
                    if (ENABLE_SIMULATION_EVENT_LOG and elapsed >= DMLST_RECRUITMENT_WINDOW
                            and stable < DMLST_RECRUITMENT_STABLE_TIME
                            and recovery.session_id not in reported_filter_timeouts):
                        reported_filter_timeouts.add(recovery.session_id)
                        log_branch_recovery_event(
                            recovery, environment.simulation_time, 'FilterRecoveryRecruitmentTimeout',
                            state='UNVERIFIED_NO_TREE_INITIALIZATION')
                    two_hop_ready = (RECOVERY_FILTER_MAX_HOPS == 2 and recovery.recovery_start_acknowledged
                                     and recovery.two_hop_formation is not None
                                     and recovery.two_hop_formation.tracker.stage == 'COMPLETE')
                    can_finalize = two_hop_ready if RECOVERY_FILTER_MAX_HOPS == 2 else bool(active)
                    if recovery.parent_link_child is not None:
                        # Do not freeze a partial ledger just because the local
                        # recruitment front stopped changing for a few rounds.
                        pending = [rid for rid in recovery.parent_link_ids
                                   if not (robots_by_id[rid].recovery_recruitment_start_received
                                           and robots_by_id[rid].recovery_recruitment_start_session_id
                                           == recovery.session_id)]
                        if pending:
                            can_finalize = False
                            if elapsed >= DMLST_RECRUITMENT_WINDOW:
                                parent_blocked(recovery, 'RECRUITMENT_CONTROL_PENDING')
                    if can_finalize and stable >= DMLST_RECRUITMENT_STABLE_TIME:
                        if RECOVERY_FILTER_MAX_HOPS == 2:
                            try:
                                targets = finalize_two_hop_filter_targets(
                                    exploration_swarm, recovery.dmlst_recruitment_context, recovery.recovery_filter_context,
                                    recovery.two_hop_formation, bfs_enabled=ENABLE_CENTRALIZED_BFS_RECOVERY)
                            except ValueError as exc:
                                anchor_motion_mode = 'RECOVERY_FILTER_FORMATION_FAILED'
                                print(f'[TwoHopTargetFailed] reason={exc}')
                                targets = []
                            filter_count = sum('FILTER' in robot.recovery_target_basis for robot in targets)
                            rmm_count = sum('BRANCH_RMM' in robot.recovery_target_basis for robot in targets)
                            overlap = sum({'FILTER', 'BRANCH_RMM'} <= robot.recovery_target_basis for robot in targets)
                            simulation_event(f'[TwoHopTargetScope] junction={recovery.junction_id} '
                                  f'branch={active_branch_id} session={recovery.session_id} '
                                  f't={environment.simulation_time:.6f} filter_targets={filter_count} '
                                  f'branch_rmm={rmm_count} fr={overlap} '
                                  f'rmm_only={rmm_count - overlap} filter_only={filter_count - overlap} '
                                  f'total_targets={len(targets)} scope=UNVERIFIED')
                        else:
                            targets = []
                            for robot in exploration_swarm:
                                if finalize_recovery_target_membership(
                                        robot, recovery.dmlst_recruitment_context):
                                    targets.append(robot)
                        if targets:
                            target_ids = {robot.robot_id for robot in targets}
                            recovery.target_membership = {
                                robot.robot_id: getattr(robot, 'recovery_target_basis', frozenset())
                                for robot in targets
                            }
                            if recovery_metrics is not None:
                                recovery.metrics = RecoveryRunMetrics()
                                recovery.metrics.targets = frozenset(target_ids)
                            # A Dead-end Initial Shepherd remains held only when
                            # it is an immutable Recovery target.  A locally
                            # rejected cohort member is not silently retained as
                            # a stationary obstacle for the whole session.
                            for robot in exploration_swarm:
                                if (getattr(robot, 'recovery_initial_shepherd_hold', False)
                                        and getattr(robot, 'recovery_initial_shepherd_session_id', None)
                                        == recovery.dmlst_recruitment_context.session_id
                                        and robot.robot_id not in target_ids):
                                    robot.recovery_initial_shepherd_hold = False
                                    robot.recovery_initial_shepherd_session_id = None
                                    robot.recovery_initial_shepherd_hold_position = None
                                    robot.recovery_initial_backtracking_shepherd_seed = False
                                    robot.recovery_recruitment_seed = False
                                    if robot.role == 'SHEPHERD' and not robot.role_frozen:
                                        release_robot_to_normal(robot)
                                        robot.mode = RobotMode.EXPLORATION
                                        robot.phase = None
                            # Evaluation only: this independent simulator label
                            # never changes target selection or scope verification.
                            log_recovery_recruitment_ground_truth(
                                exploration_swarm, recovery.dmlst_recruitment_context)
                            # Tree initialization is deliberately after immutable
                            # target finalization, not a side effect of recruitment
                            # propagation.  Scope remains unverified.
                            for robot in targets:
                                initialize_filter_recovery_member(
                                    robot, recovery.dmlst_recruitment_context)
                            # Freeze the final target identity once.  Subsequent
                            # completion uses status reports only; it never scans
                            # the moving swarm to infer a new target set.
                            recovery.recovery_completion_ledger = RecoveryCompletionLedger(
                                recovery.dmlst_recruitment_context.session_id,
                                (robot.robot_id for robot in targets))
                            log_branch_recovery_event(
                                recovery, environment.simulation_time, 'RecoveryTargetsFinalized',
                                state='TARGETS_FINALIZED', details=f'count={len(target_ids)}')
                            if ENABLE_CENTRALIZED_BFS_RECOVERY:
                                recovery.bfs_runtime = CentralizedBFSRuntime(
                                    recovery.dmlst_recruitment_context, target_ids,
                                    start_acknowledged=recovery.recovery_start_acknowledged,
                                    use_constraint_tree=ENABLE_DYNAMIC_SPANNING_TREE_RECOVERY)
                            root_marker = robots_by_id.get(recovery.dmlst_recruitment_context.root_id)
                            if root_marker is not None:
                                root_marker.initialize_dmlst_recovery(
                                    recovery.dmlst_recruitment_context.session_id,
                                    recovery.dmlst_recruitment_context.branch_id,
                                    recovery.dmlst_recruitment_context.root_id,
                                )
                            recovery.dmlst_stationary_positions = {
                                robot.robot_id: robot.position.copy() for robot in targets
                            }
                            recovery.dmlst_runtime = DMLSTInitializationRuntime(
                                recovery.dmlst_recruitment_context, environment.simulation_time,
                                participant_scope_verified=False,
                                allow_unverified_scope_recovery=(
                                    ENABLE_UNVERIFIED_FILTER_RECOVERY_EXPERIMENT
                                ),
                            )
                            distributed_backtracking_phase = BacktrackingPhase.DMLST_INITIALIZATION
                            anchor_motion_mode = 'DMLST_INITIALIZATION'
                            log_branch_recovery_event(
                                recovery, environment.simulation_time, 'FilterRecoveryTreeInitialization',
                                state=anchor_motion_mode, details='participant_scope_verified=False '
                                f'experiment_allowed={ENABLE_UNVERIFIED_FILTER_RECOVERY_EXPERIMENT} '
                                'branch_coverage=NOT_PROVEN')

            # =================================================
            # Distributed Backtracking
            # =================================================

            
            # [CURRENT] 공통 메시지/개별 Hop·자세/FSM을 먼저 갱신한 뒤 아래 phase
            # 하나를 실행한다. update_distributed_backtracking_states의 고정 round
            # 완료 플래그는 그래프 수렴 또는 모든 로봇의 자세 유효성을 뜻하지 않는다.
            elif anchor_motion_mode == "DISTRIBUTED_BACKTRACKING":

                # Anchor Heading 동기화
                anchor.heading_deg = anchor_yaw_deg

                # DEBUG: Anchor 중앙 이동 상태 확인
                if ENABLE_SIMULATION_VERBOSE_LOG and substep_index == 0:

                    left_range, right_range = (
                        extract_lateral_wall_ranges(
                            observation.lidar_scan
                        )
                    )

                    print(
                        "[AnchorCenteringDebug] "
                        f"phase={distributed_backtracking_phase} "
                        f"yaw={anchor_yaw_deg:.2f} "
                        f"left={left_range:.4f} "
                        f"right={right_range:.4f} "
                        f"error={right_range - left_range:.4f} "
                        f"speed={anchor.velocity.length():.4f}"
                    )

                # Broadcast sequence 갱신
                backtrack_broadcast_sequence += 1


                # 개별 로봇 센싱, 통신, 상태 전환
                (
                    anchor_robot_observation,
                    distributed_calculation_complete,
                ) = (
                    update_distributed_backtracking_states(
                        anchor=anchor,
                        swarm_robots=swarm_robots,
                        phase=distributed_backtracking_phase,
                        session_id=backtrack_session_id,
                        sequence=backtrack_broadcast_sequence,
                        max_hop=distributed_max_hop,
                        current_time=environment.simulation_time,
                        timeout=distributed_message_timeout,
                    )
                )

                # =============================================
                # Phase 1. Initial Recruitment [CURRENT]
                # =============================================

                if (
                    distributed_backtracking_phase
                    == BacktrackingPhase.INITIAL_RECRUITMENT
                ):

                    # 초기 Shepherd 모집 동안 Anchor 정지
                    stop_anchor(anchor)

                    # 실제 Shepherd로 전환된 로봇 확인
                    recovery.initial_backtracking_shepherd_ids = {
                        robot.robot_id
                        for robot in swarm_robots
                        if (
                            robot.role == "SHEPHERD"
                            and not getattr(
                                robot,
                                "role_frozen",
                                False,
                            )
                            and robot.mode == RobotMode.BACKTRACKING
                            and robot.phase
                            == BacktrackingPhase.INITIAL_RECRUITMENT
                        )
                    }


                    # 유효 FSM 결과로 BACKTRACKING/현재 phase인 비고정 Shepherd가
                    # 한 대 이상이고 계산 플래그가 True면 모집 완료로 취급한다.
                    # 플래그는 무조건 True이므로 추가 수렴 검사는 없다.
                    # Shepherd 모집 완료
                    if (
                        recovery.initial_backtracking_shepherd_ids
                        and distributed_calculation_complete
                    ):

                        simulation_event(
                            "[DistributedInitialRecruitment] "
                            f"count={len(recovery.initial_backtracking_shepherd_ids)} "
                            f"ids={sorted(recovery.initial_backtracking_shepherd_ids)}"
                        )

                        if ENABLE_DMLST_BACKTRACKING:
                            # Preserve the recruited Shepherd cohort. Stop its
                            # physical integration before setting dmlst_active.
                            recovery.dmlst_initial_hold_started_at = environment.simulation_time
                            recovery.dmlst_initial_hold_deadline = (environment.simulation_time
                                                           + recovery.dmlst_initial_hold_timeout)
                            recovery.dmlst_initial_hold_positions = {
                                rid: robots_by_id[rid].position.copy()
                                for rid in recovery.initial_backtracking_shepherd_ids}
                            recovery.dmlst_stop_ids = set(recovery.initial_backtracking_shepherd_ids)
                            anchor_motion_mode = 'DMLST_INITIAL_HOLD'
                            simulation_event(f'[DMLSTInitialHold] count={len(recovery.dmlst_stop_ids)} '
                                  f'ids={sorted(recovery.dmlst_stop_ids)}')
                        else:
                            # 기존 경로의 방향 전환과 재배치를 그대로 유지한다.
                            anchor_yaw_deg = normalize_angle(anchor_yaw_deg + 180.0)
                            anchor.heading_deg = anchor_yaw_deg
                            distributed_backtracking_phase = BacktrackingPhase.REPOSITIONING
                            simulation_event('[DistributedPhase] INITIAL_RECRUITMENT -> REPOSITIONING')

                # =============================================
                # Phase 2. Repositioning [CURRENT]
                # =============================================

                elif (
                    distributed_backtracking_phase
                    == BacktrackingPhase.REPOSITIONING
                ):

                    
                    # Anchor 재배치 이동 및 완료 여부 판단
                    (
                        repositioning_status,
                        anchor_yaw_deg,
                        repositioning_delta,
                    ) = update_anchor_repositioning(
                        anchor=anchor,
                        observation=anchor_robot_observation,
                        initial_shepherd_ids=(
                            recovery.initial_backtracking_shepherd_ids
                        ),
                        normal_approach_distance=(
                            repositioning_normal_approach_distance
                        ),
                        rear_clearance=(
                            repositioning_rear_clearance
                        ),
                        forward_speed=(
                            repositioning_forward_speed
                        ),
                        dt=substep_dt,
                        corridor_observation=observation,
                        yaw_degrees=anchor_yaw_deg,
                    )

                    # 갱신된 Anchor Heading 동기화
                    anchor.heading_deg = anchor_yaw_deg

                    # Repositioning 진행 상태 확인
                    if substep_index == 0:

                        if ENABLE_SIMULATION_VERBOSE_LOG:
                            print(
                                "[DistributedRepositioning] "
                                f"all_observed="
                                f"{repositioning_status.all_shepherds_observed} "
                                f"passed="
                                f"{repositioning_status.shepherds_passed} "
                                f"normal_detected="
                                f"{repositioning_status.normal_detected} "
                                f"normal_distance="
                                f"{repositioning_status.nearest_normal_distance:.3f} "
                                f"required_distance="
                                f"{repositioning_normal_approach_distance:.3f} "
                                f"moved="
                                f"{repositioning_delta.length():.4f} "
                                f"completed="
                                f"{repositioning_status.completed}"
                            )

                    # 초기 ID 전원 관측 및 각 local x < -rear_clearance, 전방
                    # NORMAL 존재 및 최근접 중심 거리 <= 접근 거리일 때만 완료.
                    # 정지는 이동 전 상태 평가 시점이며 다음 substep에서 Hop을 다시 계산한다.
                    # Repositioning 완료 시 Hop 재계산 단계로 전환
                    if repositioning_status.completed:

                        stop_anchor(anchor)

                        distributed_backtracking_phase = (
                            BacktrackingPhase.HOP_REINITIALIZATION
                        )

                        simulation_event(
                            "[DistributedPhase] "
                            "REPOSITIONING -> HOP_REINITIALIZATION"
                        )
                # =============================================
                # Phase 3. Hop Reinitialization [CURRENT]
                # =============================================

                elif (
                    distributed_backtracking_phase
                    == BacktrackingPhase.HOP_REINITIALIZATION
                ):

                    stop_anchor(anchor)

                    # 현재 Anchor 기준 재선정된 Shepherd
                    active_shepherd_ids = {
                        robot.robot_id
                        for robot in swarm_robots
                        if (
                            robot.role == "SHEPHERD"
                            and not getattr(
                                robot,
                                "role_frozen",
                                False,
                            )
                            and robot.mode == RobotMode.BACKTRACKING
                            and robot.phase
                            == BacktrackingPhase.HOP_REINITIALIZATION
                        )
                    }

                    # 위 공통 갱신에서 현재 관측/메시지로 Hop·자세와 역할을 재평가.
                    # 현 phase의 비고정 Shepherd가 한 대 이상이고 고정 round 플래그가
                    # True일 때 ACTIVE로 진행하며 연결성의 전역 수렴은 검증하지 않는다.
                    if (
                        active_shepherd_ids
                        and distributed_calculation_complete
                    ):

                        if ENABLE_SIMULATION_VERBOSE_LOG:
                            print(
                                "[DistributedHopReinitialization] "
                                f"count={len(active_shepherd_ids)} "
                                f"ids={sorted(active_shepherd_ids)}"
                            )

                        distributed_backtracking_phase = (
                            BacktrackingPhase.ACTIVE_BACKTRACKING
                        )

                        simulation_event(
                            "[DistributedPhase] "
                            "HOP_REINITIALIZATION -> ACTIVE_BACKTRACKING"
                        )

                # =============================================
                # Phase 4. Active Backtracking [CURRENT]
                # =============================================

                
                elif (
                    distributed_backtracking_phase
                    == BacktrackingPhase.ACTIVE_BACKTRACKING
                ):

                    # Anchor는 free gap을 따라 제한 속도로 이동하고 gap이 없으면 정지.
                    # 좌우 거리차는 위 진단 출력에만 쓰이며 corridor-centering 횡속도는
                    # 이 이동기에 더하지 않는다. 벽 mask는 검사하지만 robot 충돌·연결
                    # guard는 이 Anchor 경로에서 호출하지 않는다. 이 분기에는 Junction
                    # 도착/RETURN_COMPLETE/FAILED 또는 다른 motion mode 전환이 없다.
                    # 1. 현재 LiDAR 관측 정보
                    scan = observation.lidar_scan

                    # 2. 이동 가능한 Free Gap 방향 탐색
                    target_gap_angle = find_branch_free_gap(scan)

                    # 3. 이동 가능한 방향이 없으면 정지
                    if target_gap_angle is None:

                        stop_anchor(anchor)

                    else:

                        # 4. Free Gap 방향으로 회전 및 이동
                        anchor_yaw_deg, local_delta = (
                            move_anchor_through_free_gap(
                                anchor=anchor,
                                scan=scan,
                                yaw_degrees=anchor_yaw_deg,
                                target_local_angle=target_gap_angle,
                                dt=substep_dt,
                                max_forward_speed=(
                                    BACKTRACK_ANCHOR_FORWARD_SPEED
                                ),
                            )
                        )

                        # 5. Anchor Heading 동기화
                        anchor.heading_deg = anchor_yaw_deg

                    # 6. 이동 방향 확인
                    if substep_index == 0:
                        if ENABLE_SIMULATION_VERBOSE_LOG:
                            print(
                                "[BacktrackNavigation] "
                                f"position=({anchor.position.x:.4f}, "
                                f"{anchor.position.y:.4f}) "
                                f"yaw={anchor_yaw_deg:.2f} "
                                f"target_gap={target_gap_angle} "
                                f"speed={anchor.velocity.length():.4f} "
                                f"moved={local_delta.length() if target_gap_angle is not None else 0.0:.6f} "
                                f"dt={substep_dt:.6f}"
                            )


            # =================================================
            # 6-3. [UNVERIFIED: 이전 경로] Backtracking Shepherd Formation
            # 이 mode에 진입한 경우 Anchor를 정지시키고 Anchor=Hop 0에서 정책에
            # 따라 선택된 k까지 NORMAL을 BFS 모집한다. 현재 trigger는 이 mode가 아닌
            # 위 DISTRIBUTED_BACKTRACKING으로 진입한다.
            #
            # Anchor-rooted Adaptive BFS → FORM relay → PUSH relay
            # =================================================
            # [UNVERIFIED: 이전 중앙 모집] 현재 Marker/Dead-end trigger는 직접
            # DISTRIBUTED_BACKTRACKING으로 가며 이 mode로의 현재 진입 할당은
            # 확인되지 않는다. 유효 이벤트 없으면 BRANCH_EXPLORE; 있으면 Anchor
            # 기준 adaptive/fixed Hop BFS와 FORM relay로 cohort를 만들고 기존
            # 방향/대형 준비 성공 시 BACKTRACK_HEADING_ALIGN으로 전환한다.
            # Coverage의 이 분기 본문은 미기록이다. Seed 기반 보조 함수가 존재해도
            # 이 분기의 실제 모집 호출은 collect_backtracking_anchor_adaptive_hop이다.
            elif anchor_motion_mode == 'DMLST_INITIAL_HOLD':
                # Recruitment and actual stop are distinct. No role freeze or
                # DMLST activation until the cohort has stayed stationary.
                stop_anchor(anchor)
                if substep_index == 0:
                    now = environment.simulation_time
                    held_ids = set(recovery.initial_backtracking_shepherd_ids)
                    stationary = (bool(held_ids) and all(
                        robots_by_id[rid].position.distance_to(recovery.dmlst_initial_hold_positions[rid]) <= 1.0e-6
                        and robots_by_id[rid].velocity.length_squared() <= 1.0e-12
                        and robots_by_id[rid].acceleration.length_squared() <= 1.0e-12
                        for rid in held_ids))
                    if not stationary:
                        recovery.dmlst_initial_hold_started_at = now
                        recovery.dmlst_initial_hold_positions = {
                            rid: robots_by_id[rid].position.copy() for rid in held_ids}
                    hold_ready = (stationary and now - recovery.dmlst_initial_hold_started_at
                                  >= recovery.dmlst_initial_hold_duration)
                    if hold_ready or now >= recovery.dmlst_initial_hold_deadline:
                        if not hold_ready:
                            anchor_motion_mode = 'DMLST_INITIALIZATION_FAILED'
                            print('[DMLSTInitializationFailed] reason=INITIAL_HOLD_TIMEOUT')
                        else:
                            simulation_event(f'[DMLSTInitialHoldReady] shepherds={len(held_ids)} '
                                  f'elapsed={now - recovery.dmlst_initial_hold_started_at:.3f}')
                            try:
                                marker = robots_by_id.get(
                                    branch_states[active_branch_id].get('marker_id'))
                                if marker is None:
                                    raise ValueError('DMLST_RECRUITMENT_ROOT_MISSING')
                                # The context carries session/root metadata only, never a
                                # centrally selected participant snapshot.
                                recovery.dmlst_recruitment_context = build_dmlst_recovery_context(
                                    branch_states, active_branch_id, robots,
                                    dmlst_exploration_session_id, anchor.robot_id,
                                    dmlst_allocator, decentralized_recruitment=True)
                                for rid in held_ids:
                                    robots_by_id[rid].dmlst_recruitment_hold_stationary = True
                                recovery.dmlst_recruitment_received = {}
                                recovery.dmlst_recruitment_sequence = 0
                                recovery.dmlst_recruitment_started_at = now
                                recovery.dmlst_recruitment_last_change_at = now
                                distributed_backtracking_phase = BacktrackingPhase.DMLST_RECRUITMENT
                                anchor_motion_mode = 'DMLST_RECRUITMENT'
                                simulation_event(f'[DMLSTRecruitmentStart] branch={recovery.dmlst_recruitment_context.branch_id} '
                                      f'exploration_session={recovery.dmlst_recruitment_context.exploration_session_id} '
                                      f'recovery_session={recovery.dmlst_recruitment_context.session_id} '
                                      f'root={recovery.dmlst_recruitment_context.root_id} '
                                      'scope=UNVERIFIED_SCOPE')
                            except (ValueError, TypeError, OverflowError) as exc:
                                anchor_motion_mode = 'DMLST_INITIALIZATION_FAILED'
                                print(f'[DMLSTInitializationFailed] reason={exc}')

            elif anchor_motion_mode == 'DMLST_RECRUITMENT':
                stop_anchor(anchor)
                if substep_index == 0:
                    try:
                        recovery.dmlst_recruitment_sequence += 1
                        changed = run_local_dmlst_recruitment_round(
                            anchor, swarm_robots, recovery.dmlst_recruitment_context,
                            set(recovery.initial_backtracking_shepherd_ids),
                            recovery.dmlst_recruitment_received, recovery.dmlst_recruitment_sequence,
                            environment.simulation_time,
                        )
                        if changed:
                            recovery.dmlst_recruitment_last_change_at = environment.simulation_time
                        active = [robot for robot in swarm_robots if robot.dmlst_active and
                                  (robot.dmlst_session_id, robot.dmlst_branch_id, robot.dmlst_root_id) ==
                                  (recovery.dmlst_recruitment_context.session_id,
                                   recovery.dmlst_recruitment_context.branch_id,
                                   recovery.dmlst_recruitment_context.root_id)]
                        elapsed = environment.simulation_time - recovery.dmlst_recruitment_started_at
                        stable = environment.simulation_time - recovery.dmlst_recruitment_last_change_at
                        if ENABLE_SIMULATION_VERBOSE_LOG:
                            print(f'[DMLSTRecruitmentProgress] session={recovery.dmlst_recruitment_context.session_id} '
                                  f'active={len(active)} changed={changed} elapsed={elapsed:.3f} '
                                  f'stable={stable:.3f} scope=UNVERIFIED_SCOPE')
                        # Timing merely bounds this experimental inference
                        # period; it never asserts complete Branch coverage.
                        if (len(active) > 1 and (stable >= DMLST_RECRUITMENT_STABLE_TIME
                                                or elapsed >= DMLST_RECRUITMENT_WINDOW)):
                            recovery.dmlst_stationary_positions = {robot.robot_id: robot.position.copy()
                                                         for robot in active}
                            recovery.dmlst_runtime = DMLSTInitializationRuntime(
                                recovery.dmlst_recruitment_context, environment.simulation_time,
                                participant_scope_verified=False)
                            distributed_backtracking_phase = BacktrackingPhase.DMLST_INITIALIZATION
                            anchor_motion_mode = 'DMLST_INITIALIZATION'
                            simulation_event('[DMLSTScopeUnverified] reason=LOCAL_RECRUITMENT_INFERENCE')
                    except (ValueError, TypeError, OverflowError) as exc:
                        anchor_motion_mode = 'DMLST_INITIALIZATION_FAILED'
                        print(f'[DMLSTInitializationFailed] reason={exc}')

            elif anchor_motion_mode in ('DMLST_INITIALIZATION', 'RECOVERY_ANCHOR_RETURN',
                                        'DMLST_RECOVERY', 'DMLST_INITIALIZATION_FAILED',
                                        'ROOT_WAIT_INITIAL_BOUNDARIES'):
                if anchor_motion_mode == 'DMLST_INITIALIZATION' and substep_index == 0:
                    initialization_ids = (recovery.bfs_runtime.target_ids | {recovery.bfs_runtime.context.root_id}
                                          if ENABLE_CENTRALIZED_BFS_RECOVERY and recovery.bfs_runtime is not None
                                          else {robot.robot_id for robot in exploration_swarm
                                                if robot.dmlst_active and robot.dmlst_session_id
                                                == recovery.dmlst_runtime.context.session_id})
                    stationary = {rid: (robot.position == recovery.dmlst_stationary_positions.get(rid, robot.position)
                        and robot.velocity.length_squared() == 0
                        and robot.acceleration.length_squared() == 0)
                        for rid in initialization_ids if (robot := robots_by_id.get(rid)) is not None}
                    try:
                        if ENABLE_CENTRALIZED_BFS_RECOVERY:
                            status = advance_centralized_bfs_initialization(
                                recovery.dmlst_runtime, recovery.bfs_runtime, robots, robots_by_id, anchor,
                                stationary, start_acknowledged=recovery.recovery_start_acknowledged)
                        else:
                            status = advance_dmlst_initialization(recovery.dmlst_runtime, robots,
                                environment.simulation_time, environment.COMM_RANGE, stationary, recovery.dmlst_rng)
                        report = (status.get('stage'), status.get('valid_hops'), status.get('selected_parents'),
                                  status.get('approved_parents'), status.get('undecided_count'), status.get('waiting'),
                                  status.get('failure'), status.get('ready'))
                        if report != recovery.dmlst_runtime.last_report:
                            simulation_event(f'[DMLSTInitialization] session={recovery.dmlst_runtime.context.session_id} '
                                  f'unknown={len(recovery.dmlst_runtime.discovery_unknown_ids)} status={status}')
                            if status.get('tree_ready'):
                                simulation_event(f'[DMLSTTreeReady] roots={status.get("root_count")} '
                                      f'internal={status.get("internal_count")} '
                                      f'leaf={status.get("leaf_count")} '
                                      f'undecided={status.get("undecided_count")} '
                                      f'approved={status.get("approved_parents")} '
                                      f'participant_scope_verified={status.get("participant_scope_verified")}')
                            recovery.dmlst_runtime.last_report = report
                        if recovery.dmlst_runtime.failure:
                            anchor_motion_mode = 'DMLST_INITIALIZATION_FAILED'
                            print(f'[DMLSTInitializationFailed] reason={recovery.dmlst_runtime.failure}')
                        elif status.get('ready'):
                            anchor_motion_mode = 'RECOVERY_ANCHOR_RETURN'
                            recovery.live_recovery_filter_context = recovery.recovery_filter_context
                            recovery.live_recovery_marking_context = recovery.recovery_marking_context
                            recovery.live_recovery_filter_attempt = (recovery.two_hop_formation.tracker.attempt
                                                            if recovery.two_hop_formation is not None else None)
                    except (ValueError, TypeError, OverflowError) as exc:
                        recovery.dmlst_runtime.failure = str(exc)
                        anchor_motion_mode = 'DMLST_INITIALIZATION_FAILED'
                        print(f'[DMLSTInitializationFailed] reason={exc}')
                # The Anchor follows its return phase while the Branch scheduler owns swarm motion.
                if anchor_motion_mode in ('DMLST_INITIALIZATION', 'RECOVERY_ANCHOR_RETURN',
                                          'DMLST_RECOVERY', 'ROOT_WAIT_INITIAL_BOUNDARIES'):
                    if (recovery.parent_link_child is not None
                            and recovery.recovery_anchor_return_phase == 'RETURN_TO_ENTRANCE'
                            and not recovery.dmlst_recovery_runtime_active):
                        stop_anchor(anchor)
                        if (anchor_motion_mode == 'RECOVERY_ANCHOR_RETURN'
                                and not recovery.initial_boundary_created):
                            parent_blocked(recovery, 'INITIAL_BOUNDARY_PENDING')
                    elif recovery.recovery_anchor_return_phase == 'RETURN_TO_ENTRANCE':
                        anchor_yaw_deg = recovery.recovery_anchor_motion.step(
                            anchor, anchor_lidar, anchor_yaw_deg, substep_dt,
                            sample=substep_index == 0, phase='RETURN_TO_ENTRANCE')
                        if substep_index == 0:
                            reached, left, right, _dl, _dr = update_junction_entrance_detector(anchor_lidar)
                            if reached:
                                stop_anchor(anchor)
                                freeze_stationary_threshold(anchor_lidar)
                                if (anchor_lidar.lateral_baseline_left is not None
                                        and anchor_lidar.lateral_baseline_right is not None):
                                    return_base_entrance_corners_local = (
                                        pygame.Vector2(0.0, -anchor_lidar.lateral_baseline_left),
                                        pygame.Vector2(0.0, anchor_lidar.lateral_baseline_right))
                                    recovery.recovery_anchor_return_phase = 'ENTRANCE_CONFIRM'
                                    simulation_event(f'[RecoveryAnchorEntrance] L={left:.2f} R={right:.2f}')
                    elif recovery.recovery_anchor_return_phase == 'ENTRANCE_CONFIRM':
                        stop_anchor(anchor)
                        if substep_index == 0 and update_stationary_junction_confirmation(anchor_lidar):
                            return_center_target_samples.clear()
                            recovery.recovery_anchor_return_phase = 'CENTER_ESTIMATE'
                    elif recovery.recovery_anchor_return_phase == 'CENTER_ESTIMATE':
                        stop_anchor(anchor)
                        if substep_index == 0 and return_base_entrance_corners_local is not None:
                            candidate, front = observe_junction_center(anchor_lidar, return_base_entrance_corners_local)
                            if candidate is None:
                                return_center_target_samples.clear()
                            else:
                                return_center_target_samples.append(candidate.copy())
                                if len(return_center_target_samples) >= ANCHOR_ENTRANCE_STATIONARY_SCANS:
                                    return_locked_center_target_local = sum(
                                        return_center_target_samples, pygame.Vector2()) / len(return_center_target_samples)
                                    return_center_traveled_local.update(0.0, 0.0)
                                    return_center_stable_count = 0
                                    base_left, base_right = return_base_entrance_corners_local
                                    front_left, front_right = front
                                    recovery.recovery_center_corners = (base_left, front_left, front_right, base_right)
                                    recovery.recovery_anchor_return_phase = 'CENTER_TRANSIT'
                    elif recovery.recovery_anchor_return_phase == 'CENTER_TRANSIT':
                        if return_locked_center_target_local is not None:
                            centered, local_delta = move_anchor_to_locked_center(
                                anchor, return_locked_center_target_local,
                                return_center_traveled_local, anchor_yaw_deg, substep_dt)
                            return_center_traveled_local += local_delta
                            if centered and substep_index == 0:
                                return_center_stable_count += 1
                            elif not centered:
                                return_center_stable_count = 0
                            if return_center_stable_count >= ANCHOR_CENTER_STABLE_SCANS:
                                stop_anchor(anchor)
                                recovery.recovery_center_arrival_radius = junction_interior_radius(
                                    return_center_traveled_local, recovery.recovery_center_corners,
                                    environment.ROBOT_RADIUS)
                                if recovery.recovery_center_arrival_radius <= 0:
                                    if use_boundary_motion_start:
                                        recovery.parallel_recovery_failure = 'NO_SAFE_JUNCTION_INTERIOR'
                                        recovery.dmlst_recovery_runtime_active = False
                                    anchor_motion_mode = 'DMLST_INITIALIZATION_FAILED'
                                    print('[RecoveryAnchorFailed] reason=NO_SAFE_JUNCTION_INTERIOR')
                                else:
                                    frame = dfs_branches.current_descent(current_junction_id)
                                    if frame is not None and frame.returning:
                                        parent_id = frame.edge.source_junction_id
                                        matches = observed_junction_marker_matches(
                                            dfs_branches, anchor, robots_by_id, anchor_yaw_deg,
                                            departure_marker_id=None)
                                        if (set(matches) != {parent_id} or not matches[parent_id]
                                                or recovery is not frame.parent_recovery):
                                            anchor_motion_mode = 'JUNCTION_DISCOVERY_FAILED'
                                            recovery.parallel_recovery_failure = 'PARENT_JUNCTION_NOT_CONFIRMED'
                                            recovery.dmlst_recovery_runtime_active = False
                                            print(f'[ParentJunctionReturnFailed] expected={parent_id} observed={sorted(matches)}')
                                        else:
                                            current_junction_id = parent_id
                                            environment.CURRENT_JUNCTION_ID = current_junction_id
                                            confirmed_branches, branch_states = dfs_branches.junctions[parent_id]
                                            setup = dfs_branches.junction_setups[parent_id]
                                            branch_order = list(setup.branch_order)
                                            junction_reference_yaw_deg = setup.reference_yaw_deg
                                            dfs_branches.record_branch_terminal(
                                                parent_id, frame.edge.direction, branch_states,
                                                reason='PARENT_JUNCTION_RETURNED')
                                            recovery.branch_state['parent_returned'] = True
                                            dfs_branches.descent_stack.pop()
                                            parent_event(recovery, 'ParentRecoveryAnchorArrived',
                                                         state='JUNCTION_CENTERED')
                                            log_branch_recovery_event(
                                                recovery, environment.simulation_time, 'ParentJunctionRestored',
                                                state='RECOVERY_INDEPENDENT')
                                    if anchor_motion_mode != 'JUNCTION_DISCOVERY_FAILED':
                                        recovery.recovery_anchor_return_phase = 'JUNCTION_CENTERED'
                                        recovery.recovery_jam_next_broadcast_at = environment.simulation_time
                                        log_branch_recovery_event(
                                            recovery, environment.simulation_time, 'RecoveryAnchorCentered',
                                            state='JUNCTION_CENTERED', details='result=JUNCTION_CENTERED')
                    elif recovery.recovery_anchor_return_phase == 'JUNCTION_CENTERED':
                        stop_anchor(anchor)
                        # JAM is Anchor-originated and starts only after the
                        # local center-arrival stability check above.
                        if (anchor_motion_mode in ('RECOVERY_ANCHOR_RETURN', 'DMLST_RECOVERY',
                                                  'ROOT_WAIT_INITIAL_BOUNDARIES')
                                and not recovery.junction_handoff.center_shift
                                and recovery.recovery_jam_next_broadcast_at is not None
                                and environment.simulation_time >= recovery.recovery_jam_next_broadcast_at):
                            context = recovery.dmlst_runtime.context
                            jam = build_recovery_broadcast(
                                sender_id=anchor.robot_id, anchor_id=anchor.robot_id,
                                marker_id=context.root_id, branch_id=context.branch_id,
                                exploration_session_id=recovery.live_recovery_marking_context.exploration_session_id,
                                recovery_session_id=context.session_id,
                                filter_epoch=recovery.live_recovery_filter_context.filter_epoch,
                                sequence=recovery.recovery_jam_sequence, timestamp=environment.simulation_time,
                                message_type=RecoveryMessageType.JAM,
                                filter_hop=None, recruitment_hop=None, recovery_hop=None,
                                rmm_received=False,
                                junction_arrival_radius=recovery.recovery_center_arrival_radius)
                            relay_recovery_broadcast_round(
                                (anchor, *swarm_robots), {anchor.robot_id: jam}, environment.COMM_RANGE,
                                environment.simulation_time, DMLST_MESSAGE_TIMEOUT,
                                line_of_sight=_marker_sensor_line_of_sight,
                                anchor_id=anchor.robot_id, marker_id=context.root_id,
                                branch_id=context.branch_id, filter_epoch=recovery.live_recovery_filter_context.filter_epoch,
                                exploration_session_id=recovery.live_recovery_marking_context.exploration_session_id,
                                recovery_session_id=context.session_id,
                                received_messages_by_robot=recovery.recovery_jam_received, positions_stable=True)
                            recovery.recovery_jam_sequence += 1
                            if recovery.recovery_jam_sequence == 1:
                                simulation_event(f'[RecoveryJAMBroadcast] t={environment.simulation_time:.3f} '
                                      f'session={context.session_id} branch={context.branch_id} root={context.root_id} '
                                      f'arrival_radius={recovery.recovery_center_arrival_radius:.6f}')
                            recovery.recovery_jam_next_broadcast_at = (environment.simulation_time
                                                              + RECOVERY_MARKING_BROADCAST_INTERVAL)
                    else:
                        stop_anchor(anchor)
                else:
                    stop_anchor(anchor)
            elif anchor_motion_mode in ('DMLST_RECOVERY_TIMEOUT', 'DMLST_RECOVERY_STALLED',
                                        'DMLST_RECOVERY_COMMUNICATION_FAILURE'):
                # These are explicit failure outcomes, never a Branch-complete
                # signal.  Anchor return and VISITED transition remain blocked.
                stop_anchor(anchor)

            elif anchor_motion_mode == "BACKTRACK_WAIT_SHEPHERD":

                # 6-3-1. Shepherd 모집 동안 Anchor 정지
                stop_anchor(anchor)

                # Marker/Dead-end가 실제 확인된 경우에만 Backtracking 허용
                if not backtrack_event_valid:
                    print("[BacktrackBlocked] reason=NO_VALID_TERMINAL_EVENT")
                    backtrack_formation_ids.clear()
                    backtrack_chain_order.clear()
                    backtrack_roles_active = False
                    backtrack_formation_stable_count = 0
                    anchor_motion_mode = "BRANCH_EXPLORE"

                else:
                    if active_branch_id is None:
                        raise RuntimeError("BACKTRACK_WAIT_SHEPHERD without active branch.")

                    # 6-3-2. 아직 Shepherd cohort가 확정되지 않았다면 Hop 기반 모집 시작
                    if not backtrack_formation_ids:

                        # Anchor = Hop 0. 밀도 기반 k 결정 후 통신 BFS 모집.
                        cohort_ids, hop_layers, selected_k, local_density = (
                            collect_backtracking_anchor_adaptive_hop(
                                observation=observation,
                                robots_by_id=robots_by_id,
                                corridor_width=backtrack_required_width,
                                policy=BACKTRACK_HOP_POLICY,
                                fixed_k=BACKTRACK_FIXED_HOPS,
                                max_k=BACKTRACK_MAX_HOPS,
                            )
                        )
                        hop_counts = [len(layer) for layer in hop_layers]
                        simulation_event(
                            "[AnchorRecruitment] "
                            f"branch={active_branch_id} "
                            f"selected_k={selected_k} "
                            f"density={local_density:.6f} "
                            f"hop_counts={hop_counts} count={len(cohort_ids)}"
                        )

                        # NORMAL이 Anchor 통신 그래프로 접근할 때까지 재시도
                        if not cohort_ids:
                            if ENABLE_SIMULATION_VERBOSE_LOG:
                                role_debug(
                                    "backtrack-anchor-wait",
                                    f"[BacktrackingAnchorWait] branch={active_branch_id} count=0",
                                )
                        else:
                            # Anchor에서 FORM을 전파하고 전원 수신 확인
                            formation_ready = start_backtracking_shepherd_formation(
                                observation=observation,
                                formation_ids=set(cohort_ids),
                                robots_by_id=robots_by_id,
                                seed_id=None,
                                branch_id=active_branch_id,
                                event_valid=backtrack_event_valid,
                            )
                            if formation_ready:
                                captured_ids = sorted(cohort_ids)

                                if ENABLE_SIMULATION_VERBOSE_LOG:
                                    for rid in captured_ids:
                                        history = backtrack_motion_snapshot.get(rid, ())
                                        total = sum(history, pygame.Vector2())
                                        print(
                                            "[ShepherdMotionHistory] "
                                            f"id={rid} frames={len(history)} "
                                            f"total=({total.x:.3f}, {total.y:.3f})"
                                        )

                               # FORM 완료 후 최초 Heading 정렬 대상을 등록

                                backtrack_formation_ids = set(captured_ids)
                                backtrack_chain_order = list(captured_ids)

                                heading_pending_ids = set(captured_ids)
                                heading_ready_ids.clear()
                                heading_align_command_sent = False

                                heading_commanded_ids.clear()
                                heading_command_seq_by_id.clear()
                                heading_target_by_id.clear()
                                heading_reports.clear()

                        
                          
                                # 6-3-5. 초기 Backtracking Shepherd 등록
                                # PRESSURE_PUSH 중 Anchor 기준 Hop에 따라
                                # Shepherd 구성원이 동적으로 변경된다.
    
                                backtrack_roles_active = True
                                branch_states[active_branch_id]["backtrack_shepherd_ids"] = set(captured_ids)
                                backtrack_required_count = len(captured_ids)

                                estimated_backtrack_yaw_deg = None
                                
                                group_return_direction, agreement = (
                                    compute_collective_return_direction(
                                        captured_ids,
                                        backtrack_motion_snapshot,
                                    )
                                )

                                if group_return_direction is None:
                                    print(
                                        "[CollectiveDirectionFailed] "
                                        f"branch={active_branch_id} "
                                        f"agreement={agreement:.3f}"
                                    )
                                else:
                                    computed_yaw = math.degrees(
                                        math.atan2(
                                            group_return_direction.y,
                                            group_return_direction.x,
                                        )
                                    )

                                    simulation_event(
                                        "[CollectiveDirection] "
                                        f"branch={active_branch_id} "
                                        f"count={len(captured_ids)} "
                                        f"agreement={agreement:.3f} "
                                        f"return_yaw={computed_yaw:.2f}"
                                    )


                                    # ==========================================
                                    # 검증 전용: 실제 Junction 방향과 비교
                                    # ==========================================

                                    # 실제 Root Junction 중심 (시뮬레이터 Ground Truth)
                                    true_junction = pygame.Vector2(
                                        environment.junction_rect.center
                                    )

                                    # 초기 Shepherd들의 현재 위치
                                    shepherd_positions = [
                                        robots_by_id[rid].position
                                        for rid in captured_ids
                                    ]

                                    # Shepherd 집단 중심
                                    group_center = sum(
                                        shepherd_positions,
                                        pygame.Vector2()
                                    ) / len(shepherd_positions)

                                    # 집단 중심에서 실제 Junction까지의 방향
                                    true_return_vector = true_junction - group_center

                                    if true_return_vector.length() > 1e-6:
                                        true_return_yaw = math.degrees(
                                            math.atan2(
                                                true_return_vector.y,
                                                true_return_vector.x
                                            )
                                        )

                                        # 계산한 방향과 실제 방향의 최소 각도 차이
                                        angle_error = abs(
                                            (computed_yaw - true_return_yaw + 180) % 360 - 180
                                        )

                                        if ENABLE_SIMULATION_VERBOSE_LOG:
                                            print(
                                                "[ReturnDirectionValidation] "
                                                f"branch={active_branch_id} "
                                                f"computed={computed_yaw:.2f} "
                                                f"ground_truth={true_return_yaw:.2f} "
                                                f"error={angle_error:.2f}"
                                            )

                                    if ENABLE_SIMULATION_VERBOSE_LOG:
                                        print(
                                                "[ReturnDirectionCheck] "
                                                f"branch={active_branch_id} "
                                                f"computed_yaw={computed_yaw:.2f} "
                                                f"anchor_yaw={anchor_yaw_deg:.2f} "
                                                f"anchor_reverse_yaw={normalize_angle(anchor_yaw_deg + 180.0):.2f}"
                                            )

                                    # Shepherd들의 Anchor-local 상대 위치
                                    relative_by_id = dict(
                                        zip(
                                            observation.robot_ids,
                                            observation.relative_positions,
                                        )
                                    )

                                    shepherd_positions_local = [
                                        relative_by_id[rid]
                                        for rid in captured_ids
                                        if rid in relative_by_id
                                    ]

                                    # Anchor 기준 각 로봇의 상대 위치
                                    relative_by_id = dict(
                                        zip(
                                            observation.robot_ids,
                                            observation.relative_positions,
                                        )
                                    )

                                    # # Anchor와 직접 통신하는 Hop 0 로봇을
                                    # # LiDAR 통로 방향 측정 기준점으로 사용
                                    # reference_shepherd_local = relative_by_id.get(
                                                            # )

                                    # # 기존 평균 복귀 방향을 Anchor-local 좌표계로 변환
                                    # average_return_direction_local = (
                                    #     group_return_direction.rotate(-anchor_yaw_deg)
                                    # )

                                    # wall_debug = {}

                                    # corridor_axis_local = estimate_shepherd_corridor_axis(
                                    #     observation.lidar_scan,
                                    #     reference_shepherd_local,
                                    #     average_return_direction_local,
                                    #     backtrack_required_width,
                                    #     debug_out=wall_debug,
                                    # )

                                    # 1. 모집된 Shepherd들의 Anchor-local 위치 수집
                                    shepherd_positions_local = {
                                        rid: relative_by_id[rid]
                                        for rid in captured_ids
                                        if rid in relative_by_id
                                    }

                                    # 2. 집단 평균 복귀 방향을 Anchor-local 좌표계로 변환
                                    average_return_direction_local = (
                                        group_return_direction.rotate(-anchor_yaw_deg)
                                    )

                                    # 3. 1-Hop Shepherd 중 LiDAR 관측 품질이 가장 좋은 로봇 선택
                                    reference_id, corridor_axis_local, wall_debug = (
                                        select_best_shepherd_lidar_reference(
                                            scan=observation.lidar_scan,
                                            shepherd_positions_local=shepherd_positions_local,
                                            average_return_direction_local=average_return_direction_local,
                                            corridor_width=backtrack_required_width,
                                            comm_range=environment.COMM_RANGE,
                                            visibility_margin=2.0 * environment.ROBOT_RADIUS,
                                        )
                                    )

                                    # 관측 순간의 Anchor 위치·방향으로 화면 좌표 변환
                                    for side in ("left", "right"):
                                        debug_wall_world[side] = [
                                            anchor.position + point.rotate(anchor_yaw_deg)
                                            for point in wall_debug.get(side, [])
                                        ]

                                    if corridor_axis_local is None:
                                        if ENABLE_SIMULATION_VERBOSE_LOG:
                                            print("[ShepherdCorridorAxis] status=NOT_AVAILABLE")

                                    else:
                                        # Anchor-local 방향을 시뮬레이터 공통 방향 기준으로 변환
                                        corridor_axis_world = corridor_axis_local.rotate(
                                            anchor_yaw_deg
                                        )

                                        local_axis_yaw = math.degrees(
                                            math.atan2(
                                                corridor_axis_local.y,
                                                corridor_axis_local.x,
                                            )
                                        )

                                        world_axis_yaw = math.degrees(
                                            math.atan2(
                                                corridor_axis_world.y,
                                                corridor_axis_world.x,
                                            )
                                        )

                                        if ENABLE_SIMULATION_VERBOSE_LOG:
                                            print(
                                                "[CorridorAxisTransform] "
                                                f"anchor_yaw={anchor_yaw_deg:.2f} "
                                                f"local_axis={local_axis_yaw:.2f} "
                                                f"world_axis={world_axis_yaw:.2f}"
                                            )

                                        local_axis_yaw = math.degrees(
                                            math.atan2(
                                                corridor_axis_local.y,
                                                corridor_axis_local.x,
                                            )
                                        )

                                        world_axis_yaw = math.degrees(
                                            math.atan2(
                                                corridor_axis_world.y,
                                                corridor_axis_world.x,
                                            )
                                        )

                                        if ENABLE_SIMULATION_VERBOSE_LOG:
                                            print(
                                                "[CorridorAxisTransform] "
                                                f"anchor_yaw={anchor_yaw_deg:.2f} "
                                                f"local_axis={local_axis_yaw:.2f} "
                                                f"world_axis={world_axis_yaw:.2f}"
                                            )

                                        # 기존에 추가한 함수 사용
                                        final_return_direction = select_corridor_return_direction(
                                            group_return_direction,
                                            corridor_axis_world,
                                        )

                                        # 추정된 복귀 벡터를 각도(degree)로 변환
                                        if final_return_direction is not None:
                                            if final_return_direction.length_squared() > 1e-12:
                                                estimated_backtrack_yaw_deg = normalize_angle(
                                                    math.degrees(
                                                        math.atan2(
                                                            final_return_direction.y,
                                                            final_return_direction.x,
                                                        )
                                                    )
                                                )

                                                simulation_event(
                                                    "[EstimatedBacktrackYaw] "
                                                    f"branch={active_branch_id} "
                                                    f"yaw={estimated_backtrack_yaw_deg:.2f}"
                                                )

                                        if final_return_direction is None:
                                            if ENABLE_SIMULATION_VERBOSE_LOG:
                                                print("[ShepherdCorridorReturn] status=AMBIGUOUS")

                                        else:
                                            final_return_yaw = math.degrees(
                                                math.atan2(
                                                    final_return_direction.y,
                                                    final_return_direction.x,
                                                )
                                            )

                                            # 검증 전용: LiDAR 결합 복귀 방향과 실제 Junction 방향 비교
                                            true_junction = pygame.Vector2(
                                                environment.junction_rect.center
                                            )

                                            group_center = sum(
                                                (robots_by_id[rid].position for rid in captured_ids),
                                                pygame.Vector2()
                                            ) / len(captured_ids)

                                            true_return_vector = true_junction - group_center

                                            if true_return_vector.length() > 1e-6:
                                                true_yaw = math.degrees(
                                                    math.atan2(
                                                        true_return_vector.y,
                                                        true_return_vector.x,
                                                    )
                                                )

                                                error = abs(
                                                    (final_return_yaw - true_yaw + 180) % 360 - 180
                                                )

                                                if ENABLE_SIMULATION_VERBOSE_LOG:
                                                    print(
                                                        "[FusedDirectionValidation] "
                                                        f"branch={active_branch_id} "
                                                        f"fused_yaw={final_return_yaw:.2f} "
                                                        f"ground_truth={true_yaw:.2f} "
                                                        f"error={error:.2f}"
                                                    )

                                            if ENABLE_SIMULATION_VERBOSE_LOG:
                                                print(
                                                    "[ShepherdCorridorReturn] "
                                                    f"branch={active_branch_id} "
                                                    f"average_yaw={computed_yaw:.2f} "
                                                    f"final_yaw={final_return_yaw:.2f}"
                                                )


                                # 6-3-6. 현재 Anchor heading의 반대 방향을 Junction 복귀 방향으로 설정
                                # backtrack_push_yaw_deg = normalize_angle(anchor_yaw_deg + 180.0)
                                # anchor_yaw_deg = backtrack_push_yaw_deg
                                    if ENABLE_SIMULATION_VERBOSE_LOG:
                                        print(
                                            "[DirectionComparison] "
                                            f"computed={computed_yaw:.2f} "
                                            f"current_push=-90.00 "
                                            f"difference={abs((computed_yaw + 90 + 180) % 360 - 180):.2f}"
                                        )
                                
                                # LiDAR 기반 복귀 방향 추정이 성공한 경우에만 PUSH 허용
                                if estimated_backtrack_yaw_deg is None:
                                    simulation_event(
                                        "[BacktrackDirectionUnavailable] "
                                        f"branch={active_branch_id} "
                                        "PUSH_BLOCKED=True"
                                    )
                                    raise RuntimeError(
                                        "Backtracking direction unavailable. PUSH not started."
                                    )

                                backtrack_push_yaw_deg = estimated_backtrack_yaw_deg

                                simulation_event(
                                    "[BacktrackDirectionApplied] "
                                    f"branch={active_branch_id} "
                                    f"source=ESTIMATED "
                                    f"yaw={backtrack_push_yaw_deg:.2f}"
                                )

                                # 6-3-7. 실제 Pressure Push 전에 wall/collision recovery 단계 수행
                                # Shepherd는 강체 Wall Detach 없이 개별 PUSH 시작
                                backtrack_wall_detach_resume_mode = "PRESSURE_PUSH"
                                anchor_motion_mode = "BACKTRACK_HEADING_ALIGN"

                                simulation_event(
                                    "[BacktrackingTopologyCaptured] "
                                    f"branch={active_branch_id} reason={backtrack_trigger_reason} "
                                    f"root=ANCHOR selected_k={selected_k} hop_counts={hop_counts} "
                                    f"captured={len(captured_ids)} ids={captured_ids} "
                                    f"return_yaw={backtrack_push_yaw_deg:.2f} "
                                    "topology_locked=True reformation=False"
                                )



            # [UNVERIFIED: 이전 정렬] Anchor 정지, 모의 heading 보고/명령 handshake;
            # 전원 ready 및 PUSH 수락 시 PRESSURE_PUSH. 분기 본문 Coverage 미기록.
            elif anchor_motion_mode == "BACKTRACK_HEADING_ALIGN":
                stop_anchor(anchor)
                if active_branch_id is None or backtrack_push_yaw_deg is None:
                    raise RuntimeError("Heading alignment requires an active branch and return yaw")
                heading_command_seq = update_heading_alignment_session(
                    observation, robots_by_id, active_branch_id,
                    set(backtrack_formation_ids), heading_pending_ids,
                    heading_commanded_ids, heading_ready_ids,
                    heading_command_seq_by_id, heading_target_by_id,
                    backtrack_push_yaw_deg, heading_command_seq,
                    environment.simulation_time,
                )
                if backtrack_formation_ids and backtrack_formation_ids <= heading_ready_ids:
                    # The first PUSH is authorized only after completed turns.
                    received_push = relay_backtracking_shepherd_command(
                        observation=observation, robots_by_id=robots_by_id,
                        seed_id=None, formation_ids=set(backtrack_formation_ids),
                        branch_id=active_branch_id, command="PUSH",
                    )
                    accepted_push = {
                        rid for rid in received_push
                        if robots_by_id[rid].shepherd_control_state == "PUSH"
                        and robots_by_id[rid].shepherd_mode == "PUSH"
                    }
                    if accepted_push == backtrack_formation_ids:
                        direction_by_id = {rid: backtrack_push_yaw_deg for rid in accepted_push}
                        relay_backtracking_shepherd_command(
                            observation=observation, robots_by_id=robots_by_id,
                            seed_id=None, formation_ids=set(backtrack_formation_ids),
                            branch_id=active_branch_id,
                            command="SET_TURN_DIRECTIONS",
                            turn_yaw_by_id=direction_by_id,
                        )
                        heading_pending_ids.difference_update(accepted_push)
                        anchor_motion_mode = "PRESSURE_PUSH"
                        simulation_event(f"[InitialHeadingReady] branch={active_branch_id} ids={sorted(accepted_push)}")

            # =================================================
            # 6-4. Backtracking Shepherd Wall Detach
            # Backtracking Shepherd가 Junction 방향으로 PUSH하기 전에 wall과 충돌하는지 확인하고,
            # 충돌 시 formation 전체를 좌/우로 이동시켜 전진 가능한 위치로 복구한다.
            # =================================================
            # [UNVERIFIED: 이전 rigid wall detach] 그룹 횡이동으로 벽 이탈 후
            # 저장된 resume mode로 전환한다. 현재 이 mode 진입 할당은 미확인이다.
            elif anchor_motion_mode == "BACKTRACK_WALL_DETACH":

                # Junction 복귀 방향이 설정되지 않은 경우 실행 불가
                if backtrack_push_yaw_deg is None:
                    raise RuntimeError("BACKTRACK_WALL_DETACH without return heading.")

                # Wall detach 동안 Anchor는 정지
                stop_anchor(anchor)

                # Shepherd formation 전체의 전진 가능 여부 확인
                # 막혀 있으면 topology를 유지한 채 LEFT/RIGHT 방향으로 함께 이동
                detach_ready, detach_blocked_ids, detach_direction = detach_backtracking_shepherd_group_step(
                    observation, backtrack_chain_order, robots_by_id,
                    backtrack_push_yaw_deg, substep_dt, backtrack_wall_detach_direction,
                )

                # 6-4-1. Detach가 시작되면 처음 선택한 LEFT/RIGHT 방향을 episode 동안 유지
                if backtrack_wall_detach_direction is None and detach_direction in ("LEFT", "RIGHT"):
                    backtrack_wall_detach_direction = detach_direction

                # 6-4-2. 모든 Shepherd가 Junction 방향으로 다시 전진 가능하면 detach 종료
                if detach_ready:
                    next_mode = backtrack_wall_detach_resume_mode

                    # Detach 방향을 초기화하여 다음 wall contact에서는 방향을 새로 선택
                    backtrack_wall_detach_direction = None
                    anchor_motion_mode = next_mode

                    simulation_event(
                        "[BacktrackWallDetachComplete] "
                        f"branch={active_branch_id} count={len(backtrack_formation_ids)} "
                        f"resume={next_mode} forward_ready=True"
                    )

                else:
                    # 아직 막힌 Shepherd가 있으면 같은 방향으로 wall detach 계속 수행
                    if ENABLE_SIMULATION_VERBOSE_LOG:
                        role_debug(
                            "backtrack-wall-detach-progress",
                            "[BacktrackWallDetachProgress] "
                            f"branch={active_branch_id} blocked_ids={sorted(detach_blocked_ids)} "
                            f"direction={detach_direction}",
                        )


            # =================================================
            # 6-5. Pressure Push
            # Backtracking Shepherd formation이 Junction 복귀 방향으로 이동하며 NORMAL을 물리적으로 밀어낸다.
            # NORMAL에는 별도 Backtracking force를 주지 않고 기존 SPH만 적용한다.
            # =================================================
            # [UNVERIFIED: 이전 PUSH] 개별 Shepherd PUSH·접촉 및 Anchor의 기존
            # 연결 보호 추종을 수행한다. 코너면 GATHER, 역류 조건이 연속 충족되면
            # 후반 평가에서 FLOW_BACKTRACK. 현재 분산 Following과 다른 제어다.
            elif anchor_motion_mode == "PRESSURE_PUSH":

                # Junction 복귀 방향이 설정되지 않은 경우 실행 불가
                if backtrack_push_yaw_deg is None:
                    raise RuntimeError("PRESSURE_PUSH without backtrack push heading.")

                
                # 6-5-1. Shepherd 전방 장애물 확인
                pressure_wall_blockers = backtracking_forward_wall_blockers(
                    backtrack_chain_order,
                    robots_by_id,
                    backtrack_push_yaw_deg,
                    substep_dt,
                )

                # Anchor의 LiDAR 관측으로 코너 여부 판단
                pressure_corner_angle = None

                if pressure_wall_blockers:
                    pressure_corner_angle = detect_backtrack_corner(
                        observation.lidar_scan
                    )

                if pressure_corner_angle is not None:
                    # Anchor가 코너를 감지하면 방향 명령 갱신 단계 진입
                    backtrack_corner_exit_stable_count = 0
                    backtrack_corner_count += 1

                    backtrack_corner_plan = create_backtrack_corner_plan(
                        observation.lidar_scan,
                        anchor_yaw_deg,
                        backtrack_push_yaw_deg,
                        pressure_corner_angle,
                        backtrack_required_width,
                        environment.ROBOT_RADIUS,
                    )
                    corner_cohort_ids = set(backtrack_formation_ids)
                    corner_arrived_ids.clear()
                    corner_hold_ids.clear()
                    corner_heading_ready_ids.clear()
                    corner_align_command_sent = False
                    corner_staging_order.clear()

                    anchor_motion_mode = "BACKTRACK_CORNER_GATHER"

                    simulation_event(
                        "[BacktrackCornerDetected] "
                        f"source=PRESSURE_PUSH "
                        f"angle={pressure_corner_angle:.2f}"
                    )

                else:
                    # 벽에 막힌 Shepherd가 있어도
                    # 다른 Shepherd는 독립적으로 PUSH 계속
                    backtrack_contact_accelerations, moved, blocked = (
                        update_individual_shepherd_push(
                            backtrack_chain_order,
                            robots_by_id,
                            backtrack_push_yaw_deg,
                            substep_dt,
                        )
                    )

                    # Anchor가 Shepherd를 추종
                    follow_backtrack_corridor_with_comm_guard(
                        anchor,
                        robots,
                        anchor_lidar,
                        set(backtrack_formation_ids),
                        anchor_yaw_deg,
                        substep_dt,
                        return_yaw_degrees=backtrack_push_yaw_deg,
                    )

                    update_local_recovery_from_simulated_reports(
                        observation, robots_by_id, set(backtrack_formation_ids),
                        active_branch_id, substep_dt, environment.simulation_time,
                    )

                    if ENABLE_SIMULATION_VERBOSE_LOG:
                        role_debug(
                            "individual-pressure-push",
                            "[IndividualPressurePush] "
                            f"branch={active_branch_id} "
                            f"moved={moved} blocked={blocked}",
                        )



            # =================================================
            # 6-6. Flow Backtracking
            # 역방향 흐름이 형성된 뒤 기존 Backtracking Shepherd cohort를 유지한 채
            # NORMAL swarm을 밀면서 Parent Junction 방향으로 실제 복귀한다.
            # =================================================
            # [UNVERIFIED: 이전 복귀] 입구 detector가 Parent Junction을 감지하면
            # RETURN_JUNCTION_ENTRANCE, 코너면 GATHER, 아니면 PUSH·연결 보호 추종.
            # 현재 ACTIVE_BACKTRACKING에서 이 mode로 연결하는 전환은 확인되지 않았다.
            elif anchor_motion_mode == "FLOW_BACKTRACK":

                # Junction 복귀 방향이 설정되지 않은 경우 실행 불가
                if backtrack_push_yaw_deg is None:
                    raise RuntimeError("FLOW_BACKTRACK without backtrack push heading.")

                # 6-6-1. ±90° LiDAR lateral range 변화로 Parent Junction entrance 탐지
                return_entrance_reached = False
                return_left = return_right = 0.0
                return_delta_left = return_delta_right = 0.0

                # 같은 frame의 substep마다 중복 갱신하지 않고 frame당 한 번만 detector 갱신
                if substep_index == 0:
                    return_entrance_reached, return_left, return_right, return_delta_left, return_delta_right = (
                        update_junction_entrance_detector(anchor_lidar)
                    )
                    if ENABLE_SIMULATION_VERBOSE_LOG:
                        print(
                            "[ReturnJunctionProbe] "
                            f"branch={active_branch_id} L={return_left:.2f} R={return_right:.2f} "
                            f"dL={return_delta_left:.2f} dR={return_delta_right:.2f}"
                        )

                # 6-6-2. Parent Junction entrance 도착 → Anchor 정지 후 Junction 재진입 준비
                if return_entrance_reached:
                    stop_anchor(anchor)
                    return_junction_entrance_reached = True

                    # Return corridor에서 관측한 wall baseline으로 stationary Junction threshold 고정
                    freeze_stationary_threshold(anchor_lidar)
                    return_left_wall = anchor_lidar.lateral_baseline_left
                    return_right_wall = anchor_lidar.lateral_baseline_right

                    if return_left_wall is None or return_right_wall is None:
                        raise RuntimeError("Missing return corridor wall calibration.")

                    # 현재 Anchor 위치를 local origin으로 하여 들어온 Branch mouth의 좌/우 corner 저장
                    return_base_entrance_corners_local = (
                        pygame.Vector2(0.0, -return_left_wall),
                        pygame.Vector2(0.0, return_right_wall),
                    )

                    # Parent Junction center 재추정을 위한 상태 초기화
                    return_center_target_samples.clear()
                    return_locked_center_target_local = None
                    return_center_traveled_local.update(0.0, 0.0)
                    return_center_stable_count = 0
                    anchor_motion_mode = "RETURN_JUNCTION_ENTRANCE"

                    simulation_event(
                        "[ParentJunctionEntranceReached] "
                        f"branch={active_branch_id} L={return_left:.2f} R={return_right:.2f} "
                        f"dL={return_delta_left:.2f} dR={return_delta_right:.2f}"
                    )

                else:
                    # 6-6-3. 아직 Parent Junction이 아니면 return corridor의 corner 탐지
                    backtrack_corner_angle = detect_backtrack_corner(observation.lidar_scan)

                    
                    if backtrack_corner_angle is not None:
                        stop_anchor(anchor)

                        backtrack_corner_exit_stable_count = 0
                        backtrack_corner_count += 1

                        backtrack_corner_plan = create_backtrack_corner_plan(
                            observation.lidar_scan,
                            anchor_yaw_deg,
                            backtrack_push_yaw_deg,
                            backtrack_corner_angle,
                            backtrack_required_width,
                            environment.ROBOT_RADIUS,
                        )

                        corner_cohort_ids = set(backtrack_formation_ids)
                        corner_arrived_ids.clear()
                        corner_hold_ids.clear()
                        corner_heading_ready_ids.clear()
                        corner_align_command_sent = False
                        corner_staging_order.clear()

                        anchor_motion_mode = "BACKTRACK_CORNER_GATHER"

                        simulation_event(
                            "[BacktrackCornerDetected] "
                            f"branch={active_branch_id} "
                            f"corner_angle={backtrack_corner_angle:.2f} "
                            f"shepherd_count={len(backtrack_formation_ids)}"
                        )

                    else:
                        # 6-6-4. Shepherd별 개별 PUSH
                        # 벽에 막힌 Shepherd가 있더라도
                        # 나머지 Shepherd는 독립적으로 이동한다.
                        backtrack_contact_accelerations, moved, blocked = (
                            update_individual_shepherd_push(
                                backtrack_chain_order,
                                robots_by_id,
                                backtrack_push_yaw_deg,
                                substep_dt,
                            )
                        )

                        # Anchor는 Shepherd를 추종한다.
                        # 기존 Anchor 통신 보호 로직 유지
                        follow_backtrack_corridor_with_comm_guard(
                            anchor,
                            robots,
                            anchor_lidar,
                            set(backtrack_formation_ids),
                            anchor_yaw_deg,
                            substep_dt,
                            return_yaw_degrees=backtrack_push_yaw_deg,
                        )

                        # 개별 이동 결과 확인
                        update_local_recovery_from_simulated_reports(
                            observation, robots_by_id, set(backtrack_formation_ids),
                            active_branch_id, substep_dt, environment.simulation_time,
                        )

                        if ENABLE_SIMULATION_VERBOSE_LOG:
                            role_debug(
                                "individual-flow-backtrack",
                                "[IndividualFlowBacktrack] "
                                f"branch={active_branch_id} "
                                f"moved={moved} blocked={blocked}",
                            )


            # =================================================
            # 6-7. 기존 Backtracking Corner Gather
            # 이전 경로에서 Shepherd cohort의 도착·HOLD를 모으고 Anchor는 새 통로
            # 방향의 제한된 공간 확보를 시도한다. 이후 별도 heading 정렬을 수행한다.
            # =================================================
            # [UNVERIFIED: 이전 corner gathering] Anchor 기준 gate와 Shepherd 도착/
            # HOLD를 관리하며 clear_anchor_corner_entry_locally()로 공간 확보를 시도.
            # 전원 도착·HOLD면 CORNER_HEADING_ALIGN. 분기 본문 Coverage 미기록.
            elif anchor_motion_mode == "BACKTRACK_CORNER_GATHER":
                if backtrack_corner_plan is None or active_branch_id is None:
                    raise RuntimeError("CORNER_GATHER requires a plan and active branch")
                if not corner_cohort_ids:
                    raise RuntimeError("CORNER_GATHER has no Shepherd cohort")

                # The gate is a LiDAR-derived heuristic, not a global waypoint.
                # Allocate staggered waiting distances along the OLD corridor
                # to avoid placing the entire cohort at one physical point.
                corner_observation = observation
                current_positions = dict(zip(
                    corner_observation.robot_ids, corner_observation.relative_positions
                ))
                progress_by_id = {}
                lateral_by_id = {}
                for rid in corner_cohort_ids:
                    pos = current_positions.get(rid)
                    if pos is None:
                        continue
                    in_entry = (backtrack_corner_plan.anchor_displacement_local
                                + pos.rotate(anchor_yaw_deg - backtrack_corner_plan.entry_yaw_deg))
                    offset = in_entry - backtrack_corner_plan.gate_local
                    progress_by_id[rid] = offset.dot(backtrack_corner_plan.old_axis)
                    lateral_by_id[rid] = abs(offset.cross(backtrack_corner_plan.old_axis))

                if not corner_staging_order and progress_by_id:
                    corner_staging_order.extend(sorted(
                        progress_by_id, key=lambda rid: (-progress_by_id[rid], rid)
                    ))
                ordered = [rid for rid in corner_staging_order if rid in progress_by_id]
                observed_arrivals = set()
                half_room = max(0.0, 0.5 * backtrack_corner_plan.width - environment.ROBOT_RADIUS)
                for index, rid in enumerate(ordered):
                    # Stagger robots along the incoming corridor, with a
                    # radius-sized buffer at the LiDAR-estimated gate.
                    waiting_progress = -(2.0 * environment.ROBOT_RADIUS
                                         + index * 2.5 * environment.ROBOT_RADIUS)
                    if (progress_by_id[rid] >= waiting_progress
                            and lateral_by_id[rid] <= half_room
                            and current_positions[rid].length()
                            >= anchor.radius + robots_by_id[rid].radius + 1e-3):
                        observed_arrivals.add(rid)

                corner_arrived_ids.update(observed_arrivals)
                new_hold = corner_arrived_ids - corner_hold_ids
                if new_hold:
                    received_hold = relay_backtracking_shepherd_command(
                        observation=corner_observation,
                        robots_by_id=robots_by_id,
                        seed_id=None,
                        formation_ids=set(corner_cohort_ids),
                        branch_id=active_branch_id,
                        command="CORNER_HOLD",
                        target_ids=new_hold,
                    )
                    # Simulated local state acknowledgement, not a real RF ACK.
                    corner_hold_ids.update({
                        rid for rid in received_hold & new_hold
                        if robots_by_id[rid].shepherd_control_state == "CORNER_HOLD"
                    })

                # HOLD robots do not translate; only non-arrived PUSH members do.
                backtrack_contact_accelerations, corner_moved, corner_blocked = (
                    update_individual_shepherd_push(
                        backtrack_chain_order, robots_by_id,
                        backtrack_push_yaw_deg, substep_dt,
                    )
                )
                update_local_recovery_from_simulated_reports(
                    corner_observation, robots_by_id, set(corner_cohort_ids),
                    active_branch_id, substep_dt, environment.simulation_time,
                )
                # Anchor first makes room along its LiDAR-selected NEW corridor.
                # This never disables collision tests or forces Shepherd movement.
                moved_anchor, follow_reason = clear_anchor_corner_entry_locally(
                    anchor, robots, anchor_lidar, set(corner_cohort_ids),
                    anchor_yaw_deg, substep_dt, backtrack_corner_plan,
                )
                # Do NOT fall back to following Shepherds when clearance fails:
                # that could put the Anchor back into their approach corridor.
                advance_backtrack_corner_plan(
                    backtrack_corner_plan, moved_anchor, anchor_yaw_deg,
                )
                if substep_index == 0:
                    simulation_event(
                        f"[CornerGather] arrived={len(corner_arrived_ids)}/{len(corner_cohort_ids)} "
                        f"hold={len(corner_hold_ids)} moved={corner_moved} "
                        f"blocked={corner_blocked} anchor={follow_reason}"
                    )
                if (corner_cohort_ids <= corner_arrived_ids
                        and corner_cohort_ids <= corner_hold_ids):
                    # Keep the physically stationary cohort, then align yaw.
                    heading_pending_ids.clear()
                    heading_pending_ids.update(corner_cohort_ids)
                    heading_ready_ids.difference_update(corner_cohort_ids)
                    heading_commanded_ids.difference_update(corner_cohort_ids)
                    for rid in corner_cohort_ids:
                        heading_command_seq_by_id.pop(rid, None)
                        heading_target_by_id.pop(rid, None)
                    corner_heading_ready_ids.clear()
                    corner_align_command_sent = False
                    anchor_motion_mode = "BACKTRACK_CORNER_HEADING_ALIGN"
                    simulation_event(f"[CornerGatherComplete] ids={sorted(corner_cohort_ids)}")

            # [UNVERIFIED: 이전 corner heading] 전원 heading 보고와 방향/재개 명령
            # 수락이 완료되면 새 return yaw를 저장하고 FLOW_BACKTRACK으로 전환한다.
            elif anchor_motion_mode == "BACKTRACK_CORNER_HEADING_ALIGN":
                if backtrack_corner_plan is None or active_branch_id is None:
                    raise RuntimeError("CORNER_HEADING_ALIGN requires plan and active branch")
                stop_anchor(anchor)
                new_return_yaw = backtrack_corner_plan.new_yaw_deg
                heading_command_seq = update_heading_alignment_session(
                    observation, robots_by_id, active_branch_id,
                    set(corner_cohort_ids), heading_pending_ids,
                    heading_commanded_ids, heading_ready_ids,
                    heading_command_seq_by_id, heading_target_by_id,
                    new_return_yaw, heading_command_seq,
                    environment.simulation_time,
                )
                corner_heading_ready_ids.update(heading_ready_ids & corner_cohort_ids)
                if corner_cohort_ids and corner_cohort_ids <= corner_heading_ready_ids:
                    direction_by_id = {rid: new_return_yaw for rid in corner_cohort_ids}
                    received_direction = relay_backtracking_shepherd_command(
                        observation=observation, robots_by_id=robots_by_id,
                        seed_id=None, formation_ids=set(corner_cohort_ids),
                        branch_id=active_branch_id,
                        command="SET_TURN_DIRECTIONS",
                        turn_yaw_by_id=direction_by_id,
                    )
                    accepted_direction = {
                        rid for rid in received_direction
                        if robots_by_id[rid].shepherd_turn_yaw_deg == new_return_yaw
                    }
                    if accepted_direction == corner_cohort_ids:
                        received_resume = relay_backtracking_shepherd_command(
                            observation=observation, robots_by_id=robots_by_id,
                            seed_id=None, formation_ids=set(corner_cohort_ids),
                            branch_id=active_branch_id, command="RESUME_PUSH",
                        )
                        resumed = {
                            rid for rid in received_resume
                            if robots_by_id[rid].shepherd_control_state == "PUSH"
                        }
                        if resumed == corner_cohort_ids:
                            backtrack_push_yaw_deg = new_return_yaw
                            backtrack_corner_exit_stable_count = 0
                            backtrack_corner_plan = None
                            heading_pending_ids.difference_update(resumed)
                            corner_cohort_ids.clear()
                            corner_staging_order.clear()
                            corner_arrived_ids.clear()
                            corner_hold_ids.clear()
                            corner_heading_ready_ids.clear()
                            reset_junction_entrance_detector(anchor_lidar)
                            anchor_motion_mode = "FLOW_BACKTRACK"
                            simulation_event(f"[BacktrackCornerExit] branch={active_branch_id} yaw={new_return_yaw:.2f}")

            # =================================================
            # 6-8. Parent Junction Stationary Confirmation
            # Parent Junction 입구에 도착한 Anchor를 정지시키고 LiDAR로 Junction을 stationary verification한다.
            # 확인 중에도 기존 Shepherd의 Pressure Push는 유지하여 swarm의 reverse flow를 계속시킨다.
            # =================================================
            # [UNVERIFIED: 기존 Junction 복귀] 정지 scan의 지속 Opening 확인 후
            # RETURN_CENTER_ESTIMATE로 간다. 분산 active 경로에서 직접 호출되지 않는다.
            elif anchor_motion_mode == "RETURN_JUNCTION_ENTRANCE":

                # 6-8-1. Junction 입구에서 Anchor 정지
                stop_anchor(anchor)

                if backtrack_push_yaw_deg is None:
                    raise RuntimeError("RETURN_JUNCTION_ENTRANCE without push heading.")

                # 6-8-2. Anchor가 정지해 있는 동안에도 동일 Shepherd cohort의 Pressure Push 유지
                backtrack_contact_accelerations, moved, blocked = (
                    update_individual_shepherd_push(
                        backtrack_chain_order,
                        robots_by_id,
                        backtrack_push_yaw_deg,
                        substep_dt,
                    )
                )

                # 6-8-3. 정지 상태의 LiDAR 관측으로 Parent Junction 최종 확인
                if substep_index == 0 and update_stationary_junction_confirmation(anchor_lidar):
                    # Junction 확인 완료 → center 추정 단계 준비
                    return_center_target_samples.clear()
                    anchor_motion_mode = "RETURN_CENTER_ESTIMATE"

                    simulation_event(
                        "[ReturnJunctionConfirmed] "
                        f"branch={active_branch_id}"
                    )


            # =================================================
            # 6-9. Parent Junction Center Estimation
            # stationary LiDAR에서 진입 Branch와 반대편 Branch의 mouth corner를 이용해
            # Parent Junction center를 Anchor-local 좌표로 반복 추정하고 안정된 평균 위치를 고정한다.
            # =================================================
            # [UNVERIFIED] 입구/front corner로 중심 후보를 누적해 안정 목표를 잠그면
            # RETURN_CENTER_TRANSIT. Junction stack의 Parent 위치 복원이 아니다.
            elif anchor_motion_mode == "RETURN_CENTER_ESTIMATE":

                # 6-9-1. Center 추정 동안 Anchor는 정지
                stop_anchor(anchor)

                if backtrack_push_yaw_deg is None:
                    raise RuntimeError("RETURN_CENTER_ESTIMATE without push heading.")

                # Anchor가 정지해 있어도 기존 Shepherd의 Pressure Push는 계속 유지
                backtrack_contact_accelerations, moved, blocked = (
                    update_individual_shepherd_push(
                        backtrack_chain_order,
                        robots_by_id,
                        backtrack_push_yaw_deg,
                        substep_dt,
                    )
                )

                # 6-9-2. Frame당 한 번씩 Junction center 후보 추정
                if substep_index == 0 and return_base_entrance_corners_local is not None:
                    return_base_left, return_base_right = return_base_entrance_corners_local

                    # 현재 진입 Branch 반대편의 두 physical corner를 LiDAR로 검출
                    front_corners = extract_front_mouth_corners(anchor_lidar)

                    if front_corners is None:
                        candidate = None
                    else:
                        return_front_left, return_front_right = front_corners

                        # 진입측 2개 + 반대편 2개 corner로 Anchor-local Junction center 추정
                        candidate = estimate_local_junction_center(
                            return_base_left, return_base_right,
                            return_front_left, return_front_right,
                        )

                    # 6-9-3. 유효한 center를 얻지 못하면 누적 sample 초기화
                    if candidate is None:
                        return_center_target_samples.clear()
                        if ENABLE_SIMULATION_VERBOSE_LOG:
                            print("[ReturnCenterScan] center=NOT_AVAILABLE")

                    else:
                        # 이전 sample과 차이가 너무 크면 불안정한 추정으로 보고 다시 수집
                        if return_center_target_samples:
                            previous = return_center_target_samples[-1]
                            if (candidate - previous).length() > ANCHOR_TARGET_SAMPLE_TOLERANCE:
                                return_center_target_samples.clear()

                        return_center_target_samples.append(candidate.copy())

                        if ENABLE_SIMULATION_VERBOSE_LOG:
                            print(
                                "[ReturnCenterScan] "
                                f"candidate=({candidate.x:.2f},{candidate.y:.2f}) "
                                f"samples={len(return_center_target_samples)}/{ANCHOR_ENTRANCE_STATIONARY_SCANS}"
                            )

                        # 6-9-4. 충분한 수의 안정된 center sample이 모이면 평균 위치를 최종 target으로 고정
                        if len(return_center_target_samples) >= ANCHOR_ENTRANCE_STATIONARY_SCANS:
                            total = pygame.Vector2()
                            for sample in return_center_target_samples:
                                total += sample

                            return_locked_center_target_local = total / len(return_center_target_samples)

                            # Center 이동을 위한 Anchor-local odometry 초기화
                            return_center_traveled_local.update(0.0, 0.0)
                            return_center_stable_count = 0
                            anchor_motion_mode = "RETURN_CENTER_TRANSIT"

                            simulation_event(
                                "[ReturnCenterTargetLocked] "
                                f"target=({return_locked_center_target_local.x:.2f},"
                                f"{return_locked_center_target_local.y:.2f})"
                            )


            # =================================================
            # 6-10. Parent Junction Center Transit
            # 고정된 Anchor-local Junction center target까지 Anchor를 이동시키고,
            # 이동 중에도 기존 Shepherd의 Pressure Push를 유지한다.
            # =================================================
            # [UNVERIFIED] move_anchor_to_locked_center()의 실제 local odometry를
            # 누적하고 도착이 정해진 횟수만큼 지속되면 RETURN_JUNCTION_CENTERED.
            elif anchor_motion_mode == "RETURN_CENTER_TRANSIT":

                # 고정된 Junction center target이 없으면 실행 불가
                if return_locked_center_target_local is None:
                    raise RuntimeError("RETURN_CENTER_TRANSIT without locked center.")

                if backtrack_push_yaw_deg is None:
                    raise RuntimeError("RETURN_CENTER_TRANSIT without push heading.")

                # 6-10-1. Anchor가 Junction center로 이동하는 동안에도 Shepherd reverse flow 유지
                backtrack_contact_accelerations, moved, blocked = (
                    update_individual_shepherd_push(
                        backtrack_chain_order,
                        robots_by_id,
                        backtrack_push_yaw_deg,
                        substep_dt,
                    )
                )

                # 6-10-2. 고정된 Anchor-local center target을 향해 Anchor 이동
                return_centered_now, return_local_delta = move_anchor_to_locked_center(
                    anchor, return_locked_center_target_local,
                    return_center_traveled_local, anchor_yaw_deg, substep_dt,
                )

                # 실제 Anchor-local 이동량을 누적하여 target까지 남은 거리를 추적
                return_center_traveled_local += return_local_delta

                # 6-10-3. Center 도달 상태가 연속적으로 유지되는지 확인
                if return_centered_now:
                    if substep_index == 0:
                        return_center_stable_count += 1
                else:
                    return_center_stable_count = 0

                # 6-10-4. 충분한 횟수 동안 center 도달이 유지되면 Parent Junction center 복귀 완료
                if return_center_stable_count >= ANCHOR_CENTER_STABLE_SCANS:
                    stop_anchor(anchor)
                    anchor_motion_mode = "RETURN_JUNCTION_CENTERED"

                    simulation_event(
                        "[ReturnJunctionCentered] "
                        f"branch={active_branch_id} "
                        f"target=({return_locked_center_target_local.x:.2f},"
                        f"{return_locked_center_target_local.y:.2f}) "
                        f"travel=({return_center_traveled_local.x:.2f},"
                        f"{return_center_traveled_local.y:.2f})"
                    )


            # =================================================
            # 6-11. Wait for Swarm Return Preparation
            # Anchor가 Parent Junction center에 도착하면 정지하고,
            # 처음 Branch geometry를 등록했던 Junction-local 기준 heading으로 복원한 뒤
            # Backtracking swarm의 실제 Junction 복귀 완료를 기다리는 단계로 전환한다.
            # =================================================
            # [UNVERIFIED] 기준 yaw를 복원하고 WAIT_SWARM_RETURN으로 전환한다.
            elif anchor_motion_mode == "RETURN_JUNCTION_CENTERED":

                # 6-11-1. Parent Junction center에서 Anchor 정지
                stop_anchor(anchor)

                # 처음 Branch geometry 등록 시 저장한 Junction 기준 heading이 없으면 실행 불가
                if junction_reference_yaw_deg is None:
                    raise RuntimeError(
                        "RETURN_JUNCTION_CENTERED without Junction reference heading."
                    )

                # 6-11-2. Anchor heading을 처음 Branch geometry를 등록했던 Junction-local 기준으로 복원
                anchor_yaw_deg = junction_reference_yaw_deg

                # 6-11-3. Swarm 복귀 완료를 판단하기 위한 안정 count 초기화
                swarm_return_stable_count = 0

                # Anchor는 Junction center에서 대기하며 swarm의 실제 복귀 완료를 확인
                anchor_motion_mode = "WAIT_SWARM_RETURN"

                simulation_event(
                    "[WaitSwarmReturnStart] "
                    f"branch={active_branch_id}"
                )


            # =================================================
            # 6-12. Wait for Swarm Return
            # Anchor는 Parent Junction center에서 정지한 채 기다리고,
            # 기존 Backtracking Shepherd가 NORMAL을 계속 민다. 아래 완료 bool은
            # NORMAL 전체가 아닌 지정 Backtracking Shepherd의 잔류 여부에 기반한다.
            # =================================================
            # [UNVERIFIED] 기존 Shepherd PUSH를 유지하며 Branch 잔류를 검사한다.
            # branch_swarm_return_complete()의 bool은 지정 Backtracking ID 잔류가
            # 없는지에 기반한다. NORMAL 잔류 목록도 반환하지만 bool의 직접 조건은
            # 아니다. 안정 frame 조건이 되면 FINALIZE_BRANCH_RETURN으로 이동한다.
            elif anchor_motion_mode == "WAIT_SWARM_RETURN":

                # 6-12-1. Swarm 복귀를 기다리는 동안 Anchor는 Junction center에서 정지
                stop_anchor(anchor)

                if active_branch_id is None:
                    raise RuntimeError("WAIT_SWARM_RETURN without active branch.")

                if backtrack_push_yaw_deg is None:
                    raise RuntimeError("WAIT_SWARM_RETURN without push heading.")

                # 현재 탐색을 마치고 복귀 중인 ACTIVE Branch 정보
                active_branch = next(
                    branch for branch in confirmed_branches
                    if branch["id"] == active_branch_id
                )

                # 6-12-2. 기존 Backtracking Shepherd의 Pressure Push를 계속 유지하여
                # 아직 Branch 내부에 남아 있는 NORMAL을 Parent Junction 방향으로 밀어냄
                backtrack_contact_accelerations, moved, blocked = (
                    update_individual_shepherd_push(
                        backtrack_chain_order,
                        robots_by_id,
                        backtrack_push_yaw_deg,
                        substep_dt,
                    )
                )

                # 6-12-3. Frame당 한 번씩 Branch 내부 swarm의 복귀 완료 여부 확인
                if substep_index == 0:
                    swarm_return_ready, remaining_normals, remaining_backtrack = (
                        branch_swarm_return_complete(
                            observation, active_branch, robots_by_id,
                            set(backtrack_formation_ids),
                        )
                    )

                    # 복귀 완료 상태가 연속적으로 유지되는지 확인
                    if swarm_return_ready:
                        swarm_return_stable_count += 1
                    else:
                        swarm_return_stable_count = 0

                    if ENABLE_SIMULATION_VERBOSE_LOG:
                        print(
                            "[SwarmReturnCheck] "
                            f"branch={active_branch_id} "
                            f"remaining_normal={len(remaining_normals)} "
                            f"remaining_backtrack={len(remaining_backtrack)} "
                            f"stable={swarm_return_stable_count}/{SWARM_RETURN_STABLE_SCANS}"
                        )

                    # 6-12-4. Swarm 복귀가 충분한 frame 동안 안정적으로 확인되면 Branch 복귀 마무리 단계로 전환
                    if swarm_return_stable_count >= SWARM_RETURN_STABLE_SCANS:
                        anchor_motion_mode = "FINALIZE_BRANCH_RETURN"

                        simulation_event(
                            "[SwarmReturnComplete] "
                            f"branch={active_branch_id}"
                        )


            # =================================================
            # 6-13. Finalize Branch Return
            # [UNVERIFIED: 기존 복귀] 지정 Backtracking Shepherd의 잔류 판정이
            # 안정화되면 해당 집단을 해제하고 Branch를 VISITED로 기록한다.
            # =================================================
            # [UNVERIFIED] 지정 Shepherd 집단 해제 및 Branch/Marker VISITED 기록 후
            # REFORM_VISITED_BRANCH_SHEPHERD로 간다. 개별 FSM의 동적 해제와 다르다.
            elif anchor_motion_mode == "FINALIZE_BRANCH_RETURN":

                return_branch_id = (recovery.recovery_reclosure_branch_id if recovery.recovery_reclosure_authorized
                                    else active_branch_id)

                # 6-13-1. Parent Junction center에서 Anchor 정지
                stop_anchor(anchor)

                if return_branch_id is None:
                    raise RuntimeError("FINALIZE_BRANCH_RETURN without active branch.")

                # 6-13-2. 물리적 복귀에 사용한 Backtracking Shepherd를 NORMAL로 복구
                release_shepherd_group(
                    set(backtrack_formation_ids), robots_by_id
                )
                branch_states[return_branch_id]["backtrack_shepherd_ids"].clear()
                backtrack_formation_ids.clear()
                backtrack_chain_order.clear()
                backtrack_roles_active = False
                heading_reports.clear()
                heading_pending_ids.clear()
                heading_ready_ids.clear()
                heading_commanded_ids.clear()
                heading_command_seq_by_id.clear()
                heading_target_by_id.clear()
                heading_align_command_sent = False
                corner_cohort_ids.clear()
                corner_staging_order.clear()
                corner_arrived_ids.clear()
                corner_hold_ids.clear()
                corner_heading_ready_ids.clear()
                corner_align_command_sent = False
                backtrack_corner_plan = None

                # Legacy Shepherd comparison keeps its historical completion
                # point.  DMLST Recovery must instead wait for successful
                # Initial-Shepherd reclosure below before VISITED is legal.
                if not recovery.recovery_reclosure_authorized:
                    mark_branch_visited(
                        return_branch_id,
                        branch_states,
                        reason="PHYSICAL_RETURN_COMPLETE",
                    )

                simulation_event(
                    "[PhysicalReturnComplete] "
                    f"branch={return_branch_id}"
                )

                # 6-13-4. 탐색하면서 열었던 Branch 입구를 다시 Shepherd로 막을 수 있도록 상태 초기화
                prepare_branch_reclosure(branch_states[return_branch_id])
                if recovery.recovery_reclosure_authorized:
                    # Re-run the existing physical Initial Shepherd algorithm
                    # for the returning Branch and re-arm the corresponding
                    # Junction broadcast receiver state.
                    # Tree motion is released *before* formation, allowing
                    # returned NORMAL robots to be considered by the existing
                    # Initial Shepherd candidate algorithm.  Robot roles are
                    # not changed, so MARKER/previous Guards remain intact.
                    clear_finished_recovery(recovery.dmlst_runtime.context, swarm_robots, ())
                    junction_broadcast_active = True
                    junction_message_received_ids.clear()
                    simulation_event('[RecoveryReclosureStart] '
                          f'branch={return_branch_id} command=JUNCTION_CONFIRMED')

                # 6-13-5. 현재 Branch에서 사용한 Backtracking runtime 상태 초기화
                backtrack_event_valid = False
                backtrack_trigger_reason = None
                backtrack_push_yaw_deg = None
                backtrack_formation_stable_count = 0
                backtrack_reverse_stable_count = 0

                # VISITED Branch 입구의 Shepherd formation을 다시 형성하는 단계로 전환
                anchor_motion_mode = "REFORM_VISITED_BRANCH_SHEPHERD"


            # =================================================
            # 6-14. Reform Visited Branch Shepherd
            # 물리적 복귀가 완료되어 VISITED가 된 Branch의 입구에
            # Shepherd formation을 다시 형성해 해당 Branch를 물리적으로 다시 막는다.
            # =================================================
            elif anchor_motion_mode == "REFORM_VISITED_BRANCH_SHEPHERD":

                return_branch_id = (recovery.recovery_reclosure_branch_id if recovery.recovery_reclosure_authorized
                                    else active_branch_id)

                # 6-14-1. Shepherd를 다시 형성하는 동안 Anchor는 Junction center에서 정지
                stop_anchor(anchor)

                if return_branch_id is None:
                    raise RuntimeError("REFORM_VISITED_BRANCH_SHEPHERD without branch.")

                # 방금 탐색을 완료한 VISITED Branch 정보 가져오기
                active_branch = next(
                    branch for branch in confirmed_branches
                    if branch["id"] == return_branch_id
                )

                # 6-14-2. 해당 Branch 입구에 Initial Shepherd formation을 다시 형성
                resealed = form_initial_junction_shepherd_boundaries(
                    observation, robots_by_id,
                    [active_branch], branch_states, junction_message_received_ids,
                    reclosure=True,
                )

                # 6-14-3. Branch 입구가 다시 완전히 막히면 다음 DFS Branch 선택 단계로 전환
                if resealed:
                    if recovery.recovery_reclosure_authorized:
                        junction_broadcast_active = False
                        mark_branch_visited(
                            return_branch_id, branch_states,
                            reason='RECOVERY_COMPLETE_AND_RECLOSURE_COMPLETE')
                        branch_states[return_branch_id]['recovery_reclosed'] = True
                        recovery.reclosure_complete = True
                        recovery.retired = True
                        recovery = BranchRecoverySession(current_junction_id)
                        simulation_event(f'[RecoveryBranchReclosed] branch={return_branch_id}')
                    simulation_event(
                        "[VisitedBranchResealed] "
                        f"branch={return_branch_id}"
                    )

                    anchor_motion_mode = "SELECT_NEXT_BRANCH"


            # =================================================
            # 6-15. Select Next Branch
            # 초기 Guard/Marker 준비 후 첫 선택과 기존 재봉쇄 후 선택에서
            # DFS branch_order의 다음 UNVISITED Branch exploration을 준비한다.
            # =================================================
            # [CURRENT] branch_order에서 첫 UNVISITED를 골라 ACTIVE로 바꾸고 해당
            # Guard만 release, Marker 유지 후 BRANCH_ENTRY. 없으면 ROOT_COMPLETE.
            # UNVISITED가 없다는 사실만으로 모든 상태가 VISITED라고 검증하지 않는다.
            elif ready_to_select_next_branch():

                # 6-15-1. 다음 Branch를 선택하는 동안 Anchor는 Junction center에서 정지
                stop_anchor(anchor)
                confirmed_branches, branch_states = dfs_branches.junctions[current_junction_id]
                setup = dfs_branches.junction_setups[current_junction_id]
                junction_reference_yaw_deg = setup.reference_yaw_deg
                branch_order = list(setup.branch_order)

                # DFS branch_order에서 다음 UNVISITED Branch 탐색
                next_branch_id = selected_next_branch()
                next_exploration_session = (last_exploration_session_id + 1
                                            if ENABLE_DMLST_BACKTRACKING else None)
                protected_ids = frozenset(robot_recovery_owners)

                if next_branch_id is None:
                    frame = dfs_branches.current_descent(current_junction_id)
                    if frame is not None and not frame.returning and frame.blocked_reason and substep_index != 0:
                        # Leave the old sessions scheduled between radio retries.
                        stop_anchor(anchor)
                    elif frame is not None and not frame.returning:
                        parent = frame.parent_recovery
                        try:
                            if (recovery.recovery_anchor_return_phase != 'JUNCTION_CENTERED'
                                    or not recovery.recovery_jam_sequence):
                                raise ValueError('CHILD_CENTER_NOT_CONFIRMED')
                            dfs_branches.validate_child_exploration(current_junction_id, frame)
                            dfs_branches.validate_parent_link_recovery(
                                current_junction_id, parent, frame.edge.direction,
                                frame.exploration_session_id, anchor.robot_id, preparing=True)
                            resolve_dmlst_root_marker(
                                dfs_branches.junctions[parent.junction_id][1], frame.edge.direction,
                                robots, anchor.robot_id, parent_link=True)
                            transfer = prepare_parent_transfer(
                                current_junction_id, parent, branch_states, active_recovery_sessions,
                                completed_recovery_sessions, swarm_robots, robots_by_id,
                                now=environment.simulation_time, comm_range=environment.COMM_RANGE,
                                timeout=DMLST_MESSAGE_TIMEOUT, line_of_sight=_marker_sensor_line_of_sight)
                        except ValueError as exc:
                            if frame.blocked_reason != str(exc):
                                frame.blocked_reason = str(exc)
                                simulation_event(f'[ParentRecoveryBlocked] child={current_junction_id} '
                                                 f'parent={frame.edge.source_junction_id} '
                                                 f'branch={frame.edge.direction} reason={exc}')
                        else:
                            setup.locally_explored = True
                            setup.departure_offset = recovery.junction_handoff.center_shift.rotate(
                                junction_reference_yaw_deg)
                            if recovery.junction_handoff.acknowledged:
                                recovery.junction_handoff.departed = True
                            frame.returning = True
                            recovery = parent
                            active_branch_id = frame.edge.direction
                            dmlst_exploration_session_id = frame.exploration_session_id
                            anchor_yaw_deg = frame.approach_yaw_deg
                            begin_branch_backtracking('PARENT_LINK', transfer=transfer)
                    elif current_junction_id != dfs_branches.root_junction_id:
                        anchor_motion_mode = 'JUNCTION_DISCOVERY_FAILED'
                        simulation_event(f'[ParentRecoveryBlocked] child={current_junction_id} reason=MISSING_DFS_FRAME')
                        print(f'[ParentJunctionReturnFailed] junction={current_junction_id} reason=MISSING_DFS_FRAME')
                    elif use_global_recovery:
                        if not dfs_branches.root_exploration_finished(current_junction_id):
                            anchor_motion_mode = 'JUNCTION_DISCOVERY_FAILED'
                            print('[RootDFSBlocked] reason=UNFINISHED_DISCOVERED_JUNCTION')
                        else:
                            setup.locally_explored = True
                            anchor_motion_mode = "ROOT_WAIT_INITIAL_BOUNDARIES"
                    elif ENABLE_CENTRALIZED_BFS_RECOVERY and not all_recovery_branches_reclosed(branch_states):
                        anchor_motion_mode = "ROOT_WAIT_RECOVERY_COMPLETE"
                        simulation_event("[RootDFSWaiting] reason=RECOVERY_RECLOSURE_PENDING")
                    else:
                        anchor_motion_mode = "ROOT_COMPLETE"
                        simulation_event("[RootDFSComplete]")

                elif (open_next_recovery_branch(next_branch_id, branch_states, robots_by_id,
                                                recovery.bfs_runtime, next_exploration_session,
                                                protected_ids=protected_ids)
                      if recovery.junction_handoff.acknowledged else open_selected_branch(
                          next_branch_id, branch_states, robots_by_id,
                          exploration_session_id=next_exploration_session, protected_ids=protected_ids)):
                    if recovery.junction_handoff.acknowledged:
                        recovery.recovery_next_opened_branch = next_branch_id
                        recovery.junction_handoff.departed = True
                        departing_recovery = recovery
                        if not use_boundary_motion_start and not recovery.dmlst_recovery_runtime_active:
                            legacy_recovery_to_start = recovery
                        if not departing_recovery.recovery_complete:
                            continuation = ('RECOVERY_MOTION' if departing_recovery.dmlst_recovery_runtime_active
                                            else 'WAITING_FOR_MOTION' if departing_recovery.initial_boundary_created
                                            else 'STATIC_BOUNDARY_FORMATION')
                            log_branch_recovery_event(
                                departing_recovery, environment.simulation_time, 'PriorBranchRecoveryContinued',
                                state=continuation, details=f'next_branch={next_branch_id}')
                    recovery = BranchRecoverySession(
                        current_junction_id,
                        branch_state=branch_states[next_branch_id],
                        branch_geometry=next(branch for branch in confirmed_branches
                                             if branch['id'] == next_branch_id),
                        junction_reference_yaw_deg=junction_reference_yaw_deg,
                        opened_guard_ids=frozenset(branch_states[next_branch_id]['initial_shepherd_ids']),
                    )
                    distributed_backtracking_phase = None
                    active_branch_id = next_branch_id
                    select_runtime_branch(active_branch_id, branch_states)
                    if ENABLE_CENTRALIZED_BFS_RECOVERY:
                        dfs_branches.record_branch_entry(recovery.junction_id, active_branch_id)
                    # Match the session stamped at Guard release and retain
                    # the corresponding former-Shepherd seeds.
                    if ENABLE_DMLST_BACKTRACKING:
                        last_exploration_session_id = next_exploration_session
                        dmlst_exploration_session_id = next_exploration_session
                        invalidate_former_initial_shepherd_seeds(
                            robot for robot in swarm_robots
                            if robot.robot_id not in protected_ids
                            and (getattr(robot, "initial_shepherd_session_id", None) != dmlst_exploration_session_id
                                 or getattr(robot, "initial_shepherd_branch_id", None) != active_branch_id))
                    # Filter Formation is deliberately deferred until this
                    # Branch's Marker is reached during Recovery marking.
                    # Exploration must not create a Filter cohort or motion
                    # hold: ordinary SPH exploration remains untouched.
                    if ENABLE_RECOVERY_FILTER:
                        recovery_filter_epoch += 1
                        marker = robots_by_id.get(branch_states[active_branch_id]['marker_id'])
                        if marker is None:
                            raise RuntimeError('selected Branch Marker is missing for Recovery Filter')
                        recovery.recovery_filter_context = RecoveryFilterContext(
                            branch_id=active_branch_id,
                            # Share the DFS exploration identity with the
                            # later DMLST context; Recovery session binding is
                            # deferred until a concrete backtracking trigger.
                            exploration_session_id=dmlst_exploration_session_id,
                            recovery_session_id=recovery_filter_epoch,
                            filter_epoch=recovery_filter_epoch,
                            root_marker_id=marker.robot_id,
                            anchor_id=anchor.robot_id,
                        )

                    active_branch = next(
                        branch for branch in confirmed_branches
                        if branch["id"] == active_branch_id
                    )

                    if junction_reference_yaw_deg is None:
                        raise RuntimeError("Missing Junction reference heading.")

                    # 6-15-4. Junction 기준 heading + 선택 Branch의 상대 angle로 새 탐색 heading 설정
                    relative_turn_deg = active_branch["center_angle"]
                    dmlst_observation_yaw = anchor_yaw_deg
                    anchor_yaw_deg = normalize_angle(
                        junction_reference_yaw_deg + relative_turn_deg
                    )
                    if ENABLE_DMLST_BACKTRACKING:
                        dmlst_marker_offsets.clear()
                        marker = robots_by_id.get(branch_states[active_branch_id].get('marker_id'))
                        dmlst_marker_axis_offset = (normalize_angle(anchor_yaw_deg - marker.heading_deg)
                                                    if marker is not None else None)
                        dmlst_mouth_offset_local = None
                        if marker is not None:
                            marker_local = next((p for rid, p in zip(observation.robot_ids,
                                observation.relative_positions) if rid == marker.robot_id), None)
                            if marker_local is not None:
                                marker_reference = marker_local.rotate(
                                    dmlst_observation_yaw - junction_reference_yaw_deg)
                                dmlst_mouth_offset_local = (active_branch['entrance_midpoint']
                                    - marker_reference).rotate(-relative_turn_deg)
                        if ENABLE_SIMULATION_VERBOSE_LOG:
                            print(f'[DMLSTMembershipGeometry] branch={active_branch_id} '
                                  f'mouth_calibrated={dmlst_mouth_offset_local is not None}')

                    # Branch corridor 내부로 진입하기 위한 목표 거리 설정 및 odometry 초기화
                    anchor_branch_entry_target = (
                        active_branch["entrance_midpoint"].length()
                        + ANCHOR_BRANCH_ENTRY_MARGIN
                    )
                    anchor_branch_entry_traveled = (
                        departing_recovery.junction_handoff.center_shift.length() if departing_recovery else 0.0)
                    branch_explore_traveled = 0.0

                    # 6-15-5. 새로운 Branch 탐색을 위해 이전 Branch의 runtime 상태 초기화
                    origin_marker_cleared = False
                    detected_marker_id = None
                    dead_end_stable_count = 0
                    dead_end_wall_reference = None
                    dead_end_diagnostic_state = None
                    recovery_initial_anchor_stop_position = None
                    recovery_initial_anchor_stop_heading = None
                    backtrack_event_valid = False
                    backtrack_trigger_reason = None
                    backtrack_push_yaw_deg = None
                    backtrack_required_count = 0
                    backtrack_formation_ids.clear()
                    backtrack_chain_order.clear()
                    backtrack_roles_active = False
                    heading_reports.clear()
                    heading_pending_ids.clear()
                    heading_ready_ids.clear()
                    heading_commanded_ids.clear()
                    heading_command_seq_by_id.clear()
                    heading_target_by_id.clear()
                    heading_align_command_sent = False
                    corner_cohort_ids.clear()
                    corner_arrived_ids.clear()
                    corner_hold_ids.clear()
                    corner_heading_ready_ids.clear()
                    corner_align_command_sent = False
                    backtrack_corner_plan = None
                    backtrack_formation_stable_count = 0
                    backtrack_reverse_stable_count = 0
                    swarm_return_stable_count = 0

                    # Parent Junction 복귀 과정에서 사용했던 상태도 초기화
                    return_junction_entrance_reached = False
                    return_base_entrance_corners_local = None
                    return_center_target_samples.clear()
                    return_locked_center_target_local = None
                    return_center_traveled_local.update(0.0, 0.0)
                    return_center_stable_count = 0

                    # 6-15-6. 새 Branch의 입구 진입 단계부터 다시 시작
                    anchor_motion_mode = "BRANCH_ENTRY"
                    reset_junction_entrance_detector(anchor_lidar)
                    anchor_lidar.threshold_locked = False
                    previous_session_id = departing_recovery.session_id if departing_recovery is not None else None
                    log_branch_recovery_event(
                        recovery, environment.simulation_time, 'NextBranchExplorationStart',
                        state=anchor_motion_mode,
                        details=f'exploration_session={next_exploration_session} '
                                f'previous_recovery_session={previous_session_id}')

                    simulation_event(
                        "[AnchorBranchStart] "
                        f"branch={active_branch_id} "
                        f"relative_turn={relative_turn_deg:.2f} "
                        f"runtime_yaw={anchor_yaw_deg:.2f} "
                        f"entry_target={anchor_branch_entry_target:.2f}"
                    )


            # =================================================
            # 6-16. Root DFS Complete
            # 더 이상 UNVISITED Branch가 선택되지 않으면 Anchor를 정지시키고,
            # Junction-local 기준 heading으로 복원한 뒤 최종 Base 복귀 준비 단계로 전환한다.
            # =================================================
            # [UNVERIFIED: 기존 완료 경로] 기준 yaw 복원 후 FINAL_RETURN_PREP.
            elif anchor_motion_mode == "ROOT_WAIT_RECOVERY_COMPLETE":
                stop_anchor(anchor)
                if all_recovery_branches_reclosed(branch_states):
                    anchor_motion_mode = "ROOT_COMPLETE"
                    simulation_event("[RootDFSComplete]")

            elif anchor_motion_mode == "ROOT_COMPLETE":

                # 6-16-1. Root Junction DFS가 완료된 상태에서 Anchor 정지
                stop_anchor(anchor)

                if junction_reference_yaw_deg is None:
                    raise RuntimeError(
                        "ROOT_COMPLETE without Junction reference heading."
                    )

                # 6-16-2. Anchor heading을 처음 Branch geometry를 등록했던 Junction-local 기준으로 복원
                anchor_yaw_deg = junction_reference_yaw_deg

                # 6-16-3. 기존 최종 Base 복귀 준비 단계로 전환
                anchor_motion_mode = "FINAL_RETURN_PREP"


            # =================================================
            # 6-17. Final Return Preparation
            # Root DFS 완료 후 Base 최종 복귀에 사용할 Shepherd group을 선택하고,
            # 나머지 Branch의 Shepherd/Marker를 NORMAL로 해제하여 전체 swarm의 합류를 준비한다.
            # =================================================
            # [UNVERIFIED] 기존 최종 PUSH Branch를 고르고 다른 Guard/Marker를 해제해
            # FINAL_WAIT_SIDE_MERGE로 간다. 분산 active에서 도달 경로 미확인.
            elif anchor_motion_mode == "FINAL_RETURN_PREP":

                # 6-17-1. 최종 복귀 준비 동안 Anchor는 Root Junction center에서 정지
                stop_anchor(anchor)

                # 최종 Base 복귀 시 PUSH에 사용할 Branch 선택
                final_push_branch = find_final_push_branch(confirmed_branches)
                final_push_branch_id = final_push_branch["id"]

                # Final Push Branch를 제외한 나머지 side Branch 구분
                final_side_branch_ids = {
                    branch["id"] for branch in confirmed_branches
                    if branch["id"] != final_push_branch_id
                }

                # 6-17-2. 선택된 Branch의 Initial Shepherd들을 Final Push Shepherd로 전환
                final_push_ids = set(
                    branch_states[final_push_branch_id]["initial_shepherd_ids"]
                )

                for robot_id in final_push_ids:
                    robot = robots_by_id[robot_id]
                    robot.role = "SHEPHERD"
                    robot.role_branch = final_push_branch_id
                    robot.role_frozen = False
                    robot.role_frozen_position = None
                    robot.shepherd_mode = "FINAL_PUSH"

                # 6-17-3. Final Push Branch에 남아 있던 Marker도 NORMAL로 해제
                marker_id = branch_states[final_push_branch_id]["marker_id"]

                if marker_id is not None:
                    release_robot_to_normal(robots_by_id[marker_id])

                    simulation_event(
                        "[FinalMarkerReleased] "
                        f"branch={final_push_branch_id} marker_id={marker_id}"
                    )

                # 6-17-4. 나머지 side Branch의 Initial Shepherd와 Marker를 모두 NORMAL로 해제
                # 더 이상 Branch를 막을 필요가 없으므로 전체 swarm에 다시 합류시킴
                for branch_id in final_side_branch_ids:
                    state = branch_states[branch_id]

                    for robot_id in state["initial_shepherd_ids"]:
                        release_robot_to_normal(robots_by_id[robot_id])

                    marker_id = state["marker_id"]
                    if marker_id is not None:
                        release_robot_to_normal(robots_by_id[marker_id])

                # The final return releases every remaining entrance guard.
                for state in branch_states.values():
                    state["opened"] = True

                # 6-17-5. Side Branch에서 풀린 NORMAL들의 합류 안정성을 확인하기 위한 count 초기화
                final_side_merge_stable_count = 0

                # 전체 swarm 합류를 기다리는 단계로 전환
                anchor_motion_mode = "FINAL_WAIT_SIDE_MERGE"


            # =================================================
            # 6-18. Wait for Side Swarm Merge
            # Final Push를 시작하기 전에 side Branch에서 해제된 NORMAL들이
            # Branch 내부를 빠져나와 Junction swarm에 합류했는지 확인한다.
            # =================================================
            # [UNVERIFIED] side Branch의 잔류 NORMAL 없음이 안정화되면 FINAL_BASE_PUSH.
            elif anchor_motion_mode == "FINAL_WAIT_SIDE_MERGE":

                # 6-18-1. Side swarm 합류를 기다리는 동안 Anchor는 Root Junction center에서 정지
                stop_anchor(anchor)

                # Frame당 한 번씩 side Branch의 잔류 NORMAL 확인
                if substep_index == 0:
                    side_merge_ready = True

                    # 6-18-2. Final Push Branch를 제외한 모든 side Branch 검사
                    for branch_id in final_side_branch_ids:
                        side_branch = next(
                            branch for branch in confirmed_branches
                            if branch["id"] == branch_id
                        )

                        _side_return_ready, remaining_normals, _remaining_backtrack = (
                            branch_swarm_return_complete(
                                observation, side_branch, robots_by_id, set(),
                            )
                        )

                        # 하나의 side Branch라도 NORMAL이 남아 있으면 아직 합류 미완료
                        if remaining_normals:
                            side_merge_ready = False

                    # 6-18-3. 모든 side Branch가 비어 있는 상태가 연속적으로 유지되는지 확인
                    if side_merge_ready:
                        final_side_merge_stable_count += 1
                    else:
                        final_side_merge_stable_count = 0

                    # 6-18-4. Side swarm 합류가 안정적으로 확인되면 최종 Base Push 시작
                    if final_side_merge_stable_count >= FINAL_SIDE_MERGE_STABLE_SCANS:
                        final_base_return_stable_count = 0
                        anchor_motion_mode = "FINAL_BASE_PUSH"


            # =================================================
            # 6-19. Final Base Push
            # Side swarm 합류가 완료되면 Final Push Shepherd들이 swarm을 Base 방향으로 밀어 보내고,
            # swarm의 Base 복귀가 확인되면 Shepherd를 해제한 뒤 Anchor의 최종 복귀를 준비한다.
            # =================================================
            # [UNVERIFIED] 기존 Shepherd의 Base PUSH와 swarm_base_return_complete()
            # 안정화 후 Shepherd 해제 및 FINAL_ANCHOR_RETURN. 본문 Coverage 미기록.
            elif anchor_motion_mode == "FINAL_BASE_PUSH":

                # 6-19-1. Final Push 동안 Anchor는 Root Junction center에서 정지
                stop_anchor(anchor)

                if junction_reference_yaw_deg is None:
                    raise RuntimeError("FINAL_BASE_PUSH without Junction reference heading.")

                # 6-19-2. 선택된 Final Push Shepherd들을 이용해 swarm을 Base 방향으로 이동
                update_final_base_push(
                    final_push_ids, robots_by_id,
                    junction_reference_yaw_deg, substep_dt,
                )

                # 6-19-3. Frame당 한 번씩 swarm의 Base 복귀 완료 여부 확인
                if substep_index == 0:

                    if swarm_base_return_complete(observation):
                        final_base_return_stable_count += 1
                    else:
                        final_base_return_stable_count = 0

                    # 6-19-4. Base 복귀가 안정적으로 확인되면 Final Push 종료
                    if final_base_return_stable_count >= FINAL_BASE_RETURN_STABLE_SCANS:

                        # Final Push Shepherd들을 NORMAL로 복구
                        for robot_id in final_push_ids:
                            release_robot_to_normal(robots_by_id[robot_id])

                        # Anchor가 Base로 돌아갈 수 있도록 Junction 기준 heading의 반대 방향으로 회전
                        anchor_yaw_deg = normalize_angle(
                            junction_reference_yaw_deg + 180.0
                        )

                        # Anchor의 최종 복귀 odometry 초기화
                        final_anchor_return_traveled = 0.0

                        # Anchor 자신의 Base 복귀 단계로 전환
                        anchor_motion_mode = "FINAL_ANCHOR_RETURN"


            # =================================================
            # 6-20. Final Anchor Return
            # Swarm의 Base 복귀가 완료된 뒤 Anchor가 마지막으로 corridor를 따라 Base로 복귀하고,
            # 목표 복귀 거리에 도달하면 전체 Physical DFS exploration을 종료한다.
            # =================================================
            # [UNVERIFIED] corridor centering으로 실제 전진 odometry를 누적해
            # ROOT_CENTER_TO_BASE_DISTANCE 이상이면 SYSTEM_COMPLETE.
            elif anchor_motion_mode == "FINAL_ANCHOR_RETURN":

                # 6-20-1. LiDAR/local observation을 이용해 Base 방향 corridor를 따라 Anchor 이동
                final_anchor_delta = follow_corridor_locally(
                    anchor, observation, anchor_yaw_deg, substep_dt,
                )

                # 실제 Anchor-local 전진 거리만 최종 복귀 odometry에 누적
                final_anchor_return_traveled += max(
                    0.0, final_anchor_delta.x,
                )

                # 6-20-2. Root Junction center에서 Base까지의 목표 거리에 도달하면 Anchor 복귀 완료
                if final_anchor_return_traveled >= ROOT_CENTER_TO_BASE_DISTANCE:
                    stop_anchor(anchor)

                    # 기존 복귀 절차의 최종 정지 상태로 전환
                    anchor_motion_mode = "SYSTEM_COMPLETE"


            # =================================================
            # 6-21. System Complete
            # 기존 완료 절차의 최종 정지 상태. Anchor를 정지 상태로 유지하며
            # 이 분기 자체는 Main Loop의 running을 False로 바꾸지 않는다.
            # =================================================
            # [UNVERIFIED] 최종 정지 상태. 프로그램 종료 이벤트와는 별개다.
            elif anchor_motion_mode == "SYSTEM_COMPLETE":

                # 전체 탐색 완료 → Anchor를 계속 정지 상태로 유지
                stop_anchor(anchor)





            if multi_junction:
                for known in dfs_branches.junction_setups.values():
                    if known.departure_offset is not None:
                        known.departure_offset += anchor.position - anchor_substep_start_position
            parent_frame = dfs_branches.current_descent(current_junction_id)
            local_dfs_exhausted = (
                use_boundary_motion_start and find_next_recovery_exploration_branch(branch_order, branch_states) is None)
            parent_witness_needed = (local_dfs_exhausted and parent_frame is not None and not parent_frame.returning
                                     and not recovery.recovery_complete)
            if (anchor_motion_mode in ('RECOVERY_ANCHOR_RETURN', 'DMLST_RECOVERY')
                    and recovery.recovery_anchor_return_phase == 'JUNCTION_CENTERED' and recovery.recovery_jam_sequence):
                if (not use_boundary_motion_start
                        and not recovery.dmlst_recovery_runtime_active and not recovery.recovery_complete):
                    legacy_recovery_to_start = recovery
                if ENABLE_CENTRALIZED_BFS_RECOVERY and recovery.recovery_selected_branch_id is None:
                    observed_markers = {rid for rid in observation.robot_ids
                                        if robots_by_id[rid].role == 'MARKER'}
                    recovery.recovery_selected_branch_id = find_next_recovery_exploration_branch(
                        [bid for bid in branch_order if not branch_states[bid]['opened']
                         and branch_states[bid]['marker_id'] in observed_markers], branch_states)
                    if recovery.recovery_selected_branch_id is not None:
                        simulation_event(f'[RecoveryNextBranchSelected] branch={recovery.recovery_selected_branch_id} '
                              f'recovery_session={recovery.dmlst_runtime.context.session_id} '
                              f't={environment.simulation_time:.3f}')
                if local_dfs_exhausted and recovery.recovery_selected_branch_id is None and not parent_witness_needed:
                    anchor_motion_mode = 'SELECT_NEXT_BRANCH'
                else:
                    anchor_motion_mode = ('RECOVERY_ANCHOR_RETURN' if recovery.recovery_selected_branch_id is not None
                                          else 'DMLST_RECOVERY')

            if (ENABLE_CENTRALIZED_BFS_RECOVERY
                    and anchor_motion_mode in ('RECOVERY_ANCHOR_RETURN', 'DMLST_RECOVERY', 'SELECT_NEXT_BRANCH')
                    and recovery.recovery_anchor_return_phase == 'JUNCTION_CENTERED' and recovery.recovery_jam_sequence):
                witness = robots_by_id.get(recovery.junction_handoff.robot_id)
                next_branch = recovery.recovery_selected_branch_id if not recovery.junction_handoff.departed else None
                departure_pending = not recovery.junction_handoff.departed and (
                    next_branch is not None or parent_witness_needed)
                if departure_pending and recovery.junction_handoff.settled_position is None:
                    arrival_radius = recovery.recovery_center_arrival_radius
                    rotation_to_junction = anchor_yaw_deg - junction_reference_yaw_deg
                    relative_by_id = dict(zip(observation.robot_ids, observation.relative_positions))
                    eligible_witnesses = [
                        robot for robot in swarm_robots
                        if robot.role == 'NORMAL' and not getattr(robot, 'role_frozen', False)
                        and not robot.dmlst_active
                        and robot.robot_id not in recovery.bfs_runtime.active_ids
                        and robot.robot_id not in recovery.bfs_runtime.junction_approach_ids
                        and robot_recovery_owners.get(robot.robot_id) in (None, recovery.session_id)
                        # The dock controller also needs to see the Anchor locally.
                        and robot.robot_id in relative_by_id
                        and relative_by_id[robot.robot_id].length() <= min(
                            environment.COMM_RANGE, ROBOT_SENSING_RANGE)
                        and _marker_sensor_line_of_sight(anchor, robot)
                    ]
                    relative_to_center = {
                        robot.robot_id: relative_by_id[robot.robot_id].rotate(rotation_to_junction)
                        + recovery.junction_handoff.center_shift for robot in eligible_witnesses
                    }
                    nearest = min(eligible_witnesses, key=lambda robot: (
                        relative_to_center[robot.robot_id].length(), robot.robot_id), default=None)
                    # Reserve a robot diameter of usable depth outside Witness contact.
                    arrival_clearance = 3 * environment.ROBOT_RADIUS
                    # Keep the existing small staging displacement when docking is needed.
                    staging_clearance = (anchor.radius + (RECOVERY_JUNCTION_ARRIVAL_RADIUS_FACTOR - 1)
                                         * environment.ROBOT_RADIUS)
                    staging_remaining = staging_clearance - recovery.junction_handoff.center_shift.length()
                    if nearest is not None and recovery.junction_handoff.certify(
                            nearest, relative_to_center[nearest.robot_id], arrival_radius, 0.0,
                            clearance=nearest.radius + arrival_clearance):
                        witness = nearest
                        recovery.junction_handoff.robot_id = witness.robot_id
                        recovery.junction_handoff.next_broadcast_at = environment.simulation_time + substep_dt
                    elif eligible_witnesses and staging_remaining > environment.EPSILON:
                        if next_branch is None:
                            departure_angle = normalize_angle(
                                parent_frame.approach_yaw_deg + 180.0 - junction_reference_yaw_deg)
                        else:
                            departure_angle = next(branch['center_angle'] for branch in confirmed_branches
                                                   if branch['id'] == next_branch)
                        forward_local = pygame.Vector2(1, 0).rotate(
                            departure_angle - rotation_to_junction)
                        delta = integrate_anchor_local_command(
                            anchor, forward_local * min(BACKTRACK_ANCHOR_FORWARD_SPEED,
                                                        staging_remaining / substep_dt),
                            anchor_yaw_deg, substep_dt)
                        recovery.junction_handoff.center_shift += delta.rotate(rotation_to_junction)
                    elif eligible_witnesses:
                        if witness in eligible_witnesses:
                            distance = relative_to_center[witness.robot_id].length()
                            if distance < recovery.junction_handoff.closest_distance - environment.EPSILON:
                                recovery.junction_handoff.closest_distance = distance
                                recovery.junction_handoff.last_docking_progress_at = environment.simulation_time
                        if (witness not in eligible_witnesses or environment.simulation_time
                                - recovery.junction_handoff.last_docking_progress_at > 2 * DMLST_MESSAGE_TIMEOUT):
                            if witness is not None:
                                recovery.attempted_witness_ids.add(witness.robot_id)
                            candidates = [robot for robot in eligible_witnesses
                                          if robot.robot_id not in recovery.attempted_witness_ids]
                            if not candidates:
                                recovery.attempted_witness_ids.clear()
                                candidates = eligible_witnesses
                            witness = min(candidates, key=lambda robot: (
                                relative_to_center[robot.robot_id].length(), robot.robot_id))
                            recovery.junction_handoff.robot_id = witness.robot_id
                            recovery.junction_handoff.last_docking_progress_at = environment.simulation_time
                            recovery.junction_handoff.closest_distance = float('inf')
                    else:
                        recovery.junction_handoff.robot_id = None
                        if parent_witness_needed and not recovery.junction_handoff.center_shift:
                            # The centered Anchor can keep JAM active until an
                            # atomic transfer replaces every child controller.
                            anchor_motion_mode = 'SELECT_NEXT_BRANCH'

                packet = broadcast_junction_witness(recovery, robots, robots_by_id)
                if packet is not None:
                    message, deliveries = packet
                    if (departure_pending and not recovery.junction_handoff.acknowledged
                            and message in deliveries.get(anchor.robot_id, ())):
                        recovery.junction_handoff.acknowledged = True
                        anchor_motion_mode = 'SELECT_NEXT_BRANCH'
                        simulation_event(f'[RecoveryWitnessHandoff] t={environment.simulation_time:.3f} '
                              f'session={recovery.dmlst_runtime.context.session_id} '
                              f'branch={recovery.dmlst_runtime.context.branch_id} witness={witness.robot_id} '
                              f'effective_radius={recovery.junction_handoff.arrival_radius:.6f} '
                              f'center_error={recovery.junction_handoff.reference_offset.length():.6f} '
                              f'next_branch={next_branch} parent_return={parent_witness_needed}')

            if recovery.parent_link_child is not None and anchor_motion_mode.endswith('_FAILED'):
                parent_blocked(recovery, anchor_motion_mode)

            # Include registered sessions waiting for their first Boundary as well
            # as moving sessions. The Anchor has already advanced its own step.
            scheduled_sessions = list(active_recovery_sessions.values())
            if recovery.dmlst_runtime is not None and not any(session is recovery for session in scheduled_sessions):
                scheduled_sessions.append(recovery)
            if ENABLE_CENTRALIZED_BFS_RECOVERY:
                robot_recovery_owners = recovery_motion_owners(active_recovery_sessions, swarm_robots)
                for session in scheduled_sessions:
                    if session.retired:
                        continue
                    foreign_recovery_ids = frozenset(
                        rid for rid, owner in robot_recovery_owners.items() if owner != session.session_id)
                    sequence = broadcast_due_recovery_state(
                        session, anchor, swarm_robots, current_time=environment.simulation_time,
                        foreign_recovery_ids=foreign_recovery_ids)
                    if sequence is None:
                        continue
                    advance_static_boundary_formation(
                        session, anchor, swarm_robots, robots_by_id,
                        current_time=environment.simulation_time, foreign_recovery_ids=foreign_recovery_ids)
                    scope = session.recovery_boundary_context
                    if use_global_recovery and dfs_branches.awaiting_initial_boundary(
                            scope.branch_id, scope.recovery_session_id):
                        reports = relay_initial_boundary_activation(
                            anchor, swarm_robots, scope, sequence=sequence,
                            current_time=environment.simulation_time, timeout=DMLST_MESSAGE_TIMEOUT,
                            comm_range=environment.COMM_RANGE, line_of_sight=_marker_sensor_line_of_sight,
                            positions_stable=True)
                        for report in reports:
                            dfs_branches.receive_initial_boundary(
                                report, current_time=environment.simulation_time, timeout=DMLST_MESSAGE_TIMEOUT)

            if use_boundary_motion_start:
                starting_sessions = [
                    session for session in scheduled_sessions
                    if session.ready_to_start_boundary_recovery(
                        robots_by_id, current_time=environment.simulation_time)
                ]
            else:
                starting_sessions = [legacy_recovery_to_start] if legacy_recovery_to_start is not None else []

            for session in starting_sessions:
                context = session.dmlst_runtime.context
                if use_boundary_motion_start and ENABLE_SIMULATION_EVENT_LOG:
                    log_branch_recovery_event(
                        session, environment.simulation_time, 'StaticBoundaryHoldConfirmed',
                        state='PHYSICALLY_HELD', details=f'ids={sorted(session.initial_boundary_ids)}')
                for robot in swarm_robots:
                    if use_boundary_motion_start and (
                            robot.robot_id not in session.bfs_runtime.target_ids
                            or robot.robot_id in session.static_boundary_ids
                            or robot.role not in ('NORMAL', 'SHEPHERD')
                            or getattr(robot, 'role_frozen', False) or robot.recovery_boundary_static_hold
                            or robot.dmlst_session_id != context.session_id):
                        continue
                    if (getattr(robot, 'recovery_filter_formation_hold', False)
                            and getattr(robot, 'recovery_target_member', False)
                            and getattr(robot, 'recovery_target_session_id', None) == context.session_id
                            and getattr(robot, 'dmlst_active', False)
                            and (not use_boundary_motion_start
                                 or (robot.recovery_filter_hold_ready and finalized_filter_state_code(
                                     robot, session.recovery_boundary_context,
                                     completed_attempt=session.live_recovery_filter_attempt) in (1, 2)))):
                        robot.recovery_filter_formation_hold = False
                    if (getattr(robot, 'recovery_initial_shepherd_hold', False)
                            and getattr(robot, 'recovery_initial_shepherd_session_id', None) == context.session_id
                            and getattr(robot, 'dmlst_active', False)):
                        robot.recovery_initial_shepherd_hold = False
                if session is recovery:
                    distributed_backtracking_phase = BacktrackingPhase.DMLST_RECOVERY
                session.dmlst_recovery_runtime_active = True
                session.dmlst_recovery_started_at = environment.simulation_time
                if session.parent_link_child is not None:
                    session.parent_link_blocked = None
                    parent_event(session, 'ParentRecoveryReady', state='INDEPENDENT_TREE_MOTION',
                                 count=len(session.bfs_runtime.target_ids), static=len(session.static_boundary_ids))
                session.dmlst_recovery_last_progress_at = environment.simulation_time
                motion_backend = ('DYNAMIC_SPANNING_TREE' if session.bfs_runtime is not None and session.bfs_runtime.uses_constraint_tree
                                  else 'CENTRALIZED_BFS' if ENABLE_CENTRALIZED_BFS_RECOVERY else 'DYNAMIC_DMLST')
                log_branch_recovery_event(
                    session, environment.simulation_time, 'DMLSTReady', state='RECOVERY_MOTION',
                    details=f'motion={motion_backend} '
                            f'participant_scope_verified={session.dmlst_runtime.participant_scope_verified} '
                            f'experimental_unverified={session.dmlst_runtime.stage == "READY_UNVERIFIED_EXPERIMENT"}')

            # The Anchor advances one exploration at a time. Its handed-off
            # sessions continue from their own stationary Junction witnesses.
            for session in scheduled_sessions:
                if session.retired:
                    continue
                if session.junction_handoff.departed and not session.recovery_complete:
                    broadcast_junction_witness(session, robots, robots_by_id)
                robot_recovery_owners = recovery_motion_owners(active_recovery_sessions, swarm_robots)
                session.reclosure_corrections = {}
                if (ENABLE_CENTRALIZED_BFS_RECOVERY and not use_boundary_motion_start
                        and session.recovery_reclosure_authorized
                        and session.bfs_runtime is not None and session.dmlst_runtime is not None
                        and session.bfs_runtime.context == session.dmlst_runtime.context
                        and session.recovery_reclosure_branch_id == session.bfs_runtime.context.branch_id
                        and session.bfs_runtime.completion_verified(
                            session.recovery_completion_ledger,
                            participant_scope_verified=session.dmlst_runtime.participant_scope_verified)):
                    context = session.bfs_runtime.context
                    state = session.branch_state
                    session_branch_states = {context.branch_id: state}
                    marker = robots_by_id.get(context.root_id)
                    reference = robots_by_id.get(session.junction_handoff.robot_id) if session.junction_handoff.departed else anchor
                    reference_held = (reference is not None and session.junction_handoff.held(reference)
                                      if session.junction_handoff.departed else
                                      session.recovery_anchor_return_phase == 'JUNCTION_CENTERED'
                                      and not session.junction_handoff.center_shift and not anchor.velocity.length_squared())
                    if (reference_held and marker is not None and marker.role == 'MARKER'
                            and getattr(marker, 'role_frozen', False) and marker.role_branch == context.branch_id
                            and state['opened'] and state['marker_id'] == context.root_id
                            and state['visit_state'] in ('ACTIVE', 'VISITED')
                            and state['marker_state'] == 'VISITED'):
                        branch = session.branch_geometry
                        next_branch = next((branch for branch in confirmed_branches
                                            if session.junction_handoff.departed
                                            and recovery.junction_id == session.junction_id
                                            and branch['id'] == active_branch_id), None)
                        ids, positions = observe_returned_cohort(
                            reference, anchor, robots_by_id,
                            {rid for rid in session.recovery_completion_ledger.arrived_ids
                             if robot_recovery_owners.get(rid) in (None, session.session_id)
                             and (session is recovery or recovery.session_id is None
                                  or robots_by_id[rid].recovery_marking_session_id != recovery.session_id)},
                            session.junction_handoff.reference_offset if session.junction_handoff.departed else pygame.Vector2(),
                            session.junction_reference_yaw_deg, ROBOT_SENSING_RANGE,
                            observe=build_individual_observation, line_of_sight=_marker_sensor_line_of_sight)
                        cohort = reclosure_candidates(context, dict(zip(ids, positions)), robots_by_id,
                                                       branch, next_branch)
                        session.recovery_reclosure_slots, session.reclosure_corrections, row_ready = (
                            plan_initial_shepherd_reclosure(branch, cohort, robots_by_id, session.recovery_reclosure_slots))
                        ids = tuple(sorted(session.recovery_reclosure_slots))
                        junction_observation = replace(
                            observation, robot_ids=ids, relative_positions=tuple(cohort[rid] for rid in ids),
                            velocities=tuple(pygame.Vector2() for _ in ids), lidar_robot_id=reference.robot_id)
                        if substep_index == 0:
                            if ENABLE_SIMULATION_VERBOSE_LOG:
                                role_debug(f'reclosure-{context.session_id}',
                                           f'[RecoveryReclosureFormation] session={context.session_id} '
                                           f'branch={context.branch_id} candidates={len(cohort)} slots={len(ids)} '
                                           f'row_ready={row_ready} anchor_mode={anchor_motion_mode}')
                        if (row_ready
                                and all(physical_is_walkable(robots_by_id[rid].position,
                                                             robots_by_id[rid].radius, log_collision=False)
                                        for rid in ids)
                                and form_initial_junction_shepherd_boundaries(
                                    junction_observation, robots_by_id, [branch], session_branch_states, set(ids),
                                    required_cohort=set(ids), reclosure=True)):
                            state['recovery_reclosed'] = True
                            mark_branch_visited(context.branch_id, session_branch_states,
                                                reason='RECOVERY_COMPLETE_AND_RECLOSURE_COMPLETE')
                            clear_finished_recovery(
                                context, (robot for robot in swarm_robots
                                          if robot_recovery_owners.get(robot.robot_id) in (None, session.session_id)),
                                (), preserve_session_id=recovery.session_id if session is not recovery else None)
                            session.reclosure_complete = True
                            session.retired = True
                            session.reclosure_corrections.clear()
                            simulation_event(f'[RecoveryBranchReclosed] session={context.session_id} branch={context.branch_id}')
                            if session is recovery:
                                recovery = BranchRecoverySession(session.junction_id)
                                anchor_motion_mode = 'SELECT_NEXT_BRANCH'
                            continue
                if (session.dmlst_recovery_runtime_active
                        and (use_boundary_motion_start
                             or session.dmlst_recovery_started_at != environment.simulation_time)
                        and session.dmlst_runtime is not None):
                    context = session.dmlst_runtime.context
                    approach_plan_samples = None
                    if ENABLE_CENTRALIZED_BFS_RECOVERY and session.bfs_runtime is not None:
                        active = [robots_by_id[rid] for rid in sorted(
                            session.bfs_runtime.active_ids | session.bfs_runtime.junction_approach_ids)]
                    else:
                        active = [robot for robot in swarm_robots if robot.dmlst_active and
                                  (robot.dmlst_session_id, robot.dmlst_branch_id, robot.dmlst_root_id) ==
                                  (context.session_id, context.branch_id, context.root_id)]
                    # Boundary hold release is a local safety operation, not
                    # a global-completion gate.  Once this Robot has no child
                    # dependency/pending handover and retains a confirmed
                    # Parent path, it may rejoin ordinary DMLST navigation.
                    if not ENABLE_CENTRALIZED_BFS_RECOVERY and session.recovery_boundary_context is not None:
                        for robot in active:
                            if not getattr(robot, 'recovery_boundary_hold', False):
                                continue
                            dependencies_resolved = (
                                not getattr(robot, 'dmlst_confirmed_child_ids', set())
                                and not getattr(robot, 'dmlst_pending_child_ids', set())
                                and not any(record.unresolved for record in
                                            getattr(robot, 'dmlst_child_dependency_records', {}).values()))
                            handover_safe = (
                                getattr(robot, 'dmlst_outgoing_transaction', None) is None
                                and not getattr(robot, 'dmlst_handover_motion_blocked', False)
                                and getattr(robot, 'dmlst_parent_valid', False)
                                and getattr(robot, 'dmlst_parent_confirmation', None) is not None)
                            if release_recovery_boundary_hold(
                                    robot, session.recovery_boundary_context,
                                    dependencies_resolved=dependencies_resolved,
                                    handover_safe=handover_safe):
                                simulation_event(f'[RecoveryBoundaryReleased] id={robot.robot_id} '
                                      'reason=LOCAL_DEPENDENCIES_RESOLVED')
                    try:
                        if ENABLE_CENTRALIZED_BFS_RECOVERY:
                            if session.bfs_runtime is None or session.bfs_runtime.context != context:
                                raise ValueError('BFS runtime is unavailable for this Recovery session')
                            if not session.bfs_runtime.matches_completion_ledger(session.recovery_completion_ledger):
                                raise ValueError('BFS completion ledger does not match the frozen Recovery targets')
                            if not swarm_sph_prepared:
                                passage = {
                                    rid: endpoints
                                    for scheduled in active_recovery_sessions.values()
                                    if scheduled.dmlst_recovery_runtime_active and scheduled.bfs_runtime is not None
                                    for rid, endpoints in scheduled.bfs_runtime.static_passage(robots_by_id).items()
                                }
                                prepare_swarm_sph(swarm_robots, reference_density, static_passage=passage)
                                swarm_sph_prepared = True
                            approach_before = (session.bfs_runtime.junction_approach_ids
                                               if junction_approach_log_interval is not None else None)
                            approach_plan_samples = ({} if junction_approach_samples is not None else None)
                            bfs_tree, session.bfs_commands = run_centralized_bfs_recovery_round(
                                session.bfs_runtime, robots, anchor, swarm_robots,
                                boundary_context=session.recovery_boundary_context,
                                state_deliveries=session.recovery_state_deliveries,
                                current_time=environment.simulation_time, dt=substep_dt,
                                jam_deliveries={rid: tuple(packets.values())
                                                for rid, packets in session.recovery_jam_received.items()}
                                               if ((not use_boundary_motion_start or session.recovery_jam_sequence)
                                                   and (not session.junction_handoff.center_shift
                                                        or (session.junction_handoff.departed and session.junction_handoff.held(
                                                            robots_by_id[session.junction_handoff.robot_id]))))
                                               else {},
                                sph_accelerations={robot.robot_id: robot.acceleration.copy()
                                                   for robot in swarm_robots},
                                filter_attempt=session.live_recovery_filter_attempt, metrics=session.metrics,
                                witness_id=session.junction_handoff.robot_id if session.junction_handoff.departed else None,
                                completion_ledger=session.recovery_completion_ledger,
                                foreign_recovery_ids=frozenset(
                                    rid for rid, owner in robot_recovery_owners.items()
                                    if owner != context.session_id),
                                approach_diagnostics=approach_plan_samples)
                            if approach_plan_samples:
                                for rid, sample in approach_plan_samples.items():
                                    sample['branch'] = context.branch_id
                                    sample['arrival_reason'] = 'NOT_EVALUATED'
                                    sample['physics_reason'] = 'NOT_APPLIED'
                                    junction_approach_samples[context.session_id, rid] = sample
                            if approach_before is not None:
                                approaching = session.bfs_runtime.junction_approach_ids
                                for rid in sorted(approaching - approach_before):
                                    print(f'[JunctionApproachTransition] session={context.session_id} id={rid} '
                                          f't={environment.simulation_time:.6f} substep={substep_index} state=TREE_EXITED')
                                completed = session.recovery_completion_ledger.arrived_ids & approach_before
                                for rid in sorted(completed - approaching):
                                    print(f'[JunctionApproachTransition] session={context.session_id} id={rid} '
                                          f't={environment.simulation_time:.6f} substep={substep_index} state=RECOVERY_COMPLETED')
                            if (session.metrics is not None and anchor_motion_mode == 'BRANCH_EXPLORE'
                                    and active_branch_id != context.branch_id):
                                session.metrics.observe_exploration_overlap(
                                    substep_dt, moving=anchor.position != anchor_substep_start_position)
                            if substep_index == 0:
                                if ENABLE_SIMULATION_VERBOSE_LOG:
                                    print(f'[BFSRuntime] generation={bfs_tree.generation} session={context.session_id} '
                                          f'updates={session.bfs_runtime.update_count} parents={session.bfs_runtime.parent_switches} '
                                          f'roles={session.bfs_runtime.role_switches} connected={len(bfs_tree.connected_ids)} '
                                          f'disconnected={len(bfs_tree.disconnected_ids)} boundary={len(session.bfs_runtime.boundary_ids)}')
                            status = {'motion_decisions': {},
                                      'leaf_count': sum(s is BFSNodeState.LEAF for s in bfs_tree.node_state_by_id.values()),
                                      'invalid_hop_count': len(bfs_tree.disconnected_ids),
                                      'invalid_hop_ids': tuple(sorted(bfs_tree.disconnected_ids)),
                                      'root_direct_messages': (), 'handover_started': 0,
                                      'handover_started_ids': (), 'tree_state_transitions': (),
                                      'handover': {'active_outgoing': 0, 'failed_outgoing': 0}}
                        else:
                            stationary = {
                                robot.robot_id: (robot.velocity.length_squared() <= 1.0e-12
                                                 and robot.acceleration.length_squared() <= 1.0e-12)
                                for robot in active
                            }
                            direct_static_links = {}
                            for robot in active:
                                if robot.robot_id == context.root_id:
                                    direct_static_links[robot.robot_id] = True
                                    continue
                                local = build_individual_observation(
                                    robot, (anchor, *swarm_robots), anchor, ROBOT_SENSING_RANGE)
                                parent = next((item for item in local.neighbors
                                               if item.robot_id == robot.dmlst_parent_id), None)
                                parent_robot = robots_by_id.get(robot.dmlst_parent_id)
                                direct_static_links[robot.robot_id] = bool(
                                    parent is not None and parent_robot is not None
                                    and _marker_sensor_line_of_sight(robot, parent_robot))
                            status = run_dynamic_dmlst_round(
                                robots, environment.COMM_RANGE, environment.simulation_time,
                                DMLST_MESSAGE_TIMEOUT, context.session_id, context.branch_id,
                                context.root_id, context.anchor_id,
                                stationary_verified_by_robot=stationary,
                                static_links_verified_by_robot=direct_static_links,
                                tie_break_probability=DMLST_TIE_BREAK_PROBABILITY,
                                rng=session.dmlst_rng, retry_interval=0.25,
                                transaction_timeout=10.0, max_total_retries=10,
                                navigation_command_factory=build_dmlst_mid_angle_command_factory(
                                    anchor, swarm_robots, context,
                                    recovery_state_deliveries=session.recovery_state_deliveries,
                                    boundary_context=session.recovery_boundary_context),
                                line_of_sight=_marker_sensor_line_of_sight,
                            )
                        session.dmlst_recovery_motion_decisions = status['motion_decisions']
                        root_marker = robots_by_id.get(context.root_id)
                        if ENABLE_CENTRALIZED_BFS_RECOVERY and root_marker is not None:
                            for rid in session.bfs_runtime.active_ids:
                                robot = robots_by_id[rid]
                                if (bfs_tree.node_state_by_id[rid] is not BFSNodeState.LEAF
                                        or robot.dmlst_marker_goal_reached):
                                    continue
                                local = build_individual_observation(
                                    robot, (root_marker,), anchor, ROBOT_SENSING_RANGE)
                                if (not local.neighbors or local.neighbors[0].distance
                                        > DMLST_MARKER_GOAL_RADIUS_FACTOR * environment.ROBOT_RADIUS):
                                    continue
                                parent_id = bfs_tree.parent_by_id.get(rid)
                                parent = robots_by_id.get(parent_id)
                                live_link = bool(parent is not None
                                    and parent_id in session.bfs_runtime.graph_input.connectivity_graph[rid]
                                    and _marker_sensor_line_of_sight(robot, parent))
                                eligible = check_bfs_motion_eligibility(
                                    robot, root_marker, context, session.bfs_runtime.target_ids,
                                    session.bfs_runtime.tree_graph_input, bfs_tree, link_valid=live_link,
                                    filter_context=session.live_recovery_filter_context)
                                if eligible.allowed and _marker_sensor_line_of_sight(robot, root_marker):
                                    robot.dmlst_marker_goal_reached = True
                        if root_marker is not None and not ENABLE_CENTRALIZED_BFS_RECOVERY:
                            for robot in active:
                                if robot.robot_id == context.root_id:
                                    continue
                                local = build_individual_observation(
                                    robot, (anchor, *swarm_robots), anchor, ROBOT_SENSING_RANGE)
                                root_seen = next((item for item in local.neighbors
                                                  if item.robot_id == context.root_id), None)
                                completion = evaluate_local_marker_completion(
                                    robot,
                                    direct_root_marker_visible=(root_seen is not None
                                                                and _marker_sensor_line_of_sight(robot, root_marker)),
                                    direct_root_marker_distance=(root_seen.distance
                                                                 if root_seen is not None else float('inf')),
                                    goal_radius=(DMLST_MARKER_GOAL_RADIUS_FACTOR
                                                 * environment.ROBOT_RADIUS),
                                    root_path_valid=getattr(robot, 'dmlst_dynamic_path_valid', False),
                                    mark_recovery_complete=(
                                        getattr(robot, 'conditional_recruitment_session_id', None)
                                        != context.session_id
                                    ),
                                )
                                if completion.complete and completion.reason != 'COMPLETE_RELAY':
                                    session.dmlst_recovery_last_progress_at = environment.simulation_time
                                    simulation_event(f'[DMLSTRecoveryComplete] id={robot.robot_id} '
                                          'goal=MARKER_VICINITY relay=RETAINED '
                                          'branch_return=NOT_PROVEN')
                                elif completion.marker_goal_reached and substep_index == 0:
                                    simulation_event(f'[FilterRecoveryMarkerGoal] id={robot.robot_id} '
                                          'junction_return=UNVERIFIED '
                                          'dfs_transition=BLOCKED')
                        # Arrival needs evidence from the centered Anchor or its Witness.
                        arrival_candidates = (() if use_boundary_motion_start and not session.recovery_jam_sequence
                                              else active)
                        if not arrival_candidates and approach_plan_samples:
                            for sample in approach_plan_samples.values():
                                sample['arrival_reason'] = 'WAITING_FOR_FIRST_JAM'
                        arrival_nodes = arrival_grid = None
                        for robot in arrival_candidates:
                            sample = (junction_approach_samples.get((context.session_id, robot.robot_id))
                                      if junction_approach_samples is not None else None)
                            if (robot.robot_id == context.root_id or robot.recovery_boundary_static_hold
                                    or robot.recovery_initial_shepherd_hold
                                    or getattr(robot, 'role_frozen', False)
                                    or (ENABLE_CENTRALIZED_BFS_RECOVERY
                                        and robot.recovery_junction_return_complete)):
                                if sample is not None:
                                    sample['arrival_reason'] = ('ALREADY_ARRIVED' if robot.recovery_junction_return_complete
                                                                else 'HELD_OR_FROZEN')
                                continue
                            # Arrival evaluation writes completion state only.
                            if arrival_nodes is None:
                                arrival_nodes = (anchor, *swarm_robots)
                                arrival_grid = build_observation_grid(arrival_nodes)
                            local = build_individual_observation(
                                robot, arrival_nodes, anchor, ROBOT_SENSING_RANGE, spatial_grid=arrival_grid)
                            anchor_distance = (local.anchor_relative_position.length()
                                               if local.anchor_visible
                                               and _marker_sensor_line_of_sight(robot, anchor) else float('inf'))
                            if session.junction_handoff.departed:
                                witness = robots_by_id[session.junction_handoff.robot_id]
                                witness_seen = next((peer for peer in local.neighbors
                                                     if peer.robot_id == witness.robot_id), None)
                                witness_distance = (witness_seen.distance if witness_seen is not None
                                                    and session.junction_handoff.held(witness)
                                                    and _marker_sensor_line_of_sight(robot, witness)
                                                    else float('inf'))
                                witness_messages = session.recovery_jam_received.get(robot.robot_id, {}).values()
                                witness_scope = junction_witness_scope(session)
                                arrival = evaluate_witness_arrival(
                                    robot, witness_messages,
                                    witness_relative_distance=witness_distance, witness_id=witness.robot_id,
                                    current_time=environment.simulation_time,
                                    timeout=DMLST_MESSAGE_TIMEOUT,
                                    defer_completion=ENABLE_CENTRALIZED_BFS_RECOVERY, **witness_scope)
                                if sample is not None:
                                    witness_packet = valid_witness_message(
                                        witness_messages, witness_id=witness.robot_id, **witness_scope,
                                        current_time=environment.simulation_time, timeout=DMLST_MESSAGE_TIMEOUT)
                                    sample.update(
                                        witness=witness.robot_id, witness_direct=math.isfinite(witness_distance),
                                        witness_observed=witness_seen is not None,
                                        witness_held=session.junction_handoff.held(witness),
                                        witness_distance=witness_seen.distance if witness_seen is not None else None,
                                        witness_message_valid=witness_packet is not None,
                                        witness_arrival_radius=session.junction_handoff.arrival_radius,
                                        witness_packet_radius=(witness_packet.junction_arrival_radius
                                                               if witness_packet is not None else None))
                            else:
                                arrival = evaluate_local_junction_arrival(
                                    robot, (session.recovery_jam_received.get(robot.robot_id, {}).values()
                                            if not session.junction_handoff.center_shift else ()),
                                    current_time=environment.simulation_time,
                                    timeout=DMLST_MESSAGE_TIMEOUT, anchor_id=anchor.robot_id,
                                    marker_id=context.root_id, branch_id=context.branch_id,
                                    filter_epoch=session.live_recovery_filter_context.filter_epoch,
                                    exploration_session_id=session.live_recovery_marking_context.exploration_session_id,
                                    recovery_session_id=context.session_id,
                                    anchor_relative_distance=anchor_distance,
                                    defer_completion=ENABLE_CENTRALIZED_BFS_RECOVERY)
                                if sample is not None:
                                    sample.update(witness=None, anchor_distance=(anchor_distance
                                                  if math.isfinite(anchor_distance) else None))
                            if sample is not None:
                                sample['arrival_reason'] = arrival.reason
                            if arrival.arrived:
                                if ENABLE_CENTRALIZED_BFS_RECOVERY or substep_index == 0:
                                    simulation_event(f'[RecoveryJunctionArrived] id={robot.robot_id} '
                                          f'jam_sender={arrival.jam_sender_id}')
                                if (junction_approach_log_interval is not None and session.bfs_runtime is not None
                                        and robot.robot_id in session.bfs_runtime.junction_approach_ids):
                                    print(f'[JunctionApproachTransition] session={context.session_id} id={robot.robot_id} '
                                          f't={environment.simulation_time:.6f} substep={substep_index} state=ARRIVAL_CONFIRMED')

                        # The legacy distributed backend relays arrivals to the
                        # Root. BFS commits directly observed arrivals when the
                        # target's safe Tree exit has also been verified.
                        status_outgoing = {}
                        for robot in (() if ENABLE_CENTRALIZED_BFS_RECOVERY else active):
                            outgoing = []
                            if not (getattr(robot, 'recovery_target_member', False)
                                    and getattr(robot, 'recovery_target_session_id', None) == context.session_id):
                                pass
                            else:
                                status_code = (RecoveryStatusCode.JUNCTION_ARRIVED
                                               if getattr(robot, 'dmlst_junction_return_complete', False)
                                               else (RecoveryStatusCode.MARKER_REACHED
                                                     if getattr(robot, 'dmlst_marker_goal_reached', False)
                                                     else RecoveryStatusCode.IN_PROGRESS))
                                outgoing.append(build_recovery_broadcast(
                                    sender_id=robot.robot_id, anchor_id=anchor.robot_id,
                                    marker_id=context.root_id, branch_id=context.branch_id,
                                    exploration_session_id=session.live_recovery_marking_context.exploration_session_id,
                                    recovery_session_id=context.session_id,
                                    filter_epoch=session.live_recovery_filter_context.filter_epoch,
                                    sequence=robot.recovery_status_sequence,
                                    timestamp=environment.simulation_time,
                                    message_type=RecoveryMessageType.RECOVERY_STATUS,
                                    filter_hop=None, recruitment_hop=None, recovery_hop=None,
                                    rmm_received=False, origin_sender_id=robot.robot_id,
                                    target_member=True, recovery_status=status_code))
                                robot.recovery_status_sequence += 1
                            # Forward every locally retained target report as
                            # its own fixed-size packet.  ``origin_sender_id``
                            # makes this a set union rather than a count, so a
                            # changed Parent cannot duplicate or erase it.
                            for report in session.recovery_status_received.get(robot.robot_id, {}).values():
                                if (report.message_type is not RecoveryMessageType.RECOVERY_STATUS
                                        or report.recovery_status is not RecoveryStatusCode.JUNCTION_ARRIVED):
                                    continue
                                origin = (report.origin_sender_id if report.origin_sender_id is not None
                                          else report.sender_id)
                                if origin == robot.robot_id:
                                    continue
                                outgoing.append(build_recovery_broadcast(
                                    sender_id=robot.robot_id, anchor_id=anchor.robot_id,
                                    marker_id=context.root_id, branch_id=context.branch_id,
                                    exploration_session_id=session.live_recovery_marking_context.exploration_session_id,
                                    recovery_session_id=context.session_id,
                                    filter_epoch=session.live_recovery_filter_context.filter_epoch,
                                    sequence=robot.recovery_status_sequence,
                                    timestamp=environment.simulation_time,
                                    message_type=RecoveryMessageType.RECOVERY_STATUS,
                                    filter_hop=None, recruitment_hop=None, recovery_hop=None,
                                    rmm_received=False, origin_sender_id=origin,
                                    target_member=True,
                                    recovery_status=RecoveryStatusCode.JUNCTION_ARRIVED))
                                robot.recovery_status_sequence += 1
                            if outgoing:
                                status_outgoing[robot.robot_id] = tuple(outgoing)
                        status_deliveries = relay_recovery_broadcast_round(
                            (anchor, *swarm_robots), status_outgoing, environment.COMM_RANGE,
                            environment.simulation_time, DMLST_MESSAGE_TIMEOUT,
                            line_of_sight=_marker_sensor_line_of_sight,
                            anchor_id=anchor.robot_id, marker_id=context.root_id,
                            branch_id=context.branch_id, filter_epoch=session.live_recovery_filter_context.filter_epoch,
                            exploration_session_id=session.live_recovery_marking_context.exploration_session_id,
                            recovery_session_id=context.session_id,
                            received_messages_by_robot=session.recovery_status_received,
                            positions_stable=True) if status_outgoing else {}
                        if session.recovery_completion_ledger is not None and not ENABLE_CENTRALIZED_BFS_RECOVERY:
                            root_reports = status_deliveries.get(context.root_id, ())
                            for report in root_reports:
                                session.recovery_completion_ledger.record(
                                    (report.origin_sender_id if report.origin_sender_id is not None
                                     else report.sender_id), session_id=report.recovery_session_id,
                                    junction_arrived=(report.recovery_status
                                                      is RecoveryStatusCode.JUNCTION_ARRIVED))
                        if ENABLE_CENTRALIZED_BFS_RECOVERY:
                            safe_tree_exit = session.bfs_runtime.tree_exit_complete
                            completion_gate = session.bfs_runtime.completion_verified(
                                session.recovery_completion_ledger,
                                participant_scope_verified=session.dmlst_runtime.participant_scope_verified)
                            recovery_root_valid = (root_marker is not None
                                                   and root_marker.role == 'MARKER'
                                                   and root_marker.role_branch == context.branch_id
                                                   and getattr(root_marker, 'role_frozen', False)
                                                   and session.branch_state['marker_id'] == context.root_id)
                        else:
                            recovery_root_valid = True
                            completion_gate = (session.recovery_completion_ledger is not None
                                               and session.recovery_completion_ledger.completion_verified(
                                                   participant_scope_verified=session.dmlst_runtime.participant_scope_verified))
                            safe_tree_exit = all(
                                getattr(robot, 'dmlst_outgoing_transaction', None) is None
                                and not getattr(robot, 'dmlst_pending_child_ids', set())
                                and not getattr(robot, 'dmlst_handover_motion_blocked', False)
                                for robot in active)
                        all_targets_returned = (
                            session.bfs_runtime.ordinary_recovery_complete(session.recovery_completion_ledger)
                            if ENABLE_CENTRALIZED_BFS_RECOVERY and ENABLE_RECOVERY_BOUNDARY_NAVIGATION
                            else safe_tree_exit and session.recovery_completion_ledger is not None
                            and session.recovery_completion_ledger.complete
                        )
                        cohort_complete = (
                            all_targets_returned and recovery_root_valid
                            and (session.parent_link_child is None or session.parent_link_ids
                                 <= session.recovery_completion_ledger.arrived_ids)
                            and session.recovery_anchor_return_phase == 'JUNCTION_CENTERED'
                            and (not session.junction_handoff.center_shift or session.junction_handoff.departed))
                        recovery_complete_verified = (
                            cohort_complete and completion_gate and not use_boundary_motion_start
                            and (not ENABLE_CENTRALIZED_BFS_RECOVERY or not ENABLE_RECOVERY_BOUNDARY_NAVIGATION
                                 or session.initial_boundary_created))
                        if cohort_complete and not session.recovery_complete:
                            session.recovery_complete = True
                            session.branch_state['recovery_complete'] = True
                            if session.parent_link_child is not None:
                                parent_event(session, 'ParentRecoveryComplete',
                                             arrived=len(session.recovery_completion_ledger.arrived_ids),
                                             static=len(session.static_boundary_ids),
                                             state='ORDINARY_RECOVERY_COMPLETE')
                            if use_boundary_motion_start:
                                session.dmlst_recovery_runtime_active = False
                                session.bfs_commands.clear()
                            log_branch_recovery_event(
                                session, environment.simulation_time, 'RecoveryCohortComplete',
                                state='ORDINARY_RECOVERY_COMPLETE')
                        if ENABLE_CENTRALIZED_BFS_RECOVERY and session.recovery_completion_ledger:
                            report_static_boundary_progress(
                                session.bfs_runtime, session.recovery_completion_ledger,
                                sequence=session.recovery_state_sequence, ordinary_complete=cohort_complete)
                            session.branch_state.update(
                                initial_boundary_ids=session.initial_boundary_ids,
                                initial_boundary_created=session.initial_boundary_created,
                                initial_boundary_created_at=session.initial_boundary_created_at,
                                static_boundary_ids=session.static_boundary_ids,
                                static_boundary_hold_active=session.static_boundary_hold_active,
                            )
                            arrived = len(session.recovery_completion_ledger.arrived_ids)
                            target_count = len(session.bfs_runtime.target_ids)
                            if ENABLE_SIMULATION_VERBOSE_LOG:
                                role_debug(f'recovery-progress-{context.session_id}',
                                           f'[RecoveryProgress] session={context.session_id} root={context.root_id} '
                                           f'arrived={arrived} targets={target_count} unrecovered={target_count - arrived} '
                                           f'safe_tree_exit={safe_tree_exit} root_valid={recovery_root_valid} '
                                           f'participant_scope_verified={session.dmlst_runtime.participant_scope_verified} '
                                           f'completion_approved={recovery_complete_verified}')
                            if getattr(session.bfs_runtime, 'last_arrival_count', None) != arrived:
                                session.bfs_runtime.last_arrival_count = arrived
                                if session.recovery_completion_ledger.complete:
                                    simulation_event(f'[RecoveryAllTargetsArrived] session={context.session_id}')
                            if (safe_tree_exit and session.recovery_completion_ledger.complete
                                    and not session.dmlst_runtime.participant_scope_verified
                                    and not getattr(session.bfs_runtime, 'reported_unverified_scope', False)):
                                session.bfs_runtime.reported_unverified_scope = True
                                simulation_event(f'[BFSRecoveryAwaitingScope] session={context.session_id} '
                                      'all_arrived=True safe_tree_exit=True')
                        if recovery_complete_verified:
                            simulation_event(f'[RecoveryComplete] session={context.session_id}')
                            # No legacy WAIT_SWARM_RETURN/pressure-push path:
                            # the frozen target aggregate and safe tree exit
                            # are the only new-Recovery reclosure authority.
                            session.recovery_reclosure_authorized = True
                            session.recovery_reclosure_branch_id = context.branch_id
                            session.dmlst_recovery_runtime_active = False
                            if ENABLE_CENTRALIZED_BFS_RECOVERY:
                                prepare_branch_reclosure(session.branch_state)
                                simulation_event(f'[RecoveryReclosureStart] branch={context.branch_id} '
                                      f'session={context.session_id}')
                            else:
                                session.junction_handoff = JunctionHandoff()
                                anchor_motion_mode = 'FINALIZE_BRANCH_RETURN'
                            simulation_event('[RecoveryCompleteVerified] '
                                  f'session={context.session_id} targets={len(session.recovery_completion_ledger.target_ids)}')
                        marker_progress = marker_completion_progress(
                            participant_scope_verified=session.dmlst_runtime.participant_scope_verified,
                            direct_messages=status['root_direct_messages'])
                        report = (status['leaf_count'], status['invalid_hop_count'],
                                  status.get('invalid_hop_ids', ()),
                                  status['handover_started'],
                                  status['handover'].get('active_outgoing'),
                                  status['handover'].get('failed_outgoing'),
                                  marker_progress['state'])
                        # No transition to WAIT_SWARM_RETURN/FINALIZE_BRANCH_RETURN is
                        # permitted for the DMLST Filter route.  Those legacy
                        # modes use Shepherd pressure-push membership, not a
                        # distributed Recovery completion proof.
                        junction_progress = junction_return_progress()
                        if (not ENABLE_CENTRALIZED_BFS_RECOVERY
                                and report != session.dmlst_recovery_last_status and substep_index == 0):
                            if ENABLE_SIMULATION_VERBOSE_LOG:
                                print(f'[DMLSTDynamicRound] session={context.session_id} '
                                      f'leaf_motion={status["leaf_count"]} '
                                      f'invalid_hops={status["invalid_hop_count"]} '
                                      f'invalid_hop_ids={status.get("invalid_hop_ids", ())} '
                                      f'invalid_hop_reasons={status.get("invalid_hop_reasons", {})} '
                                      f'handover={status["handover"]} '
                                      f'completion={marker_progress} '
                                      f'junction_return={junction_progress.state} '
                                      f'missing={junction_progress.missing_requirements}')
                            session.dmlst_recovery_last_status = report
                        if status['handover_started_ids']:
                            simulation_event(f'[DMLSTParentHandover] session={context.session_id} '
                                  f'robots={status["handover_started_ids"]}')
                        for robot_id, before_state, after_state in status['tree_state_transitions']:
                            simulation_event(f'[DMLSTTreeStateTransition] id={robot_id} '
                                  f'before={before_state.value} after={after_state.value}')
                        elapsed = environment.simulation_time - session.dmlst_recovery_started_at
                        stalled = environment.simulation_time - session.dmlst_recovery_last_progress_at
                        if ENABLE_CENTRALIZED_BFS_RECOVERY and not all_targets_returned:
                            if elapsed >= DMLST_RECOVERY_TIMEOUT and not getattr(session.bfs_runtime, 'reported_boundary_timeout', False):
                                session.bfs_runtime.reported_boundary_timeout = True
                                simulation_event(f'[BFSRecoveryPending] session={context.session_id} reason=TIMEOUT')
                            if (not bfs_tree.connected_ids - {context.root_id}
                                    and not session.bfs_runtime.junction_approach_ids and session.bfs_runtime.active_ids
                                    and stalled >= DMLST_RECOVERY_STALL_TIMEOUT):
                                role_debug(f'bfs-boundary-stall-{context.session_id}',
                                           f'[BFSRecoveryPending] session={context.session_id} reason=MOTION_STALLED')
                        if (not ENABLE_CENTRALIZED_BFS_RECOVERY and not recovery_complete_verified
                                and len(active) > 1 and status['invalid_hop_count'] >= len(active) - 1):
                            session.dmlst_recovery_runtime_active = False
                            if session is not recovery:
                                session.parallel_recovery_failure = 'DMLST_RECOVERY_COMMUNICATION_FAILURE'
                            else:
                                anchor_motion_mode = 'DMLST_RECOVERY_COMMUNICATION_FAILURE'
                            print('[DMLSTConnectivityFailure] result=COMMUNICATION_FAILURE')
                        elif (not ENABLE_CENTRALIZED_BFS_RECOVERY and not recovery_complete_verified
                              and elapsed >= DMLST_RECOVERY_TIMEOUT):
                            session.dmlst_recovery_runtime_active = False
                            if session is not recovery:
                                session.parallel_recovery_failure = 'DMLST_RECOVERY_TIMEOUT'
                            else:
                                anchor_motion_mode = 'DMLST_RECOVERY_TIMEOUT'
                            print('[DMLSTRecoveryFailed] result=TIMEOUT')
                        elif (not ENABLE_CENTRALIZED_BFS_RECOVERY and not recovery_complete_verified
                              and status['leaf_count'] == 0
                              and stalled >= DMLST_RECOVERY_STALL_TIMEOUT):
                            session.dmlst_recovery_runtime_active = False
                            if session is not recovery:
                                session.parallel_recovery_failure = 'DMLST_RECOVERY_STALLED'
                            else:
                                anchor_motion_mode = 'DMLST_RECOVERY_STALLED'
                            print('[DMLSTRecoveryFailed] result=MOTION_STALLED')
                    except (ValueError, TypeError, OverflowError) as exc:
                        session.dmlst_recovery_motion_decisions = {}
                        session.dmlst_recovery_runtime_active = False
                        if use_boundary_motion_start or session is not recovery:
                            session.parallel_recovery_failure = 'DMLST_INITIALIZATION_FAILED'
                        else:
                            anchor_motion_mode = 'DMLST_INITIALIZATION_FAILED'
                        print(f'[DMLSTDynamicFailed] reason={exc}')

                if not ENABLE_CENTRALIZED_BFS_RECOVERY:
                    broadcast_due_recovery_state(
                        session, anchor, exploration_swarm, current_time=environment.simulation_time,
                        foreign_recovery_ids=frozenset(
                            rid for rid, owner in robot_recovery_owners.items()
                            if owner != session.session_id))

            # A completed cohort can release its witness once the Anchor has
            # handed off or no longer needs a Junction reference. Reclosure still
            # requires the existing independent participant-scope proof.
            for key, session in tuple(active_recovery_sessions.items()):
                if (ENABLE_CENTRALIZED_BFS_RECOVERY and ENABLE_RECOVERY_BOUNDARY_NAVIGATION
                        and not use_boundary_motion_start
                        and session is recovery and session.recovery_complete
                        and not session.recovery_reclosure_authorized and anchor_motion_mode == 'DMLST_RECOVERY'):
                    # No movers still need the Anchor. Keep the session and any
                    # static relays live when the Anchor goes back to DFS selection.
                    recovery = BranchRecoverySession(session.junction_id)
                    anchor_motion_mode = 'SELECT_NEXT_BRANCH'
                if (ENABLE_CENTRALIZED_BFS_RECOVERY and not ENABLE_RECOVERY_BOUNDARY_NAVIGATION
                        and session.recovery_complete and not session.recovery_reclosure_authorized and not session.retired
                        and (session.junction_handoff.departed
                             or (session is recovery and anchor_motion_mode == 'DMLST_RECOVERY'))):
                    clear_finished_recovery(
                        session.dmlst_runtime.context,
                        (robot for robot in swarm_robots
                         if robot_recovery_owners.get(robot.robot_id) in (None, session.session_id)),
                        (), preserve_session_id=recovery.session_id if session is not recovery else None)
                    session.dmlst_recovery_runtime_active = False
                    session.retired = True
                    if session is recovery:
                        recovery = BranchRecoverySession(session.junction_id)
                        anchor_motion_mode = 'SELECT_NEXT_BRANCH'
                if session.retired:
                    completed_recovery_sessions[key] = active_recovery_sessions.pop(key)
            robot_recovery_owners = recovery_motion_owners(active_recovery_sessions, swarm_robots)

            initial_motion_gate_modes = (
                'RECOVERY_INITIAL_RECRUITMENT',
                'RECOVERY_INITIAL_HOLD',
                'RECOVERY_INITIAL_RECRUITMENT_FAILED',
                'RECOVERY_INITIAL_HOLD_FAILED',
            )
            if anchor_motion_mode in initial_motion_gate_modes:
                # No Anchor controller is permitted after this gate.  Do not
                # repair a changed position: report the exact substep so an
                # unexpected movement path remains visible during GUI runs.
                anchor_delta = anchor.position - anchor_substep_start_position
                heading_delta = normalize_angle(anchor_yaw_deg - anchor_substep_start_heading)
                if (anchor_delta.length_squared() > 1.0e-12
                        or abs(heading_delta) > 1.0e-9):
                    print('[RecoveryInitialAnchorMotionViolation] '
                          f'mode={anchor_motion_mode} delta={anchor_delta.length():.9f} '
                          f'heading_delta={heading_delta:.9f} '
                          f'position=({anchor.position.x:.6f},{anchor.position.y:.6f})')
                stop_anchor(anchor)
                if substep_index == 0:
                    if ENABLE_SIMULATION_VERBOSE_LOG:
                        print('[RecoveryInitialAnchorHold] '
                              f'mode={anchor_motion_mode} '
                              f'position=({anchor.position.x:.6f},{anchor.position.y:.6f}) '
                              f'heading={anchor_yaw_deg:.6f} velocity={anchor.velocity.length():.9f}')
                active_dmlst = [robot.robot_id for robot in exploration_swarm
                                if getattr(robot, 'dmlst_active', False)]
                if active_dmlst:
                    print('[RecoveryInitialDMLSTViolation] '
                          f'mode={anchor_motion_mode} active_ids={active_dmlst}')

            # =================================================
            # 7. SPH Swarm Motion [CURRENT]
            # 각 physics substep에서 swarm의 밀도와 압력을 계산하고
            # NORMAL 로봇에 f_SPH = f_press + f_vis를 적용하여 실제 위치를 갱신한다.
            # 이전 PUSH 분기에서 생성된 contact acceleration이 있으면 NORMAL에 추가한다.
            # =================================================

            # Anchor는 swarm에서 제외. 고정 Marker/Guard와 Shepherd도 swarm grid와
            # 압력/점성 가속도 계산에는 포함되나 그 가속도가 모두 이동에 쓰이는 것은
            # 아니다. 개별 관측의 local density는 일반 grid 밀도와 이웃 집합이 다르다.
            if not swarm_sph_prepared:
                prepare_swarm_sph(swarm_robots, reference_density)

            # 7-3. [UNVERIFIED: 이전 PUSH] 계산된 contact acceleration이 있을 때 추가
            # 별도의 goal/backtracking force가 아니라 실제 robot-to-robot contact response
            for robot_id, contact_acceleration in backtrack_contact_accelerations.items():
                robot = robots_by_id[robot_id]

                # NORMAL에게만 Shepherd의 물리적 접촉 효과 적용
                if robot.role != "NORMAL":
                    continue

                robot.acceleration = environment.limit_vector(
                    robot.acceleration + contact_acceleration,
                    environment.MAX_ACCELERATION,
                )
                robot.filtered_acceleration.update(robot.acceleration)

            bfs_motion_counts = defaultdict(Counter)
            sph_moved_count = 0
            # 7-4. 역할에 따라 각 swarm robot의 실제 motion 처리
            sessions_by_id = {session.session_id: session for session in active_recovery_sessions.values()}
            for robot in swarm_robots:
                if robot.recovery_boundary_static_hold:
                    stop_static_boundary_motion(robot)
                    continue
                owner_id = robot_recovery_owners.get(robot.robot_id)
                motion_session = sessions_by_id.get(owner_id, recovery)
                if robot.robot_id in motion_session.reclosure_corrections:
                    apply_reclosure_slot_motion(robot, motion_session.reclosure_corrections[robot.robot_id],
                                                motion_session.junction_reference_yaw_deg, substep_dt)
                    continue
                if owner_id is not None and robot.robot_id == motion_session.junction_handoff.robot_id:
                    if motion_session.junction_handoff.settled_position is not None:
                        # Holding removes this robot's integration, with no position writes.
                        stop_anchor(robot)
                        robot.filtered_acceleration.update(0, 0)
                    else:
                        local = build_individual_observation(robot, robots, anchor, ROBOT_SENSING_RANGE)
                        toward = local.anchor_relative_position
                        if local.anchor_visible and toward is not None:
                            toward -= motion_session.junction_handoff.center_shift.rotate(
                                motion_session.junction_reference_yaw_deg - robot.heading_deg)
                            travel = toward.length()
                            if travel > 0.0:
                                command = toward.normalize() * min(DMLST_MAX_SPEED, travel / substep_dt)
                                integrate_dmlst_local_command(robot, tuple(command), substep_dt, robots, DMLST_MAX_SPEED)
                            else:
                                stop_anchor(robot)
                        else:
                            stop_anchor(robot)
                    continue

                runtime = motion_session.bfs_runtime
                if (runtime is not None
                        and robot.robot_id in runtime.active_ids | runtime.junction_approach_ids):
                    rid = robot.robot_id
                    if not (motion_session.dmlst_recovery_runtime_active
                            or motion_session.parallel_recovery_failure is not None):
                        stop_anchor(robot)
                        robot.filtered_acceleration.update(0, 0)
                        continue
                    snapshot = runtime.tree.snapshot
                    metrics = motion_session.metrics
                    before = robot.position.copy() if metrics is not None else None
                    sample = (junction_approach_samples.get((motion_session.session_id, rid))
                              if junction_approach_samples is not None else None)
                    sample_start = (before if before is not None else robot.position.copy()) if sample is not None else None
                    result, link_lost = apply_centralized_bfs_physics(
                        robot, runtime,
                        motion_session.bfs_commands if motion_session.parallel_recovery_failure is None else {},
                        robots_by_id, anchor, swarm_robots, substep_dt, metrics=metrics)
                    if sample is not None:
                        sample.update(
                            displacement=tuple(robot.position - sample_start), moved=result['moved'],
                            physics_reason=(sorted(result['reasons']) or
                                            ('MOVED' if result['moved'] else 'ZERO_DISPLACEMENT')),
                            link_lost=link_lost, step_reduced_after_rollback=bool(result.get('link_step_reduced')))
                    counts = bfs_motion_counts[motion_session.session_id]
                    counts['stopped'] += (
                        not result['moved'] and
                        (rid in runtime.active_ids or rid in runtime.junction_approach_ids))
                    counts['wall_blocks'] += 'WALL' in result['reasons']
                    counts['link_blocks'] += (link_lost or 'RADIO_LINK_ROLLBACK' in result['reasons'])
                    if before is not None and rid in runtime.target_ids:
                        if link_lost:
                            metrics.physical['TREE_LINK_ALREADY_LOST'] += 1
                        if result.get('link_step_reduced'):
                            metrics.physical['STEP_REDUCED_AFTER_ROLLBACK'] += 1
                        parent_id = snapshot.parent_by_id.get(rid)
                        parent = robots_by_id.get(parent_id)
                        metrics.displacement(
                            rid, before, robot.position, parent.position if parent is not None else None,
                            robots_by_id[runtime.context.root_id].position)
                    if result['moved']:
                        counts['moved'] += 1
                        if rid in runtime.boundary_ids:
                            counts['boundary_moved'] += 1
                            if metrics is not None:
                                metrics.boundary_moved.add(rid)
                        motion_session.dmlst_recovery_last_progress_at = environment.simulation_time
                    if snapshot.generation % 60 == 1 and (
                            result.get('link_step_reduced') or 'RADIO_LINK_ROLLBACK' in result['reasons']):
                        if ENABLE_SIMULATION_VERBOSE_LOG:
                            print(f'[BFSLinkStepLimited] id={rid} generation={snapshot.generation} '
                                  f'moved={result["moved"]}')
                    if link_lost:
                        # Each remaining mover checks its own links before commit.
                        # The next round repairs the Tree from live observations.
                        simulation_event(f'[BFSLinkLost] id={rid} parent={snapshot.parent_by_id.get(rid)}')
                    continue

                # Dynamic DMLST owns the entire physical update for active
                # participants. ROOT/UNDECIDED/INTERNAL receive the same hard
                # stop; only an already-authorized LEAF receives one local
                # Mid-angle command. No SPH or Shepherd-Following integration
                # is allowed to run after this branch.
                # Legacy gate was: and anchor_motion_mode == 'DMLST_RECOVERY'.
                # The live runtime latch below supersedes it so Anchor transit
                # cannot pause individual Recovery navigation.
                if (ENABLE_DMLST_BACKTRACKING and not ENABLE_CENTRALIZED_BFS_RECOVERY
                        # Navigation is governed by the independently-live
                        # Recovery runtime, not the Anchor's current FSM mode.
                        # This keeps leaf motion valid while the Anchor moves.
                        and recovery.dmlst_recovery_runtime_active
                        # An old runtime must never pre-empt a new Initial
                        # Recruitment/Hold.  Require the runtime's current
                        # session and explicitly exclude the formation gate.
                        and anchor_motion_mode not in (
                            'RECOVERY_INITIAL_RECRUITMENT',
                            'RECOVERY_INITIAL_HOLD',
                            'RECOVERY_INITIAL_RECRUITMENT_FAILED',
                            'RECOVERY_INITIAL_HOLD_FAILED',
                        )
                        and recovery.dmlst_runtime is not None
                        and robot.dmlst_active
                        and robot.dmlst_session_id == recovery.dmlst_runtime.context.session_id):
                    robot.following_velocity_local.update(0.0, 0.0)
                    robot.following_type = 'STOP'
                    decision = recovery.dmlst_recovery_motion_decisions.get(robot.robot_id)
                    if (decision is not None and decision.allowed
                            and robot.tree_state == TreeState.LEAF
                            and not robot.dmlst_recovery_complete
                            and not getattr(robot, 'recovery_initial_shepherd_hold', False)
                            and not getattr(robot, 'recovery_filter_formation_hold', False)
                            and not getattr(robot, 'recovery_boundary_hold', False)
                            and not getattr(robot, 'dmlst_handover_motion_blocked', False)
                            and getattr(robot, 'dmlst_parent_valid', False)
                            and getattr(robot, 'dmlst_parent_confirmation', None) is not None
                            and (getattr(robot, 'conditional_recruitment_session_id', None)
                                 != robot.dmlst_session_id
                                 or (getattr(robot, 'recovery_target_member', False)
                                     and getattr(robot, 'recovery_target_session_id', None)
                                     == robot.dmlst_session_id
                                     and getattr(robot, 'recovery_marked', False)
                                     and getattr(robot, 'recovery_marking_session_id', None)
                                     == robot.dmlst_session_id))
                            and not getattr(robot, 'role_frozen', False)):
                        robot.dmlst_command_velocity_local.update(
                            decision.dmlst_command_velocity_local)
                        # One Tree/Broadcast update is performed per physics
                        # substep.  The maximum single displacement is also
                        # bounded by the configured communication safety margin.
                        comm_margin = max(environment.EPSILON,
                                          (1.0 - DMLST_COMM_SAFETY_RATIO)
                                          * environment.COMM_RANGE)
                        result = integrate_dmlst_local_command(
                            robot, decision.dmlst_command_velocity_local,
                            substep_dt, (anchor, *swarm_robots), DMLST_MAX_SPEED,
                            max_step_distance=comm_margin,
                        )
                        if result['reasons']:
                            robot.dmlst_command_velocity_local.update(0.0, 0.0)
                            if substep_index == 0:
                                if ENABLE_SIMULATION_VERBOSE_LOG:
                                    print(f'[DMLSTLeafStopped] id={robot.robot_id} '
                                          f'reasons={sorted(result["reasons"])}')
                        if (DMLST_COLLISION_AVOIDANCE_ENABLED
                                and getattr(robot, 'dmlst_avoidance_applied', False)
                                and substep_index == 0):
                            displacement = robot.position.distance_to(robot.previous_position)
                            if ENABLE_SIMULATION_VERBOSE_LOG:
                                print('[DMLSTAvoidanceMotion] '
                                      f'id={robot.robot_id} session={robot.dmlst_session_id} '
                                      f'command=({robot.dmlst_command_velocity_local[0]:.3f},'
                                      f'{robot.dmlst_command_velocity_local[1]:.3f}) '
                                      f'realized=({result["realized_velocity"].x:.3f},'
                                      f'{result["realized_velocity"].y:.3f}) '
                                      f'displacement={displacement:.6f} '
                                      f'physics_reasons={sorted(result["reasons"])}')
                        elif result['moved'] and substep_index == 0:
                            if ENABLE_SIMULATION_VERBOSE_LOG:
                                print(f'[DMLSTNavigation] id={robot.robot_id} '
                                      f'hop={robot.recovery_hop} '
                                      f'command=({decision.dmlst_command_velocity_local[0]:.3f},'
                                      f'{decision.dmlst_command_velocity_local[1]:.3f}) '
                                      f'actual={result["realized_velocity"].length():.3f}')
                    else:
                        if getattr(robot, 'role_frozen', False):
                            robot.position.update(robot.role_frozen_position)
                        robot.previous_position.update(robot.position)
                        robot.velocity.update(0.0, 0.0)
                        robot.acceleration.update(0.0, 0.0)
                        robot.filtered_acceleration.update(0.0, 0.0)
                        robot.commanded_velocity.update(0.0, 0.0)
                        robot.observed_velocity.update(0.0, 0.0)
                        robot.dmlst_command_velocity_local.update(0.0, 0.0)
                    continue

                # 초기화·실패·Recovery 대기 동안 기존 SPH/Following의 최종 적분을 차단한다.
                if (ENABLE_DMLST_BACKTRACKING
                        and owner_id in (None, recovery.session_id)
                        and (anchor_motion_mode in (
                            'DMLST_INITIAL_HOLD', 'DMLST_RECRUITMENT', 'DMLST_INITIALIZATION',
                            'RECOVERY_ANCHOR_RETURN', 'DMLST_INITIALIZATION_FAILED',
                            'DMLST_RECOVERY_TIMEOUT', 'DMLST_RECOVERY_STALLED',
                            'DMLST_RECOVERY_COMMUNICATION_FAILURE')
                             or (anchor_motion_mode == 'SELECT_NEXT_BRANCH' and recovery.junction_handoff.acknowledged))
                        and (robot.dmlst_active or getattr(robot, 'dmlst_recruitment_hold_stationary', False)
                             or (anchor_motion_mode == 'DMLST_INITIAL_HOLD'
                                 and robot.robot_id in recovery.dmlst_stop_ids))
                        and not getattr(robot, 'role_frozen', False)):
                    robot.previous_position.update(robot.position)
                    robot.velocity.update(0.0, 0.0)
                    robot.acceleration.update(0.0, 0.0)
                    robot.filtered_acceleration.update(0.0, 0.0)
                    robot.commanded_velocity.update(0.0, 0.0)
                    robot.observed_velocity.update(0.0, 0.0)
                    continue

                # Initial-Shepherd and Filter-Formation holds are independent
                # protocol facts, but a robot may hold both at once.  They
                # share one physical stop path so the Initial-Shepherd gate
                # cannot skip the Filter HOLD_READY observation.
                initial_shepherd_hold = (
                    getattr(robot, 'recovery_initial_shepherd_hold', False)
                    and getattr(robot, 'recovery_initial_shepherd_session_id', None)
                    == motion_session.session_id
                )
                filter_formation_hold = getattr(robot, 'recovery_filter_formation_hold', False)
                parent_transfer_hold = (motion_session.parent_link_child is not None
                                        and motion_session.bfs_runtime is None
                                        and robot.robot_id in motion_session.parent_link_ids)
                if initial_shepherd_hold or filter_formation_hold or parent_transfer_hold:
                    hold_position = getattr(robot, 'recovery_filter_hold_position', None)
                    # This is after SPH force calculation and before every
                    # ordinary position integrator.  The first pass installs
                    # a real stop; only a later pass that observes the same
                    # position and zero physical state may advertise READY.
                    if filter_formation_hold:
                        if not getattr(robot, 'recovery_filter_hold_physics_observed', False):
                            robot.recovery_filter_hold_physics_observed = True
                        elif (hold_position is not None
                              and robot.position.distance_to(hold_position) <= 1.0e-6
                              and robot.velocity.length_squared() <= 1.0e-12
                              and robot.acceleration.length_squared() <= 1.0e-12
                              and robot.commanded_velocity.length_squared() <= 1.0e-12
                              and robot.observed_velocity.length_squared() <= 1.0e-12):
                            if not getattr(robot, 'recovery_filter_hold_ready', False):
                                robot.recovery_filter_hold_ready = True
                                robot.recovery_filter_formation_phase = int(
                                    RecoveryFormationPhase.HOLD_READY)
                                simulation_event('[RecoveryFilterHoldReady] '
                                      f'id={robot.robot_id} '
                                      f'attempt={getattr(robot, "recovery_filter_formation_attempt_id", None)}')
                    robot.previous_position.update(robot.position)
                    robot.velocity.update(0.0, 0.0)
                    robot.acceleration.update(0.0, 0.0)
                    robot.filtered_acceleration.update(0.0, 0.0)
                    robot.commanded_velocity.update(0.0, 0.0)
                    robot.observed_velocity.update(0.0, 0.0)
                    robot.dmlst_command_velocity_local.update(0.0, 0.0)
                    continue

                # The current recruitment gate owns only its own recruits.
                if (anchor_motion_mode == 'FILTER_RECOVERY_RECRUITMENT'
                        and ((getattr(robot, 'conditional_recruitment_active', False)
                              and robot.conditional_recruitment_session_id == recovery.session_id)
                             or (robot.dmlst_active and robot.dmlst_session_id == recovery.session_id))
                        and not getattr(robot, 'role_frozen', False)):
                    robot.previous_position.update(robot.position)
                    robot.velocity.update(0.0, 0.0)
                    robot.acceleration.update(0.0, 0.0)
                    robot.filtered_acceleration.update(0.0, 0.0)
                    robot.commanded_velocity.update(0.0, 0.0)
                    robot.observed_velocity.update(0.0, 0.0)
                    robot.dmlst_command_velocity_local.update(0.0, 0.0)
                    continue

                # Frozen Shepherd / Marker는 지정된 위치에 고정
                if getattr(robot, "role_frozen", False):
                    frozen_position = robot.role_frozen_position
                    robot.position.update(frozen_position)
                    robot.previous_position.update(frozen_position)
                    robot.velocity.update(0.0, 0.0)
                    robot.acceleration.update(0.0, 0.0)
                    robot.filtered_acceleration.update(0.0, 0.0)
                    robot.commanded_velocity.update(0.0, 0.0)
                    robot.observed_velocity.update(0.0, 0.0)
                    continue

                # Distributed Backtracking 준비 단계의 Shepherd 정지
                if (
                    anchor_motion_mode == "DISTRIBUTED_BACKTRACKING"
                    and robot.role == "SHEPHERD"
                    and robot.mode == RobotMode.BACKTRACKING
                    and distributed_backtracking_phase in (
                        BacktrackingPhase.INITIAL_RECRUITMENT,
                        BacktrackingPhase.REPOSITIONING,
                        BacktrackingPhase.HOP_REINITIALIZATION,
                    )
                ):

                    robot.previous_position.update(
                        robot.position
                    )

                    robot.velocity.update(0.0, 0.0)
                    robot.acceleration.update(0.0, 0.0)

                    robot.filtered_acceleration.update(
                        0.0, 0.0
                    )

                    robot.commanded_velocity.update(
                        0.0, 0.0
                    )

                    robot.observed_velocity.update(
                        0.0, 0.0
                    )

                    continue
                # [CURRENT] ACTIVE Shepherd: world SPH 가속도를 복사하여 개별
                # Following의 DIRECT/PARENT 명령 및 밀집 시 Local SPH 보정에 사용.
                # 유효 메시지/대상 없으면 controller가 STOP한다. local 보정/명령을
                # heading으로 world 회전 후 축별 벽 검사로 이동하고 실제 변위/dt를
                # 저장한다. 이 호출은 robot 간 충돌 callback을 넘기지 않는다.
                # Distributed Active Backtracking Shepherd
                if (
                    anchor_motion_mode == "DISTRIBUTED_BACKTRACKING"
                    and robot.role == "SHEPHERD"
                    and robot.mode == RobotMode.BACKTRACKING
                    and robot.phase
                    == BacktrackingPhase.ACTIVE_BACKTRACKING
                    and distributed_backtracking_phase
                    == BacktrackingPhase.ACTIVE_BACKTRACKING
                ):

                    # 기존 SPH 가속도 저장
                    sph_acceleration_world = (
                        robot.acceleration.copy()
                    )

                    # Following + 밀집 시 Local SPH
                    velocity_local = (
                        robot.update_shepherd_controller(
                            anchor_id=anchor.robot_id,
                            current_time=(
                                environment.simulation_time
                            ),
                            timeout=(
                                distributed_message_timeout
                            ),
                            reference_density=(
                                reference_density
                            ),
                            smoothing_length=(
                                environment.SMOOTHING_LENGTH
                            ),
                            sph_acceleration_world=(
                                sph_acceleration_world
                            ),
                            dt=substep_dt,
                        )
                    )

                    # 물리 엔진 좌표계로 변환
                    command_world = velocity_local.rotate(
                        robot.heading_deg
                    )

                    old_position = robot.position.copy()

                    robot.commanded_velocity.update(
                        command_world
                    )

                    # 기존 이동 함수 재사용
                    move_sph_by_axes(
                        robot,
                        command_world * substep_dt,
                    )

                    # 실제 이동 속도 계산
                    realized_velocity = (
                        robot.position - old_position
                    ) / max(
                        substep_dt,
                        environment.EPSILON,
                    )

                    # Shepherd 실제 이동 상태 확인
                    if ENABLE_SIMULATION_VERBOSE_LOG and substep_index == 0:

                        requested_delta = command_world * substep_dt
                        actual_delta = robot.position - old_position

                        requested_distance = requested_delta.length()
                        actual_distance = actual_delta.length()

                        anchor_distance = (
                            anchor.position - robot.position
                        ).length()

                        movement_ratio = (
                            actual_distance / requested_distance
                            if requested_distance > environment.EPSILON
                            else 0.0
                        )

                        print(
                            "[ShepherdMovementDebug] "
                            f"id={robot.robot_id} "
                            f"anchor_speed={anchor.velocity.length():.4f} "
                            f"anchor_distance={anchor_distance:.4f} "
                            f"command_speed={command_world.length():.4f} "
                            f"actual_speed={realized_velocity.length():.4f} "
                            f"requested_move={requested_distance:.6f} "
                            f"actual_move={actual_distance:.6f} "
                            f"movement_ratio={movement_ratio:.4f}"
                        )

                    robot.velocity.update(
                        realized_velocity
                    )

                    robot.observed_velocity.update(
                        realized_velocity
                    )

                    robot.previous_position.update(
                        old_position
                    )

                    # SPH 중복 적분 방지
                    robot.acceleration.update(
                        0.0, 0.0
                    )

                    continue

                # FINAL_BASE_PUSH Shepherd는 별도 Final Push controller가 직접 이동시키므로 SPH 적분 제외
                if anchor_motion_mode == "FINAL_BASE_PUSH" and robot.robot_id in final_push_ids:
                    robot.acceleration.update(0.0, 0.0)
                    continue

                # Backtracking PUSH Shepherd는 개별 이동 제어를 사용하므로 SPH 적분에서 제외
                if (
                    anchor_motion_mode in (
                        "PRESSURE_PUSH",
                        "FLOW_BACKTRACK",
                        "BACKTRACK_CORNER_TURN",
                        "BACKTRACK_HEADING_ALIGN",
                        "BACKTRACK_CORNER_GATHER",
                        "BACKTRACK_CORNER_HEADING_ALIGN",
                        "RETURN_JUNCTION_ENTRANCE",
                        "RETURN_CENTER_ESTIMATE",
                        "RETURN_CENTER_TRANSIT",
                        "RETURN_JUNCTION_CENTERED",
                        "WAIT_SWARM_RETURN",
                        "FINALIZE_BRANCH_RETURN",
                    )
                    and robot.robot_id in backtrack_formation_ids
                ):
                    robot.acceleration.update(0.0, 0.0)
                    continue

                # 앞의 고정·특수 Shepherd 분기를 통과한 나머지를 순서대로 적분한다.
                # 반암시적 Euler 속도 제한 및 축별 벽 검사를 하지만 기본 경로는
                # 다른 로봇과의 비관통 검사를 수행하지 않는다.
                # 7-5. 위 특수 분기에 해당하지 않는 나머지 로봇의 SPH 속도·위치 적분
                integrate_sph_only_robot(robot, substep_dt)
                sph_moved_count += int(robot.position != robot.previous_position)

            for session in active_recovery_sessions.values():
                if session.bfs_runtime and session.dmlst_recovery_runtime_active and session.bfs_runtime.generation % 60 == 1:
                    snapshot = session.bfs_runtime.tree.snapshot
                    crowding = recovery_sph_metrics(
                        swarm_robots, session.bfs_runtime.target_ids,
                        getattr(session.bfs_runtime, 'last_bfs_tracking_acceleration', {}))
                    print(f'[BFSContact] generation={snapshot.generation} ' +
                          ' '.join(f'{key}={value:.6g}' for key, value in crowding.items()))
                    blocked, reasons, edges, wall_blocks, link_blocks = getattr(
                        session.bfs_runtime, 'last_motion_diagnostics', (0, [], {}, 0, 0))
                    arrived = len(session.recovery_completion_ledger.arrived_ids)
                    marker_reached = arrived + sum(
                        robots_by_id[rid].dmlst_marker_goal_reached
                        for rid in session.bfs_runtime.active_ids | session.bfs_runtime.junction_approach_ids)
                    counts = bfs_motion_counts[session.session_id]
                    print(f'[RecoverySPHConcurrent] session={session.bfs_runtime.context.session_id} '
                          f'generation={snapshot.generation} sim_t={environment.simulation_time:.3f} '
                          f'targets={len(session.bfs_runtime.target_ids)} '
                          f'bfs_moved={counts["moved"]} bfs_stopped={counts["stopped"]} '
                          f'boundary_moved={counts["boundary_moved"]} '
                          f'sph_moved={sph_moved_count} '
                          f'parents={session.bfs_runtime.parent_switches} blocked={blocked} reasons={reasons} '
                          f'planned_wall_blocks={wall_blocks} planned_link_blocks={link_blocks} '
                          f'physical_wall_blocks={counts["wall_blocks"]} '
                          f'physical_link_blocks={counts["link_blocks"]} '
                          f'edge_rejections={edges} connected={len(snapshot.connected_ids)-1} '
                          f'disconnected={len(snapshot.disconnected_ids)} boundary={len(session.bfs_runtime.boundary_ids)} '
                          f'exited={len(session.bfs_runtime.exited_ids)} '
                          f'junction_approach={len(session.bfs_runtime.junction_approach_ids)} '
                          f'marker={marker_reached} junction={arrived} '
                          f'unrecovered={len(session.bfs_runtime.target_ids) - arrived}')

            if junction_approach_samples:
                for (session_id, rid), sample in junction_approach_samples.items():
                    robot = robots_by_id[rid]
                    motion_session = sessions_by_id.get(session_id)
                    sample.update(
                        state=robot.recovery_navigation_phase.name,
                        motion_owner=robot_recovery_owners.get(rid),
                        arrived=robot.recovery_junction_return_complete,
                        completed=(rid in motion_session.recovery_completion_ledger.arrived_ids
                                   if motion_session is not None else None))
                    print(f'[JunctionApproach] session={session_id} id={rid} '
                          f't={environment.simulation_time:.6f} substep={substep_index} {sample}')

            if recovery_initial_shepherd_substep_positions:
                for robot_id, start_position in recovery_initial_shepherd_substep_positions.items():
                    robot = robots_by_id[robot_id]
                    actual_delta = robot.position - start_position
                    if (actual_delta.length_squared() > 1.0e-12
                            or robot.velocity.length_squared() > 1.0e-12
                            or robot.acceleration.length_squared() > 1.0e-12):
                        print('[RecoveryInitialShepherdMotionViolation] '
                              f'id={robot_id} delta={actual_delta.length():.9f} '
                              f'velocity={robot.velocity.length():.9f} '
                              f'acceleration={robot.acceleration.length():.9f}')
                    elif substep_index == 0:
                        if ENABLE_SIMULATION_VERBOSE_LOG:
                            print('[RecoveryInitialShepherdHold] '
                                  f'id={robot_id} delta=0 velocity=0 acceleration=0')

            # Preserve the diagnostic snapshot in checkpoint runs.
            # In ordinary runs only verbose rendering logs consume it.
            if trace_rendered_robots:
                for robot in swarm_robots:
                    body_color = get_robot_body_color(robot, anchor)
                    is_green = body_color == DMLST_INTERNAL_COLOR
                    trace = (
                        body_color, robot.role, getattr(robot, 'mode', None),
                        getattr(robot, 'phase', None), getattr(robot, 'anchor_hop', None),
                        getattr(robot, 'relative_pose_valid', None),
                        getattr(robot, 'is_behind_anchor', None),
                        getattr(robot, 'dmlst_active', None), getattr(robot, 'tree_state', None),
                        getattr(robot, 'recovery_initial_shepherd_hold', None),
                        getattr(robot, 'recovery_target_member', None),
                    )
                    if recovery_render_trace_by_id.get(robot.robot_id) == trace:
                        continue
                    recovery_render_trace_by_id[robot.robot_id] = trace
                    if ENABLE_SIMULATION_VERBOSE_LOG and body_color in (DMLST_INTERNAL_COLOR, RMM_RECEIVER_COLOR):
                        color_reason = (
                            ('STATIC_BOUNDARY_HOLD' if robot.recovery_boundary_static_hold
                             else 'DMLST_INTERNAL_CURRENT_TARGET_SESSION') if is_green else 'RMM_RECEIVER_ONLY'
                        )
                        print('[RecoveryRenderedRobot] '
                              f'id={robot.robot_id} anchor_mode={anchor_motion_mode} '
                              f'role={robot.role} mode={robot.mode} phase={robot.phase} '
                              f'hop={robot.anchor_hop} pose_valid={robot.relative_pose_valid} '
                              f'behind={robot.is_behind_anchor} dmlst_active={robot.dmlst_active} '
                              f'tree_state={robot.tree_state} '
                              f'initial_hold={robot.recovery_initial_shepherd_hold} '
                              f'target={robot.recovery_target_member} '
                              f'velocity={robot.velocity.length():.6f} '
                              f'color={body_color} reason={color_reason}')

            # Former Initial Shepherds continue through the same SPH path above.
            # During entry/exploration, expose the resulting displacement only
            # as local odometry evidence; this does not alter forces or roles.
            if (ENABLE_DMLST_BACKTRACKING
                    and anchor_motion_mode in ('BRANCH_ENTRY', 'BRANCH_EXPLORE')):
                update_former_initial_shepherd_local_motion_evidence(
                    (robot for robot in swarm_robots
                     if robot_recovery_owners.get(robot.robot_id) in (None, recovery.session_id)),
                    active_branch_id, dmlst_exploration_session_id,
                    environment.simulation_time, substep_dt,
                )

            # Filter Formation은 one-hop 통신 결과만 이용해 각 Robot-local Hop을
            # 갱신한다. 이 블록은 역할, TreeState, velocity, SPH force를 변경하지
            # 않으므로 기존 탐색 중 이동을 방해하지 않는다.
            if (False  # superseded by the Marker-local RECOVERY_FILTER_FORMATION FSM above
                    and ENABLE_RECOVERY_FILTER
                    and anchor_motion_mode in ('BRANCH_ENTRY', 'BRANCH_EXPLORE', 'RECOVERY_MARKING')
                    and recovery.recovery_filter_context is not None):
                recovery_filter_outgoing = {}
                for robot in swarm_robots:
                    message = build_recovery_filter_broadcast(
                        robot, recovery.recovery_filter_context,
                        sequence=recovery.recovery_filter_sequence,
                        timestamp=environment.simulation_time,
                    )
                    if message is not None:
                        recovery_filter_outgoing[robot.robot_id] = message
                deliveries = relay_recovery_broadcast_round(
                    swarm_robots, recovery_filter_outgoing, environment.COMM_RANGE,
                    environment.simulation_time, DMLST_MESSAGE_TIMEOUT,
                    line_of_sight=_marker_sensor_line_of_sight,
                    anchor_id=recovery.recovery_filter_context.anchor_id,
                    marker_id=recovery.recovery_filter_context.root_marker_id,
                    branch_id=recovery.recovery_filter_context.branch_id,
                    filter_epoch=recovery.recovery_filter_context.filter_epoch,
                    exploration_session_id=recovery.recovery_filter_context.exploration_session_id,
                    recovery_session_id=recovery.recovery_filter_context.recovery_session_id,
                    received_messages_by_robot=recovery.recovery_filter_received,
                )
                if not recovery.recovery_filter_formation_complete:
                    update_recovery_filter_round(
                        swarm_robots, deliveries, recovery.recovery_filter_context,
                        current_time=environment.simulation_time,
                        timeout=DMLST_MESSAGE_TIMEOUT,
                        max_hops=RECOVERY_FILTER_MAX_HOPS,
                    )
                if substep_index == 0:
                    hop_counts = {}
                    for robot in swarm_robots:
                        if (getattr(robot, 'recovery_filter_active', False)
                                and getattr(robot, 'recovery_filter_session_id', None)
                                == recovery.recovery_filter_context.recovery_session_id
                                and getattr(robot, 'recovery_filter_branch_id', None)
                                == recovery.recovery_filter_context.branch_id):
                            hop = getattr(robot, 'recovery_filter_hop', None)
                            hop_counts[hop] = hop_counts.get(hop, 0) + 1
                    report = tuple(sorted(hop_counts.items()))
                    if report != recovery.recovery_filter_last_report:
                        recovery.recovery_filter_last_report = report
                        if ENABLE_SIMULATION_VERBOSE_LOG:
                            print('[RecoveryFilterBFS] '
                                  f'branch={recovery.recovery_filter_context.branch_id} '
                                  f'root={recovery.recovery_filter_context.root_marker_id} '
                                  f'members={sum(hop_counts.values())} hops={dict(report)} '
                                  f'max_hops={RECOVERY_FILTER_MAX_HOPS}')
                    membership = tuple(sorted(
                        (robot.robot_id, getattr(robot, 'recovery_filter_hop', None))
                        for robot in swarm_robots
                        if (getattr(robot, 'recovery_filter_active', False)
                            and robot.robot_id != recovery.recovery_filter_context.root_marker_id
                            and getattr(robot, 'recovery_filter_session_id', None)
                            == recovery.recovery_filter_context.recovery_session_id)))
                    if not recovery.recovery_filter_formation_complete:
                        if membership:
                            if membership == recovery.recovery_filter_formation_last_membership:
                                recovery.recovery_filter_formation_stable_rounds += 1
                            else:
                                recovery.recovery_filter_formation_last_membership = membership
                                recovery.recovery_filter_formation_stable_rounds = 1
                            if (recovery.recovery_filter_formation_stable_rounds
                                    >= recovery.recovery_filter_formation_required_rounds):
                                recovery.recovery_filter_formation_complete = True
                                for robot in swarm_robots:
                                    if robot.robot_id in {robot_id for robot_id, _hop in membership}:
                                        robot.recovery_filter_formation_hold = True
                                        robot.recovery_filter_formation_complete = True
                                simulation_event('[RecoveryFilterFormationComplete] '
                                      f'branch={recovery.recovery_filter_context.branch_id} '
                                      f'members={len(membership)} rounds='
                                      f'{recovery.recovery_filter_formation_stable_rounds}')
                        else:
                            recovery.recovery_filter_formation_last_membership = None
                            recovery.recovery_filter_formation_stable_rounds = 0
                recovery.recovery_filter_sequence += 1

        
            # 7-6. [UNVERIFIED: 이전 경로] Pressure Push to Flow Backtracking Transition
            # Pressure Push 이후 NORMAL들의 실제 observed velocity를 확인하여 충분한 로봇이 Junction 방향으로 역류하면 FLOW_BACKTRACK으로 전환한다.
            # Pressure 값 자체를 전환 조건으로 사용하지 않는다.
            if anchor_motion_mode == "PRESSURE_PUSH":

                # 7-6-1. SPH 이동이 반영된 실제 velocity를 사용하기 위해 local observation 갱신
                flow_observation = LocalObservationBuilder.build(
                    anchor, robots, anchor_lidar, anchor_yaw_deg,
                )

                # NORMAL들이 실제 Junction 복귀 방향으로 이동하고 있는지 평가
                reverse_flow_ready, reverse_eligible_count, reverse_count, reverse_ratio, mean_reverse_speed = (
                    evaluate_normal_reverse_flow(
                        flow_observation, robots_by_id, backtrack_chain_order,
                        backtrack_required_width,
                    )
                )

                # 7-6-2. Reverse flow가 연속적으로 유지되는지 frame마다 한 번씩 확인
                if substep_index == 0:
                    if reverse_flow_ready:
                        backtrack_reverse_stable_count += 1
                    else:
                        backtrack_reverse_stable_count = 0

                    if ENABLE_SIMULATION_VERBOSE_LOG:
                        print(
                            "[ReverseFlowCheck] "
                            f"branch={active_branch_id} eligible={reverse_eligible_count} "
                            f"reverse={reverse_count} ratio={reverse_ratio:.3f} "
                            f"mean_reverse_speed={mean_reverse_speed:.3f} "
                            f"ready={reverse_flow_ready} "
                            f"stable={backtrack_reverse_stable_count}/{BACKTRACK_REVERSE_STABLE_SCANS}"
                        )

                # 7-6-3. 실제 reverse flow가 충분한 frame 동안 유지되면 FLOW_BACKTRACK 시작
                if backtrack_reverse_stable_count >= BACKTRACK_REVERSE_STABLE_SCANS:

                    if backtrack_push_yaw_deg is None:
                        raise RuntimeError(
                            "FLOW_BACKTRACK without backtrack push heading."
                        )

                    # 현재 return corridor를 기준으로 Junction entrance detector를 새로 학습
                    # 이전 Root 진입 과정에서 저장된 lateral baseline/history는 제거
                    reset_junction_entrance_detector(anchor_lidar)

                    return_junction_entrance_reached = False

                    # Anchor와 동일 Shepherd cohort가 return corridor를 따라 실제 복귀 시작
                    anchor_motion_mode = "FLOW_BACKTRACK"

                    simulation_event(
                        "[FlowBacktrackStart] "
                        f"branch={active_branch_id} "
                        f"anchor_yaw={anchor_yaw_deg:.2f}"
                    )



            # Complete the first-visit setup after this substep's swarm movement.
            if anchor_motion_mode == "JUNCTION_SETUP" and confirmed_branches:
                if not initial_shepherds_ready:
                    post_move_observation = LocalObservationBuilder.build(
                        anchor, robots, anchor_lidar, anchor_yaw_deg)
                    initial_shepherds_ready = form_initial_junction_shepherd_boundaries(
                        post_move_observation, robots_by_id, confirmed_branches, branch_states,
                        junction_message_received_ids,
                        recovery_owned_ids=robot_recovery_owners.keys(),
                        line_of_sight=_marker_sensor_line_of_sight,
                    )

                    if initial_shepherds_ready:
                        junction_broadcast_active = False
                        simulation_event("[AnchorBroadcast] command=JUNCTION_CONFIRMED "
                              "active=False reason=INITIAL_SHEPHERDS_READY")
                        simulation_event("[AllInitialShepherdBoundariesReady]")

                if initial_shepherds_ready:
                    if not markers_ready:
                        marker_observation = LocalObservationBuilder.build(
                            anchor, robots, anchor_lidar, anchor_yaw_deg)
                        create_initial_branch_markers(
                            marker_observation, confirmed_branches, branch_states, robots_by_id)
                        markers_ready = True
                        simulation_event("[AllInitialMarkersReady]")

                    branch_order = [branch["id"] for branch in reversed(confirmed_branches)]
                    dfs_branches.junction_setups[current_junction_id].branch_order = tuple(branch_order)
                    simulation_event("[RuntimeBranchOrder] " f"order={branch_order}")

                    active_branch_id = None
                    anchor_motion_mode = "SELECT_NEXT_BRANCH"
                    stop_anchor(anchor)
                    simulation_event("[BranchCycleStart] " f"order={branch_order}")

            if use_global_recovery and dfs_branches.base_gate_event(current_junction_id) == 'BASE_GATE_OPEN':
                apply_base_map_geometry(base_end_wall_removed=True)
                simulation_event(f'[BaseEndWallRemoved] t={environment.simulation_time:.6f}')
                simulation_event(f'[GlobalRecoveryRequested] t={environment.simulation_time:.6f}')

            # Both exploration triggers arrive here after Initial Hold. Resume
            # at the next substep, which dispatches the first RMM and reversal.
            backtracking_handoff = (
                save_backtracking_checkpoint and anchor_motion_mode == 'RECOVERY_MARKING_START'
            )
            filter_handoff = (
                save_filter_checkpoint
                and filter_checkpoint_exploration_session in (None, dmlst_exploration_session_id)
                and filter_checkpoint_ready(
                    mode=anchor_motion_mode, formation_complete=recovery.recovery_filter_formation_complete,
                    scheduler=recovery.two_hop_formation, marking_context=recovery.recovery_marking_context,
                    filter_context=recovery.recovery_filter_context,
                    rmm_terminated=recovery.recovery_marking_rmm_terminated,
                    start_sequence=recovery.recovery_start_sequence,
                    start_sent_count=recovery.recovery_start_sent_count,
                    start_acknowledged=recovery.recovery_start_acknowledged,
                    return_phase=recovery.recovery_anchor_return_phase,
                    recovery_runtime_active=recovery.dmlst_recovery_runtime_active, bfs_runtime=recovery.bfs_runtime,
                )
            )
            entry_marker = None
            if save_before_j1_b2 and current_junction_id == J1_BEFORE_B2_ENTRY[0] and ready_to_select_next_branch():
                entry_checkpoint_owners = recovery_motion_owners(active_recovery_sessions, swarm_robots)
                entry_marker = j1_before_b2_marker(entry_checkpoint_owners)
            if ((save_recovery_checkpoint and marker_handoff) or backtracking_handoff or filter_handoff
                    or entry_marker is not None):
                saved_path = checkpoint_path
                phase_detail = (
                    f" boundary=before_first_rmm branch={active_branch_id} mode={anchor_motion_mode} "
                    f"phase={getattr(distributed_backtracking_phase, 'name', None)} "
                    f"reason={backtrack_trigger_reason}"
                    if backtracking_handoff else ""
                )
                if entry_marker is not None:
                    phase_detail = (f" boundary=before_branch_open junction={current_junction_id} "
                                    f"branch={J1_BEFORE_B2_ENTRY[1]} dfs_order={branch_order} "
                                    f"active_recovery_sessions={len(active_recovery_sessions)}")
                try:
                    saved_path = checkpoint_path.resolve()
                    if backtracking_handoff and not backtracking_checkpoint_ready(
                            mode=anchor_motion_mode, reason=backtrack_trigger_reason,
                            event_valid=backtrack_event_valid, marking_context=recovery.recovery_marking_context,
                            hold_ready_session_id=recovery.recovery_initial_hold_ready_session_id,
                            rmm_sequence=recovery.recovery_marking_sequence, rmm_received=recovery.recovery_marking_received,
                            rmm_terminated=recovery.recovery_marking_rmm_terminated,
                            recovery_runtime_active=recovery.dmlst_recovery_runtime_active):
                        raise ValueError(
                            "Invalid pre-RMM state "
                            f"event_valid={backtrack_event_valid} "
                            f"hold_session={recovery.recovery_initial_hold_ready_session_id} "
                            f"marking_session={getattr(recovery.recovery_marking_context, 'session_id', None)} "
                            f"rmm_sequence={recovery.recovery_marking_sequence} "
                            f"rmm_received={bool(recovery.recovery_marking_received)} "
                            f"rmm_terminated={recovery.recovery_marking_rmm_terminated} "
                            f"recovery_runtime_active={recovery.dmlst_recovery_runtime_active}"
                        )
                    robot_digest = robot_state_digest(robots)
                    snapshot = simulation_checkpoint(substep_index + 1, robot_digest)
                    if entry_marker is not None:
                        snapshot['branch_entry_checkpoint'] = J1_BEFORE_B2_ENTRY
                        snapshot['robot_recovery_owners'] = entry_checkpoint_owners
                        snapshot['base_communication']['communication_redundant_links'] = (
                            environment.communication_redundant_links)
                    marker_id = (entry_marker.robot_id if entry_marker is not None
                                 else recovery.recovery_marking_context.root_id)
                    digest = save_checkpoint(checkpoint_path, snapshot, backtracking=backtracking_handoff,
                                             filter_checkpoint=filter_handoff)
                except Exception as error:
                    print(f"[{checkpoint_label}Failed] path={saved_path} "
                          f"time={environment.simulation_time:.9f}{phase_detail} "
                          f"error={type(error).__name__}: {error}", file=sys.stderr, flush=True)
                    pygame.quit()
                    raise
                print(f"[{checkpoint_label}Saved] path={saved_path} "
                      f"sha256={digest} time={environment.simulation_time:.9f} robots={len(robots)} "
                      f"anchor={anchor.robot_id} marker={marker_id} "
                      f"next_substep={substep_index + 1} robot_sha256={robot_digest}{phase_detail}",
                      flush=True)
                if entry_marker is None:
                    pygame.quit()
                    return
                # The Branch-open FSM runs on the next substep as usual.
                save_before_j1_b2 = False

            if (save_recovery_checkpoint or save_backtracking_checkpoint or save_filter_checkpoint
                    or save_global_checkpoint or save_before_j1_b2) and anchor_motion_mode in (
                    'RECOVERY_INITIAL_RECRUITMENT_FAILED', 'RECOVERY_INITIAL_HOLD_FAILED',
                    'RECOVERY_FILTER_FORMATION_FAILED'):
                pygame.quit()
                raise ValueError(
                    f"{anchor_motion_mode} at t={environment.simulation_time:.3f} "
                    f"before {checkpoint_label} was reached"
                )
            if save_before_j1_b2:
                junction_id, branch_id = J1_BEFORE_B2_ENTRY
                j1_states = dfs_branches.junctions.get(junction_id, ((), {}))[1]
                if (j1_states.get(branch_id, {}).get('opened')
                        or anchor_motion_mode in ('JUNCTION_DISCOVERY_FAILED', 'ROOT_WAIT_INITIAL_BOUNDARIES',
                                                  'ROOT_WAIT_RECOVERY_COMPLETE', 'ROOT_COMPLETE')):
                    pygame.quit()
                    raise ValueError('DFS did not reach a checkpoint before opening J1:B2')
            if (save_filter_checkpoint and filter_checkpoint_exploration_session is not None
                    and anchor_motion_mode in ('ROOT_WAIT_INITIAL_BOUNDARIES',
                                               'ROOT_WAIT_RECOVERY_COMPLETE', 'ROOT_COMPLETE')):
                pygame.quit()
                raise ValueError(
                    f"Filter handoff for exploration session {filter_checkpoint_exploration_session} was not reached"
                )

            if recovery_metrics is not None:
                elapsed = environment.simulation_time - checkpoint_time
                terminal = anchor_motion_mode.endswith(('_FAILED', '_FAILURE', '_TIMEOUT', '_STALLED'))
                finished = recovery_seconds is not None and (elapsed >= recovery_seconds or terminal)
                if finished or environment.simulation_time - last_metrics_report_time >= 0.5:
                    report_session = recovery if recovery.bfs_runtime is not None else next(
                        reversed(active_recovery_sessions.values()),
                        next(reversed(completed_recovery_sessions.values()), recovery))
                    (report_session.metrics or recovery_metrics).report(
                        now=environment.simulation_time, elapsed=elapsed, mode=anchor_motion_mode,
                        anchor=anchor, anchor_phase=report_session.recovery_anchor_return_phase,
                        jam_count=report_session.recovery_jam_sequence,
                        next_branch=report_session.recovery_next_opened_branch, robots=robots, runtime=report_session.bfs_runtime,
                        exploration_branch=(active_branch_id if anchor_motion_mode in
                                            ('BRANCH_ENTRY', 'BRANCH_EXPLORE') else None),
                        recovery_active=report_session.dmlst_recovery_runtime_active,
                        holding_witness=report_session.junction_handoff.robot_id,
                        witness_broadcasts=report_session.junction_handoff.sequence,
                        handoff_staged_distance=report_session.junction_handoff.center_shift.length(),
                        witness_arrival_radius=report_session.junction_handoff.arrival_radius,
                        pending_trigger=None,
                        recovery_failure=report_session.parallel_recovery_failure,
                        participant_scope_verified=(report_session.dmlst_runtime.participant_scope_verified
                                                    if report_session.dmlst_runtime is not None else None))
                    last_metrics_report_time = environment.simulation_time
                if finished:
                    pygame.quit()
                    return

        # 최근 15프레임 NORMAL 이동 벡터 기록
        if not paused:
            for robot in swarm_robots:
                if robot.role != "NORMAL":
                    continue

                previous_position = frame_start_positions.get(robot.robot_id)

                if previous_position is None:
                    continue

                displacement = robot.position - previous_position

                robot_motion_history[robot.robot_id].append(
                    displacement.copy()
                )
        if ENABLE_SIMULATION_VERBOSE_LOG and not paused and robot_motion_history:
            sample_id = next(iter(robot_motion_history))
            history = robot_motion_history[sample_id]

            if len(history) == MOTION_HISTORY_FRAMES:
                if ENABLE_SIMULATION_VERBOSE_LOG:
                    role_debug(
                        "motion-history",
                        f"[MotionHistory] robot={sample_id} "
                        f"frames={len(history)} "
                        f"total={sum(history, pygame.Vector2())}"
                    )

        # =====================================================
        # 12. End of Physics Substeps
        # 한 frame의 8개 physics substep이 모두 완료된 이후
        # rendering과 communication에 사용할 최신 상태를 갱신한다.
        # =====================================================

        if ENABLE_SIMULATION_SUMMARY_LOG and environment.simulation_time >= next_simulation_summary_at:
            log_simulation_summary(
                environment.simulation_time, current_junction_id, active_branch_id, anchor_motion_mode,
                dfs_branches, active_recovery_sessions, completed_recovery_sessions, global_recovery,
            )
            next_simulation_summary_at = environment.simulation_time + SIMULATION_SUMMARY_INTERVAL

        # 12-1. Rendering에 사용할 최신 Anchor LiDAR scan 갱신
        anchor_lidar.scan(anchor.position, anchor_yaw_deg)


        # =====================================================
        # 13. Communication Update [SHARED: 기존 Base 통신]
        # 현재 로봇 배치를 기준으로 robot-to-robot communication 상태를 갱신한다.
        # =====================================================
        # frame당 한 번 Base-rooted 이웃/LOS 및 Pebble 방문 지식·연결/표시 정보를
        # 갱신한다. 이 함수는 comm_neighbors, comm_hop, comm_parent, received_*
        # 등 별도 필드를 덮어쓰지만, 확인한 구현은 분산 FSM의 role, anchor_hop,
        # latest_anchor_message, neighbor_messages를 직접 갱신하지 않는다.
        if not paused:
            grid = environment.build_spatial_grid(robots)
            if current_junction_id == dfs_branches.root_junction_id and not environment.multi_junction_map_enabled:
                environment.update_communication_system(robots, grid)
            else:
                environment.update_communication_neighbors(robots, grid)


        # =====================================================
        # 14. Runtime State Trace
        # Anchor의 state가 변경될 때만 현재 command, Branch 및 역할별 로봇 수를 출력한다.
        # =====================================================
        if anchor_motion_mode != last_logged_anchor_motion_mode:
            if ENABLE_SIMULATION_EVENT_LOG:
                normal_count = sum(robot.role == "NORMAL" for robot in swarm_robots)
                shepherd_count = sum(robot.role == "SHEPHERD" for robot in swarm_robots)
                marker_count = sum(robot.role == "MARKER" for robot in swarm_robots)

                print(
                    "[AnchorStage] "
                    f"t={environment.simulation_time:.2f} stage={anchor_motion_mode} "
                    f"command={anchor_command_name(anchor_motion_mode)} junction={current_junction_id} branch={active_branch_id} "
                    f"yaw={anchor_yaw_deg:.1f} roles=NORMAL:{normal_count} "
                    f"SHEPHERD:{shepherd_count} MARKER:{marker_count}"
                )
            last_logged_anchor_motion_mode = anchor_motion_mode


        # =====================================================
        # 15. Frozen Role Audit
        # 고정된 Shepherd/Marker가 지정된 위치에서 움직이지 않았는지 검사한다.
        # =====================================================
        if initial_shepherds_ready:
            frozen_robots = [
                robot for robot in swarm_robots
                if getattr(robot, "role_frozen", False)
            ]

            drifted = [
                (robot.robot_id, round(robot.position.distance_to(robot.role_frozen_position), 6))
                for robot in frozen_robots
                if robot.position.distance_to(robot.role_frozen_position) > 1.0e-6
            ]

            if drifted or ENABLE_SIMULATION_VERBOSE_LOG:
                role_debug(
                    "freeze-audit",
                    (
                        "[FreezeAudit] "
                        f"shepherds={sum(robot.role == 'SHEPHERD' for robot in swarm_robots)} "
                        f"markers={sum(robot.role == 'MARKER' for robot in swarm_robots)} "
                        f"frozen={len(frozen_robots)} drifted={drifted[:10]}"
                    ),
                )


        # =====================================================
        # 16. Rendering
        # 현재 simulation map, communication link, robots 및 control 정보를 화면에 출력한다.
        # =====================================================
        if HEADLESS:
            continue
        screen.fill(COLORS["background"])
        draw_map(screen, font)

        # Communication link를 robot보다 먼저 그려 robot이 link 위에 표시되도록 함
        if show_comm_links:
            if global_recovery is not None and global_recovery.owns_motion:
                draw_global_recovery_links(
                    screen, global_recovery.runtime.tree.snapshot, robots_by_id,
                    multi_link_visible=_marker_sensor_line_of_sight if multi_junction else None,
                )
            else:
                environment.draw_communication_links(screen, robots, multi_junction=multi_junction)

        draw_robots(
            screen, robots, color_reference_density, anchor,
            anchor_lidar, junction_detected, anchor_yaw_deg,
            show_dmlst_links=not multi_junction or show_comm_links,
            multi_link_visible=_marker_sensor_line_of_sight if multi_junction else None,
        )

        # LiDAR가 선택한 왼쪽 벽 관측점: 빨강
        for point in debug_wall_world["left"]:
            pygame.draw.circle(
                screen,
                (255, 60, 60),
                (round(point.x), round(point.y)),
                3,
            )

        # LiDAR가 선택한 오른쪽 벽 관측점: 파랑
        for point in debug_wall_world["right"]:
            pygame.draw.circle(
                screen,
                (50, 120, 255),
                (round(point.x), round(point.y)),
                3,
            )

        draw_visited_marker_rings(screen, robots_by_id, branch_states)

        draw_controls(
            screen, font, paused, show_comm_links,
            anchor_motion_mode, active_branch_id, branch_states,
        )
        if global_recovery is not None:
            draw_global_recovery_panel(
                screen, global_recovery, dfs_branches.base_gate_progress(),
                dfs_branches.gate_open_emitted, len(active_recovery_sessions))

        # 현재 frame을 실제 화면에 표시
        pygame.display.flip()


    # =====================================================
    # 17. Simulation Shutdown
    # main loop 종료 후 Pygame을 종료한다.
    # =====================================================
    pygame.quit()


def run_cli(args):
    try:
        main(save_recovery_checkpoint=args.save_recovery_checkpoint,
             resume_recovery=args.resume_recovery,
             save_backtracking_checkpoint=args.save_backtracking_checkpoint,
             resume_backtracking=args.resume_backtracking,
             save_filter_checkpoint=args.save_filter_checkpoint,
             resume_filter=args.resume_filter,
             filter_checkpoint_exploration_session=args.filter_checkpoint_exploration_session,
             save_global_checkpoint=args.save_global_checkpoint,
             resume_global=args.resume_global,
             save_before_j1_b2=args.save_before_j1_b2,
             resume_before_j1_b2=args.resume_before_j1_b2,
             checkpoint_path=args.checkpoint_path,
             multi_junction=args.multi_junction,
             recovery_seconds=args.recovery_seconds,
             robot_count=args.robot_count,
             junction_approach_log_interval=args.junction_approach_log_interval)
    except (OSError, ValueError) as error:
        if not (args.save_recovery_checkpoint or args.resume_recovery
                or args.save_backtracking_checkpoint or args.resume_backtracking
                or args.save_filter_checkpoint or args.resume_filter
                or args.save_global_checkpoint or args.resume_global
                or args.save_before_j1_b2 or args.resume_before_j1_b2):
            raise
        raise SystemExit(f"Recovery checkpoint run failed: {error}") from error


if __name__ == "__main__":
    run_cli(_CLI)
