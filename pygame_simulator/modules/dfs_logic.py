# [CURRENT] 현재 Root Junction의 Branch 선택·상태 기록과 물리 Marker/Guard
# 관리를 돕는다. 일반 DFS가 그래프 상태만 방문하는 것과 달리 여기서는 Anchor가
# 실제 Branch로 이동하고 입구 Guard와 Marker 로봇을 역할·위치에 고정한다.
# 하위 Junction 진입과 부모 Branch 복귀는 Anchor가 관측한 DFS 기록에 저장한다.
#
# 현재 확인된 흐름: Root Junction LiDAR 검출·중심 추정 → Branch 등록 및
# initial_shepherd.py의 Guard 형성 → 이 파일의 Marker 생성 → 역순 branch_order →
# UNVISITED 선택·ACTIVE 전환·선택 Guard 해제 → Branch 탐색 → Marker 또는
# 연속 Free Gap 부재 시 Distributed Backtracking INITIAL_RECRUITMENT 시작.
# 이후 REPOSITIONING → HOP_REINITIALIZATION → ACTIVE_BACKTRACKING으로
# 이어진다. 이 active 분기에서 RETURN_COMPLETE 또는 아래 기존 Junction 복귀
# motion mode로 전환하는 코드는 확인되지 않는다. FSM의 동적 해제는 역할 조건에
# 따르며, 전체 복귀 완료/DFS 갱신을 의미하지 않는다.
#
# 기존 별도 복귀 분기에는 Junction 재검출·중심 복귀·잔류 검사 → VISITED →
# 재봉쇄 → 다음 선택 → Root 완료·Base 복귀 코드가 있으나 위 분산 active에서
# 그 분기로의 연결은 확인되지 않았다. 재봉쇄 호출은 formation 함수의 필수
# junction_message_received_ids 인자를 누락해 도달 시 TypeError가 발생한다.
# 해당 분기의 도달 여부는 별도이며 이 모듈에서 수정하지 않는다.
#
# Main Loop는 현재 Junction의 registered Branch geometry와 상태를 사용한다.
# Root 외의 Branch ID에는 Junction ID를 붙인다. Branch descriptor는
# Anchor-local 각도(도), mouth·입구 좌표(시뮬레이터 거리), axis/tangent를 담고,
# 별도 junction_reference_yaw_deg는 world 기준 도 단위 heading이다. branch_states
# 의 ID별 dict에는 initial_shepherd_ids, backtrack_shepherd_ids, initial_sealed,
# marker_id, marker_state, visit_state 및 물리 입구 상태 opened가 초기화된다.
# Junction ID/Parent Branch 저장은 이 경로에서 확인되지 않는다.
# Anchor-local 위치는 world 시뮬레이터 상태에서 생성된 관측이며, 중심/복귀 이동은
# local odometry와 등록된 local geometry를 사용한다. DFS dict를 각 로봇에
# broadcast하는 구현은 확인되지 않는다. 출력되는 AnchorBroadcast 문구 자체는
# 패킷 송신이 아니다. [SHARED] 역할 고정·해제는 별도 모듈에서 재사용한다.

from __future__ import annotations

import math
import pygame
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pygame_simulator.modules.single_junction_sph_dfs_environment as environment
from pygame_simulator.modules.communication import RecoveryMessageType, is_recovery_broadcast_message_valid
from pygame_simulator.modules.dmlst_recruitment import reset_seed_motion_evidence

from pygame_simulator.modules.config import (
    MARKER_DETECTION_RANGE,
    MARKER_HALF_ANGLE_DEG,
    MARKER_LINE_OF_SIGHT_MARGIN,
)

from pygame_simulator.modules.map_geometry import (
    KNOWN_CORRIDOR_WIDTH,
)

from pygame_simulator.modules.geometry import (
    normalize_angle,
)

from pygame_simulator.modules.perception import (
    AnchorLidar,
    LocalObservation,
    lidar_range_at_local_angle,
)

from pygame_simulator.modules.initial_shepherd import (
    freeze_role_robot,
)

from pygame_simulator.modules.backtracking_shepherd import (
    release_shepherd_group,
)
from pygame_simulator.modules.utils import role_debug, simulation_event

if TYPE_CHECKING:
    from pygame_simulator.modules.recovery_junction import BranchRecoverySession


# [UNVERIFIED] Step 9 관리 기반이다. Main Loop와 무선 Broadcast에는 연결하지 않는다.
# ID 목록은 시뮬레이션 초기화/진단에만 사용하며 개별 Tree 계산에 전달하지 않는다.
@dataclass(frozen=True)
class DMLSTRecoveryContext:
    branch_id: str
    exploration_session_id: int
    session_id: int
    root_id: int
    anchor_id: int
    participant_ids: frozenset[int]
    normal_count: int
    shepherd_count: int
    unknown_membership_ids: frozenset[int]


@dataclass
class DMLSTSessionAllocator:
    # 한 시뮬레이션 실행 동안 같은 인스턴스를 유지해야 ID 재사용을 막을 수 있다.
    next_session_id: int = 0
    _issued: dict[int, DMLSTRecoveryContext] = field(default_factory=dict, init=False, repr=False)
    _initialized: set[int] = field(default_factory=set, init=False, repr=False)
    _observed: set[int] = field(default_factory=set, init=False, repr=False)


def _dmlst_robot_index(robots):
    result = {}
    for robot in robots:
        if not isinstance(robot, environment.Robot):
            raise ValueError('DMLST participant inventory must contain Robot instances')
        rid = robot.robot_id
        if type(rid) is not int or not 0 <= rid < 0xffffffff or rid in result:
            raise ValueError('invalid or duplicate robot ID')
        result[rid] = robot
    return result


def _validate_exploration_session(session_id):
    if type(session_id) is not int or session_id < 0:
        raise ValueError('invalid exploration session ID')


def register_exploration_membership(robots, participant_ids, branch_id, exploration_session_id, anchor_id):
    """호출자가 실제 참여를 확인한 ID만 등록한다. 진입 감지나 분산 Membership은 아니다."""
    _validate_exploration_session(exploration_session_id)
    if not isinstance(branch_id, str) or not branch_id:
        raise ValueError('branch ID is required')
    index = _dmlst_robot_index(robots)
    ids = tuple(participant_ids)
    if any(type(rid) is not int for rid in ids) or len(ids) != len(set(ids)):
        raise ValueError('duplicate participant ID')
    for rid in ids:
        robot = index.get(rid)
        if (robot is None or rid == anchor_id or robot.role not in ('NORMAL', 'SHEPHERD')
                or getattr(robot, 'role_frozen', False) or robot.dmlst_active):
            raise ValueError('ineligible exploration participant')
        existing = (robot.exploration_branch_id, robot.exploration_session_id)
        if existing not in ((None, None), (branch_id, exploration_session_id)):
            raise ValueError('existing exploration membership must not be overwritten')
    for rid in ids:
        index[rid].exploration_branch_id = branch_id
        index[rid].exploration_session_id = exploration_session_id


def resolve_dmlst_root_marker(branch_states, active_branch_id, robots, anchor_id, *, parent_link=False):
    """Resolve the Marker of an active or completed, still-open Branch."""
    index = _dmlst_robot_index(robots)
    if type(anchor_id) is not int or anchor_id not in index:
        raise ValueError('anchor must be present in robot inventory')
    state = branch_states.get(active_branch_id, {})
    if state.get('visit_state') != 'ACTIVE' and not (
            (state.get('visit_state') == 'VISITED'
             or (parent_link and state.get('visit_state') == 'ACTIVE_CHILD')) and state.get('opened')
            and not state.get('recovery_reclosed')):
        raise ValueError('active branch is required')
    root_id = branch_states[active_branch_id].get('marker_id')
    if type(root_id) is not int or root_id == anchor_id or root_id not in index:
        raise ValueError('branch marker is missing or invalid')
    root = index[root_id]
    if root.role != 'MARKER' or getattr(root, 'role_branch', None) != active_branch_id:
        raise ValueError('marker does not belong to active branch')
    if any(branch != active_branch_id and state.get('marker_id') == root_id for branch, state in branch_states.items()):
        raise ValueError('marker is registered to another branch')
    return root_id


def collect_dmlst_recovery_participants(robots, branch_id, exploration_session_id, root_id, anchor_id):
    """명시 소속만 수집한다. 통신 Hop과 좌표는 참여 여부에 사용하지 않는다."""
    _validate_exploration_session(exploration_session_id)
    index = _dmlst_robot_index(robots)
    if root_id not in index or root_id == anchor_id or index[root_id].role != 'MARKER':
        raise ValueError('invalid root marker')
    participants = {root_id}
    unknown = set()
    normal_count = shepherd_count = 0
    for rid, robot in index.items():
        if rid in (anchor_id, root_id) or robot.role not in ('NORMAL', 'SHEPHERD'):
            continue
        membership = (robot.exploration_branch_id, robot.exploration_session_id)
        if None in membership:
            if not getattr(robot, 'role_frozen', False):
                unknown.add(rid)
            continue
        if membership != (branch_id, exploration_session_id):
            continue
        if getattr(robot, 'role_frozen', False):
            raise ValueError('frozen branch participant requires explicit resolution')
        participants.add(rid)
        normal_count += robot.role == 'NORMAL'
        shepherd_count += robot.role == 'SHEPHERD'
    return frozenset(participants), normal_count, shepherd_count, frozenset(unknown)


def build_dmlst_recovery_context(branch_states, active_branch_id, robots, exploration_session_id, anchor_id,
                                 allocator, *, participant_ids=None, scope_unknown_ids=(),
                                 decentralized_recruitment=False, parent_link=False):
    """Reserve a DMLST session from an explicit recovery-discovery snapshot.

    ``participant_ids`` is deliberately not inferred from exploration membership:
    membership records describe a different DFS concern and are not evidence that
    a robot lies between the recovery boundaries.
    """
    from pygame_simulator.modules.dmlst import _validate_session
    if not isinstance(allocator, DMLSTSessionAllocator):
        raise TypeError('DMLST session allocator required')
    robots = tuple(robots)
    root_id = resolve_dmlst_root_marker(branch_states, active_branch_id, robots, anchor_id,
                                       parent_link=parent_link)
    if decentralized_recruitment:
        # This context allocates only a session and Root identity.  Dynamic
        # participant activation is each Robot's local decision and must not
        # be reconstructed from exploration membership or a central ID list.
        ids, normals, shepherds, unknown = frozenset({root_id}), 0, 0, frozenset(scope_unknown_ids)
    elif participant_ids is None:
        ids, normals, shepherds, unknown = collect_dmlst_recovery_participants(
            robots, active_branch_id, exploration_session_id, root_id, anchor_id)
    else:
        ids = frozenset(participant_ids)
        unknown = frozenset(scope_unknown_ids)
        index = _dmlst_robot_index(robots)
        if root_id not in ids or anchor_id in ids:
            raise ValueError('explicit recovery participants must contain root and exclude anchor')
        invalid = {rid for rid in ids if rid not in index or
                   (rid != root_id and (index[rid].role not in ('NORMAL', 'SHEPHERD') or
                                        getattr(index[rid], 'role_frozen', False)))}
        if invalid:
            raise ValueError(f'invalid explicit recovery participants: {sorted(invalid)}')
        normals = sum(index[rid].role == 'NORMAL' for rid in ids)
        shepherds = sum(index[rid].role == 'SHEPHERD' for rid in ids)
    allocator._observed.update(r.dmlst_session_id for r in robots if r.dmlst_session_id is not None)
    session_id = allocator.next_session_id
    if type(session_id) is not int or session_id < 0:
        raise ValueError('invalid next DMLST session ID')
    while session_id in allocator._observed or session_id in allocator._issued:
        session_id += 1
    _validate_session(session_id, active_branch_id, root_id)
    context = DMLSTRecoveryContext(active_branch_id, exploration_session_id, session_id,
                                   root_id, anchor_id, ids, normals, shepherds, unknown)
    allocator._issued[session_id] = context
    allocator.next_session_id = session_id + 1
    return context


def initialize_dmlst_recovery_context(context, allocator, branch_states, robots):
    """모든 대상의 역할·소속·기존 세션을 선검증한 후 기존 Robot 초기화기를 호출한다."""
    if not isinstance(context, DMLSTRecoveryContext) or not isinstance(allocator, DMLSTSessionAllocator):
        raise TypeError('DMLST context and allocator required')
    if allocator._issued.get(context.session_id) is not context:
        raise ValueError('context was not issued by this allocator')
    robots = tuple(robots)
    index = _dmlst_robot_index(robots)
    root = resolve_dmlst_root_marker(branch_states, context.branch_id, robots, context.anchor_id)
    ids = context.participant_ids
    normals = sum(index[rid].role == 'NORMAL' for rid in ids)
    shepherds = sum(index[rid].role == 'SHEPHERD' for rid in ids)
    invalid = {rid for rid in ids if rid not in index or
               (rid != root and (index[rid].role not in ('NORMAL', 'SHEPHERD') or
                                 getattr(index[rid], 'role_frozen', False)))}
    if (root != context.root_id or root not in ids or context.anchor_id in ids
            or invalid or normals != context.normal_count or shepherds != context.shepherd_count):
        raise ValueError('recovery participants changed after context creation')
    for rid in sorted(ids):
        robot = index[rid]
        same = (robot.dmlst_active and (robot.dmlst_session_id, robot.dmlst_branch_id, robot.dmlst_root_id)
                == (context.session_id, context.branch_id, context.root_id))
        if context.session_id in allocator._initialized:
            if not same:
                raise ValueError('previously initialized session cannot be restarted')
        elif robot.dmlst_active:
            raise ValueError('participant has an active DMLST session')
        if not robot.dmlst_active and (robot.dmlst_session_id is not None or robot.dmlst_branch_id is not None
                or robot.dmlst_root_id is not None or robot.dmlst_outgoing_transaction is not None
                or robot.dmlst_incoming_transactions or robot.dmlst_child_dependency_records
                or robot.dmlst_completed_transactions or robot.dmlst_completed_release_records
                or robot.dmlst_parent_confirmation is not None or robot.dmlst_motion_block_reasons
                or robot.dmlst_handover_motion_blocked or robot.dmlst_handover_outbox
                or robot.dmlst_confirmed_child_ids or robot.dmlst_pending_child_ids
                or robot.dmlst_neighbor_messages or robot.dmlst_handover_received_sequences
                or robot.dmlst_handover_response_cache or robot.dmlst_parent_id is not None
                or robot.dmlst_pending_parent_id is not None or robot.dmlst_parent_valid
                or robot.dmlst_sequence or robot.dmlst_handover_sequence or robot.dmlst_next_transaction_id
                or robot.dmlst_children_count or robot.dmlst_recovery_complete or robot.dmlst_stationary
                or robot.dmlst_local_observation is not None or robot.dmlst_command_velocity_local.length_squared()
                or robot.recovery_hop_valid or robot.recovery_hop != float('inf')
                or robot.tree_state.value != 'INACTIVE'):
            raise ValueError('inactive participant retains DMLST state requiring recovery')
    for rid in sorted(ids):
        index[rid].initialize_dmlst_recovery(context.session_id, context.branch_id, context.root_id)
    allocator._initialized.add(context.session_id)
    return context


# Branch를 탐색하다가 앞에 실제로 접근 가능한 Marker가 보이는지 확인하는 함수 (옆 Branch의 Marker나 벽 너머 Marker를 잘못 인식하지 않도록 걸러냄)
# Anchor 전방에서 실제로 보이는 Marker를 탐색하고, 조건을 만족하는 Marker 중 가장 가까운 Marker ID를 반환한다.
# 현재 Branch 진입 시 통과하는 자기 Branch Marker는 제외하고, 현재 corridor 안·전방 시야각·탐지 거리·LiDAR line-of-sight를 모두 만족하는 Marker만 인정한다.
# [CURRENT] BRANCH_EXPLORE에서 활성화 거리 이후 호출한다. Anchor-local 관측,
# ID별 Robot, LiDAR와 무시할 자기 Marker ID를 받아 가장 가까운 ID 또는 None.
# MARKER, x>0, |y|<=0.45×통로 폭, 거리<=min(탐지거리, scan 최대거리),
# |atan2(y,x)|<=시야각 및 거리<=해당 방향 벽 거리+LOS margin을 모두 요구한다.
# Marker 감지는 다른 Branch의 VISITED 기록 및 분산 Backtracking 시작에 쓰인다.
def detect_visible_marker_ahead(
    observation: LocalObservation,
    robots_by_id: dict[int, environment.Robot],
    lidar: AnchorLidar,
    ignore_marker_id: int | None,
) -> int | None:

    # 조건을 만족하는 Marker 중 가장 가까운 Marker를 찾기 위한 초기값
    nearest_marker_id: int | None = None
    nearest_distance = float("inf")

    # Marker 탐지 거리를 설정하되 LiDAR 최대 측정 거리를 넘지 않도록 제한
    detection_range = min(MARKER_DETECTION_RANGE, observation.lidar_scan.max_range)

    # Anchor-local 관측에 포함된 모든 로봇을 검사
    for robot_id, local_position in zip(observation.robot_ids, observation.relative_positions):

        # 현재 Branch 진입 시 통과하는 자기 Branch Marker는 탐지 대상에서 제외
        if robot_id == ignore_marker_id:
            continue

        robot = robots_by_id[robot_id]

        # MARKER 역할인 로봇만 탐지
        if robot.role != "MARKER":
            continue

        # Anchor 뒤쪽(x<=0)에 있는 Marker는 제외
        if local_position.x <= 0.0:
            continue

        # 현재 진행 중인 corridor 중앙 영역 밖의 Marker는 다른 Branch/Junction Marker로 보고 제외
        if abs(local_position.y) > 0.45 * KNOWN_CORRIDOR_WIDTH:
            continue

        # Anchor와 Marker 사이의 상대 거리 계산 후 탐지 범위를 벗어나면 제외
        distance = local_position.length()
        if distance > detection_range:
            continue

        # Marker가 Anchor 정면에서 어느 각도에 있는지 계산
        angle = math.degrees(math.atan2(local_position.y, local_position.x))

        # Marker가 Anchor의 Marker 탐지 시야각 밖에 있으면 제외
        if abs(angle) > MARKER_HALF_ANGLE_DEG:
            continue

        # Marker 방향의 LiDAR 벽 거리를 확인하여 Marker와 Anchor 사이에 벽이 있는지 검사
        wall_range = lidar_range_at_local_angle(lidar.last_scan, angle)

        # Marker보다 가까운 위치에 벽이 있으면 가려진 Marker이므로 제외
        if distance > wall_range + MARKER_LINE_OF_SIGHT_MARGIN:
            continue

        # 모든 조건을 만족한 Marker 중 Anchor와 가장 가까운 Marker를 저장
        if distance < nearest_distance:
            nearest_distance = distance
            nearest_marker_id = robot_id

    # 실제로 보이는 가장 가까운 Marker ID 반환, 없으면 None
    return nearest_marker_id


# Marker ID를 이용해 해당 Marker가 어느 Branch에 속해 있는지 찾는 함수
# [CURRENT] BRANCH_EXPLORE에서 현재 branch_states의 marker_id를 선형 검색해
# 최초 Branch ID 또는 None을 반환한다. 다른 Junction context 검색은 없다.
def find_branch_id_by_marker(
    marker_id: int,
    branch_states: dict,
) -> str | None:

    # 현재 Junction에 등록된 모든 Branch 상태를 순회
    for branch_id, state in branch_states.items():

        # 해당 Branch가 가지고 있는 marker_id가 찾는 Marker ID와 같으면
        if state.get("marker_id") == marker_id and not state.get("marker_released"):

            # 그 Marker가 속한 Branch ID 반환
            return branch_id

    # 일치하는 Marker가 없으면 None 반환
    return None


# Branch 탐색이 완료되었을 때 해당 Branch의 상태를 VISITED로 변경하고,
# 그 Branch에 Marker가 존재하면 Marker 상태도 함께 VISITED로 변경한다. (이미 탐색한 곳을 다시 선택하지 않도록 기록)
def record_branch_marker_visit(branch_id: str, branch_states: dict) -> None:
    """Record the physical Marker visit while preserving the DFS lifecycle."""
    state = branch_states[branch_id]
    if state.get("marker_id") is not None and state["marker_state"] != "VISITED":
        state["marker_state"] = "VISITED"
        simulation_event(f"[BranchMarkerVisited] branch={branch_id} marker={state['marker_id']}")


def all_recovery_branches_reclosed(branch_states: dict) -> bool:
    """Require each visited gate to be reclosed or to have stayed sealed."""
    return bool(branch_states) and all(
        (state.get("recovery_reclosed") is True or state.get("visited_from_opposite_side") is True)
        and state["visit_state"] == "VISITED"
        and state["initial_sealed"]
        and not state["opened"]
        for state in branch_states.values()
    )


@dataclass(frozen=True)
class DFSBaseGateProgress:
    total: int
    explored: int
    recovery_started: int
    initial_boundaries: int
    exploration_complete: bool


@dataclass
class AnchorBacktrackingRecord:
    junction_id: str
    context: DMLSTRecoveryContext
    filter_epoch: int
    started_at: float
    initial_boundary_report: object | None = None


@dataclass
class JunctionSetup:
    reference_yaw_deg: float
    branch_order: tuple[str, ...] = ()
    parent_edge: environment.BranchEdge | None = None
    return_yaw_deg: float | None = None
    locally_explored: bool = False
    # Anchor odometry since the last confirmed center, for retired landmarks.
    departure_offset: pygame.Vector2 | None = None


@dataclass
class JunctionDescent:
    edge: environment.BranchEdge
    parent_recovery: BranchRecoverySession
    exploration_session_id: int
    approach_yaw_deg: float
    returning: bool = False
    blocked_reason: str | None = None


@dataclass
class DiscoveredDFSBranches:
    """Anchor-local DFS history and received Recovery evidence."""

    junctions: dict[str, tuple[list[dict], dict]] = field(default_factory=dict)
    exploration_stack: list[tuple[str, str]] = field(default_factory=list)
    backtracking_history: dict[tuple[str, int], AnchorBacktrackingRecord] = field(default_factory=dict)
    all_explored_logged: bool = False
    all_boundaries_logged: bool = False
    gate_open_emitted: bool = False
    junction_setups: dict[str, JunctionSetup] = field(default_factory=dict)
    root_junction_id: str = environment.ROOT_JUNCTION_ID
    next_junction_index: int = 1
    descent_stack: list[JunctionDescent] = field(default_factory=list)

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.__dict__.setdefault("junction_setups", {})
        self.__dict__.setdefault("descent_stack", [])

    def register_junction(self, junction_id, descriptors, branch_states, *, reference_yaw_deg=None):
        """Keep the original Branch geometry and live DFS state on rediscovery."""
        if junction_id not in self.junctions and reference_yaw_deg is not None:
            self.junction_setups[junction_id] = JunctionSetup(reference_yaw_deg)
        return self.junctions.setdefault(junction_id, (descriptors, branch_states))

    def record_branch_entry(self, junction_id, branch_id):
        self.exploration_stack.append((junction_id, branch_id))

    def descend(self, recovery, exploration_session_id, approach_yaw_deg, traveled):
        branch_id = recovery.branch_geometry['id']
        if not self.exploration_stack or self.exploration_stack[-1] != (recovery.junction_id, branch_id):
            raise ValueError('A child Junction must be reached through the active DFS Branch')
        junction_id = f'J{self.next_junction_index}'
        self.next_junction_index += 1
        edge = environment.BranchEdge(
            edge_id=f'{recovery.junction_id}/{branch_id}', source_junction_id=recovery.junction_id,
            target_node_id=junction_id, direction=branch_id, length=traveled)
        recovery.branch_geometry['child_junction_id'] = junction_id
        recovery.branch_state['visit_state'] = 'ACTIVE_CHILD'
        self.descent_stack.append(JunctionDescent(edge, recovery, exploration_session_id, approach_yaw_deg))
        return junction_id

    def root_exploration_finished(self, current_junction_id):
        root = self.root_junction_id
        return (current_junction_id == root and root in self.junctions
                and not self.descent_stack and not self.exploration_stack
                and all(state['visit_state'] == 'VISITED'
                        for _, states in self.junctions.values() for state in states.values())
                and all(descriptor.get('child_junction_id') is None
                        or descriptor['child_junction_id'] in self.junctions
                        for descriptors, _ in self.junctions.values() for descriptor in descriptors))

    def current_descent(self, junction_id):
        if self.descent_stack and self.descent_stack[-1].edge.target_node_id == junction_id:
            return self.descent_stack[-1]
        return None

    def validate_parent_link_recovery(self, child_id, recovery, branch_id, exploration_session_id, anchor_id,
                                      *, preparing=False):
        """Validate the live return frame before admitting its ACTIVE_CHILD edge."""
        frame = self.current_descent(child_id)
        parent = self.junctions.get(recovery.junction_id)
        scope = recovery.recovery_filter_context
        if (frame is None or frame.returning == preparing or frame.parent_recovery is not recovery
                or frame.edge.source_junction_id != recovery.junction_id or frame.edge.direction != branch_id
                or frame.exploration_session_id != exploration_session_id
                or not self.exploration_stack or self.exploration_stack[-1] != (recovery.junction_id, branch_id)
                or parent is None or parent[1].get(branch_id) is not recovery.branch_state
                or recovery.branch_state.get('visit_state') != 'ACTIVE_CHILD'
                or recovery.branch_geometry.get('id') != branch_id
                or recovery.branch_geometry.get('child_junction_id') != child_id
                or recovery.recovery_marking_context is not None or scope is None
                or (scope.branch_id, scope.exploration_session_id, scope.root_marker_id, scope.anchor_id)
                != (branch_id, exploration_session_id, recovery.branch_state.get('marker_id'), anchor_id)):
            raise ValueError('Parent Link Recovery does not match the active DFS return frame')

    def validate_child_exploration(self, child_id, frame):
        setup = self.junction_setups[child_id]
        branches, states = self.junctions[child_id]
        if (setup.parent_edge != frame.edge or not states or set(setup.branch_order) != set(states)
                or {branch['id'] for branch in branches} != set(states)):
            raise ValueError('INCOMPLETE_CHILD_BRANCH_RECORDS')
        for bid, state in states.items():
            if (state.get('visit_state') != 'VISITED' or not state.get('exploration_complete')
                    or state.get('marker_state') != 'VISITED' or state.get('marker_id') is None):
                raise ValueError('CHILD_BRANCH_NOT_VISITED')
            if state.get('visited_from_opposite_side'):
                peer, other = state.get('opposite_entry_of') or (None, None)
                source = self.junctions.get(peer, (None, {}))[1].get(other, {})
                if (not source.get('exploration_complete') or source.get('visited_from_opposite_side')
                        or (peer, other) == (child_id, bid)):
                    raise ValueError('UNCONFIRMED_CYCLE_ENTRY')
            else:
                history = self.backtracking_history.get((bid, state.get('recovery_session_id')))
                if history is None or history.junction_id != child_id or history.initial_boundary_report is None:
                    raise ValueError('CHILD_BOUNDARY_REPORT_PENDING')

    def validate_restored_descent(self, current_junction_id):
        parent_id = self.root_junction_id
        for frame in self.descent_stack:
            edge = frame.edge
            recorded = self.junctions.get(parent_id)
            if (edge.source_junction_id != parent_id or recorded is None
                    or recorded[1].get(edge.direction) is not frame.parent_recovery.branch_state
                    or (parent_id, edge.direction) not in self.exploration_stack
                    or frame.parent_recovery.branch_geometry.get('child_junction_id') != edge.target_node_id):
                raise ValueError('Checkpoint contains an inconsistent DFS parent edge')
            parent_id = edge.target_node_id
        if current_junction_id != parent_id:
            raise ValueError('Checkpoint Junction does not match the active DFS path')

    def record_branch_terminal(self, junction_id, branch_id, branch_states, *, reason):
        mark_branch_visited(branch_id, branch_states, reason=reason)
        if self.exploration_stack and self.exploration_stack[-1] == (junction_id, branch_id):
            self.exploration_stack.pop()

    def record_backtracking_start(self, junction_id, context, filter_epoch, current_time):
        key = (context.branch_id, context.session_id)
        self.backtracking_history.setdefault(
            key, AnchorBacktrackingRecord(junction_id, context, filter_epoch, current_time))
        state = self.junctions[junction_id][1][context.branch_id]
        state['recovery_started'] = True
        state['recovery_session_id'] = context.session_id

    def awaiting_initial_boundary(self, branch_id, recovery_session_id):
        history = self.backtracking_history.get((branch_id, recovery_session_id))
        return history is not None and history.initial_boundary_report is None

    def receive_initial_boundary(self, packet, *, current_time, timeout):
        if packet.message_type is not RecoveryMessageType.BOUNDARY_ACTIVATED:
            return
        key = (packet.branch_id, packet.recovery_session_id)
        history = self.backtracking_history.get(key)
        if history is None or history.initial_boundary_report is not None or packet.timestamp < history.started_at:
            return
        context = history.context
        if is_recovery_broadcast_message_valid(
                packet, current_time, timeout, anchor_id=context.anchor_id, marker_id=context.root_id,
                branch_id=context.branch_id, exploration_session_id=context.exploration_session_id,
                recovery_session_id=context.session_id, filter_epoch=history.filter_epoch):
            history.initial_boundary_report = packet
            simulation_event(f'[AnchorInitialBoundaryConfirmed] junction={history.junction_id} '
                  f'branch={packet.branch_id} session={packet.recovery_session_id} '
                  f'origin={packet.origin_sender_id} t={current_time:.6f} message=BOUNDARY_ACTIVATED')

    def base_gate_progress(self, current_junction_id=None):
        branches = {
            (junction_id, branch_id): state
            for junction_id, (_, states) in self.junctions.items()
            for branch_id, state in states.items()
        }
        # An unopened mouth reached from the opposite side is another entrance
        # of the already explored physical Branch. Its own state is untouched.
        targets = {
            key: state for key, state in branches.items()
            if not (state.get('visited_from_opposite_side')
                    and state.get('opposite_entry_of') in branches
                    and state['opposite_entry_of'] != key
                    and not branches[state['opposite_entry_of']].get('visited_from_opposite_side'))
        }
        explored = started = boundaries = 0
        for (junction_id, branch_id), state in targets.items():
            explored += (state.get('exploration_complete') is True and state.get('marker_state') == 'VISITED')
            key = (branch_id, state.get('recovery_session_id'))
            history = self.backtracking_history.get(key)
            if history is None or history.junction_id != junction_id:
                continue
            started += 1
            boundaries += history.initial_boundary_report is not None
        if current_junction_id is None:
            current_junction_id = self.root_junction_id
        dfs_exhausted = bool(targets) and self.root_exploration_finished(current_junction_id)
        return DFSBaseGateProgress(
            len(targets), explored, started, boundaries, dfs_exhausted and explored == len(targets))

    def base_gate_event(self, current_junction_id=None):
        """Emit the compatibility event for removal of the existing Base end wall."""
        if self.gate_open_emitted:
            return None
        progress = self.base_gate_progress(current_junction_id)
        counts = (f'explored={progress.explored} branches={progress.total} '
                  f'boundary_created={progress.initial_boundaries} recovery_started={progress.recovery_started}')
        if progress.exploration_complete and not self.all_explored_logged:
            self.all_explored_logged = True
            simulation_event(f'[AllBranchesExplored] {counts}')
        if progress.total and progress.initial_boundaries == progress.total and not self.all_boundaries_logged:
            self.all_boundaries_logged = True
            simulation_event(f'[AllBranchesBoundaryCreated] {counts}')
        if base_gate_open_allowed(progress, base_gate_opened=self.gate_open_emitted):
            self.gate_open_emitted = True
            return 'BASE_GATE_OPEN'
        return None


def base_gate_open_allowed(progress, *, base_gate_opened):
    """Authorize end-wall removal from DFS, Recovery start and Boundary activation."""
    return (not base_gate_opened and progress.exploration_complete
            and progress.explored == progress.recovery_started == progress.initial_boundaries == progress.total)


# [CURRENT/SHARED] Branch ID·상태 dict·사유 문자열을 받아 visit_state를
# 무조건 VISITED로 바꾸고 marker_id가 있으면 marker_state도 VISITED로 설정한다.
# 탐색 상태만 기록한다. 물리 입구와 Recovery 소유권은 그대로 유지한다.
def mark_branch_visited(
    branch_id: str,
    branch_states: dict,
    reason: str,
    *,
    from_opposite_side: bool = False,
    opposite_entry_of: tuple[str, str] | None = None,
) -> None:

    # 탐색이 완료된 Branch의 상태 정보 가져오기
    state = branch_states[branch_id]
    state["exploration_complete"] = True

    if state["visit_state"] == "VISITED" and (
            state.get("marker_id") is None or state["marker_state"] == "VISITED"):
        return

    # A previously unvisited gate that stayed sealed has no reclosure to await.
    if (from_opposite_side and state["visit_state"] == "UNVISITED"
            and state["initial_sealed"] and not state["opened"]):
        state["visited_from_opposite_side"] = True
        state["opposite_entry_of"] = opposite_entry_of

    # 해당 Branch 자체를 탐색 완료(VISITED) 상태로 변경
    state["visit_state"] = "VISITED"

    # Branch에 Marker가 존재하면 Marker 역시 탐색 완료 상태로 변경
    if state.get("marker_id") is not None:
        state["marker_state"] = "VISITED"

    # 어떤 Branch가 어떤 이유로 VISITED 처리되었는지 로그 출력
    simulation_event(f"[BranchVisited] branch={branch_id} marker={state.get('marker_id')} "
          f"marker_state={state.get('marker_state')} reason={reason}")


# 현재 Junction에 정의된 DFS 탐색 순서(branch_order)를 따라
# 아직 탐색하지 않은 UNVISITED Branch 중 가장 먼저 나오는 Branch를 선택한다.
# Branch의 실제 LEFT/RIGHT/UP 방향은 사용하지 않고 DFS에 저장된 순서만 사용한다.
# [CURRENT] SELECT_NEXT_BRANCH에서 branch_order 순서상 첫 UNVISITED ID를
# 반환하고 없으면 None이다. ACTIVE 등 다른 상태는 선택하지 않으므로 None은
# 엄밀히 모든 Branch가 VISITED임을 별도로 검사한 결과는 아니다.
def find_next_unvisited_branch(
    branch_order: list[str],
    branch_states: dict,
) -> str | None:

    # DFS에 저장된 Branch 탐색 순서를 앞에서부터 확인
    for branch_id in branch_order:

        # 아직 방문하지 않은 Branch를 발견하면 다음 탐색 Branch로 반환
        if branch_states[branch_id]["visit_state"] == "UNVISITED":
            return branch_id

    # 모든 Branch가 이미 탐색되었다면 더 이상 선택할 Branch가 없음
    return None


# 최종 Base 복귀를 위해 어느 Branch의 Shepherd들을 FINAL_PUSH에 사용할지 선택한다.
# 모든 Branch 탐색이 끝난 뒤 Anchor heading은 처음 Root Junction에서
# Branch geometry를 등록할 때 저장한 junction_reference_yaw_deg로 복원된다.
# 따라서 그 기준에서 center_angle이 0°에 가장 가까운 Branch를 선택하고,
# 이후 해당 Branch의 Initial Shepherd들을 FINAL_PUSH Shepherd로 사용한다.
# [UNVERIFIED] 기존 FINAL_RETURN_PREP에서 중심각 절댓값이 최소인 Branch를
# 반환한다. 빈 목록이면 min 예외; 기존 Coverage 본문 미실행이며 현재 분산
# 복귀에서 이 단계까지의 연결은 확인되지 않았다.
def find_next_recovery_exploration_branch(branch_order, branch_states):
    """Use DFS ordering and skip Markers already recorded as visited."""
    eligible = [branch_id for branch_id in branch_order
                if branch_states[branch_id].get("marker_state") != "VISITED"]
    return find_next_unvisited_branch(eligible, branch_states)


def find_final_push_branch(branches: list[dict]) -> dict:

    # Junction 기준 정면 0°와 중심각 차이가 가장 작은 Branch 선택
    return min(
        branches,
        key=lambda branch: abs(normalize_angle(branch["center_angle"])),
    )



# Initial Branch Marker Creation
# 모든 Initial Shepherd boundary가 완성된 뒤, 각 Branch마다 가장 안쪽에 있으면서 중심선에 가까운 Shepherd 1대를 Marker로 남긴다.
# [CURRENT] 모든 초기 Guard READY 후 Main Loop에서 호출. Branch마다 현재 관측된
# 초기 Shepherd 중 최대 depth에서 GRID_SPACING 이내이면서 |lateral|이 최소인
# 한 대를 고정 MARKER로 전환한다. initial_shepherd_ids에서 제거하고 marker_id,
# marker_state=UNVISITED를 저장한다. 후보가 없으면 RuntimeError; 반환은 None.
# 완료/복귀용으로 서로 다른 Marker 타입을 만드는 코드는 이 경로에 없다.
def create_initial_branch_markers(
    observation: LocalObservation,
    branches: list[dict],
    branch_states: dict,
    robots_by_id: dict[int, environment.Robot],
) -> None:

    # Anchor-relative local 위치를 robot ID별로 저장
    local_position_by_id = {
        robot_id: local_position
        for robot_id, local_position
        in zip(observation.robot_ids, observation.relative_positions)
    }

    # 각 runtime Branch마다 Marker 1대 생성
    for branch in branches:
        branch_id = branch["id"]
        state = branch_states[branch_id]

        # 이미 Marker가 생성된 Branch는 제외
        if state["marker_id"] is not None:
            continue

        # 해당 Branch의 Initial Shepherd 집합 가져오기
        shepherd_ids = set(state["initial_shepherd_ids"])
        if not shepherd_ids:
            raise RuntimeError(f"No Initial Shepherds for {branch_id}")

        # 현재 Anchor observation에서 실제 관측되는 Shepherd만 사용
        shepherd_ids = {
            robot_id for robot_id in shepherd_ids
            if robot_id in local_position_by_id
        }
        if not shepherd_ids:
            raise RuntimeError(f"No observable Initial Shepherds for {branch_id}")

        # Branch-local 진행방향(axis), 폭방향(tangent), 입구 중심 가져오기
        axis = branch["branch_axis"].normalize()
        tangent = branch["entrance_tangent"].normalize()
        entrance_midpoint = branch["entrance_midpoint"]

        # Branch 입구에서 안쪽으로 얼마나 깊이 들어가 있는지 계산
        def branch_depth(robot_id: int) -> float:
            offset = local_position_by_id[robot_id] - entrance_midpoint
            return offset.dot(axis)

        # Branch 중심선에서 좌우로 얼마나 떨어져 있는지 계산
        def lateral_offset(robot_id: int) -> float:
            offset = local_position_by_id[robot_id] - entrance_midpoint
            return abs(offset.dot(tangent))

        # Initial Shepherd 중 가장 깊은 위치 확인
        max_depth = max(branch_depth(robot_id) for robot_id in shepherd_ids)

        # 최심부 로봇 주변 GRID_SPACING 이내의 Shepherd들을 Marker 후보로 선정
        depth_margin = environment.GRID_SPACING
        deepest_candidates = {
            robot_id for robot_id in shepherd_ids
            if branch_depth(robot_id) >= max_depth - depth_margin
        }

        if not deepest_candidates:
            raise RuntimeError(f"No deepest Marker candidates for {branch_id}")

        # 최심부 후보 중 Branch 중심선에 가장 가까운 Shepherd 1대를 Marker로 선택
        marker_id = min(deepest_candidates, key=lateral_offset)
        marker = robots_by_id[marker_id]

        # Debug용 Marker의 depth와 중심선 거리 저장
        marker_depth = branch_depth(marker_id)
        marker_lateral = lateral_offset(marker_id)

        # 선택된 Shepherd를 MARKER로 전환하고 현재 위치에 고정
        freeze_role_robot(marker, "MARKER", branch_id)

        # Marker가 된 로봇은 Initial Shepherd 집합에서 제거
        state["initial_shepherd_ids"].discard(marker_id)

        # 해당 Branch의 Marker로 등록하고 초기 상태를 UNVISITED로 설정
        state["marker_id"] = marker_id
        state["marker_state"] = "UNVISITED"

        # 생성된 Marker 정보 출력
        simulation_event(
            "[InitialMarkerCreated] "
            f"branch={branch_id} "
            f"marker_id={marker_id} "
            f"max_depth={max_depth:.3f} "
            f"marker_depth={marker_depth:.3f} "
            f"lateral_offset={marker_lateral:.3f} "
            f"deepest_candidates={len(deepest_candidates)} "
            f"state=UNVISITED sim_t={environment.simulation_time:.6f}"
        )



def initialize_runtime_branch_states(branches):
    """Create independent branch records for a Junction's outgoing geometry.

    opened tracks deliberate guard release until a boundary is locked again.
    initial_sealed tracks completion of the current formation pass.
    visit_state is the independent DFS lifecycle.
    """
    return {
        branch["id"]: {
            "initial_formation_phase": "INITIAL_RECRUITMENT",
            "initial_seed_id": None,
            "initial_seed_selected_at": None,
            "initial_seed_local_pose": None,
            "initial_max_recruitment_depth": None,
            "initial_seed_cohort_ids": set(),
            "initial_seed_hop_by_id": {},
            "initial_seed_hop_counts": [],
            "initial_cohort_frozen_at": None,
            "progressive_shepherd_ids": set(),
            "progressive_shepherd_hop_by_id": {},
            "initial_shepherd_ids": set(),
            "backtrack_shepherd_ids": set(),
            "initial_sealed": False,
            "opened": False,
            "marker_id": None,
            "marker_state": "UNVISITED",
            "visit_state": "UNVISITED",
            "exploration_complete": False,
            "recovery_started": False,
            "recovery_session_id": None,
            "initial_boundary_ids": frozenset(),
            "initial_boundary_created": False,
            "initial_boundary_created_at": None,
            "static_boundary_ids": frozenset(),
            "static_boundary_hold_active": False,
            "recovery_complete": False,
            "recovery_reclosed": False,
        }
        for branch in branches
    }


# Runtime Branch Selection
# DFS가 선택한 UNVISITED Branch를 ACTIVE로 전환하고, 해당 Branch 탐색 시작 명령을 출력한다.
# [CURRENT] Main Loop의 선택 단계에서 ID와 중앙 상태 dict를 받는다. UNVISITED만
# ACTIVE로 바꾸고 나머지는 유지한다. 출력은 명령 로그이며 메시지 전달은 아니다.
def select_runtime_branch(
    branch_id: str,
    branch_states: dict,
) -> None:

    # 선택하려는 Branch의 현재 상태 가져오기
    state = branch_states[branch_id]

    # UNVISITED Branch가 아니면 다시 선택하지 않음
    if state["visit_state"] != "UNVISITED":
        return

    # 선택된 Branch를 현재 탐색 중인 ACTIVE 상태로 전환
    state["visit_state"] = "ACTIVE"

    # Branch 선택 상태 출력
    simulation_event(
        "[BranchSelected] "
        f"branch={branch_id} "
        "state=ACTIVE"
    )

    # Anchor가 해당 Branch 탐색 시작 명령을 전달했음을 출력
    simulation_event(
        "[AnchorBroadcast] "
        f"EXPLORE {branch_id}"
    )



# Selected Branch Opening
# 선택된 Branch를 막고 있던 Initial Shepherd들을 NORMAL로 해제하여 입구를 열고, Marker는 그대로 남겨 Branch의 물리적 표시를 유지한다.
# [CURRENT] 선택 Branch의 initial_shepherd_ids만 release_shepherd_group()으로
# NORMAL 해제하고 opened=True를 저장한다. Marker는 남기고 다른 Branch 상태는
# 건드리지 않는다. 로그의 RELEASE 문구와 별도로 실제 역할 변경은 직접 함수 호출이다.
def open_selected_branch(
    branch_id: str,
    branch_states: dict,
    robots_by_id: dict[int, environment.Robot],
    *,
    exploration_session_id: int | None = None,
    protected_ids: frozenset[int] = frozenset(),
) -> bool:
    """Open a gate once, refusing to release Guards owned by live Recovery."""

    # 선택된 Branch의 현재 상태 가져오기
    state = branch_states[branch_id]
    if state["opened"]:
        return True
    # 해당 Branch 입구를 막고 있는 Initial Shepherd ID 집합
    marker_id = state["marker_id"]
    # The stored formation roster can outlive a robot's Guard role.
    shepherd_ids = {
        robot_id for robot_id in state["initial_shepherd_ids"]
        if robot_id != marker_id and (robot := robots_by_id.get(robot_id)) is not None
        and robot.role == "SHEPHERD" and getattr(robot, "role_branch", None) == branch_id
    }
    conflicts = shepherd_ids & protected_ids
    if conflicts:
        role_debug(f"branch-open-{branch_id}",
                   f"[BranchOpenDeferred] branch={branch_id} protected_ids={sorted(conflicts)}")
        return False

    if exploration_session_id is not None and (
            type(exploration_session_id) is not int or exploration_session_id < 0):
        raise ValueError("exploration session ID must be a nonnegative integer")

    # Branch 개방 시작 상태 출력
    simulation_event(
        "[BranchOpenStart] "
        f"branch={branch_id} "
        f"shepherd_count={len(shepherd_ids)} "
        f"marker_id={marker_id}"
    )

    # Initial Shepherd들에게 역할 해제 명령을 전달했음을 출력
    simulation_event(
        "[AnchorBroadcast] "
        f"branch={branch_id} "
        "command=RELEASE_INITIAL_SHEPHERD "
        f"ids={sorted(shepherd_ids)}"
    )

    # There is no actual Branch-open packet yet: the AnchorBroadcast above is
    # only a log.  In this simulator path, record the receiving Guard's local
    # history at the same authoritative release point, before its role changes.
    # Do not treat this Formation ID list as a recovery cohort.
    seeded_ids = []
    if exploration_session_id is not None:
        for robot_id in sorted(shepherd_ids):
            robot = robots_by_id[robot_id]
            robot.was_initial_shepherd = True
            robot.initial_shepherd_branch_id = branch_id
            robot.initial_shepherd_session_id = exploration_session_id
            robot.initial_shepherd_seed_valid = True
            reset_seed_motion_evidence(robot)
            seeded_ids.append(robot_id)
        simulation_event(
            "[FormerInitialShepherd] "
            f"branch={branch_id} session={exploration_session_id} "
            f"ids={seeded_ids} delivery=SIMULATOR_RELEASE_POINT"
        )

    # Initial Shepherd들을 NORMAL로 되돌려 Branch 입구를 개방.
    # History recorded above intentionally survives this role transition.
    # Marker는 이미 shepherd_ids에서 제외되어 있으므로 그대로 유지됨
    release_shepherd_group(shepherd_ids, robots_by_id)

    # 해당 Branch가 물리적으로 개방되었음을 상태에 기록
    state["opened"] = True

    # Marker를 유지한 채 Branch 개방 완료
    simulation_event(
        "[BranchOpened] "
        f"branch={branch_id} "
        f"marker_retained={marker_id}"
    )
    return True


def prepare_branch_reclosure(state):
    """Rearm guard formation while preserving the last physical gate state."""
    state["initial_shepherd_ids"].clear()
    state["initial_sealed"] = False


def invalidate_former_initial_shepherd_seeds(robots) -> None:
    """Retain audit history but invalidate it for a newly selected Branch.

    This is session rollover bookkeeping only.  It neither changes roles nor
    derives participation, movement, or a recovery cohort.
    """
    for robot in robots:
        robot.initial_shepherd_seed_valid = False
        robot.seed_exploration_history_valid = False

