"""Session-scoped safety decisions for the centralized recovery backend."""

from dataclasses import dataclass

from .centralized_bfs_recovery import (
    BFSNodeState, BFSRecoveryInput, DynamicBFSTree, build_connectivity_graph,
    build_bfs_tree, validate_bfs_snapshot,
)
from .recovery_target_evidence import classify_recovery_target


@dataclass(frozen=True)
class BFSMotionEligibility:
    allowed: bool
    reason: str
    parent_id: int | None = None


def check_bfs_motion_eligibility(robot, root, context, target_ids, graph_input, snapshot,
                                 *, link_valid, leaf_only=False, filter_context=None,
                                 snapshot_validator=None):
    """Validate the published tree and common recovery motion restrictions.

    ``link_valid`` must be a fresh direct connectivity observation; none of
    the DMLST confirmation or handover fields are inferred or written here.
    """
    def stop(reason, parent=None):
        return BFSMotionEligibility(False, reason, parent)

    if (type(context.session_id) is not int or context.session_id < 0
            or not isinstance(context.branch_id, str) or not context.branch_id
            or (graph_input.recovery_session_id, graph_input.branch_id, graph_input.root_id)
            != (context.session_id, context.branch_id, context.root_id)
            or root is None or root.robot_id != context.root_id
            or getattr(root, 'role', None) != 'MARKER'
            or getattr(root, 'role_branch', None) != context.branch_id
            or context.anchor_id == context.root_id):
        return stop('INVALID_CONTEXT_OR_ROOT')
    try:
        (snapshot_validator or validate_bfs_snapshot)(graph_input, snapshot)
    except (TypeError, ValueError, KeyError):
        return stop('INVALID_TREE')
    rid = robot.robot_id
    if rid == context.root_id:
        return stop('ROOT')
    rmm_received = (getattr(robot, 'recovery_marked', False) is True
                    and getattr(robot, 'recovery_marking_session_id', None) == context.session_id)
    filter_eligible = ('FILTER' in classify_recovery_target(
        robot, context, filter_context).basis) if filter_context is not None else False
    if (rid == context.anchor_id or rid not in target_ids
            or rid not in graph_input.recovery_target_ids
            or not getattr(robot, 'recovery_target_member', False)
            or getattr(robot, 'recovery_target_session_id', None) != context.session_id
            or not (rmm_received or filter_eligible)
            or getattr(robot, 'role', None) not in ('NORMAL', 'SHEPHERD')
            or getattr(robot, 'role_frozen', False)):
        return stop('NOT_CURRENT_TARGET')
    if (getattr(robot, 'recovery_boundary_hold', False)
            or getattr(robot, 'recovery_initial_shepherd_hold', False)
            or getattr(robot, 'recovery_filter_formation_hold', False)
            or getattr(robot, 'dmlst_recovery_complete', False)
            or getattr(robot, 'recovery_junction_return_complete', False)):
        return stop('COMMON_RECOVERY_HOLD')
    state = snapshot.node_state_by_id.get(rid)
    if (state not in (BFSNodeState.LEAF, BFSNodeState.INTERNAL)
            or rid not in snapshot.connected_ids or (leaf_only and state is not BFSNodeState.LEAF)):
        return stop('NOT_ELIGIBLE_TREE_NODE')
    parent = snapshot.parent_by_id.get(rid)
    if (parent is None or parent not in snapshot.connected_ids
            or parent not in graph_input.connectivity_graph[rid]
            or snapshot.hop_by_id[parent] != snapshot.hop_by_id[rid] - 1
            or rid not in snapshot.children_by_id[parent] or link_valid is not True):
        return stop('INVALID_PARENT_LINK', parent)
    return BFSMotionEligibility(True, 'BFS_NODE_READY', parent)


class CentralizedBFSRuntime:
    """One ACK-authorized, frozen-target recovery session, independent of DMLST."""

    def __init__(self, context, target_ids, *, start_acknowledged):
        if start_acknowledged is not True:
            raise ValueError('Recovery Start ACK is required')
        if (type(context.session_id) is not int or context.session_id < 0
                or not isinstance(context.branch_id, str) or not context.branch_id
                or type(context.root_id) is not int or type(context.anchor_id) is not int
                or context.root_id == context.anchor_id):
            raise ValueError('invalid recovery session or branch')
        self.context = context
        self.target_ids = frozenset(target_ids)
        if not self.target_ids or context.root_id in self.target_ids or context.anchor_id in self.target_ids:
            raise ValueError('invalid finalized target set')
        self.active_ids = set(self.target_ids)
        self.boundary_ids = set()
        self.exited_ids = set()
        self.tree = DynamicBFSTree()
        self.generation = 0
        self.graph_input = None
        self.update_count = 0
        self.parent_switches = 0
        self.role_switches = 0

    def refresh(self, robots, *, root, anchor_id, comm_range, line_of_sight):
        ctx = self.context
        if (root is None or root.robot_id != ctx.root_id or root.role != 'MARKER'
                or getattr(root, 'role_branch', None) != ctx.branch_id
                or anchor_id != ctx.anchor_id):
            raise ValueError('invalid recovery root or anchor')
        index = {robot.robot_id: robot for robot in robots}
        if len(index) != len(robots) or not self.target_ids <= index.keys():
            raise ValueError('missing or duplicated recovery target')
        for rid in self.target_ids:
            robot = index[rid]
            if (not getattr(robot, 'recovery_target_member', False)
                    or getattr(robot, 'recovery_target_session_id', None) != ctx.session_id):
                raise ValueError('target membership changed')
        graph = build_connectivity_graph(
            robots, root_id=ctx.root_id, recovery_target_ids=self.active_ids,
            anchor_id=anchor_id, comm_range=comm_range, line_of_sight=line_of_sight)
        data = BFSRecoveryInput(ctx.session_id, ctx.branch_id, ctx.root_id, self.active_ids, graph)
        before = self.tree.snapshot
        candidate = self.tree.update_graph(data, generation=self.generation + 1)
        if before is not None:
            shared = before.participant_ids & candidate.participant_ids
            self.parent_switches += sum(before.parent_by_id[i] != candidate.parent_by_id[i]
                                        for i in shared if i != ctx.root_id)
            self.role_switches += sum(before.node_state_by_id[i] != candidate.node_state_by_id[i]
                                      for i in shared if i != ctx.root_id)
        self.generation += 1
        self.update_count += 1
        self.graph_input = data
        return candidate

    def enter_boundary(self, robot_id):
        """Switch navigation while keeping the robot and its radio links in the Tree."""
        snapshot = self.tree.snapshot
        if (snapshot is None or robot_id not in self.active_ids
                or robot_id not in snapshot.connected_ids):
            return False
        self.boundary_ids.add(robot_id)
        return True

    @property
    def junction_approach_ids(self):
        """Boundary navigators released from the Tree but still in Recovery."""
        return self.boundary_ids & self.exited_ids

    @property
    def tree_exit_complete(self):
        snapshot = self.tree.snapshot
        context = self.context
        return (not self.active_ids and not self.junction_approach_ids
                and self.exited_ids == self.target_ids and snapshot is not None
                and (snapshot.recovery_session_id, snapshot.branch_id, snapshot.root_id)
                == (context.session_id, context.branch_id, context.root_id)
                and snapshot.participant_ids == {context.root_id})

    def matches_completion_ledger(self, ledger):
        return (ledger is not None and ledger.session_id == self.context.session_id
                and ledger.target_ids == self.target_ids)

    def release_boundary(self, robot):
        """Release a connected navigator once the caller has fresh exit guidance."""
        rid = robot.robot_id
        snapshot = self.tree.snapshot
        if snapshot is None or rid not in self.boundary_ids or rid not in snapshot.connected_ids:
            return False
        return self._exit_tree(robot)

    def exit_arrived(self, robot):
        """Commit a Tree without this arrived relay only if reachability is preserved."""
        if (not getattr(robot, 'recovery_junction_return_complete', False)
                or not getattr(robot, 'recovery_target_member', False)
                or getattr(robot, 'recovery_target_session_id', None) != self.context.session_id):
            return False
        rid = robot.robot_id
        if rid not in self.junction_approach_ids:
            snapshot = self.tree.snapshot
            if snapshot is None or rid not in snapshot.connected_ids or not self._exit_tree(robot):
                return False
        self.boundary_ids.discard(rid)
        return True

    def _exit_tree(self, robot):
        rid = robot.robot_id
        if (self.tree.snapshot is None or self.graph_input is None or rid not in self.active_ids
                or not getattr(robot, 'recovery_target_member', False)
                or getattr(robot, 'recovery_target_session_id', None) != self.context.session_id):
            return False
        before = self.tree.snapshot
        graph = self.graph_input.connectivity_graph
        remaining = self.active_ids - {rid}
        data = BFSRecoveryInput(self.context.session_id, self.context.branch_id, self.context.root_id,
                                remaining, {node: neighbors - {rid}
                                            for node, neighbors in graph.items() if node != rid})
        candidate = build_bfs_tree(data, generation=before.generation, preferred_parents=before.parent_by_id)
        if (not before.children_by_id[rid] <= candidate.connected_ids
                or not (before.connected_ids - {rid}) <= candidate.connected_ids):
            return False
        self.tree.publish_reparent(data, candidate)
        self.graph_input = data
        self.active_ids.remove(rid)
        self.exited_ids.add(rid)
        self.parent_switches += sum(before.parent_by_id[node] != candidate.parent_by_id[node]
                                    for node in remaining)
        return True
