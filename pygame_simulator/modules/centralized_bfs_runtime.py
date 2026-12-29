"""Session-scoped safety decisions for the centralized recovery backend."""

from dataclasses import dataclass

from .centralized_bfs_recovery import (
    BFSNodeState, BFSRecoveryInput, ConstraintReparentCandidate, ConstraintTreeSnapshot,
    DynamicBFSTree, DynamicConstraintTree, build_bfs_tree, build_connectivity_graph,
    build_constraint_tree, detached_recovery_components, validate_bfs_snapshot,
    validate_constraint_tree_snapshot,
)
from .recovery_target_evidence import classify_recovery_target
from .recovery_boundary import boundary_tree_exit_allowed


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
        if snapshot_validator is not None:
            snapshot_validator(graph_input, snapshot)
        elif isinstance(snapshot, ConstraintTreeSnapshot):
            validate_constraint_tree_snapshot(graph_input, snapshot, anchor_id=context.anchor_id)
        else:
            validate_bfs_snapshot(graph_input, snapshot)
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
            or snapshot.tree_depth_by_id[parent] != snapshot.tree_depth_by_id[rid] - 1
            or rid not in snapshot.children_by_id[parent] or link_valid is not True):
        return stop('INVALID_PARENT_LINK', parent)
    return BFSMotionEligibility(True, 'BFS_NODE_READY', parent)


class CentralizedBFSRuntime:
    """One ACK-authorized, frozen-target recovery session, independent of DMLST."""

    def __init__(self, context, target_ids, *, start_acknowledged, use_constraint_tree=False):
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
        self.tree = (DynamicConstraintTree(anchor_id=context.anchor_id)
                     if use_constraint_tree else DynamicBFSTree())
        self.generation = 0
        self.graph_input = None
        self.update_count = 0
        self.parent_switches = 0
        self.role_switches = 0

    @property
    def uses_constraint_tree(self):
        return isinstance(self.tree, DynamicConstraintTree)

    @property
    def tree_graph_input(self):
        """Graph used to validate the published Tree, including a legacy BFS trial."""
        return getattr(self, '_bfs_planning_graph', None) or self.graph_input

    def publish_bfs_reparent(self, data, candidate):
        self.tree.publish_reparent(data, candidate)
        self._bfs_planning_graph = data

    def propose_constraint_replan(self, parent_by_id):
        """Rebuild a trial topology on the measured graph for live publication."""
        current = self.tree.snapshot
        if not self.uses_constraint_tree or current is None:
            raise ValueError('a live Constraint Tree is required')
        candidate = build_constraint_tree(
            self.graph_input, parent_by_id, anchor_id=self.context.anchor_id,
            generation=current.generation, revision=current.revision + 1,
        )
        return ConstraintReparentCandidate(current, candidate)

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
        if self.uses_constraint_tree:
            prior_links = getattr(self, 'detached_links', ())
            candidate = self.tree.update_graph(data, generation=self.generation + 1, detached_links=prior_links)
        else:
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
        self._bfs_planning_graph = None
        if self.uses_constraint_tree:
            self.detached_components = detached_recovery_components(
                data, candidate, previous=before, previous_links=prior_links)
            self.detached_links = tuple(edge for component in self.detached_components for edge in component.links)
            neighbors = {rid: set() for rid in candidate.disconnected_ids}
            for a, b in self.detached_links:
                neighbors[a].add(b)
                neighbors[b].add(a)
            self.detached_neighbors = neighbors
            self.repaired_parent_ids = frozenset(
                rid for rid in (before.connected_ids & candidate.connected_ids) - {ctx.root_id}
                if before.parent_by_id[rid] not in graph[rid]) if before is not None else frozenset()
            self.rejoined_ids = (before.disconnected_ids & candidate.connected_ids
                                 if before is not None else frozenset())
            self.newly_detached_ids = (before.connected_ids & candidate.disconnected_ids
                                       if before is not None else candidate.disconnected_ids)
            self.reconnection_states = dict.fromkeys(candidate.disconnected_ids, 'WAITING_FOR_GUIDANCE')
            if not hasattr(self, 'last_parent_bearing'):
                self.last_parent_bearing = {}
            expired = (self.last_parent_bearing.keys() - candidate.participant_ids) | self.rejoined_ids
            for rid in expired:
                self.last_parent_bearing.pop(rid, None)
        return candidate

    def remember_parent_bearing(self, robot_id, parent_id, bearing_world, now):
        """Record a current direct observation in this Recovery session."""
        current = self.tree.snapshot
        if (robot_id in current.connected_ids and parent_id is not None
                and current.parent_by_id[robot_id] == parent_id
                and parent_id in self.graph_input.connectivity_graph[robot_id]):
            self.last_parent_bearing[robot_id] = parent_id, bearing_world, now

    def reconnection_bearing(self, robot_id, now, *, max_age):
        """Use a recent boundary-of-component bearing toward a rooted peer."""
        evidence = self.last_parent_bearing.get(robot_id)
        if evidence is not None:
            parent, bearing, observed = evidence
            tree = self.tree.snapshot
            if (robot_id in tree.disconnected_ids and parent in tree.connected_ids
                    and 0 <= now - observed <= max_age):
                return bearing
        return None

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

    def completion_verified(self, ledger, *, participant_scope_verified):
        """Apply the existing scope proof to the frozen ledger and final Tree."""
        return (self.matches_completion_ledger(ledger) and self.tree_exit_complete
                and ledger.completion_verified(participant_scope_verified=participant_scope_verified))

    def release_boundary(self, robot):
        """Release a connected navigator once the caller has fresh exit guidance."""
        rid = robot.robot_id
        snapshot = self.tree.snapshot
        if (snapshot is None or rid not in self.boundary_ids or rid not in snapshot.connected_ids
                or getattr(robot, 'recovery_boundary_hold', False)
                or not boundary_tree_exit_allowed(robot, self.context)):
            return False
        return self._exit_tree(robot)

    def exit_arrived(self, robot):
        """Commit a Tree without this arrived relay only if reachability is preserved."""
        if (not getattr(robot, 'recovery_junction_return_complete', False)
                or not getattr(robot, 'recovery_target_member', False)
                or getattr(robot, 'recovery_target_session_id', None) != self.context.session_id
                or not boundary_tree_exit_allowed(robot, self.context, junction_arrived=True)):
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
        remaining = self.active_ids - {rid}
        if self.uses_constraint_tree:
            candidate = self.tree.remove_target(rid)
            if candidate is None:
                return False
            data = self.tree.graph_input
        else:
            def without_target(source):
                return BFSRecoveryInput(
                    source.recovery_session_id, source.branch_id, source.root_id, remaining,
                    {node: neighbors - {rid} for node, neighbors in source.connectivity_graph.items()
                     if node != rid},
                )

            planning = without_target(self.tree_graph_input)
            candidate = build_bfs_tree(planning, generation=before.generation, preferred_parents=before.parent_by_id)
            if (not before.children_by_id[rid] <= candidate.connected_ids
                    or not (before.connected_ids - {rid}) <= candidate.connected_ids):
                return False
            data = without_target(self.graph_input)
            self.publish_bfs_reparent(planning, candidate)
        self.graph_input = data
        self.active_ids.remove(rid)
        self.exited_ids.add(rid)
        self.parent_switches += sum(before.parent_by_id[node] != candidate.parent_by_id[node]
                                    for node in remaining)
        self.role_switches += sum(before.node_state_by_id[node] != candidate.node_state_by_id[node]
                                  for node in remaining)
        return True
