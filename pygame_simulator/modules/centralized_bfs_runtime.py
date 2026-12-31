"""Session-scoped safety decisions for the centralized recovery backend."""

from dataclasses import dataclass

from .centralized_bfs_recovery import (
    BFSNodeState, BFSRecoveryInput, ConstraintReparentCandidate, ConstraintTreeSnapshot,
    DynamicBFSTree, DynamicConstraintTree, build_bfs_tree, build_connectivity_graph,
    build_constraint_tree, detached_recovery_components, validate_bfs_snapshot,
    validate_constraint_tree_snapshot,
)
from .recovery_target_evidence import classify_recovery_target
from .recovery_boundary import activate_static_boundary, boundary_tree_exit_allowed
from .robot_fsm import RecoveryNavigationPhase


@dataclass(frozen=True)
class BFSMotionEligibility:
    allowed: bool
    reason: str
    parent_id: int | None = None


def check_bfs_motion_eligibility(robot, root, context, target_ids, graph_input, snapshot,
                                 *, link_valid, leaf_only=False, filter_context=None,
                                 snapshot_validator=None, moving_root=False):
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
            or (moving_root and context.anchor_id != context.root_id)
            or (not moving_root and (getattr(root, 'role', None) != 'MARKER'
                                    or getattr(root, 'role_branch', None) != context.branch_id
                                    or context.anchor_id == context.root_id))):
        return stop('INVALID_CONTEXT_OR_ROOT')
    try:
        if snapshot_validator is not None:
            snapshot_validator(graph_input, snapshot)
        elif isinstance(snapshot, ConstraintTreeSnapshot):
            validate_constraint_tree_snapshot(
                graph_input, snapshot, anchor_id=None if moving_root else context.anchor_id)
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
    in_session = (getattr(robot, 'global_recovery_session_id', None) == context.session_id
                  if moving_root else
                  getattr(robot, 'recovery_target_member', False)
                  and getattr(robot, 'recovery_target_session_id', None) == context.session_id
                  and (rmm_received or filter_eligible))
    if (rid == context.anchor_id or rid not in target_ids
            or rid not in graph_input.recovery_target_ids
            or not in_session
            or getattr(robot, 'role', None) not in ('NORMAL', 'SHEPHERD')
            or getattr(robot, 'role_frozen', False)):
        return stop('NOT_CURRENT_TARGET')
    if (getattr(robot, 'recovery_boundary_static_hold', False)
            or getattr(robot, 'recovery_boundary_hold', False)
            or getattr(robot, 'recovery_initial_shepherd_hold', False)
            or getattr(robot, 'recovery_filter_formation_hold', False)
            or (not moving_root and (getattr(robot, 'dmlst_recovery_complete', False)
                                    or getattr(robot, 'recovery_junction_return_complete', False)))):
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

    def __init__(self, context, target_ids, *, start_acknowledged, use_constraint_tree=False, moving_root=False):
        if start_acknowledged is not True:
            raise ValueError('Recovery Start ACK is required')
        if (type(context.session_id) is not int or context.session_id < 0
                or not isinstance(context.branch_id, str) or not context.branch_id
                or type(context.root_id) is not int or type(context.anchor_id) is not int
                or (context.root_id == context.anchor_id) != moving_root
                or (moving_root and not use_constraint_tree)):
            raise ValueError('invalid recovery session or branch')
        self.context = context
        self.moving_root = moving_root
        self.target_ids = frozenset(target_ids)
        if ((not self.target_ids and not moving_root)
                or context.root_id in self.target_ids or context.anchor_id in self.target_ids):
            raise ValueError('invalid finalized target set')
        self.active_ids = set(self.target_ids)
        self.stationary_ids = set()
        self.route_bearings = {}
        self.boundary_ids = set()
        self.boundary_history_ids = set()
        self.initial_boundary_ids = frozenset()
        self.initial_boundary_created_at = None
        self.static_boundary_ids = frozenset()
        self.junction_guidance_relays = {}
        self.exited_ids = set()
        self.tree = (DynamicConstraintTree(anchor_id=self.excluded_anchor_id)
                     if use_constraint_tree else DynamicBFSTree())
        self.generation = 0
        self.graph_input = None
        self.update_count = 0
        self.parent_switches = 0
        self.role_switches = 0

    @property
    def excluded_anchor_id(self):
        return None if self.moving_root else self.context.anchor_id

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
            self.graph_input, parent_by_id, anchor_id=self.excluded_anchor_id,
            generation=current.generation, revision=current.revision + 1,
        )
        return ConstraintReparentCandidate(current, candidate)

    def queue_parent_review(self, ids, reason):
        """Store the review reason and the candidate IDs served in its current sweep."""
        if not hasattr(self, 'pending_parent_reviews'):
            self.pending_parent_reviews = {}
        for rid in ids:
            self.pending_parent_reviews[rid] = (reason, set())

    def add_global_targets(self, ids):
        """Stage Global membership for the next measured graph update."""
        ids = frozenset(ids)
        if (not self.moving_root or self.context.root_id in ids
                or any(type(rid) is not int or rid < 0 for rid in ids)):
            raise ValueError('invalid Global target expansion')
        self.target_ids |= ids
        self.active_ids.update(ids)

    def refresh(self, robots, *, root, anchor_id, comm_range, line_of_sight,
                prefer_shallow_repairs=False, review_parent_changes=False):
        ctx = self.context
        if (root is None or root.robot_id != ctx.root_id
                or (not self.moving_root and (root.role != 'MARKER'
                                             or getattr(root, 'role_branch', None) != ctx.branch_id))
                or anchor_id != ctx.anchor_id):
            raise ValueError('invalid recovery root or anchor')
        index = {robot.robot_id: robot for robot in robots}
        if len(index) != len(robots) or not self.target_ids <= index.keys():
            raise ValueError('missing or duplicated recovery target')
        # Exited, arrived targets remain in the frozen ledger. Their live
        # Robot state can now belong to another Branch.
        for rid in self.active_ids | self.junction_approach_ids:
            robot = index[rid]
            owned = (getattr(robot, 'global_recovery_session_id', None) == ctx.session_id
                     if self.moving_root else
                     getattr(robot, 'recovery_target_member', False)
                     and getattr(robot, 'recovery_target_session_id', None) == ctx.session_id)
            if not owned:
                raise ValueError('target membership changed')
        return self.refresh_measured_graph(
            robots, comm_range=comm_range, line_of_sight=line_of_sight,
            prefer_shallow_repairs=prefer_shallow_repairs, review_parent_changes=review_parent_changes)

    def refresh_measured_graph(self, robots, *, comm_range, line_of_sight,
                               prefer_shallow_repairs=False, review_parent_changes=False):
        """Refresh the measured graph, including a staged Global ownership transfer."""
        ctx = self.context
        graph = build_connectivity_graph(
            robots, root_id=ctx.root_id, recovery_target_ids=self.active_ids,
            anchor_id=self.excluded_anchor_id, comm_range=comm_range, line_of_sight=line_of_sight)
        data = BFSRecoveryInput(ctx.session_id, ctx.branch_id, ctx.root_id, self.active_ids, graph)
        before = self.tree.snapshot
        if self.uses_constraint_tree:
            prior_links = getattr(self, 'detached_links', ())
            candidate = self.tree.update_graph(
                data, generation=self.generation + 1, detached_links=prior_links,
                allow_target_additions=self.moving_root, prefer_shallow_repairs=prefer_shallow_repairs)
        else:
            candidate = self.tree.update_graph(data, generation=self.generation + 1)
        review_repairs = self.uses_constraint_tree and (review_parent_changes or prefer_shallow_repairs)
        if before is not None:
            shared = before.participant_ids & candidate.participant_ids
            if review_repairs:
                changed_parents = {rid for rid in shared - {ctx.root_id}
                                   if before.parent_by_id[rid] != candidate.parent_by_id[rid]}
                self.parent_switches += len(changed_parents)
            else:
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
            if review_repairs and before is not None:
                repaired = candidate.connected_ids & (changed_parents | (candidate.participant_ids - shared))
                if repaired:
                    self.queue_parent_review(repaired, 'REPAIR')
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

    @property
    def initial_boundary_created(self):
        return self.initial_boundary_created_at is not None

    @property
    def static_boundary_hold_active(self):
        return bool(self.static_boundary_ids)

    def commit_initial_boundary(self, candidates, robots_by_id, context, *, current_time):
        """Freeze the first nonempty candidate set without changing its Tree links."""
        if self.initial_boundary_created or not candidates:
            return
        if ((context.recovery_session_id, context.branch_id, context.root_marker_id,
             context.exploration_session_id, context.anchor_id)
                != (self.context.session_id, self.context.branch_id, self.context.root_id,
                    self.context.exploration_session_id, self.context.anchor_id)
                or not candidates.keys() <= self.active_ids | self.junction_approach_ids):
            raise ValueError("Static Boundary candidates must belong to the active Recovery session")
        self.initial_boundary_ids = self.static_boundary_ids = frozenset(candidates)
        self.initial_boundary_created_at = current_time
        for rid, direction in candidates.items():
            activate_static_boundary(robots_by_id[rid], context, direction)

    def release_static_boundaries_for_global_recovery(self, robots_by_id):
        """Global Recovery entry point. Ordinary Branch completion keeps the hold."""
        for rid in self.static_boundary_ids:
            robot = robots_by_id[rid]
            robot.recovery_boundary_static_hold = False
            robot.recovery_boundary_active = robot.recovery_boundary_detected = False
            robot.recovery_boundary_session_id = robot.recovery_boundary_branch_id = None
            robot.recovery_static_boundary_guidance = None
            robot.recovery_boundary_direction_valid = False
            robot.recovery_boundary_direction_local = None
            robot.recovery_boundary_reason = 'GLOBAL_RECOVERY_STARTED'
            approaching = rid in self.junction_approach_ids
            robot.recovery_boundary_navigation_active = approaching
            robot.recovery_navigation_phase = (
                RecoveryNavigationPhase.JUNCTION_APPROACH if approaching else RecoveryNavigationPhase.INACTIVE)
        self.static_boundary_ids = frozenset()

    def enter_boundary(self, robot_id):
        """Start Junction navigation while keeping the existing radio links."""
        snapshot = self.tree.snapshot
        if (snapshot is None or robot_id in self.static_boundary_ids or robot_id not in self.active_ids
                or robot_id not in snapshot.connected_ids):
            return False
        self.boundary_ids.add(robot_id)
        self.boundary_history_ids.add(robot_id)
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

    def ordinary_recovery_complete(self, ledger):
        """All non-Boundary targets have arrived and safely exited the Tree."""
        return (self.matches_completion_ledger(ledger)
                and (self.target_ids - self.static_boundary_ids) <= ledger.arrived_ids
                and (self.active_ids | self.junction_approach_ids) <= self.static_boundary_ids)

    def static_passage(self, robots_by_id):
        """Identify moving targets and held endpoints still owned by this Tree runtime."""
        endpoints = frozenset(
            rid for rid in self.static_boundary_ids
            if robots_by_id[rid].recovery_boundary_static_hold
            and robots_by_id[rid].recovery_boundary_session_id == self.context.session_id
            and robots_by_id[rid].recovery_boundary_branch_id == self.context.branch_id)
        if not endpoints:
            return {}
        return {
            rid: endpoints for rid in (self.active_ids | self.junction_approach_ids) - endpoints
            if robots_by_id[rid].recovery_target_member
            and robots_by_id[rid].recovery_target_session_id == self.context.session_id
            and not (robots_by_id[rid].recovery_initial_shepherd_hold
                     or robots_by_id[rid].recovery_filter_formation_hold
                     or robots_by_id[rid].recovery_boundary_hold
                     or robots_by_id[rid].recovery_junction_return_complete
                     or getattr(robots_by_id[rid], 'role_frozen', False))
        }

    def release_boundary(self, robot, *, prefer_shallow_repairs=False, review_parent_changes=False):
        """Release a connected navigator once the caller has fresh exit guidance."""
        rid = robot.robot_id
        snapshot = self.tree.snapshot
        if (snapshot is None or rid not in self.boundary_ids or rid not in snapshot.connected_ids
                or getattr(robot, 'recovery_boundary_hold', False)
                or not boundary_tree_exit_allowed(robot, self.context)):
            return False
        return self._exit_tree(robot, prefer_shallow_repairs=prefer_shallow_repairs,
                               review_parent_changes=review_parent_changes)

    def exit_arrived(self, robot, *, prefer_shallow_repairs=False, review_parent_changes=False):
        """Commit a Tree without this arrived relay only if reachability is preserved."""
        if (self.moving_root or getattr(robot, 'recovery_initial_shepherd_hold', False)
                or getattr(robot, 'role_frozen', False)
                or not getattr(robot, 'recovery_junction_return_complete', False)
                or not getattr(robot, 'recovery_target_member', False)
                or getattr(robot, 'recovery_target_session_id', None) != self.context.session_id
                or not boundary_tree_exit_allowed(robot, self.context, junction_arrived=True)):
            return False
        rid = robot.robot_id
        if rid not in self.junction_approach_ids:
            snapshot = self.tree.snapshot
            if (snapshot is None or rid not in snapshot.connected_ids
                    or not self._exit_tree(robot, prefer_shallow_repairs=prefer_shallow_repairs,
                                           review_parent_changes=review_parent_changes)):
                return False
        self.boundary_ids.discard(rid)
        return True

    def _exit_tree(self, robot, *, prefer_shallow_repairs=False, review_parent_changes=False):
        rid = robot.robot_id
        if (self.tree.snapshot is None or self.graph_input is None or rid not in self.active_ids
                or not getattr(robot, 'recovery_target_member', False)
                or getattr(robot, 'recovery_target_session_id', None) != self.context.session_id):
            return False
        before = self.tree.snapshot
        remaining = self.active_ids - {rid}
        if self.uses_constraint_tree:
            candidate = self.tree.remove_target(rid, prefer_shallow_repairs=prefer_shallow_repairs)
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
        if self.uses_constraint_tree and (review_parent_changes or prefer_shallow_repairs):
            getattr(self, 'pending_parent_reviews', {}).pop(rid, None)
            repaired = {node for node in remaining & candidate.connected_ids
                        if before.parent_by_id[node] != candidate.parent_by_id[node]}
            if repaired:
                self.queue_parent_review(repaired, 'REPAIR')
        return True
