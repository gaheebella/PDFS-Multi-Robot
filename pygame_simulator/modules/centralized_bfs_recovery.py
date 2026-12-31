"""Data contracts for an independent, marker-rooted recovery tree.

Recruitment supplies the already finalized target IDs. The graph is an
undirected adjacency mapping scoped to those IDs and the marker. Tree state is
independent of Robot instances and DMLST transaction state.
"""

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from enum import Enum
from heapq import heappop, heappush
import math
from types import MappingProxyType
from typing import Mapping, Optional

from .recovery_boundary import BoundaryDirectionResult


class BFSNodeState(str, Enum):
    ROOT = "ROOT"
    LEAF = "LEAF"
    INTERNAL = "INTERNAL"
    DISCONNECTED = "DISCONNECTED"


@dataclass(frozen=True)
class BFSRecoveryInput:
    recovery_session_id: int
    branch_id: str
    root_id: int
    recovery_target_ids: frozenset[int]
    connectivity_graph: Mapping[int, frozenset[int]]

    def __post_init__(self):
        targets = frozenset(self.recovery_target_ids)
        if self.root_id in targets:
            raise ValueError("root is a participant, not a recovery target")
        participants = targets | {self.root_id}
        graph = {node: frozenset(neighbors)
                 for node, neighbors in self.connectivity_graph.items()}
        if set(graph) != participants:
            raise ValueError("graph keys must match root and recovery targets")
        if any(node in neighbors or not neighbors <= participants
               for node, neighbors in graph.items()):
            raise ValueError("graph contains a self-link or out-of-scope neighbor")
        if any(node not in graph[neighbor]
               for node, neighbors in graph.items() for neighbor in neighbors):
            raise ValueError("connectivity graph must be undirected")
        object.__setattr__(self, "recovery_target_ids", targets)
        object.__setattr__(self, "connectivity_graph", MappingProxyType(graph))

    @property
    def participant_ids(self) -> frozenset[int]:
        return self.recovery_target_ids | {self.root_id}


@dataclass(frozen=True)
class BFSTreeSnapshot:
    """One immutable tree result; disconnected nodes have no parent or hop.

    Each mapping is keyed by every participant. Root and disconnected parent
    values are None; disconnected hop values are None. Children are empty for
    disconnected nodes. Producers are responsible for tree consistency.
    """

    root_id: int
    recovery_session_id: int
    branch_id: str
    participant_ids: frozenset[int]
    parent_by_id: Mapping[int, Optional[int]]
    children_by_id: Mapping[int, frozenset[int]]
    hop_by_id: Mapping[int, Optional[int]]
    node_state_by_id: Mapping[int, BFSNodeState]
    connected_ids: frozenset[int]
    disconnected_ids: frozenset[int]
    generation: Optional[int] = None

    def __post_init__(self):
        for name in ("participant_ids", "connected_ids", "disconnected_ids"):
            object.__setattr__(self, name, frozenset(getattr(self, name)))
        for name in ("parent_by_id", "hop_by_id", "node_state_by_id"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        object.__setattr__(self, "children_by_id", MappingProxyType({
            node: frozenset(children) for node, children in self.children_by_id.items()
        }))

    @property
    def bfs_hop_by_id(self) -> Mapping[int, Optional[int]]:
        return self.hop_by_id

    @property
    def tree_depth_by_id(self) -> Mapping[int, Optional[int]]:
        # A shortest-path tree has identical hop and depth values.
        return self.hop_by_id


@dataclass(frozen=True)
class ConstraintTreeSnapshot:
    """A marker-rooted spanning tree with separate graph hops and tree depths."""

    root_id: int
    recovery_session_id: int
    branch_id: str
    participant_ids: frozenset[int]
    parent_by_id: Mapping[int, Optional[int]]
    children_by_id: Mapping[int, frozenset[int]]
    bfs_hop_by_id: Mapping[int, Optional[int]]
    tree_depth_by_id: Mapping[int, Optional[int]]
    node_state_by_id: Mapping[int, BFSNodeState]
    connected_ids: frozenset[int]
    disconnected_ids: frozenset[int]
    generation: Optional[int] = None
    revision: int = 0

    def __post_init__(self):
        for name in ("participant_ids", "connected_ids", "disconnected_ids"):
            object.__setattr__(self, name, frozenset(getattr(self, name)))
        for name in ("parent_by_id", "bfs_hop_by_id", "tree_depth_by_id", "node_state_by_id"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        object.__setattr__(self, "children_by_id", MappingProxyType({
            node: frozenset(children) for node, children in self.children_by_id.items()
        }))


@dataclass(frozen=True)
class DetachedRecoveryComponent:
    members: frozenset[int]
    links: tuple[tuple[int, int], ...]


def detached_recovery_components(data, snapshot, *, previous=None, previous_links=()):
    """Keep a spanning set of live links for each non-Marker component."""
    detached = snapshot.disconnected_ids
    graph = data.connectivity_graph
    representatives = {rid: rid for rid in detached}

    def representative(rid):
        while representatives[rid] != rid:
            representatives[rid] = representatives[representatives[rid]]
            rid = representatives[rid]
        return rid

    retained = list(previous_links)
    if previous is not None:
        retained.extend((rid, parent) for rid, parent in previous.parent_by_id.items()
                        if parent is not None)
    live_edges = ((rid, peer) for rid in sorted(detached) for peer in sorted(graph[rid]) if rid < peer)
    links = []
    for a, b in (*retained, *live_edges):
        if a not in detached or b not in detached or b not in graph[a]:
            continue
        first, second = representative(a), representative(b)
        if first != second:
            representatives[second] = first
            links.append((min(a, b), max(a, b)))

    groups = defaultdict(set)
    component_links = defaultdict(list)
    for rid in sorted(detached):
        groups[representative(rid)].add(rid)
    for a, b in links:
        component_links[representative(a)].append((a, b))
    return tuple(DetachedRecoveryComponent(frozenset(nodes), tuple(component_links[key]))
                 for key, nodes in groups.items())


@dataclass(frozen=True)
class _PositionSnapshot:
    robot_id: int
    position: object


@dataclass(frozen=True)
class BoundaryParentPreference:
    """Boundary result and candidate vectors in the same robot-local frame.

    The caller supplies a fresh result from the existing boundary detector and
    direct candidate vectors for this exact session, branch, root and generation.
    This opt-in hint never adds participants or changes BFS hop distances.
    """
    recovery_session_id: int
    branch_id: str
    root_id: int
    generation: int
    direction: BoundaryDirectionResult
    candidate_vectors: Mapping[int, tuple[float, float]]


def _unit_vector(value):
    try:
        x, y = value
        if (isinstance(x, bool) or isinstance(y, bool)
                or not math.isfinite(x) or not math.isfinite(y)):
            return None
        length = math.hypot(x, y)
        if not math.isfinite(length) or length <= 1.0e-9:
            return None
        return x / length, y / length
    except (TypeError, ValueError, OverflowError):
        return None


def _boundary_parent(preference, data, generation, candidates, default):
    """Choose only among hop-1 neighbors; invalid evidence preserves BFS."""
    if (not isinstance(preference, BoundaryParentPreference) or generation is None
            or (preference.recovery_session_id, preference.branch_id,
                preference.root_id, preference.generation)
            != (data.recovery_session_id, data.branch_id, data.root_id, generation)):
        return default
    direction = preference.direction
    if (not isinstance(direction, BoundaryDirectionResult) or direction.valid is not True
            or direction.reason != 'DIRECT_RMM_GAP_BEARING'
            or type(direction.neighbor_count) is not int or direction.neighbor_count < 1):
        return default
    unit = _unit_vector(direction.direction_local)
    if unit is None or not isinstance(preference.candidate_vectors, Mapping):
        return default
    vectors = {candidate: _unit_vector(preference.candidate_vectors.get(candidate))
               for candidate in candidates}
    if any(vector is None for vector in vectors.values()):
        return default
    scores = {candidate: unit[0] * vector[0] + unit[1] * vector[1]
              for candidate, vector in vectors.items()}
    best = max(scores.values())
    # Preserve the first-discovered parent when equally aligned.
    if math.isclose(scores[default], best, abs_tol=1.0e-12):
        return default
    return min(candidate for candidate in candidates
               if math.isclose(scores[candidate], best, abs_tol=1.0e-12))


def build_connectivity_graph(robots, *, root_id, recovery_target_ids, anchor_id,
                             comm_range, line_of_sight):
    """Snapshot participant positions, then build a bidirectional LOS graph.

    ``line_of_sight`` is the simulator's visibility callback and receives
    objects with robot_id and copied position attributes in both directions.
    Target membership must already be finalized for the current session.
    Call synchronously, without advancing physics or mutating the map.
    """
    if (isinstance(comm_range, bool) or not isinstance(comm_range, (int, float))
            or not math.isfinite(comm_range) or comm_range < 0):
        raise ValueError("invalid communication range")
    if not callable(line_of_sight):
        raise TypeError("line_of_sight callback is required")
    targets = tuple(recovery_target_ids)
    if len(set(targets)) != len(targets):
        raise ValueError("duplicate recovery target ID")
    if root_id in targets or anchor_id == root_id or anchor_id in targets:
        raise ValueError("root and anchor cannot be recovery targets")
    index = {}
    for robot in robots:
        if robot.robot_id in index:
            raise ValueError("duplicate robot ID")
        index[robot.robot_id] = robot
    participants = set(targets) | {root_id}
    if not participants <= index.keys():
        raise ValueError("root or recovery target missing from robot inventory")
    positions = {}
    for node in participants:
        position = index[node].position.copy()
        if not math.isfinite(position.x) or not math.isfinite(position.y):
            raise ValueError("non-finite participant position")
        positions[node] = _PositionSnapshot(node, position)
    graph = {node: set() for node in participants}
    ordered = sorted(participants)
    # Broad-phase buckets only. Keep the original distance and directed LOS tests.
    # A cell wider than the radio range also leaves room for rounding at its edge.
    cell_size = 2.0 * max(1.0, comm_range)
    cells = {}
    buckets = defaultdict(list)
    for node in ordered:
        position = positions[node].position
        cell = (math.floor(position.x / cell_size), math.floor(position.y / cell_size))
        cells[node] = cell
        buckets[cell].append(node)
    for first in ordered:
        x, y = cells[first]
        nearby = sorted(second
                        for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                        for second in buckets.get((x + dx, y + dy), ())
                        if second > first)
        for second in nearby:
            a, b = positions[first], positions[second]
            if (math.hypot(a.position.x - b.position.x, a.position.y - b.position.y)
                    <= comm_range and line_of_sight(a, b) and line_of_sight(b, a)):
                graph[first].add(second)
                graph[second].add(first)
    return MappingProxyType({node: frozenset(neighbors) for node, neighbors in graph.items()})


def _bfs_parent_and_hops(data):
    root = data.root_id
    graph = data.connectivity_graph
    participants = data.participant_ids
    parents = {node: None for node in participants}
    hops = {node: None for node in participants}
    hops[root] = 0
    queue = deque([root])
    while queue:
        current = queue.popleft()
        for neighbor in sorted(graph[current]):
            if hops[neighbor] is not None:
                continue
            parents[neighbor] = current
            hops[neighbor] = hops[current] + 1
            queue.append(neighbor)
    return parents, hops


def build_bfs_tree(recovery_input: BFSRecoveryInput, *, generation=None,
                   boundary_preferences=None, preferred_parents=None):
    """Build a scoped tree, optionally preferring a verified boundary direction.

    Formation edges point root to child; recovery follows child to parent.
    Without fresh, valid boundary evidence the first-discovered parent remains.
    """
    if not isinstance(recovery_input, BFSRecoveryInput):
        raise TypeError("recovery_input must be BFSRecoveryInput")
    root = recovery_input.root_id
    graph = recovery_input.connectivity_graph
    participants = recovery_input.participant_ids
    parents, hops = _bfs_parent_and_hops(recovery_input)
    children = {node: set() for node in participants}
    connected = frozenset(node for node in participants if hops[node] is not None)
    disconnected = participants - connected
    if boundary_preferences is not None:
        if not isinstance(boundary_preferences, Mapping):
            raise TypeError("boundary_preferences must be a mapping")
        for node in connected - {root}:
            candidates = tuple(neighbor for neighbor in graph[node]
                               if hops[neighbor] == hops[node] - 1)
            if len(candidates) > 1:
                parents[node] = _boundary_parent(boundary_preferences.get(node),
                                                  recovery_input, generation,
                                                  candidates, parents[node])
    for node, parent in (preferred_parents or {}).items():
        if (node in connected and node != root and parent in graph[node]
                and hops[parent] == hops[node] - 1):
            parents[node] = parent
    # Children are derived solely from the final child-to-parent assignments.
    for node in connected - {root}:
        children[parents[node]].add(node)
    states = {node: (BFSNodeState.ROOT if node == root else
                     BFSNodeState.DISCONNECTED if node in disconnected else
                     BFSNodeState.INTERNAL if children[node] else BFSNodeState.LEAF)
              for node in participants}
    return BFSTreeSnapshot(root, recovery_input.recovery_session_id,
                           recovery_input.branch_id, participants, parents, children,
                           hops, states, connected, disconnected, generation)


def _constraint_tree_relations(data, parents, hops):
    nodes, root = data.participant_ids, data.root_id
    if set(parents) != nodes:
        raise ValueError("parent mapping must cover the recovery scope")
    connected = frozenset(node for node, hop in hops.items() if hop is not None)
    disconnected = nodes - connected
    if parents[root] is not None or any(parents[node] is not None for node in disconnected):
        raise ValueError("the Marker and disconnected nodes must have no parent")
    children = {node: set() for node in nodes}
    for node in connected - {root}:
        parent = parents[node]
        if parent not in data.connectivity_graph[node]:
            raise ValueError("parent must be a direct communication neighbor")
        children[parent].add(node)

    depths = dict.fromkeys(nodes)
    depths[root] = 0
    queue = deque([root])
    while queue:
        parent = queue.popleft()
        for child in children[parent]:
            depths[child] = depths[parent] + 1
            queue.append(child)
    # With one parent per reachable non-root, any chain outside this traversal
    # contains a cycle and cannot reach the Marker.
    if any(depths[node] is None for node in connected):
        raise ValueError("parent cycle prevents a path to the Marker")

    states = {node: BFSNodeState.DISCONNECTED for node in disconnected}
    states[root] = BFSNodeState.ROOT
    for node in connected - {root}:
        states[node] = BFSNodeState.INTERNAL if children[node] else BFSNodeState.LEAF
    return children, depths, states, connected, disconnected


def build_constraint_tree(data: BFSRecoveryInput, parent_by_id, *, anchor_id, generation=None, revision=0):
    """Rebuild a spanning tree from one parent entry per scoped participant.

    The root in data is the Branch Marker or the Global Anchor. Use a None
    parent for the root and for targets outside its communication component.
    """
    if not isinstance(data, BFSRecoveryInput):
        raise TypeError("data must be BFSRecoveryInput")
    if anchor_id in data.participant_ids:
        raise ValueError("Anchor cannot participate in the recovery tree")
    if type(revision) is not int or revision < 0:
        raise ValueError("revision must be a nonnegative integer")
    parents = dict(parent_by_id)
    _, hops = _bfs_parent_and_hops(data)
    children, depths, states, connected, disconnected = _constraint_tree_relations(data, parents, hops)
    return ConstraintTreeSnapshot(
        data.root_id, data.recovery_session_id, data.branch_id, data.participant_ids,
        parents, children, hops, depths, states, connected, disconnected, generation, revision,
    )


def validate_constraint_tree_snapshot(data: BFSRecoveryInput, snapshot: ConstraintTreeSnapshot, *, anchor_id):
    """Verify the tree and shortest graph hops against the live scoped graph."""
    if not isinstance(data, BFSRecoveryInput) or not isinstance(snapshot, ConstraintTreeSnapshot):
        raise TypeError("expected BFSRecoveryInput and ConstraintTreeSnapshot")
    if anchor_id in data.participant_ids:
        raise ValueError("Anchor cannot participate in the recovery tree")
    if type(snapshot.revision) is not int or snapshot.revision < 0:
        raise ValueError("invalid constraint tree revision")
    if (snapshot.root_id, snapshot.recovery_session_id, snapshot.branch_id, snapshot.participant_ids) != (
            data.root_id, data.recovery_session_id, data.branch_id, data.participant_ids):
        raise ValueError("snapshot Marker, session, Branch or target scope mismatch")

    _, hops = _bfs_parent_and_hops(data)
    children, depths, states, connected, disconnected = _constraint_tree_relations(data, snapshot.parent_by_id, hops)
    if (snapshot.connected_ids != connected or snapshot.disconnected_ids != disconnected
            or snapshot.children_by_id != children):
        raise ValueError("invalid tree partition or child relationships")
    for actual, expected, label in (
            (snapshot.bfs_hop_by_id, hops, "shortest BFS hops"),
            (snapshot.tree_depth_by_id, depths, "tree depths"),
            (snapshot.node_state_by_id, states, "node states")):
        if (actual.keys() != expected.keys()
                or any(actual[node] != value or type(actual[node]) is not type(value)
                       for node, value in expected.items())):
            raise ValueError(f"invalid {label}")


@dataclass(frozen=True)
class ConstraintReparentCandidate:
    """A validated proposal tied to the exact snapshot it was built from."""

    base_snapshot: ConstraintTreeSnapshot
    snapshot: ConstraintTreeSnapshot


def build_constraint_reparent_candidate(data, snapshot, node, parent, *, anchor_id):
    """Propose a new parent on the current graph without changing live state."""
    validate_constraint_tree_snapshot(data, snapshot, anchor_id=anchor_id)
    if node == snapshot.root_id or node not in snapshot.connected_ids or node == parent:
        raise ValueError("only a connected non-root node can change its parent")
    if parent not in snapshot.connected_ids or parent not in data.connectivity_graph[node]:
        raise ValueError("new parent must be a direct neighbor with a path to the Marker")
    ancestor = parent
    while ancestor is not None:
        if ancestor == node:
            raise ValueError("a descendant cannot become its ancestor's parent")
        ancestor = snapshot.parent_by_id[ancestor]

    parents = dict(snapshot.parent_by_id)
    parents[node] = parent
    candidate = build_constraint_tree(
        data, parents, anchor_id=anchor_id, generation=snapshot.generation,
        revision=snapshot.revision + 1,
    )
    validate_constraint_tree_snapshot(data, candidate, anchor_id=anchor_id)
    return ConstraintReparentCandidate(snapshot, candidate)


def _repair_constraint_parents(data, previous, *, detached_links=(), prefer_shallow_repairs=False):
    """Keep the live parent forest and attach orphan components to the root."""
    graph = data.connectivity_graph
    nodes = data.participant_ids
    parents = dict.fromkeys(nodes)
    children = {node: set() for node in nodes}
    for node in nodes - {data.root_id}:
        parent = previous.parent_by_id.get(node)
        if parent in graph[node]:
            parents[node] = parent
            children[parent].add(node)

    # Carry over the previously protected detached forest. It supplies local
    # edges only. The Marker traversal below is the sole rooting operation.
    detached_neighbors = defaultdict(set)
    for a, b in detached_links:
        if (a in previous.disconnected_ids and b in previous.disconnected_ids
                and a in graph and b in graph[a]):
            detached_neighbors[a].add(b)
            detached_neighbors[b].add(a)
    visited = set()
    for seed in sorted(detached_neighbors):
        if seed in visited:
            continue
        visited.add(seed)
        queue = deque([seed])
        while queue:
            node = queue.popleft()
            for peer in sorted(detached_neighbors[node] - visited):
                visited.add(peer)
                parents[peer] = node
                children[node].add(peer)
                queue.append(peer)

    rooted = set()
    pending = deque([data.root_id])
    frontier = []
    rooted_depths = {} if prefer_shallow_repairs else None
    while pending or frontier:
        while pending:
            node = pending.popleft()
            rooted.add(node)
            if rooted_depths is not None:
                parent = parents[node]
                rooted_depths[node] = 0 if parent is None else rooted_depths[parent] + 1
            pending.extend(children[node])
            for neighbor in graph[node] - rooted:
                # Attach at the old component root when possible so every
                # surviving parent within that component can be retained.
                if rooted_depths is not None:
                    heappush(frontier, (parents[neighbor] is not None, rooted_depths[node] + 1, neighbor, node))
                else:
                    heappush(frontier, (parents[neighbor] is not None, neighbor, node))
        if not frontier:
            break
        if rooted_depths is not None:
            _, _, node, parent = heappop(frontier)
        else:
            _, node, parent = heappop(frontier)
        if node in rooted:
            continue
        pending.append(node)
        # A link into the middle of an orphan subtree requires reversing only
        # the path from that entry node to the old component root.
        reversed_nodes = set()
        while node is not None:
            if node in reversed_nodes or node in rooted:
                raise ValueError("previous parent assignments do not form an orphan tree")
            reversed_nodes.add(node)
            old_parent = parents[node]
            if old_parent is not None:
                children[old_parent].remove(node)
            parents[node] = parent
            children[parent].add(node)
            node, parent = old_parent, node
    for node in nodes - rooted:
        parents[node] = None
    return parents


def maintain_constraint_tree(data: BFSRecoveryInput, previous=None, *, anchor_id, generation,
                             detached_links=(), allow_target_additions=False, prefer_shallow_repairs=False):
    """Initialize from BFS or repair the last validated tree on a newer graph."""
    if not isinstance(data, BFSRecoveryInput):
        raise TypeError("data must be BFSRecoveryInput")
    if type(generation) is not int or generation < 0:
        raise ValueError("generation must be a nonnegative integer")
    if previous is None:
        parents = build_bfs_tree(data).parent_by_id
    else:
        if not isinstance(previous, ConstraintTreeSnapshot):
            raise TypeError("previous must be a ConstraintTreeSnapshot")
        same_scope = (previous.root_id, previous.recovery_session_id, previous.branch_id) == (
            data.root_id, data.recovery_session_id, data.branch_id)
        same_members = previous.participant_ids == data.participant_ids
        valid_expansion = allow_target_additions and previous.participant_ids <= data.participant_ids
        if not same_scope or not (same_members or valid_expansion):
            raise ValueError("recovery context or target scope changed")
        if previous.generation is None or generation <= previous.generation:
            raise ValueError("generation must increase")
        parents = _repair_constraint_parents(
            data, previous, detached_links=detached_links, prefer_shallow_repairs=prefer_shallow_repairs)
    result = build_constraint_tree(data, parents, anchor_id=anchor_id, generation=generation)
    validate_constraint_tree_snapshot(data, result, anchor_id=anchor_id)
    return result


class DynamicConstraintTree:
    """Publish validated graph updates and proposals. Callers serialize updates."""

    def __init__(self, *, anchor_id):
        self._anchor_id = anchor_id
        self._data = None
        self._snapshot = None

    @property
    def snapshot(self):
        return self._snapshot

    @property
    def graph_input(self):
        return self._data

    def update_graph(self, data, *, generation, detached_links=(), allow_target_additions=False,
                     prefer_shallow_repairs=False):
        snapshot = maintain_constraint_tree(
            data, self.snapshot, anchor_id=self._anchor_id, generation=generation, detached_links=detached_links,
            allow_target_additions=allow_target_additions, prefer_shallow_repairs=prefer_shallow_repairs,
        )
        self._data, self._snapshot = data, snapshot
        return snapshot

    def publish_reparent(self, proposal: ConstraintReparentCandidate):
        current = self.snapshot
        candidate = proposal.snapshot
        if (current is None or proposal.base_snapshot is not current
                or type(candidate.generation) is not int
                or candidate.generation != current.generation
                or candidate.revision != current.revision + 1):
            raise ValueError("stale constraint tree proposal")
        validate_constraint_tree_snapshot(self._data, candidate, anchor_id=self._anchor_id)
        if not current.connected_ids <= candidate.connected_ids:
            raise ValueError("reparenting would lose a path to the Marker")
        self._snapshot = candidate
        return candidate

    def remove_target(self, robot_id, *, prefer_shallow_repairs=False):
        """Shrink the live graph only if the remaining tree keeps its paths."""
        current = self.snapshot
        if current is None or robot_id not in self._data.recovery_target_ids:
            return None
        data = self._data
        reduced = BFSRecoveryInput(
            data.recovery_session_id, data.branch_id, data.root_id,
            data.recovery_target_ids - {robot_id},
            {node: neighbors - {robot_id} for node, neighbors in data.connectivity_graph.items()
             if node != robot_id},
        )
        parents = _repair_constraint_parents(reduced, current, prefer_shallow_repairs=prefer_shallow_repairs)
        candidate = build_constraint_tree(
            reduced, parents, anchor_id=self._anchor_id, generation=current.generation,
            revision=current.revision + 1,
        )
        if not (current.connected_ids - {robot_id}) <= candidate.connected_ids:
            return None
        validate_constraint_tree_snapshot(reduced, candidate, anchor_id=self._anchor_id)
        self._data, self._snapshot = reduced, candidate
        return candidate


def build_same_hop_reparent_candidate(snapshot, node, parent):
    """Update the affected relationships for a live lower-hop neighbor."""
    old_parent = snapshot.parent_by_id[node]
    if snapshot.hop_by_id[parent] != snapshot.hop_by_id[node] - 1 or old_parent is None:
        raise ValueError("expected a connected node and a lower-hop parent")
    if parent == old_parent:
        return snapshot
    parents = dict(snapshot.parent_by_id)
    parents[node] = parent
    children = dict(snapshot.children_by_id)
    children[old_parent] = children[old_parent] - {node}
    children[parent] = children[parent] | {node}
    states = dict(snapshot.node_state_by_id)
    for changed in (old_parent, parent):
        if changed != snapshot.root_id:
            states[changed] = BFSNodeState.INTERNAL if children[changed] else BFSNodeState.LEAF
    return replace(snapshot, parent_by_id=parents, children_by_id=children,
                   node_state_by_id=states)


def validate_bfs_snapshot(data: BFSRecoveryInput, snapshot: BFSTreeSnapshot):
    """Reject incomplete, inconsistent or non-shortest tree results."""
    if not isinstance(data, BFSRecoveryInput) or not isinstance(snapshot, BFSTreeSnapshot):
        raise TypeError("expected BFSRecoveryInput and BFSTreeSnapshot")
    nodes, root, graph = data.participant_ids, data.root_id, data.connectivity_graph
    if ((snapshot.root_id, snapshot.recovery_session_id, snapshot.branch_id,
         snapshot.participant_ids) != (root, data.recovery_session_id, data.branch_id, nodes)
            or any(set(mapping) != nodes for mapping in
                   (snapshot.parent_by_id, snapshot.children_by_id,
                    snapshot.hop_by_id, snapshot.node_state_by_id))
            or snapshot.connected_ids & snapshot.disconnected_ids
            or snapshot.connected_ids | snapshot.disconnected_ids != nodes):
        raise ValueError("snapshot scope or partition mismatch")
    if (root not in snapshot.connected_ids or snapshot.parent_by_id[root] is not None
            or type(snapshot.hop_by_id[root]) is not int or snapshot.hop_by_id[root] != 0
            or snapshot.node_state_by_id[root] is not BFSNodeState.ROOT):
        raise ValueError("invalid root")
    expected_children = {node: set() for node in nodes}
    for node in nodes:
        parent, hop = snapshot.parent_by_id[node], snapshot.hop_by_id[node]
        if node in snapshot.disconnected_ids:
            if (parent is not None or hop is not None or snapshot.children_by_id[node]
                    or snapshot.node_state_by_id[node] is not BFSNodeState.DISCONNECTED):
                raise ValueError("invalid disconnected node")
            if graph[node] & snapshot.connected_ids:
                raise ValueError("disconnected node adjacent to connected node")
        elif node != root:
            if (type(hop) is not int or hop < 1 or parent not in snapshot.connected_ids
                    or parent not in graph[node] or type(snapshot.hop_by_id[parent]) is not int
                    or snapshot.hop_by_id[parent] != hop - 1):
                raise ValueError("invalid parent or hop")
            expected_children[parent].add(node)
        if node in snapshot.connected_ids:
            for neighbor in graph[node]:
                neighbor_hop = snapshot.hop_by_id[neighbor]
                if (neighbor not in snapshot.connected_ids or type(neighbor_hop) is not int
                        or type(hop) is not int or abs(neighbor_hop - hop) > 1):
                    raise ValueError("snapshot does not contain shortest graph hops")
    for node in nodes:
        if snapshot.children_by_id[node] != expected_children[node]:
            raise ValueError("parent and child relationships disagree")
        if node in snapshot.connected_ids and node != root:
            state = BFSNodeState.INTERNAL if expected_children[node] else BFSNodeState.LEAF
            if snapshot.node_state_by_id[node] is not state:
                raise ValueError("invalid node classification")


class DynamicBFSTree:
    """Publish complete validated snapshots for one recovery session.

    Call once per simulation step; this object does not schedule itself. Updates
    are synchronous: callers must serialize concurrent access and prevent robot
    or map changes while the graph is captured. On failure the previous snapshot
    is retained. Create a new instance for a different session, branch or root.
    """

    def __init__(self):
        self._snapshot = None

    @property
    def snapshot(self):
        return self._snapshot

    def update_graph(self, data: BFSRecoveryInput, *, generation,
                     boundary_preferences=None):
        if not isinstance(data, BFSRecoveryInput):
            raise TypeError("data must be BFSRecoveryInput")
        if type(generation) is not int or generation < 0:
            raise ValueError("generation must be a nonnegative integer")
        previous = self._snapshot
        if previous is not None:
            if ((data.recovery_session_id, data.branch_id, data.root_id)
                    != (previous.recovery_session_id, previous.branch_id, previous.root_id)):
                raise ValueError("recovery context changed")
            if generation <= previous.generation:
                raise ValueError("generation must increase")
        candidate = build_bfs_tree(data, generation=generation,
                                   boundary_preferences=boundary_preferences,
                                   preferred_parents=previous.parent_by_id if previous else None)
        validate_bfs_snapshot(data, candidate)
        if candidate.generation != generation:
            raise ValueError("snapshot generation mismatch")
        self._snapshot = candidate
        return candidate

    def publish_reparent(self, data, candidate):
        if self.snapshot is None or candidate.generation != self.snapshot.generation:
            raise ValueError("stale parent change")
        validate_bfs_snapshot(data, candidate)
        self._snapshot = candidate

    def update_from_robots(self, robots, *, recovery_session_id, branch_id, root_id,
                           recovery_target_ids, anchor_id, comm_range, line_of_sight,
                           generation, boundary_preferences=None):
        targets = tuple(recovery_target_ids)
        graph = build_connectivity_graph(
            robots, root_id=root_id, recovery_target_ids=targets, anchor_id=anchor_id,
            comm_range=comm_range, line_of_sight=line_of_sight)
        data = BFSRecoveryInput(recovery_session_id, branch_id, root_id, targets, graph)
        return self.update_graph(data, generation=generation,
                                 boundary_preferences=boundary_preferences)
