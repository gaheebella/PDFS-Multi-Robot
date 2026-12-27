"""Tests for the independent BFS recovery data contracts."""

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pygame_simulator.modules.centralized_bfs_recovery import (
    BFSNodeState, BFSRecoveryInput, BFSTreeSnapshot, BoundaryParentPreference,
    DynamicBFSTree, build_bfs_tree, build_connectivity_graph,
)
from pygame_simulator.modules.recovery_boundary import BoundaryDirectionResult


class CentralizedBFSRecoveryDataTests(unittest.TestCase):
    def test_configured_flag_and_states(self):
        config = Path(__file__).parent / "modules" / "config.py"
        statements = ast.parse(config.read_text()).body
        values = [ast.literal_eval(statement.value) for statement in statements
                  if isinstance(statement, ast.Assign)
                  and any(isinstance(target, ast.Name)
                          and target.id == "ENABLE_CENTRALIZED_BFS_RECOVERY"
                          for target in statement.targets)]
        self.assertEqual(len(values), 1)
        self.assertIs(type(values[0]), bool)
        self.assertEqual({state.value for state in BFSNodeState},
                         {"ROOT", "LEAF", "INTERNAL", "DISCONNECTED"})

    def test_input_scope_and_defensive_copy(self):
        graph = {9: {1}, 1: {9}, 2: set()}
        targets = {1, 2}
        data = BFSRecoveryInput(4, "B0", 9, targets, graph)
        graph[9].clear()
        targets.add(3)
        self.assertEqual(data.participant_ids, {9, 1, 2})
        self.assertEqual(data.connectivity_graph[9], {1})
        with self.assertRaises(TypeError):
            data.connectivity_graph[9] = frozenset()

    def test_rejects_out_of_scope_and_invalid_graph(self):
        for targets, graph in [({1}, {9: {1, 7}, 1: {9}}),
                               ({1}, {9: {1}, 1: set()}),
                               ({9}, {9: set()})]:
            with self.subTest(graph=graph), self.assertRaises(ValueError):
                BFSRecoveryInput(4, "B0", 9, targets, graph)

    def test_snapshot_independent_immutable_copy(self):
        children = {9: {1}, 1: set(), 2: set()}
        parents = {9: None, 1: 9, 2: None}
        snapshot = BFSTreeSnapshot(
            9, 4, "B0", {9, 1, 2}, parents, children,
            {9: 0, 1: 1, 2: None},
            {9: BFSNodeState.ROOT, 1: BFSNodeState.LEAF,
             2: BFSNodeState.DISCONNECTED}, {9, 1}, {2}, generation=3,
        )
        children[9].clear()
        parents[1] = None
        self.assertEqual(snapshot.children_by_id[9], {1})
        self.assertEqual(snapshot.parent_by_id[1], 9)
        self.assertEqual(snapshot.disconnected_ids, {2})
        with self.assertRaises(TypeError):
            snapshot.parent_by_id[1] = None


class Position:
    def __init__(self, x, y=0):
        self.x, self.y = x, y

    def copy(self):
        return Position(self.x, self.y)


def robot(robot_id, x, y=0):
    return SimpleNamespace(robot_id=robot_id, position=Position(x, y))


class CentralizedBFSTreeTests(unittest.TestCase):
    def tree(self, graph, root=0):
        data = BFSRecoveryInput(7, "B0", root, set(graph) - {root}, graph)
        tree = build_bfs_tree(data, generation=5)
        self.assertEqual(tree.parent_by_id[root], None)
        self.assertEqual(tree.hop_by_id[root], 0)
        self.assertEqual(tree.connected_ids | tree.disconnected_ids, tree.participant_ids)
        for node in tree.connected_ids - {root}:
            parent = tree.parent_by_id[node]
            self.assertIn(parent, graph[node])
            self.assertIn(node, tree.children_by_id[parent])
            self.assertEqual(tree.hop_by_id[node], tree.hop_by_id[parent] + 1)
            seen = set()
            while node != root:
                self.assertNotIn(node, seen)
                seen.add(node)
                node = tree.parent_by_id[node]
        for node in tree.disconnected_ids:
            self.assertIsNone(tree.parent_by_id[node])
            self.assertIsNone(tree.hop_by_id[node])
            self.assertEqual(tree.node_state_by_id[node], BFSNodeState.DISCONNECTED)
        return tree

    def test_chain(self):
        t = self.tree({0: {1}, 1: {0, 2}, 2: {1}})
        self.assertEqual(dict(t.hop_by_id), {0: 0, 1: 1, 2: 2})
        self.assertEqual(t.node_state_by_id[1], BFSNodeState.INTERNAL)
        self.assertEqual(t.node_state_by_id[2], BFSNodeState.LEAF)

    def test_branches_and_cycle_with_deterministic_parent(self):
        t = self.tree({0: {2, 1}, 1: {0, 3, 4}, 2: {0, 3},
                       3: {1, 2}, 4: {1}})
        self.assertEqual(t.parent_by_id[3], 1)
        self.assertEqual(t.children_by_id[0], {1, 2})
        self.assertEqual(t.children_by_id[1], {3, 4})

    def test_disconnected_and_root_only(self):
        t = self.tree({0: {1}, 1: {0}, 2: {3}, 3: {2}})
        self.assertEqual(t.disconnected_ids, {2, 3})
        self.assertEqual(self.tree({0: set()}).node_state_by_id[0], BFSNodeState.ROOT)

    def test_graph_scope_range_and_bidirectional_visibility(self):
        robots = [robot(0, 0), robot(1, 1), robot(2, 2), robot(3, 1), robot(99, 1)]
        calls = []
        def los(a, b):
            calls.append((a.robot_id, b.robot_id))
            return (a.robot_id, b.robot_id) != (2, 1)
        graph = build_connectivity_graph(robots, root_id=0, recovery_target_ids=[1, 2],
                                         anchor_id=99, comm_range=1, line_of_sight=los)
        self.assertEqual(dict(graph), {0: {1}, 1: {0}, 2: set()})
        self.assertIn((2, 1), calls)
        robots[1].position.x = 50
        self.assertEqual(graph[0], {1})
        self.assertEqual(self.tree(graph).disconnected_ids, {2})

    def test_invalid_inputs(self):
        robots = [robot(0, 0), robot(1, 1)]
        def build(items=robots, root=0, targets=(1,), anchor=99):
            return build_connectivity_graph(items, root_id=root, recovery_target_ids=targets,
                                            anchor_id=anchor, comm_range=1,
                                            line_of_sight=lambda a, b: True)
        for args in ((robots, 3, (1,), 99), (robots + [robot(1, 3)], 0, (1,), 99),
                     (robots, 0, (1, 1), 99), (robots, 0, (1,), 1)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                build(*args)
        for graph in ({1: set()}, {0: {2}, 1: set()}, {0: {1}, 1: set()}):
            with self.subTest(graph=graph), self.assertRaises(ValueError):
                BFSRecoveryInput(7, "B0", 0, {1}, graph)

    def test_hop_restriction_and_parent_child_consistency(self):
        # All participants can have the same RMM status: no RMM field is read.
        graph = {0: {1, 2}, 1: {0, 3, 6}, 2: {0, 3},
                 3: {1, 2, 4, 5, 6}, 4: {3, 5}, 5: {3, 4}, 6: {1, 3}}
        data = BFSRecoveryInput(7, "B0", 0, {1, 2, 3, 4, 5, 6}, graph)
        hint = BoundaryParentPreference(7, "B0", 0, 5,
            BoundaryDirectionResult(True, (1, 0), 'DIRECT_RMM_GAP_BEARING', 1),
            {1: (-1, 0), 2: (0, 1), 4: (1, 0), 5: (1, 0),
             6: (1, 0), 99: (1, 0)})
        t = build_bfs_tree(data, generation=5, boundary_preferences={3: hint})
        self.assertEqual(t.parent_by_id[3], 2)
        self.assertEqual(t.hop_by_id[3], 2)
        self.assertEqual(t.hop_by_id[6], 2)
        self.assertEqual(t.hop_by_id[4], 3)
        self.assertNotIn(3, t.children_by_id[1])
        self.assertIn(3, t.children_by_id[2])
        for parent, children in t.children_by_id.items():
            for child in children:
                self.assertEqual(t.parent_by_id[child], parent)
                self.assertEqual(t.hop_by_id[child], t.hop_by_id[parent] + 1)
        self.assertNotIn(99, t.participant_ids)
        self.assertNotIn(99, t.parent_by_id.values())

    def test_invalid_stale_or_missing_direction_retains_default(self):
        data = BFSRecoveryInput(7, "B0", 0, {1, 2, 3},
                                {0: {1, 2}, 1: {0, 3}, 2: {0, 3}, 3: {1, 2}})
        valid = BoundaryDirectionResult(True, (1, 0), 'DIRECT_RMM_GAP_BEARING', 1)
        hints = [None,
                 BoundaryParentPreference(6, "B0", 0, 5, valid, {1: (-1, 0), 2: (1, 0)}),
                 BoundaryParentPreference(7, "B0", 0, 4, valid, {1: (-1, 0), 2: (1, 0)}),
                 BoundaryParentPreference(7, "B0", 0, 5,
                     BoundaryDirectionResult(False, None, 'NO_DIRECT_EXPLICIT_RMM_GAP', 0), {}),
                 BoundaryParentPreference(7, "B0", 0, 5,
                     BoundaryDirectionResult(True, (float('nan'), 0), 'DIRECT_RMM_GAP_BEARING', 1), {}),
                 BoundaryParentPreference(7, "B0", 0, 5, valid, {2: (1, 0)})]
        for hint in hints:
            with self.subTest(hint=hint):
                t = build_bfs_tree(data, generation=5, boundary_preferences={3: hint})
                self.assertEqual(t.parent_by_id[3], 1)
        t = build_bfs_tree(data, boundary_preferences={3: hints[1]})
        self.assertEqual(t.parent_by_id[3], 1)


class DynamicBFSTreeTests(unittest.TestCase):
    def data(self, graph):
        return BFSRecoveryInput(7, "B0", 0, {1, 2, 3}, graph)

    def test_rebuild_roles_parent_disconnect_and_reconnect(self):
        dynamic = DynamicBFSTree()
        chain = self.data({0: {1}, 1: {0, 2}, 2: {1, 3}, 3: {2}})
        first = dynamic.update_graph(chain, generation=1)
        self.assertEqual(first.parent_by_id[3], 2)
        self.assertEqual(first.node_state_by_id[2], BFSNodeState.INTERNAL)
        self.assertEqual(first.node_state_by_id[3], BFSNodeState.LEAF)
        shortcut = self.data({0: {1}, 1: {0, 2, 3}, 2: {1, 3}, 3: {1, 2}})
        shortcut_tree = dynamic.update_graph(shortcut, generation=2)
        self.assertEqual(shortcut_tree.parent_by_id[3], 1)
        self.assertEqual(shortcut_tree.node_state_by_id[2], BFSNodeState.LEAF)
        branch = self.data({0: {1}, 1: {0, 2, 3}, 2: {1}, 3: {1}})
        second = dynamic.update_graph(branch, generation=3)
        self.assertEqual(second.parent_by_id[3], 1)
        self.assertEqual(second.node_state_by_id[2], BFSNodeState.LEAF)
        self.assertNotIn(3, second.children_by_id[2])
        third = dynamic.update_graph(chain, generation=4)
        self.assertEqual(third.node_state_by_id[2], BFSNodeState.INTERNAL)
        self.assertEqual(third.parent_by_id[3], 2)
        disconnected = self.data({0: {1}, 1: {0}, 2: {3}, 3: {2}})
        fourth = dynamic.update_graph(disconnected, generation=5)
        self.assertEqual(fourth.disconnected_ids, {2, 3})
        self.assertIsNone(fourth.parent_by_id[3])
        isolated_root = self.data({0: set(), 1: {2}, 2: {1, 3}, 3: {2}})
        fifth = dynamic.update_graph(isolated_root, generation=6)
        self.assertEqual(fifth.connected_ids, {0})
        self.assertIs(fifth.node_state_by_id[0], BFSNodeState.ROOT)
        sixth = dynamic.update_graph(branch, generation=7)
        self.assertEqual(sixth.parent_by_id[3], 1)
        repeated = dynamic.update_graph(branch, generation=8)
        self.assertEqual(sixth.parent_by_id, repeated.parent_by_id)
        self.assertEqual(sixth.children_by_id, repeated.children_by_id)
        self.assertEqual(sixth.hop_by_id, repeated.hop_by_id)
        self.assertEqual(sixth.node_state_by_id, repeated.node_state_by_id)
        self.assertEqual(first.parent_by_id[3], 2)

    def test_positions_rebuild_and_failed_update_preserves_snapshot(self):
        dynamic = DynamicBFSTree()
        robots = [robot(0, 0), robot(1, 1), robot(2, 2), robot(3, 3)]
        def update(step):
            return dynamic.update_from_robots(
                robots, recovery_session_id=7, branch_id="B0", root_id=0,
                recovery_target_ids=[1, 2, 3], anchor_id=99, comm_range=1,
                line_of_sight=lambda a, b: True, generation=step)
        first = update(1)
        self.assertEqual(first.parent_by_id[3], 2)
        robots[3].position.x = 1.5
        second = update(2)
        self.assertEqual(second.parent_by_id[3], 1)
        self.assertEqual(second.node_state_by_id[2], BFSNodeState.LEAF)
        with self.assertRaises(ValueError):
            update(2)
        self.assertIs(dynamic.snapshot, second)
        corrupt = BFSTreeSnapshot(0, 7, "B0", {0, 1, 2, 3},
            {0: None, 1: 0, 2: 1, 3: 1}, {0: {1}, 1: {2}, 2: set(), 3: set()},
            {0: 0, 1: 1, 2: 2, 3: 2},
            {0: BFSNodeState.ROOT, 1: BFSNodeState.INTERNAL,
             2: BFSNodeState.LEAF, 3: BFSNodeState.LEAF}, {0, 1, 2, 3}, set(), 3)
        with patch('pygame_simulator.modules.centralized_bfs_recovery.build_bfs_tree', return_value=corrupt):
            with self.assertRaises(ValueError):
                update(3)
        self.assertIs(dynamic.snapshot, second)


if __name__ == "__main__":
    unittest.main()
