"""Joint safety uses local observations and explicit frame transformations."""
from types import SimpleNamespace
import unittest
import ast
import inspect
import pygame

from pygame_simulator.modules.centralized_bfs_local_safety import (
    LocalSafetyObservation, bfs_risk_categories, motion_safe_radio_graph, swept_link_risk,
    validate_local_joint_commands,
)
from pygame_simulator.modules.centralized_bfs_recovery import BFSRecoveryInput, build_bfs_tree, validate_bfs_snapshot


def neighbor(rid, x, y, heading=0, velocity=(0, 0)):
    return SimpleNamespace(robot_id=rid, relative_position=pygame.Vector2(x, y),
                           relative_heading=heading,
                           relative_velocity=pygame.Vector2(velocity))


def observation(rid, neighbors, *, walls=(), sensing=5):
    obstacles = SimpleNamespace(sensing_range=sensing, static_obstacles=walls,
                                robot_neighbors=tuple(neighbors))
    return LocalSafetyObservation(rid, .2, {n.robot_id: n for n in neighbors}, obstacles)


class LocalJointSafetyTests(unittest.TestCase):
    def test_joint_safety_does_not_read_world_position(self):
        source = inspect.getsource(validate_local_joint_commands)
        attributes = {node.attr for node in ast.walk(ast.parse(source))
                      if isinstance(node, ast.Attribute)}
        self.assertNotIn('position', attributes)

    def setUp(self):
        data = BFSRecoveryInput(1, 'B', 0, {1, 2}, {0: {1}, 1: {0, 2}, 2: {1}})
        self.tree = build_bfs_tree(data)
        self.obs = {0: observation(0, [neighbor(1, 1, 0)]),
                    1: observation(1, [neighbor(0, -1, 0), neighbor(2, 1, 0, 90)]),
                    2: observation(2, [neighbor(1, 0, 1, -90)])}

    def check(self, commands, *, safe=2, comm=2):
        return validate_local_joint_commands(self.tree, self.obs, commands,
            dt=.1, comm_range=comm, safe_comm_range=safe, collision_margin=0)

    def test_distinct_headings_are_transformed_for_simultaneous_motion(self):
        commands = {1: (-1, 0), 2: (0, 1)}
        self.assertEqual(self.check(commands).commands, commands)

    def test_missing_child_observation_stops_parent(self):
        self.obs[2].neighbors.clear()
        result = self.check({1: (-1, 0)})
        self.assertIn('MISSING_TREE_OBSERVATION', result.reasons)
        self.assertEqual(result.commands[1], (0, 0))

    def test_link_margin_blocks_candidate(self):
        result = self.check({1: (-1, 0)}, safe=1, comm=2)
        self.assertIn('TREE_LINK', result.reasons)
        self.assertEqual(result.commands[1], (0, 0))

    def test_unknown_heading_and_outside_wall_sensor_stop(self):
        self.obs[2].neighbors[1].relative_heading = None
        self.assertIn('MISSING_TREE_OBSERVATION', self.check({1: (-1, 0)}).reasons)
        self.obs[2] = observation(2, [neighbor(1, 0, 1, -90)], sensing=.5)
        self.assertIn('LINK_LOS_OUTSIDE_SENSOR', self.check({1: (-1, 0)}).reasons)

    def test_joint_motion_can_keep_root_path_with_new_hops(self):
        # 3 and 4 start at the same hop. When 1 moves, 3 can still reach
        # the root through 4. A search restricted to old hop-1 misses it.
        graph = {0: {1, 2}, 1: {0, 3}, 2: {0, 4}, 3: {1, 4}, 4: {2, 3}}
        coordinates = {0: (0, 0), 1: (1.5, 0), 2: (0, 1.8),
                       3: (3.4, 0), 4: (1.7, 1.0)}
        observations = {}
        for rid, (x, y) in coordinates.items():
            observations[rid] = observation(rid, [
                neighbor(peer, coordinates[peer][0] - x, coordinates[peer][1] - y)
                for peer in graph[rid]])
        current = BFSRecoveryInput(1, 'B', 0, {1, 2, 3, 4}, graph)
        self.assertEqual(build_bfs_tree(current).hop_by_id[3], 2)
        commands = {1: (-2, 0), 3: (0, .5), 4: (0, -.25)}
        safe, reasons = motion_safe_radio_graph(graph, observations, commands, dt=.1, comm_range=2)
        self.assertNotIn(3, safe[1])
        self.assertEqual(reasons, {'TREE_LINK': 1})
        candidate = BFSRecoveryInput(1, 'B', 0, current.recovery_target_ids, safe)
        tree = build_bfs_tree(candidate)
        validate_bfs_snapshot(candidate, tree)
        self.assertEqual(tree.connected_ids, current.participant_ids)
        self.assertEqual(tree.hop_by_id[3], 3)
        self.assertEqual(tree.parent_by_id[3], 4)
        result = validate_local_joint_commands(tree, observations, commands, dt=.1,
                                               comm_range=2, safe_comm_range=2, collision_margin=0)
        self.assertEqual(result.commands, commands)

    def test_wall_in_bounding_box_but_outside_swept_radio_hull(self):
        wall = SimpleNamespace(segment_start_local=pygame.Vector2(0, 1.0),
                               segment_end_local=pygame.Vector2(.1, 1.0))
        obs = {1: observation(1, [neighbor(2, 1, 1)], walls=(wall,))}
        commands = {1: (.1, 0)}
        self.assertIsNone(swept_link_risk(1, 2, obs, commands, .1, 2, 2))
        wall.segment_start_local.update(.5, .4)
        wall.segment_end_local.update(.5, .6)
        self.assertEqual(swept_link_risk(1, 2, obs, commands, .1, 2, 2),
                         'POSSIBLE_LINK_OCCLUSION')

    def test_wall_and_robot_collision(self):
        wall = SimpleNamespace(segment_start_local=pygame.Vector2(-.25, -1),
                               segment_end_local=pygame.Vector2(-.25, 1))
        self.obs[1] = observation(1, [neighbor(0, -1, 0), neighbor(2, 1, 0, 90)], walls=(wall,))
        self.assertIn('WALL_COLLISION', self.check({1: (-1, 0)}).reasons)
        self.obs[1] = observation(1, [neighbor(0, -1, 0), neighbor(2, .45, 0, 90)])
        self.assertIn('ROBOT_COLLISION', self.check({1: (1, 0)}).reasons)

    def test_risks_keep_distinct_per_robot_reasons(self):
        self.obs[1] = observation(1, [neighbor(0, -1, 0), neighbor(2, 1, 0, 90),
                                      neighbor(7, -.45, 0)])
        result = validate_local_joint_commands(
            self.tree, self.obs, {1: (-1, 0), 2: (0, 1)}, dt=.1, comm_range=2,
            safe_comm_range=1, collision_margin=0,
            physical_wall_risk=lambda rid, velocity: 'PIXEL_WALL_AXIS' if rid == 2 else None)
        self.assertEqual(result.reasons_by_id[1], {'ROBOT_COLLISION', 'TREE_LINK'})
        self.assertEqual(result.reasons_by_id[2], {'PIXEL_WALL_AXIS', 'TREE_LINK'})
        self.assertEqual(bfs_risk_categories(result.reasons_by_id[1]), {'RobotCollisionRisk', 'LinkRisk'})
        self.assertEqual(bfs_risk_categories(result.reasons_by_id[2]), {'WallRisk', 'LinkRisk'})
        self.assertEqual(bfs_risk_categories({'MISSING_TREE_OBSERVATION'}), {'ObservationRisk'})

    def test_uncommanded_neighbor_without_velocity_is_not_assumed_stationary(self):
        unknown = SimpleNamespace(robot_id=7, relative_position=pygame.Vector2(0, 2),
                                  relative_heading=None)
        self.obs[1] = observation(1, [neighbor(0, -1, 0), neighbor(2, 1, 0, 90), unknown])
        result = self.check({1: (-1, 0)})
        self.assertIn('MISSING_RELATIVE_VELOCITY', result.reasons)
        self.assertEqual(result.commands[1], (0, 0))


if __name__ == '__main__':
    unittest.main()
