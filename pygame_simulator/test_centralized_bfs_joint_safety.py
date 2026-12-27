"""Joint speed combinations and sequential-integration safety."""
from types import SimpleNamespace
import unittest

from pygame_simulator.modules.centralized_bfs_joint_safety import validate_joint_commands
from pygame_simulator.modules.centralized_bfs_recovery import BFSRecoveryInput, build_bfs_tree


class Position:
    def __init__(self, x, y):
        self.x, self.y = x, y
    def copy(self):
        return Position(self.x, self.y)
    def update(self, x, y):
        self.x, self.y = x, y


def robot(rid, x, y=0, radius=.2):
    return SimpleNamespace(robot_id=rid, position=Position(x, y),
                           heading_deg=0, radius=radius)


class JointSafetyTests(unittest.TestCase):
    def setUp(self):
        data = BFSRecoveryInput(1, 'B', 0, {1, 2}, {0: {1}, 1: {0, 2}, 2: {1}})
        self.tree = build_bfs_tree(data, generation=1)

    def check(self, robots, commands, *, safe=1.8, comm=2.0, dt=.1):
        return validate_joint_commands(self.tree, robots, commands, dt=dt,
                                       comm_range=comm, safe_comm_range=safe,
                                       collision_margin=0)

    def test_parent_child_move_together_with_margin(self):
        robots = [robot(0, 0), robot(1, 1), robot(2, 2.5)]
        commands = {1: (-1, 0), 2: (-1, 0)}
        result = self.check(robots, commands)
        self.assertEqual(result.commands, commands)

    def test_sequential_stop_would_break_link_blocks_both(self):
        robots = [robot(0, 0), robot(1, 1), robot(2, 2.8)]
        result = self.check(robots, {1: (-1, 0), 2: (-1, 0)})
        self.assertIn('TREE_LINK', result.reasons)
        self.assertEqual(result.commands[1], (0, 0))
        self.assertEqual(result.commands[2], (0, 0))

    def test_wall_stopped_child_does_not_allow_parent_to_break_link(self):
        robots = [robot(0, 0), robot(1, 1), robot(2, 2.8)]
        result = self.check(robots, {1: (-1, 0), 2: (0, 0)})
        self.assertEqual(result.commands[1], (0, 0))
        self.assertIn('TREE_LINK', result.reasons)

    def test_individually_plausible_head_on_commands_are_blocked(self):
        robots = [robot(0, 0), robot(1, 1), robot(2, 2), robot(3, 1.5)]
        result = self.check(robots, {1: (1, 0), 3: (-1, 0)}, safe=5, comm=5, dt=.2)
        self.assertIn('ROBOT_COLLISION', result.reasons)
        self.assertEqual(result.commands[1], (0, 0))
        self.assertEqual(result.commands[3], (0, 0))

    def test_sampled_future_los_loss_blocks_movement(self):
        robots = [robot(0, 0), robot(1, 1), robot(2, 2.5)]
        result = validate_joint_commands(
            self.tree, robots, {1: (0, 1), 2: (0, 1)}, dt=.1,
            comm_range=3, safe_comm_range=3, collision_margin=0,
            line_of_sight=lambda a, b: a.position.y < .04 and b.position.y < .04)
        self.assertIn('TREE_LINE_OF_SIGHT', result.reasons)
        self.assertEqual(result.commands[1], (0, 0))
        self.assertEqual(result.commands[2], (0, 0))
