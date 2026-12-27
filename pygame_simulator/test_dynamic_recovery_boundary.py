"""Dynamic Boundary guidance and safe Tree exit use separate lifecycle states."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from pygame_simulator.modules import final_pdfs as sim
from pygame_simulator.modules.centralized_bfs_runtime import CentralizedBFSRuntime
from pygame_simulator.modules.communication import (
    RECOVERY_BROADCAST_SIZE, RECOVERY_STATE_OUTSIDE_FILTER,
    build_recovery_broadcast, serialize_recovery_broadcast, deserialize_recovery_broadcast,
)
from pygame_simulator.modules.recovery_boundary import (
    DirectRecoveryBoundaryNeighbor, RecoveryBoundaryContext,
    compute_region_navigation_direction, update_dynamic_boundary,
)


class DynamicBoundaryTests(TestCase):
    def setUp(self):
        self.boundary = RecoveryBoundaryContext(99, 10, 'B', 3, 7, 5)
        self.context = SimpleNamespace(anchor_id=99, root_id=10, branch_id='B', session_id=7)

    def message(self, source, scope, marked=False, session=7, timestamp=1):
        return build_recovery_broadcast(
            sender_id=source, anchor_id=99, marker_id=10, branch_id='B',
            exploration_session_id=3, recovery_session_id=session, filter_epoch=5,
            sequence=1, timestamp=timestamp, message_type=sim.RecoveryMessageType.RECOVERY_STATE,
            filter_hop=scope, recruitment_hop=None, recovery_hop=None, rmm_received=marked)

    def set_filter(self, robot):
        robot.recovery_filter_active = robot.recovery_filter_hop_valid = True
        robot.recovery_filter_hop = 1
        robot.recovery_filter_branch_id, robot.recovery_filter_root_marker_id = 'B', 10
        robot.recovery_filter_session_id, robot.recovery_filter_epoch = 7, 5
        robot.recovery_filter_finalized_session_id = 7
        robot.recovery_filter_membership_finalized = True
        robot.recovery_filter_formation_complete = True
        robot.recovery_filter_formation_session_id = 7
        robot.recovery_filter_formation_attempt_id = 2

    def test_scope_wire_roundtrip_and_local_direction_priority(self):
        inside = self.message(20, 2)
        outside = self.message(21, RECOVERY_STATE_OUTSIDE_FILTER)
        for message in (inside, outside):
            wire = serialize_recovery_broadcast(message)
            self.assertEqual(len(wire), RECOVERY_BROADCAST_SIZE)
            self.assertEqual(deserialize_recovery_broadcast(wire), message)
        neighbors = [
            DirectRecoveryBoundaryNeighbor(inside, 2, 0, 0, True),
            DirectRecoveryBoundaryNeighbor(outside, 0, 2, 90, True),
            DirectRecoveryBoundaryNeighbor(self.message(22, 3, True), -2, 0, 180, True),
            DirectRecoveryBoundaryNeighbor(self.message(23, None), 0, -2, -90, True),
            DirectRecoveryBoundaryNeighbor(self.message(24, 3, session=6), 0, -2, -90, True),
            DirectRecoveryBoundaryNeighbor(self.message(25, 3, timestamp=0), 0, -2, -90, True),
        ]

        def direction(items, **kwargs):
            return compute_region_navigation_direction(items, self.boundary,
                                                       current_time=1, timeout=.5, **kwargs)
        self.assertEqual(direction(neighbors).direction_local, (1., 0.))
        self.assertAlmostEqual(direction(neighbors, prefer_outside=True).direction_local[1], 1)
        self.assertFalse(direction(neighbors[2:]).valid)
        opposite = DirectRecoveryBoundaryNeighbor(self.message(26, 2), -2, 0, 180, True)
        self.assertFalse(direction([neighbors[0], opposite]).valid)

    def test_boundary_label_changes_with_current_neighbors_without_holding(self):
        robot = SimpleNamespace(robot_id=11, recovery_marked=True, recovery_marking_session_id=7,
                                recovery_target_member=False)
        self.set_filter(robot)
        report = DirectRecoveryBoundaryNeighbor(self.message(20, 2), 2, 0, 0, True)
        self.assertTrue(update_dynamic_boundary(robot, [report], self.boundary,
                                                completed_attempt=2, current_time=1, timeout=.5))
        self.assertFalse(robot.recovery_boundary_hold)
        self.assertFalse(update_dynamic_boundary(robot, [report], self.boundary,
                                                 completed_attempt=2, current_time=2, timeout=.5))
        self.assertFalse(robot.recovery_boundary_active)
        self.assertFalse(update_dynamic_boundary(robot, [report], self.boundary,
                                                 completed_attempt=3, current_time=1, timeout=.5))

    def test_internal_moves_with_child_then_arrived_relay_exits_when_path_exists(self):
        env = sim.environment
        x, y = env.junction_rect.center
        root, middle, child, other, anchor = [
            env.Robot(x + dx, y + dy, rid) for rid, dx, dy in
            [(10, 0, 0), (11, 2.3, 0), (12, 4.9, 0), (20, 2.3, -2.6), (99, -8, -4)]]
        root.role, root.role_branch = 'MARKER', 'B'
        for robot in (middle, child):
            robot.recovery_marked = robot.recovery_target_member = True
            robot.recovery_marking_session_id = robot.recovery_target_session_id = 7
            robot.heading_deg = 0
        runtime = CentralizedBFSRuntime(self.context, {11, 12}, start_acknowledged=True)
        self.set_filter(middle)
        robots, swarm = [root, middle, child, other, anchor], [root, middle, child, other]
        packets = {11: (self.message(20, 2),)}
        with patch.object(env, 'COMM_RANGE', 3.2):
            def run(time):
                return sim.run_centralized_bfs_recovery_round(
                    runtime, robots, anchor, swarm, boundary_context=self.boundary,
                    state_deliveries=packets, current_time=time, dt=.04, filter_attempt=2)
            tree, commands = run(1)
            self.assertEqual(tree.parent_by_id[12], 11)
            self.assertEqual(runtime.boundary_ids, {11})
            self.assertEqual(runtime.active_ids, {11, 12})
            self.assertFalse(middle.recovery_boundary_hold)
            self.assertLess(commands[11][1], 0)
            result, lost = sim.apply_centralized_bfs_physics(
                middle, runtime, commands, {r.robot_id: r for r in robots}, anchor, swarm, .04)
            self.assertTrue(result['moved'])
            self.assertFalse(lost)
            self.assertFalse(runtime.exit_arrived(middle))
            middle.recovery_junction_return_complete = middle.dmlst_recovery_complete = True
            _, commands = run(1.1)
            self.assertIn(11, runtime.active_ids)
            self.assertNotIn(11, commands)
            child.position.update(x + 3, y)
            tree, _ = run(1.2)
            self.assertEqual(tree.parent_by_id[12], 10)
            self.assertEqual(runtime.exited_ids, {11})
            self.assertEqual(runtime.target_ids, {11, 12})

    def test_wrong_transmitter_cannot_confirm_junction_arrival(self):
        robot = SimpleNamespace(recovery_target_member=True, recovery_target_session_id=7)
        jam = build_recovery_broadcast(
            sender_id=20, anchor_id=99, marker_id=10, branch_id='B',
            exploration_session_id=3, recovery_session_id=7, filter_epoch=5,
            sequence=1, timestamp=1, message_type=sim.RecoveryMessageType.JAM,
            filter_hop=None, recruitment_hop=None, recovery_hop=None, rmm_received=False,
            junction_arrival_radius=2)
        result = sim.evaluate_local_junction_arrival(
            robot, (jam,), current_time=1, timeout=.5, anchor_id=99, marker_id=10,
            branch_id='B', filter_epoch=5, exploration_session_id=3, recovery_session_id=7,
            anchor_relative_distance=1)
        self.assertFalse(result.arrived)
