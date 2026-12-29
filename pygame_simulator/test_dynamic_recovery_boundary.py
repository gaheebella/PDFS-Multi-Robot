"""Dynamic Boundary guidance and safe Tree exit use separate lifecycle states."""
from dataclasses import replace
import struct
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
    BoundaryDirectionResult, DirectRecoveryBoundaryNeighbor, RecoveryBoundaryContext,
    boundary_state_broadcast, compute_region_navigation_direction, update_dynamic_boundary,
)
from pygame_simulator.modules import rendering


class DynamicBoundaryTests(TestCase):
    def setUp(self):
        self.boundary = RecoveryBoundaryContext(99, 10, 'B', 3, 7, 5)
        self.context = SimpleNamespace(anchor_id=99, root_id=10, branch_id='B', session_id=7,
                                       exploration_session_id=3)

    def message(self, source, scope, marked=False, session=7, timestamp=1, *, outside_normal=False):
        return build_recovery_broadcast(
            sender_id=source, anchor_id=99, marker_id=10, branch_id='B',
            exploration_session_id=3, recovery_session_id=session, filter_epoch=5,
            sequence=1, timestamp=timestamp, message_type=sim.RecoveryMessageType.RECOVERY_STATE,
            filter_hop=scope, recruitment_hop=None, recovery_hop=None, rmm_received=marked,
            outside_normal=outside_normal)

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

    def test_legacy_wire_state_decodes_without_outside_or_handover_evidence(self):
        old_size = struct.calcsize('!IIIIIIId16sBIIIBIBBBBfIBB')
        packet = self.message(20, RECOVERY_STATE_OUTSIDE_FILTER)
        self.assertEqual(deserialize_recovery_broadcast(serialize_recovery_broadcast(packet)[:old_size]),
                         packet)

    def test_seed_requires_confirmed_filter_and_fresh_explicit_outside_normal(self):
        robot = sim.environment.Robot(0, 0, 11)
        robot.recovery_target_member, robot.recovery_target_session_id = True, 7
        self.set_filter(robot)
        report = DirectRecoveryBoundaryNeighbor(
            self.message(20, RECOVERY_STATE_OUTSIDE_FILTER, outside_normal=True), 2, 0, 0, True)
        unknown = replace(report, message=self.message(20, RECOVERY_STATE_OUTSIDE_FILTER))
        wrong_session = replace(report, message=replace(report.message, recovery_session_id=6))
        for neighbor, now, attempt in ((unknown, 1, 2), (report, 2, 2), (wrong_session, 1, 2),
                                       (report, 1, None), (replace(report, direct_observation_valid=False), 1, 2)):
            self.advance(robot, [neighbor], now, attempt=attempt)
            self.assertFalse(robot.recovery_boundary_active)
        direction, waiting = self.advance(robot, [report], 1)
        self.assertEqual(direction.direction_local, (1, 0))
        self.assertTrue(robot.recovery_boundary_active)
        self.assertFalse(waiting)
        self.assertIsNone(self.advance(robot, [], 2)[0])
        self.assertFalse(robot.recovery_boundary_direction_valid)

    def advance(self, robot, peers, now, attempt=2):
        return update_dynamic_boundary(
            robot, peers, self.boundary, completed_attempt=attempt, current_time=now, timeout=.5,
            can_navigate=True, jam_direction=BoundaryDirectionResult(False, None, 'NO_JAM', 0))

    def test_serial_handover_rotates_bearing_preserves_navigation_and_refuses_reacquisition(self):
        first, second, third = [sim.environment.Robot(0, 0, rid) for rid in (11, 12, 13)]
        first.heading_deg, second.heading_deg, third.heading_deg = 0, 90, 180
        for robot in (first, second, third):
            robot.recovery_target_member, robot.recovery_target_session_id = True, 7
        self.set_filter(first)

        def observe(sender, receiver, now):
            packet = boundary_state_broadcast(sender, self.boundary, sequence=int(now * 100),
                                              current_time=now, timeout=.5)
            packet = deserialize_recovery_broadcast(serialize_recovery_broadcast(packet))
            return DirectRecoveryBoundaryNeighbor(
                packet, 2, 0, 0, True, sender.heading_deg - receiver.heading_deg)

        outside = DirectRecoveryBoundaryNeighbor(
            self.message(20, RECOVERY_STATE_OUTSIDE_FILTER, outside_normal=True), 2, 0, 0, True)
        self.advance(first, [outside], 1)
        self.advance(second, [], 1)
        self.assertTrue(self.advance(first, [observe(second, first, 1.1)], 1.1)[1])
        incoming = observe(first, second, 1.1)
        stale = replace(incoming, message=replace(incoming.message, recovery_session_id=6))
        self.assertIsNone(self.advance(second, [stale], 1.1)[0])
        guidance, _ = self.advance(second, [incoming], 1.1)
        self.assertAlmostEqual(guidance.direction_local[1], -1)
        self.assertTrue(first.recovery_boundary_active)
        self.assertEqual(second.recovery_boundary_handover.predecessor_id, 11)

        old_guidance, waiting = self.advance(first, [observe(second, first, 1.2)], 1.2)
        self.assertFalse(first.recovery_boundary_active)
        self.assertFalse(waiting)
        self.assertAlmostEqual(old_guidance.direction_local[0], 1)
        self.assertEqual(first.recovery_boundary_handover.successes, 1)
        self.advance(third, [observe(second, third, 1.2)], 1.2)
        self.advance(second, [observe(third, second, 1.3)], 1.3)
        self.assertFalse(second.recovery_boundary_active)
        self.assertTrue(third.recovery_boundary_active)
        self.advance(first, [observe(third, first, 1.3)], 1.3)
        self.assertFalse(first.recovery_boundary_active)
        self.assertIsNone(self.advance(first, [incoming], 1.6)[0])

    def test_missing_ack_releases_wait_without_clearing_role_or_evidence_checks(self):
        seed, pending = [sim.environment.Robot(0, 0, rid) for rid in (11, 12)]
        for robot in (seed, pending):
            robot.recovery_target_member, robot.recovery_target_session_id = True, 7
        self.set_filter(seed)
        self.advance(pending, [], 1)
        for now, expected_wait in ((1, True), (1.6, False)):
            ready = boundary_state_broadcast(pending, self.boundary, sequence=int(now * 10),
                                             current_time=now, timeout=.5)
            outside = self.message(20, RECOVERY_STATE_OUTSIDE_FILTER, timestamp=now, outside_normal=True)
            direction, waiting = self.advance(seed, [
                DirectRecoveryBoundaryNeighbor(ready, 1, 0, 0, True),
                DirectRecoveryBoundaryNeighbor(outside, 2, 0, 0, True),
            ], now)
            self.assertEqual(waiting, expected_wait)
            self.assertTrue(direction.valid)
            self.assertTrue(seed.recovery_boundary_active)
        state = seed.recovery_boundary_handover
        self.assertEqual(state.failures, {'NO_FRESH_SUCCESSOR_ACK': 1})
        self.assertEqual(state.successes, 0)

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
        ledger = sim.RecoveryCompletionLedger(7, runtime.target_ids)
        self.set_filter(middle)
        robots, swarm = [root, middle, child, other, anchor], [root, middle, child, other]
        packets = {11: (self.message(20, RECOVERY_STATE_OUTSIDE_FILTER, outside_normal=True),)}
        with patch.object(env, 'COMM_RANGE', 3.2):
            def run(time):
                return sim.run_centralized_bfs_recovery_round(
                    runtime, robots, anchor, swarm, boundary_context=self.boundary,
                    state_deliveries=packets, current_time=time, dt=.04, filter_attempt=2,
                    completion_ledger=ledger)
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
            self.assertFalse(runtime.release_boundary(middle))
            self.assertIn(11, runtime.active_ids)
            self.arrive(middle, 1.1)
            self.assertFalse(middle.dmlst_recovery_complete)
            _, commands = run(1.1)
            self.assertIn(11, runtime.active_ids)
            self.assertNotIn(11, commands)
            self.assertFalse(ledger.arrived_ids)
            child.position.update(x + 3, y)
            run(1.2)
            self.assertEqual(runtime.tree.snapshot.parent_by_id[12], 10)
            self.assertEqual(runtime.exited_ids, {11})
            self.assertEqual(ledger.arrived_ids, {11})
            self.assertFalse(runtime.tree_exit_complete)
            self.assertFalse(runtime.junction_approach_ids)
            self.assertEqual(middle.recovery_navigation_phase, sim.RecoveryNavigationPhase.RETURNED_TO_NORMAL)
            self.assertEqual(middle.mode, sim.RobotMode.EXPLORATION)
            self.assertEqual(runtime.target_ids, {11, 12})

    def arrive(self, robot, now, *, witness_id=None):
        packet_type = sim.RecoveryMessageType.JAM if witness_id is None else sim.RecoveryMessageType.JUNCTION_WITNESS
        packet = build_recovery_broadcast(
            sender_id=99 if witness_id is None else witness_id, anchor_id=99, marker_id=10,
            branch_id='B', exploration_session_id=3, recovery_session_id=7, filter_epoch=5,
            sequence=1, timestamp=now, message_type=packet_type, filter_hop=None,
            recruitment_hop=None, recovery_hop=None, rmm_received=False,
            origin_sender_id=99 if witness_id is not None else None, junction_arrival_radius=2)
        kwargs = dict(current_time=now, timeout=.5, anchor_id=99, marker_id=10, branch_id='B',
                      filter_epoch=5, exploration_session_id=3, recovery_session_id=7,
                      defer_completion=True)
        if witness_id is None:
            result = sim.evaluate_local_junction_arrival(robot, [packet], anchor_relative_distance=1, **kwargs)
        else:
            result = sim.evaluate_witness_arrival(
                robot, [packet], witness_relative_distance=1, witness_id=witness_id, **kwargs)
        self.assertTrue(result.arrived)
        self.assertEqual(robot.recovery_navigation_phase, sim.RecoveryNavigationPhase.ARRIVED_WAITING_TREE_EXIT)

    def test_live_packets_handover_and_recovery_survive_anchor_departure(self):
        self.check_live_handover(use_constraint_tree=False)

    def test_constraint_tree_handover_and_recovery_survive_anchor_departure(self):
        self.check_live_handover(use_constraint_tree=True)

    def check_live_handover(self, *, use_constraint_tree):
        env = sim.environment
        x, y = env.junction_rect.center
        root, seed, target, guide, anchor = [
            env.Robot(x + dx, y + dy, rid) for rid, dx, dy in
            [(10, 0, 0), (11, 3, 0), (12, 8, 0), (20, 5, -2), (99, -8, -4)]]
        root.role, root.role_branch = 'MARKER', 'B'
        for robot in (seed, target):
            robot.recovery_target_member, robot.recovery_target_session_id = True, 7
            robot.heading_deg = 0
        self.set_filter(seed)
        seed.recovery_target_basis = frozenset({'FILTER'})
        target.recovery_marked, target.recovery_marking_session_id = True, 7
        target.recovery_target_basis = frozenset({'BRANCH_RMM'})
        swarm = [root, seed, target, guide]
        robots = [anchor, *swarm]
        by_id = {robot.robot_id: robot for robot in robots}
        runtime = CentralizedBFSRuntime(self.context, {11, 12}, start_acknowledged=True,
                                        use_constraint_tree=use_constraint_tree)
        ledger = sim.RecoveryCompletionLedger(7, runtime.target_ids)
        inbox = {}

        def tick(sequence):
            now = 1 + sequence / 10
            deliveries, boundary = sim.run_recovery_state_and_boundary_round(
                anchor, swarm, self.context, SimpleNamespace(filter_epoch=5), inbox,
                sequence=sequence, current_time=now, filter_attempt=2)
            return sim.run_centralized_bfs_recovery_round(
                runtime, robots, anchor, swarm, boundary_context=boundary,
                state_deliveries=deliveries, current_time=now, dt=.025, filter_attempt=2,
                completion_ledger=ledger)

        with patch.object(env, 'COMM_RANGE', 6), patch.object(
                sim, '_marker_sensor_line_of_sight', return_value=True):
            tick(0)
            self.assertTrue(seed.recovery_boundary_active)
            self.assertNotIn(12, runtime.boundary_ids)
            # Anchor now explores a distinct Branch, outside this local radio neighborhood.
            anchor.position.update(x - 30, y)
            anchor.role_branch = 'NEXT'
            target.position.update(x + 4, y + 2)
            tick(1)
            self.assertTrue(seed.recovery_boundary_active)
            self.assertTrue(target.recovery_boundary_active)
            self.assertEqual(target.recovery_boundary_handover.predecessor_id, 11)
            tree, commands = tick(2)
            self.assertFalse(seed.recovery_boundary_active)
            self.assertEqual(seed.recovery_boundary_handover.successes, 1)
            self.assertTrue(seed.recovery_target_member)
            self.assertEqual(seed.recovery_target_session_id, 7)
            self.assertEqual(rendering.get_robot_body_color(seed, anchor), rendering.BFS_RECOVERY_TARGET_COLOR)
            self.assertEqual(rendering.get_robot_body_color(target, anchor), rendering.DYNAMIC_BOUNDARY_COLOR)
            self.assertLess(commands[11][1], 0)
            if use_constraint_tree:
                self.assertNotIn(11, tree.connected_ids)
                self.assertIn(12, tree.connected_ids)
            else:
                self.assertIn(11, tree.connected_ids)
            self.assertEqual(runtime.boundary_ids, {11, 12})
            self.assertTrue(sim.apply_centralized_bfs_physics(
                seed, runtime, commands, by_id, anchor, swarm, .025)[0]['moved'])
            if not use_constraint_tree:
                self.assertTrue(runtime.release_boundary(seed))
            tree, commands = tick(3)
            self.assertNotIn(11, tree.participant_ids)
            self.assertIn(11, runtime.junction_approach_ids)
            self.assertLess(commands[11][1], 0)
            self.assertTrue(sim.apply_centralized_bfs_physics(
                seed, runtime, commands, by_id, anchor, swarm, .025)[0]['moved'])
            self.assertFalse(seed.recovery_junction_return_complete)
            self.assertFalse(ledger.arrived_ids)
            self.arrive(seed, 1.3, witness_id=20)
            tick(4)
            self.assertFalse(runtime.tree_exit_complete)
            self.assertTrue(target.recovery_boundary_active)
            self.assertFalse(target.recovery_boundary_handover.pending)
            self.assertFalse(ledger.complete)
            self.assertEqual(rendering.get_robot_body_color(seed, anchor), (220, 225, 230))
            self.assertTrue(seed.recovery_target_member)
            self.assertTrue(seed.dmlst_recovery_complete)
            self.assertEqual(ledger.arrived_ids, {11})
            self.arrive(target, 1.4, witness_id=20)
            tick(5)
            self.assertTrue(runtime.tree_exit_complete)
            self.assertFalse(target.recovery_boundary_active)
            self.advance(seed, [], 1.5)
            self.assertFalse(seed.recovery_boundary_active)
            self.assertTrue(ledger.complete)
            self.assertFalse(ledger.completion_verified(participant_scope_verified=False))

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

    def test_session_cleanup_retires_only_completed_boundary_and_navigation_state(self):
        finished = sim.environment.Robot(0, 0, 11)
        next_target = sim.environment.Robot(1, 0, 12)
        finished.recovery_target_member = True
        finished.recovery_target_session_id = 7
        finished.recovery_boundary_session_id = 7
        finished.recovery_boundary_active = True
        finished.recovery_navigation_phase = sim.RecoveryNavigationPhase.RETURNED_TO_NORMAL
        next_target.recovery_target_member = True
        next_target.recovery_target_session_id = 8
        next_target.recovery_boundary_session_id = 8
        next_target.recovery_boundary_active = True
        inbox = {11: {'old': SimpleNamespace(recovery_session_id=7, branch_id='B'),
                      'next': SimpleNamespace(recovery_session_id=8, branch_id='NEXT')}}

        sim.clear_finished_recovery(self.context, (finished, next_target), (inbox,), preserve_session_id=8)

        self.assertFalse(finished.recovery_target_member)
        self.assertFalse(finished.recovery_boundary_active)
        self.assertIs(finished.recovery_navigation_phase, sim.RecoveryNavigationPhase.INACTIVE)
        self.assertTrue(next_target.recovery_target_member)
        self.assertTrue(next_target.recovery_boundary_active)
        self.assertEqual(set(inbox[11]), {'next'})
