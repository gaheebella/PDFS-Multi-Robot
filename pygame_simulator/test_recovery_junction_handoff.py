"""Checks for the stationary Junction reference and its radio evidence."""

from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

from pygame import Vector2

from pygame_simulator.modules import final_pdfs as sim
from pygame_simulator.modules.communication import (
    RECOVERY_BROADCAST_SIZE, RecoveryMessageType, build_recovery_broadcast,
    deserialize_recovery_broadcast, serialize_recovery_broadcast,
)
from pygame_simulator.modules.recovery_junction import (
    JunctionHandoff, evaluate_witness_arrival, observe_returned_cohort,
)


class RecoveryJunctionHandoffTests(TestCase):
    session = dict(anchor_id=9, marker_id=10, branch_id='B2', filter_epoch=1,
                   exploration_session_id=2, recovery_session_id=3)

    def packet(self, radius):
        return build_recovery_broadcast(
            **self.session, sender_id=4, origin_sender_id=9, sequence=1, timestamp=10.0,
            message_type=RecoveryMessageType.JUNCTION_WITNESS,
            filter_hop=None, recruitment_hop=None, recovery_hop=None, rmm_received=False,
            junction_arrival_radius=radius)

    def arrival(self, packet, distance, *, target_session=3, now=10.1, witness_id=4):
        robot = SimpleNamespace(recovery_target_member=True, recovery_target_session_id=target_session)
        return evaluate_witness_arrival(
            robot, [packet], **self.session, witness_id=witness_id,
            current_time=now, timeout=0.5, witness_relative_distance=distance)

    def test_certification_preserves_center_radius_across_the_fixed_size_wire_format(self):
        handoff = JunctionHandoff(robot_id=4)
        witness = SimpleNamespace(position=Vector2(10, 20), velocity=Vector2())
        offset = Vector2(0.8, 0.3)
        self.assertTrue(handoff.certify(witness, offset, 1.0, 90))
        self.assertEqual(handoff.reference_offset, offset.rotate(90))
        encoded = serialize_recovery_broadcast(self.packet(handoff.arrival_radius))
        self.assertEqual(len(encoded), RECOVERY_BROADCAST_SIZE)
        decoded = deserialize_recovery_broadcast(encoded)
        self.assertLessEqual(decoded.junction_arrival_radius + offset.length(), 1.0)
        self.assertTrue(self.arrival(decoded, 0.1).arrived)
        self.assertFalse(self.arrival(decoded, 0.15).arrived)
        self.assertTrue(handoff.held(witness))
        witness.position.x += 0.01
        self.assertFalse(handoff.held(witness))

    def test_docking_certificate_leaves_space_for_a_target_robot(self):
        handoff = JunctionHandoff(robot_id=4)
        witness = SimpleNamespace(position=Vector2(10, 20), velocity=Vector2())
        self.assertFalse(handoff.certify(witness, Vector2(0.9, 0), 1.014, 0, clearance=0.922))
        self.assertIsNone(handoff.settled_position)
        self.assertTrue(handoff.certify(witness, Vector2(0.05, 0), 1.014, 0, clearance=0.922))
        self.assertGreater(handoff.arrival_radius, 0.922)

    def test_arrival_needs_fresh_direct_matching_session_and_sender(self):
        packet = self.packet(0.2)
        for kwargs in ({'target_session': 8}, {'now': 10.6}, {'witness_id': 5}):
            self.assertFalse(self.arrival(packet, 0.1, **kwargs).arrived)
        self.assertFalse(self.arrival(packet, float('inf')).arrived)
        self.assertFalse(self.arrival(replace(packet, recovery_session_id=8), 0.1).arrived)
        self.assertFalse(self.arrival(replace(packet, origin_sender_id=5), 0.1).arrived)

    def test_reclosure_observes_only_returned_robots_through_local_sightings(self):
        robots = {i: SimpleNamespace(robot_id=i, heading_deg=heading)
                  for i, heading in enumerate((90, 180, 180, 0))}
        edges = {
            0: [(1, Vector2(1, 0), 90), (3, Vector2(0, 2), -90)],
            1: [(2, Vector2(2, 0), 0)],
            2: [],
        }

        def observe(observer, inventory, _anchor, _range):
            ids = {robot.robot_id for robot in inventory}
            return SimpleNamespace(neighbors=[
                SimpleNamespace(robot_id=rid, relative_position=position, relative_heading=angle)
                for rid, position, angle in edges[observer.robot_id] if rid in ids])

        ids, positions = observe_returned_cohort(
            robots[0], None, robots, {1, 2}, Vector2(0, 0.25), 90, 10,
            observe=observe, line_of_sight=lambda a, b: True)
        self.assertEqual(ids, (1, 2))
        self.assertEqual(positions, (Vector2(1, 0.25), Vector2(1, 2.25)))

    def test_legacy_visited_branch_is_not_selected_without_reclosure(self):
        states = {
            'old': {'visit_state': 'VISITED'},
            'next': {'visit_state': 'UNVISITED', 'recovery_reclosed': False},
        }
        self.assertEqual(sim.find_next_recovery_exploration_branch(['old', 'next'], states), 'next')
        states['next']['visit_state'] = 'ACTIVE'
        self.assertIsNone(sim.find_next_recovery_exploration_branch(['old', 'next'], states))
