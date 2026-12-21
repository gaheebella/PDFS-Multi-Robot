"""Dependency-free tests for Algorithm-4 local Mid-angle navigation."""

import math
import unittest

from pygame_simulator.modules.communication import DMLSTNeighborMessage
from pygame_simulator.modules.dmlst_navigation import (
    DirectNavigationNeighbor,
    compute_mid_angle_navigation,
)
from pygame_simulator.modules.robot_fsm import TreeState


def neighbor(robot_id, hop, bearing, *, session=4, timestamp=10.0):
    message = DMLSTNeighborMessage(
        sender_id=robot_id, session_id=session, sequence=1, timestamp=timestamp,
        branch_id='B0', root_id=9, recovery_hop=hop, hop_valid=True,
        children_count=0, selected_parent_id=None, pending_parent_id=None,
        parent_valid=False,
        stationary=True, tree_state=TreeState.ROOT if hop == 0 else TreeState.LEAF,
        recovery_complete=False,
    )
    return DirectNavigationNeighbor(message, relative_bearing_deg=bearing)


def command(neighbors, **changes):
    values = dict(recovery_hop=2, direct_neighbors=neighbors, session_id=4,
                  branch_id='B0', root_id=9, current_time=10.2, timeout=1.0,
                  local_heading_deg=0.0, max_speed=2.0)
    values.update(changes)
    return compute_mid_angle_navigation(**values)


class MidAngleNavigationTests(unittest.TestCase):
    def test_all_lower_hop_guides_are_averaged(self):
        result = command((neighbor(1, 1, -20), neighbor(2, 1, 20)))
        self.assertEqual(result.guide_ids, (1, 2))
        self.assertEqual(result.reason, 'MID_ANGLE')
        self.assertAlmostEqual(result.target_bearing_deg, 0.0, places=6)
        self.assertAlmostEqual(result.dmlst_command_velocity_local[0], 2.0, places=6)
        self.assertAlmostEqual(result.dmlst_command_velocity_local[1], 0.0, places=6)

    def test_single_lower_hop_adds_nearest_same_hop_guide(self):
        result = command((neighbor(1, 1, -10), neighbor(2, 2, 50),
                          neighbor(3, 2, 130)))
        self.assertEqual(result.guide_ids, (1, 2))
        self.assertAlmostEqual(result.target_bearing_deg, 20.0, places=6)

    def test_single_lower_hop_without_same_hop_uses_it_alone(self):
        result = command((neighbor(1, 1, -35),))
        self.assertEqual(result.guide_ids, (1,))
        self.assertAlmostEqual(result.target_bearing_deg, -35.0, places=6)

    def test_no_lower_hop_stops(self):
        result = command((neighbor(1, 2, 0), neighbor(2, 3, 30)))
        self.assertTrue(result.is_stop)
        self.assertEqual(result.reason, 'NO_LOWER_HOP_GUIDE')

    def test_circular_mean_handles_plus_minus_179(self):
        result = command((neighbor(1, 1, 179), neighbor(2, 1, -179)))
        self.assertFalse(result.is_stop)
        self.assertAlmostEqual(abs(result.target_bearing_deg), 180.0, places=6)

    def test_cancelling_bearings_stop_for_ambiguity(self):
        result = command((neighbor(1, 1, 0), neighbor(2, 1, 180)))
        self.assertTrue(result.is_stop)
        self.assertEqual(result.reason, 'AMBIGUOUS_CIRCULAR_MEAN')

    def test_wrong_session_neighbor_is_not_a_guide(self):
        result = command((neighbor(1, 1, 0, session=8),))
        self.assertTrue(result.is_stop)
        self.assertEqual(result.reason, 'NO_LOWER_HOP_GUIDE')

    def test_expired_neighbor_is_not_a_guide(self):
        result = command((neighbor(1, 1, 0, timestamp=1.0),))
        self.assertTrue(result.is_stop)
        self.assertEqual(result.reason, 'NO_LOWER_HOP_GUIDE')

    def test_local_relative_position_can_supply_bearing(self):
        message = neighbor(1, 1, 0).message
        result = command((DirectNavigationNeighbor(message, relative_x=0.0, relative_y=1.0),))
        self.assertAlmostEqual(result.target_bearing_deg, 90.0, places=6)
        self.assertTrue(math.isclose(result.dmlst_command_velocity_local[0], 0.0, abs_tol=1e-8))


if __name__ == '__main__':
    unittest.main()
