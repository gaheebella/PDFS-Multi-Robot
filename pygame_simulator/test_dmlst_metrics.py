"""Ground-truth evaluation stays outside distributed DMLST decisions."""

from types import SimpleNamespace
import unittest

from pygame_simulator.modules.dmlst_metrics import compute_dmlst_recovery_metrics


class DMLSTMetricsTests(unittest.TestCase):
    def robot(self, robot_id, *, active=True, state='LEAF', rooted=True):
        return SimpleNamespace(robot_id=robot_id, dmlst_active=active,
                               tree_state=state, dmlst_dynamic_path_valid=rooted)

    def test_ground_truth_metrics_are_calculated_only_when_supplied(self):
        robots = (self.robot(1, state='ROOT'), self.robot(2, state='INTERNAL'),
                  self.robot(3), self.robot(4, rooted=False))
        metrics = compute_dmlst_recovery_metrics(
            robots, ground_truth_branch_member_ids={1, 2, 3, 9}, marker_one_hop_ids={4},
            recruitment_elapsed=2.0, tree_elapsed=1.0, recovery_elapsed=1.0,
            broadcast_payload_bytes=73, broadcast_count=16, total_communication_bytes=1168,
            physical_collision_count=2, physical_overlap_count=1)
        self.assertEqual((metrics.true_positive, metrics.false_positive, metrics.false_negative), (3, 1, 1))
        self.assertAlmostEqual(metrics.recruitment_precision, .75)
        self.assertAlmostEqual(metrics.recruitment_recall, .75)
        self.assertEqual(metrics.marker_one_hop_external_participants, 1)
        self.assertEqual((metrics.internal_count, metrics.leaf_count), (1, 2))
        self.assertAlmostEqual(metrics.root_connectivity_ratio, .75)
        self.assertEqual(metrics.broadcasts_per_robot_per_time, 1.0)

    def test_without_ground_truth_accuracy_is_explicitly_unknown(self):
        metrics = compute_dmlst_recovery_metrics((self.robot(1),))
        self.assertIsNone(metrics.actual_branch_robot_count)
        self.assertIsNone(metrics.true_positive)
        self.assertIsNone(metrics.recruitment_precision)
        self.assertIsNone(metrics.marker_one_hop_external_participants)


if __name__ == '__main__':
    unittest.main()
