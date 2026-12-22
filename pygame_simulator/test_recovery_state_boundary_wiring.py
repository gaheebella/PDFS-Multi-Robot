"""Main-loop contracts for Recovery-State based Boundary classification."""

from pathlib import Path
import unittest


SOURCE = (Path(__file__).resolve().parent / 'modules' / 'final_pdfs.py').read_text()


class RecoveryStateBoundaryWiringTests(unittest.TestCase):
    def test_periodic_recovery_state_scheduler_is_connected(self):
        self.assertIn('def run_recovery_state_and_boundary_round(', SOURCE)
        self.assertIn('message_type=RecoveryMessageType.RECOVERY_STATE', SOURCE)
        self.assertIn('recovery_state_next_broadcast_at', SOURCE)
        self.assertIn('run_recovery_state_and_boundary_round(', SOURCE)

    def test_boundary_evaluation_uses_local_state_inbox_not_neighbor_instance_state(self):
        self.assertIn('DirectRecoveryBoundaryNeighbor(', SOURCE)
        self.assertIn('evaluate_recovery_boundary(', SOURCE)
        self.assertNotIn("getattr(other, 'recovery_boundary_active', False)", SOURCE)
        self.assertIn('compute_recovery_gap_navigation(', SOURCE)


if __name__ == '__main__':
    unittest.main()
