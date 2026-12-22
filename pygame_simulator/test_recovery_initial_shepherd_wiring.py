import pathlib
import unittest
from types import SimpleNamespace

from pygame_simulator.modules.dmlst_recruitment import (
    designate_initial_recovery_shepherd_seed,
)


class RecoveryInitialShepherdTests(unittest.TestCase):
    def test_designation_is_session_scoped_and_does_not_forge_rmm_receipt(self):
        context = SimpleNamespace(anchor_id=99, session_id=7)
        robot = SimpleNamespace(
            robot_id=3,
            role='SHEPHERD',
            role_frozen=False,
            recovery_initial_shepherd_hold=True,
            recovery_initial_shepherd_session_id=7,
            recovery_initial_backtracking_shepherd_seed=False,
            recovery_recruitment_seed=False,
            recovery_recruitment_session_id=None,
            recovery_rmm_active=False,
            recovery_rmm_session_id=None,
            recovery_marked=False,
        )
        self.assertTrue(designate_initial_recovery_shepherd_seed(robot, context))
        self.assertTrue(robot.recovery_initial_backtracking_shepherd_seed)
        self.assertTrue(robot.recovery_recruitment_seed)
        self.assertEqual(robot.recovery_recruitment_session_id, 7)
        self.assertFalse(robot.recovery_rmm_active)
        self.assertIsNone(robot.recovery_rmm_session_id)
        self.assertFalse(robot.recovery_marked)

    def test_stale_session_or_non_shepherd_cannot_be_designated(self):
        context = SimpleNamespace(anchor_id=99, session_id=7)
        robot = SimpleNamespace(
            robot_id=3,
            role='NORMAL',
            role_frozen=False,
            recovery_initial_shepherd_hold=True,
            recovery_initial_shepherd_session_id=6,
            recovery_initial_backtracking_shepherd_seed=False,
            recovery_recruitment_seed=False,
            recovery_recruitment_session_id=None,
        )
        self.assertFalse(designate_initial_recovery_shepherd_seed(robot, context))
        self.assertFalse(robot.recovery_recruitment_seed)

    def test_filter_dead_end_requires_initial_shepherd_runtime_before_rmm(self):
        source = pathlib.Path(__file__).with_name('modules').joinpath('final_pdfs.py').read_text()
        dead_end = source.index("backtrack_trigger_reason = \"DEAD_END\"")
        recruitment = source.index("anchor_motion_mode = 'RECOVERY_INITIAL_RECRUITMENT'", dead_end)
        hold = source.index("anchor_motion_mode = 'RECOVERY_INITIAL_HOLD'", recruitment)
        marking = source.index("anchor_motion_mode = 'RECOVERY_MARKING_START'", hold)
        start = source.index("elif anchor_motion_mode == 'RECOVERY_MARKING_START'", marking)
        rmm = source.index("broadcast_direct_recovery_marking", start)
        self.assertLess(dead_end, recruitment)
        self.assertLess(recruitment, hold)
        self.assertLess(hold, marking)
        self.assertLess(start, rmm)
        self.assertIn('seed_direct_receivers=True', source[start:rmm + 1000])
        self.assertIn('BACKTRACK_FIXED_HOPS', source[dead_end:marking])
        self.assertIn('recovery_filter_formation_hold', source)
        self.assertIn("BacktrackingPhase.REPOSITIONING", source)  # legacy path remains


if __name__ == '__main__':
    unittest.main()
