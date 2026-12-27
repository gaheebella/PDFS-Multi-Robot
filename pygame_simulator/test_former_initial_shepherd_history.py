"""Unit coverage for Former Initial Shepherd history (Step 2)."""

import unittest

try:
    import pygame  # noqa: F401 -- required by the simulator modules
except ModuleNotFoundError:  # pragma: no cover - dependency-specific
    PYGAME_AVAILABLE = False
else:
    PYGAME_AVAILABLE = True

if PYGAME_AVAILABLE:
    from pygame_simulator.modules import single_junction_sph_dfs_environment as environment
    from pygame_simulator.modules.dfs_logic import (
        initialize_runtime_branch_states,
        invalidate_former_initial_shepherd_seeds,
        open_selected_branch,
    )


@unittest.skipUnless(PYGAME_AVAILABLE, "pygame is required for simulator history tests")
class FormerInitialShepherdHistoryTests(unittest.TestCase):
    def setUp(self):
        self.guard = environment.Robot(10, 10, 1)
        self.guard.role = "SHEPHERD"
        self.guard.role_branch = "B0"
        self.marker = environment.Robot(20, 10, 2)
        self.marker.role = "MARKER"
        self.marker.role_branch = "B0"
        self.anchor = environment.Robot(0, 10, 99)
        self.anchor.role = "ANCHOR"
        self.state = initialize_runtime_branch_states([{"id": "B0"}])
        self.state["B0"].update(initial_shepherd_ids={1}, marker_id=2)
        self.robots = {1: self.guard, 2: self.marker, 99: self.anchor}

    def test_release_records_and_preserves_former_guard_history(self):
        open_selected_branch("B0", self.state, self.robots, exploration_session_id=7)
        self.assertEqual(self.guard.role, "NORMAL")
        self.assertTrue(self.guard.was_initial_shepherd)
        self.assertEqual(self.guard.initial_shepherd_branch_id, "B0")
        self.assertEqual(self.guard.initial_shepherd_session_id, 7)
        self.assertTrue(self.guard.initial_shepherd_seed_valid)

    def test_marker_and_anchor_are_not_former_guard_seeds(self):
        open_selected_branch("B0", self.state, self.robots, exploration_session_id=7)
        self.assertEqual(self.marker.role, "MARKER")
        self.assertFalse(self.marker.was_initial_shepherd)
        self.assertFalse(self.marker.initial_shepherd_seed_valid)
        self.assertFalse(self.anchor.was_initial_shepherd)
        self.assertFalse(self.anchor.initial_shepherd_seed_valid)

    def test_new_session_invalidates_old_seed_without_erasing_history(self):
        open_selected_branch("B0", self.state, self.robots, exploration_session_id=7)
        invalidate_former_initial_shepherd_seeds(self.robots.values())
        self.assertTrue(self.guard.was_initial_shepherd)
        self.assertEqual(self.guard.initial_shepherd_branch_id, "B0")
        self.assertEqual(self.guard.initial_shepherd_session_id, 7)
        self.assertFalse(self.guard.initial_shepherd_seed_valid)


if __name__ == "__main__":
    unittest.main()
