"""Dependency-free local-control tests for continuous Dynamic DMLST rounds."""

from types import SimpleNamespace
import unittest

from pygame_simulator.modules.dmlst_dynamic import run_dynamic_dmlst_round
from pygame_simulator.modules.robot_fsm import TreeState


class Vec:
    def __init__(self, x, y=0.0):
        self.x, self.y = x, y

    def __sub__(self, other):
        return Vec(self.x - other.x, self.y - other.y)

    def length(self):
        return (self.x ** 2 + self.y ** 2) ** 0.5


def robot(robot_id, role, x, hop, parent=None, *, parent_valid=False, state=TreeState.LEAF):
    return SimpleNamespace(
        robot_id=robot_id, role=role, role_frozen=False, position=Vec(x),
        dmlst_active=True, dmlst_session_id=4, dmlst_branch_id='B0', dmlst_root_id=9,
        recovery_hop=hop, recovery_hop_valid=True, dmlst_sequence=0,
        dmlst_children_count=0, dmlst_parent_id=parent,
        dmlst_pending_parent_id=None, dmlst_parent_valid=parent_valid,
        dmlst_stationary=True, dmlst_recovery_complete=False, tree_state=state,
        dmlst_confirmed_child_ids=set(), dmlst_pending_child_ids=set(),
        dmlst_child_dependency_records={}, dmlst_outgoing_transaction=None,
        dmlst_parent_confirmation=(None if parent is None else object()),
        dmlst_child_relationships_verified=True,
        dmlst_unresolved_child_dependency=False,
        dmlst_handover_motion_blocked=False,
        dmlst_dynamic_candidate_signature=None,
        dmlst_dynamic_candidate_parent_id=None,
        dmlst_dynamic_path_valid=False,
    )


def root():
    return robot(9, 'MARKER', 0.0, 0, None, parent_valid=False, state=TreeState.ROOT)


def no_handover(*args, **kwargs):
    return {'active_outgoing': 0, 'failed_outgoing': 0}


def run(robots, *, comm_range=1.1, commands=None, start=None, handover=no_handover, **options):
    return run_dynamic_dmlst_round(
        robots, comm_range, 10.0, 1.0, 4, 'B0', 9, 0,
        stationary_verified_by_robot={item.robot_id: True for item in robots},
        static_links_verified_by_robot={item.robot_id: True for item in robots},
        local_navigation_commands_by_robot={} if commands is None else commands,
        tie_break_probability=1.0, rng=SimpleNamespace(random=lambda: 0.0),
        start_handover_v2=(lambda *_args, **_kwargs: False) if start is None else start,
        run_handover_v2=handover,
        **options,
    )


class DynamicDMLSTTests(unittest.TestCase):
    def test_internal_becomes_leaf_and_receives_local_command(self):
        r, child = root(), robot(1, 'NORMAL', 1.0, 1, 9, parent_valid=True,
                                  state=TreeState.INTERNAL)
        status = run((r, child), commands={1: (0.5, 0.0)})
        self.assertEqual(child.tree_state, TreeState.LEAF)
        self.assertTrue(status['motion_decisions'][1].allowed)
        self.assertEqual(status['motion_decisions'][1].dmlst_command_velocity_local, (0.5, 0.0))

    def test_leaf_becomes_internal_when_high_hop_child_selects_it(self):
        r = root()
        middle = robot(1, 'NORMAL', 1.0, 1, 9, parent_valid=True)
        high = robot(2, 'NORMAL', 2.0, 2, 1, parent_valid=True)
        run((r, middle, high))
        self.assertEqual(middle.dmlst_children_count, 1)
        self.assertEqual(middle.tree_state, TreeState.INTERNAL)

    def test_undecided_high_hop_child_blocks_motion(self):
        r = root()
        middle = robot(1, 'NORMAL', 1.0, 1, 9, parent_valid=True)
        high = robot(2, 'NORMAL', 2.0, 2, None, parent_valid=False, state=TreeState.UNDECIDED)
        status = run((r, middle, high), commands={1: (1.0, 0.0)})
        self.assertEqual(middle.dmlst_children_count, 1)
        self.assertFalse(status['motion_decisions'][1].allowed)

    def test_parent_change_is_requested_only_after_stable_candidate_round(self):
        r = root()
        old_parent = robot(10, 'NORMAL', 0.7, 1, 9, parent_valid=True, state=TreeState.INTERNAL)
        child = robot(1, 'NORMAL', 1.8, 2, 10, parent_valid=True)
        alternate = robot(2, 'NORMAL', 0.9, 1, 9, parent_valid=True, state=TreeState.INTERNAL)
        # Add three potential children so alternate has a higher advertised count
        # than Root, while all links remain local.
        highs = tuple(robot(i, 'NORMAL', 1.9, 2, 2, parent_valid=True) for i in (3, 4, 5))
        alternate.dmlst_children_count = 3
        calls = []

        def start(candidate, new_parent, *_args, **_kwargs):
            calls.append((candidate.robot_id, new_parent))
            candidate.dmlst_parent_id = new_parent  # mock completed V2 outcome
            candidate.dmlst_parent_valid = True
            candidate.dmlst_parent_confirmation = object()
            return True

        robots = (r, old_parent, child, alternate, *highs)
        run(robots, comm_range=1.1, start=start)
        self.assertEqual(calls, [])  # neighbor set changed: Algorithm-2 defer
        status = run(robots, comm_range=1.1, start=start)
        self.assertEqual(calls, [(1, 2)])
        self.assertEqual(child.dmlst_parent_id, 2)
        self.assertEqual(status['handover_started'], 1)

    def test_handover_timeout_keeps_motion_blocked(self):
        r, child = root(), robot(1, 'NORMAL', 1.0, 1, 9, parent_valid=True)
        child.dmlst_outgoing_transaction = object()
        child.dmlst_handover_motion_blocked = True
        status = run((r, child), commands={1: (1.0, 0.0)},
                     handover=lambda *_args, **_kwargs: {'failed_outgoing': 1})
        self.assertEqual(status['handover']['failed_outgoing'], 1)
        self.assertFalse(status['motion_decisions'][1].allowed)

    def test_link_break_invalidates_hop_and_stops(self):
        r, child = root(), robot(1, 'NORMAL', 5.0, 1, 9, parent_valid=True)
        status = run((r, child), commands={1: (1.0, 0.0)})
        self.assertFalse(child.recovery_hop_valid)
        self.assertFalse(child.dmlst_parent_valid)
        self.assertEqual(status['invalid_hop_count'], 1)
        self.assertFalse(status['motion_decisions'][1].allowed)

    def test_los_blocked_link_is_not_a_direct_neighbor(self):
        r, child = root(), robot(1, 'NORMAL', 1.0, 1, 9, parent_valid=True)
        run((r, child), line_of_sight=lambda *_args: False)
        self.assertFalse(child.recovery_hop_valid)

    def test_stale_or_cyclic_claim_cannot_become_parent(self):
        # No root-visible lower Hop exists: stale retained values are not read and
        # equal/higher claims cannot satisfy strict lower-Hop selection.
        r = root()
        a = robot(1, 'NORMAL', 2.0, 1, 2, parent_valid=True)
        b = robot(2, 'NORMAL', 3.0, 1, 1, parent_valid=True)
        run((r, a, b), comm_range=1.1)
        self.assertFalse(a.recovery_hop_valid)
        self.assertFalse(b.recovery_hop_valid)

    def test_active_handover_forbids_motion(self):
        r, child = root(), robot(1, 'NORMAL', 1.0, 1, 9, parent_valid=True)
        child.dmlst_outgoing_transaction = object()
        status = run((r, child), commands={1: (1.0, 0.0)})
        self.assertFalse(status['motion_decisions'][1].allowed)

    def test_filter_member_leaf_without_hold_can_move(self):
        r, child = root(), robot(1, 'NORMAL', 1.0, 1, 9, parent_valid=True)
        child.recovery_filter_locked = True
        child.recovery_filter_active = True
        child.recovery_filter_hop_valid = True
        child.conditional_recruitment_session_id = 4
        child.recovery_target_member = True
        child.recovery_target_session_id = 4
        child.recovery_marked = True
        child.recovery_marking_session_id = 4
        status = run((r, child), commands={1: (1.0, 0.0)})
        self.assertEqual(child.tree_state, TreeState.LEAF)
        self.assertTrue(status['motion_decisions'][1].allowed)

    def test_filter_member_internal_node_stays_stopped(self):
        r = root()
        fr = robot(1, 'NORMAL', 1.0, 1, 9, parent_valid=True)
        fr.recovery_filter_active = True
        fr.recovery_filter_hop_valid = True
        fr.conditional_recruitment_session_id = 4
        fr.recovery_target_member = True
        fr.recovery_target_session_id = 4
        fr.recovery_marked = True
        fr.recovery_marking_session_id = 4
        child = robot(2, 'NORMAL', 2.0, 2, 1, parent_valid=True)
        status = run((r, fr, child), commands={1: (1.0, 0.0)})
        self.assertEqual(fr.tree_state, TreeState.INTERNAL)
        self.assertFalse(status['motion_decisions'][1].allowed)

    def test_filter_recovery_leaf_requires_same_session_rmm_but_then_moves(self):
        r, child = root(), robot(1, 'NORMAL', 1.0, 1, 9, parent_valid=True)
        child.conditional_recruitment_session_id = 4
        child.recovery_target_member = True
        child.recovery_target_session_id = 4
        blocked = run((r, child), commands={1: (1.0, 0.0)})
        self.assertFalse(blocked['motion_decisions'][1].allowed)
        self.assertEqual(blocked['motion_decisions'][1].reason, 'RMM_SESSION_NOT_RECEIVED')
        child.recovery_marked = True
        child.recovery_marking_session_id = 4
        allowed = run((r, child), commands={1: (1.0, 0.0)})
        self.assertTrue(allowed['motion_decisions'][1].allowed)

    def test_boundary_active_alone_does_not_hold_but_boundary_hold_does(self):
        r, child = root(), robot(1, 'NORMAL', 1.0, 1, 9, parent_valid=True)
        child.recovery_boundary_active = True
        active_only = run((r, child), commands={1: (1.0, 0.0)})
        self.assertTrue(active_only['motion_decisions'][1].allowed)
        child.recovery_boundary_hold = True
        held = run((r, child), commands={1: (1.0, 0.0)})
        self.assertFalse(held['motion_decisions'][1].allowed)
        self.assertEqual(held['motion_decisions'][1].reason, 'RECOVERY_BOUNDARY_HOLD')
        child.recovery_boundary_hold = False
        released = run((r, child), commands={1: (1.0, 0.0)})
        self.assertTrue(released['motion_decisions'][1].allowed)

    def test_filter_only_robot_is_not_a_filter_recovery_tree_participant(self):
        r, filter_only = root(), robot(1, 'NORMAL', 1.0, 1, 9, parent_valid=True)
        filter_only.conditional_recruitment_session_id = 4
        status = run((r, filter_only), commands={1: (1.0, 0.0)})
        self.assertNotIn(1, status['motion_decisions'])


if __name__ == '__main__':
    unittest.main()
