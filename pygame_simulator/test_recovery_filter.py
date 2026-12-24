"""Robot-local marker-centered Recovery Filter Formation tests."""

from types import SimpleNamespace
import unittest

from pygame_simulator.modules.recovery_filter import (
    RecoveryFilterContext,
    bind_recovery_filter_recovery_session,
    build_recovery_filter_broadcast,
    finalize_recovery_filter_membership,
    apply_filter_formation_control,
    build_filter_formation_control,
    start_filter_formation_attempt,
    start_recovery_filter_formation,
    update_recovery_filter_hop,
)
from pygame_simulator.modules.communication import RecoveryFormationPhase
from pygame_simulator.modules.communication import relay_recovery_broadcast_round
import pygame_simulator.modules.single_junction_sph_dfs_environment as environment
from pygame_simulator.modules.swarm_control import compute_sph_only_forces


def robot(robot_id):
    return SimpleNamespace(
        robot_id=robot_id, recovery_filter_active=False,
        recovery_filter_hop=float('inf'), recovery_filter_hop_valid=False,
        recovery_filter_session_id=None, recovery_filter_branch_id=None,
        recovery_filter_epoch=None, recovery_filter_root_marker_id=None,
        recovery_filter_reason='NOT_EVALUATED', recovery_hop=99,
        recovery_filter_membership_finalized=False,
        recovery_filter_finalized_session_id=None,
        recovery_filter_formation_attempt_id=0,
        recovery_filter_formation_phase=0,
        recovery_filter_formation_stable_rounds=0,
        recovery_filter_formation_ready=False,
        recovery_filter_formation_hold=False,
        recovery_filter_hold_ready=False,
        recovery_filter_formation_closed=False,
        recovery_filter_release_ack=False,
        recovery_filter_formation_session_id=None,
        recovery_filter_hold_position=None,
        recovery_filter_hold_physics_observed=False,
        position=__import__('pygame').Vector2(),
    )


def context(**changes):
    values = dict(branch_id='B0', exploration_session_id=3, recovery_session_id=4,
                  filter_epoch=5, root_marker_id=9, anchor_id=0)
    values.update(changes)
    return RecoveryFilterContext(**values)


class RecoveryFilterTests(unittest.TestCase):
    def test_one_hop_filter_never_expands_to_second_hop(self):
        root, one, two = robot(9), robot(1), robot(2)
        ctx = context()
        start_recovery_filter_formation(root, ctx)
        root_message = build_recovery_filter_broadcast(root, ctx, sequence=1, timestamp=10.0)
        self.assertEqual(update_recovery_filter_hop(
            one, (root_message,), ctx, current_time=10.1, timeout=1.0, max_hops=1), 1)
        one_message = build_recovery_filter_broadcast(one, ctx, sequence=2, timestamp=10.1)
        self.assertIsNone(update_recovery_filter_hop(
            two, (one_message,), ctx, current_time=10.2, timeout=1.0, max_hops=1))

    def test_recovery_session_bind_and_finalization_preserve_filter_evidence(self):
        root, member = robot(9), robot(1)
        formed = context(exploration_session_id=3, recovery_session_id=5, filter_epoch=7)
        start_recovery_filter_formation(root, formed)
        root_message = build_recovery_filter_broadcast(root, formed, sequence=1, timestamp=10.0)
        self.assertEqual(update_recovery_filter_hop(
            member, (root_message,), formed, current_time=10.1, timeout=1.0, max_hops=1), 1)

        bound = bind_recovery_filter_recovery_session(
            (root, member), formed, exploration_session_id=11, recovery_session_id=13)
        self.assertEqual((member.recovery_filter_session_id,
                          member.recovery_filter_epoch,
                          member.recovery_filter_hop), (13, 7, 1))
        finalized = finalize_recovery_filter_membership((root, member), bound)
        self.assertEqual(finalized, frozenset({9, 1}))
        self.assertTrue(member.recovery_filter_membership_finalized)
        self.assertEqual(member.recovery_filter_finalized_session_id, 13)
        self.assertFalse(hasattr(member, 'recovery_filter_locked'))

    def test_marker_is_hop_zero_and_neighbors_use_minimum_hop(self):
        root, first, second = robot(9), robot(1), robot(2)
        ctx = context()
        start_recovery_filter_formation(root, ctx)
        root_message = build_recovery_filter_broadcast(root, ctx, sequence=1, timestamp=10.0)
        self.assertEqual(update_recovery_filter_hop(
            first, (root_message,), ctx, current_time=10.1, timeout=1.0, max_hops=3), 1)
        first_message = build_recovery_filter_broadcast(first, ctx, sequence=1, timestamp=10.1)
        self.assertEqual(update_recovery_filter_hop(
            second, (first_message, root_message), ctx, current_time=10.2,
            timeout=1.0, max_hops=3), 1)
        self.assertEqual(second.recovery_hop, 99)  # DMLST Hop remains independent.

    def test_hop_limit_prevents_expansion_beyond_maximum(self):
        root, one, two, three, four = (robot(9), robot(1), robot(2), robot(3), robot(4))
        ctx = context()
        start_recovery_filter_formation(root, ctx)
        chain = [root, one, two, three]
        for index, target in enumerate(chain[1:], start=1):
            source = chain[index - 1]
            packet = build_recovery_filter_broadcast(source, ctx, sequence=index, timestamp=10.0 + index)
            self.assertEqual(update_recovery_filter_hop(
                target, (packet,), ctx, current_time=10.1 + index,
                timeout=1.0, max_hops=3), index)
        max_packet = build_recovery_filter_broadcast(three, ctx, sequence=4, timestamp=14.0)
        self.assertIsNone(update_recovery_filter_hop(
            four, (max_packet,), ctx, current_time=14.1, timeout=1.0, max_hops=3))
        self.assertFalse(four.recovery_filter_active)

    def test_wrong_epoch_branch_or_expired_message_cannot_join_filter(self):
        root, candidate = robot(9), robot(1)
        ctx = context()
        start_recovery_filter_formation(root, ctx)
        stale_root = robot(9)
        wrong_epoch_context = context(filter_epoch=6)
        start_recovery_filter_formation(stale_root, wrong_epoch_context)
        wrong_epoch = build_recovery_filter_broadcast(
            stale_root, wrong_epoch_context, sequence=1, timestamp=10.0)
        self.assertIsNone(update_recovery_filter_hop(
            candidate, (wrong_epoch,), ctx, current_time=10.1, timeout=1.0, max_hops=3))
        wrong_branch_context = context(branch_id='B1')
        start_recovery_filter_formation(stale_root, wrong_branch_context)
        wrong_branch = build_recovery_filter_broadcast(
            stale_root, wrong_branch_context, sequence=2, timestamp=10.0)
        self.assertIsNone(update_recovery_filter_hop(
            candidate, (wrong_branch,), ctx, current_time=10.1, timeout=1.0, max_hops=3))
        expired = build_recovery_filter_broadcast(root, ctx, sequence=3, timestamp=0.0)
        self.assertIsNone(update_recovery_filter_hop(
            candidate, (expired,), ctx, current_time=10.1, timeout=1.0, max_hops=3))

    def test_attempt_control_rejects_wrong_attempt_and_abort_keeps_rmm_facts(self):
        root, member = robot(9), robot(1)
        ctx = context()
        start_filter_formation_attempt(root, ctx, 2)
        root_message = build_recovery_filter_broadcast(
            root, ctx, sequence=1, timestamp=10.0, attempt_id=2)
        self.assertEqual(update_recovery_filter_hop(
            member, (root_message,), ctx, current_time=10.1, timeout=1.0,
            max_hops=1, attempt_id=2), 1)
        member.recovery_rmm_active = True
        member.recovery_rmm_session_id = ctx.recovery_session_id
        wrong = build_filter_formation_control(
            root, ctx, attempt_id=1, phase=7, sequence=2, timestamp=10.1)
        self.assertIsNone(apply_filter_formation_control(
            member, (wrong,), ctx, attempt_id=2, current_time=10.2, timeout=1.0))
        abort = build_filter_formation_control(
            root, ctx, attempt_id=2, phase=7, sequence=3, timestamp=10.2)
        apply_filter_formation_control(member, (abort,), ctx, attempt_id=2,
                                       current_time=10.3, timeout=1.0)
        self.assertTrue(member.recovery_filter_release_ack)
        self.assertFalse(member.recovery_filter_formation_closed)
        self.assertTrue(member.recovery_rmm_active)

    def test_stable_rounds_are_saturated_before_fixed_size_broadcast(self):
        root, member = robot(9), robot(1)
        ctx = context()
        start_filter_formation_attempt(root, ctx, 1)
        root_message = build_recovery_filter_broadcast(
            root, ctx, sequence=1, timestamp=10.0, attempt_id=1)
        self.assertEqual(update_recovery_filter_hop(
            member, (root_message,), ctx, current_time=10.1, timeout=1.0,
            max_hops=1, attempt_id=1), 1)
        member.recovery_filter_formation_stable_rounds = 254
        root_message = build_recovery_filter_broadcast(
            root, ctx, sequence=2, timestamp=10.2, attempt_id=1)
        update_recovery_filter_hop(
            member, (root_message,), ctx, current_time=10.2, timeout=1.0,
            max_hops=1, attempt_id=1)
        self.assertEqual(member.recovery_filter_formation_stable_rounds, 255)
        root_message = build_recovery_filter_broadcast(
            root, ctx, sequence=3, timestamp=10.3, attempt_id=1)
        update_recovery_filter_hop(
            member, (root_message,), ctx, current_time=10.3, timeout=1.0,
            max_hops=1, attempt_id=1)
        self.assertEqual(member.recovery_filter_formation_stable_rounds, 255)
        packet = build_recovery_filter_broadcast(
            member, ctx, sequence=4, timestamp=10.4, attempt_id=1)
        self.assertEqual(packet.formation_stable_rounds, 255)

    def test_repeated_hold_command_preserves_observed_ready_state(self):
        root, member = robot(9), robot(1)
        ctx = context()
        start_filter_formation_attempt(root, ctx, 1)
        root_message = build_recovery_filter_broadcast(
            root, ctx, sequence=1, timestamp=10.0, attempt_id=1)
        update_recovery_filter_hop(member, (root_message,), ctx,
                                   current_time=10.1, timeout=1.0,
                                   max_hops=1, attempt_id=1)
        hold = build_filter_formation_control(
            root, ctx, attempt_id=1, phase=RecoveryFormationPhase.HOLD_COMMAND,
            sequence=2, timestamp=10.1)
        apply_filter_formation_control(member, (hold,), ctx, attempt_id=1,
                                       current_time=10.2, timeout=1.0)
        hold_position = member.recovery_filter_hold_position
        member.recovery_filter_hold_physics_observed = True
        member.recovery_filter_hold_ready = True
        member.recovery_filter_formation_phase = int(RecoveryFormationPhase.HOLD_READY)
        repeated_hold = build_filter_formation_control(
            root, ctx, attempt_id=1, phase=RecoveryFormationPhase.HOLD_COMMAND,
            sequence=3, timestamp=10.3)
        apply_filter_formation_control(member, (repeated_hold,), ctx, attempt_id=1,
                                       current_time=10.4, timeout=1.0)
        self.assertIs(member.recovery_filter_hold_position, hold_position)
        self.assertTrue(member.recovery_filter_hold_physics_observed)
        self.assertTrue(member.recovery_filter_hold_ready)
        self.assertEqual(member.recovery_filter_formation_phase,
                         int(RecoveryFormationPhase.HOLD_READY))

    def test_one_hop_formation_control_flow_reaches_anchor_complete(self):
        """Exercise real fixed-size delivery, not a global membership scan."""
        anchor, root, member = robot(0), robot(9), robot(1)
        anchor.position.update(0, 0)
        root.position.update(10, 0)
        member.position.update(11, 0)
        ctx = context(anchor_id=0, root_marker_id=9)
        received = {}
        relay_kwargs = dict(comm_range=100.0, current_time=10.0, timeout=1.0,
                            line_of_sight=lambda _sender, _receiver: True,
                            anchor_id=ctx.anchor_id, marker_id=ctx.root_marker_id,
                            branch_id=ctx.branch_id, filter_epoch=ctx.filter_epoch,
                            exploration_session_id=ctx.exploration_session_id,
                            recovery_session_id=ctx.recovery_session_id,
                            received_messages_by_robot=received)

        start = build_filter_formation_control(
            anchor, ctx, attempt_id=1, phase=RecoveryFormationPhase.FORMATION_START,
            sequence=1, timestamp=10.0)
        deliveries = relay_recovery_broadcast_round(
            (anchor, root, member), {anchor.robot_id: [start]}, **relay_kwargs)
        apply_filter_formation_control(root, deliveries[root.robot_id], ctx,
                                       attempt_id=1, current_time=10.0, timeout=1.0)
        self.assertEqual(root.recovery_filter_formation_attempt_id, 1)

        root_advertisement = build_recovery_filter_broadcast(
            root, ctx, sequence=2, timestamp=10.1, attempt_id=1)
        deliveries = relay_recovery_broadcast_round(
            (anchor, root, member), {root.robot_id: [root_advertisement]},
            **{**relay_kwargs, 'current_time': 10.1})
        self.assertEqual(update_recovery_filter_hop(
            member, deliveries[member.robot_id], ctx, current_time=10.1,
            timeout=1.0, max_hops=1, attempt_id=1), 1)

        hold = build_filter_formation_control(
            root, ctx, attempt_id=1, phase=RecoveryFormationPhase.HOLD_COMMAND,
            sequence=3, timestamp=10.2)
        deliveries = relay_recovery_broadcast_round(
            (anchor, root, member), {root.robot_id: [hold]},
            **{**relay_kwargs, 'current_time': 10.2})
        apply_filter_formation_control(member, deliveries[member.robot_id], ctx,
                                       attempt_id=1, current_time=10.2, timeout=1.0)
        self.assertTrue(member.recovery_filter_formation_hold)
        hold_position = member.recovery_filter_hold_position.copy()
        # Equivalent to the post-integration observation: it occurs only
        # after the HOLD command and leaves the physical state unchanged.
        member.recovery_filter_hold_physics_observed = True
        self.assertEqual(member.position, hold_position)
        member.recovery_filter_hold_ready = True
        member.recovery_filter_formation_phase = int(RecoveryFormationPhase.HOLD_READY)

        complete = build_filter_formation_control(
            root, ctx, attempt_id=1, phase=RecoveryFormationPhase.FORMATION_COMPLETE,
            sequence=4, timestamp=10.3)
        deliveries = relay_recovery_broadcast_round(
            (anchor, root, member), {root.robot_id: [complete]},
            **{**relay_kwargs, 'current_time': 10.3})
        for robot_instance in (anchor, root, member):
            apply_filter_formation_control(
                robot_instance, deliveries[robot_instance.robot_id], ctx,
                attempt_id=1, current_time=10.3, timeout=1.0)
        self.assertTrue(anchor.recovery_filter_formation_complete)
        self.assertTrue(member.recovery_filter_formation_complete)
        self.assertTrue(member.recovery_filter_membership_finalized)

    def test_filter_hold_excludes_sph_force_before_physics_ready_check(self):
        """A held robot stays observable but SPH cannot re-arm acceleration."""
        held = environment.Robot(100.0, 100.0, 1)
        neighbor = environment.Robot(101.0, 100.0, 2)
        for item in (held, neighbor):
            item.density = 1.0
            item.pressure = 1.0
        held.recovery_filter_formation_hold = True
        held.acceleration.update(7.0, -3.0)
        held.filtered_acceleration.update(7.0, -3.0)
        grid = environment.build_physics_grid((held, neighbor))
        compute_sph_only_forces((held, neighbor), grid, reference_density=1.0)
        self.assertEqual(held.acceleration.length_squared(), 0.0)
        self.assertEqual(held.filtered_acceleration.length_squared(), 0.0)


if __name__ == '__main__':
    unittest.main()
