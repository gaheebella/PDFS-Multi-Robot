"""Observational counters for one resumed Recovery run."""

import json
from collections import Counter, defaultdict

from pygame_simulator.modules.centralized_bfs_local_safety import bfs_risk_categories
from pygame_simulator.modules.recovery_checkpoint import robot_state_digest


class RecoveryRunMetrics:
    def __init__(self):
        self.rounds = 0
        self.exploration_overlap_seconds = 0.0
        self.moving_exploration_overlap_seconds = 0.0
        self.targets = frozenset()
        self.connected_first = None
        self.connected_min = None
        self.connected_max = 0
        self.connected_last = 0
        self.parent_switches = 0
        self.boundary = set()
        self.boundary_entry_roles = Counter()
        self.boundary_entry_triggers = Counter()
        self.boundary_moved = set()
        self.arrived = set()
        self.previous_report_distance = {}
        self.exited = set()
        self.distance = defaultdict(float)
        self.parent_progress = defaultdict(float)
        self.marker_progress = defaultdict(float)
        self.parent_outcomes = Counter()
        self.risk = Counter()
        self.final_risk = Counter()
        self.blocked_risk = Counter()
        self.radio_edge_rejections = Counter()
        self.stopped_by_id = defaultdict(Counter)
        self.physical = Counter()
        self.plan_reasons = Counter()
        self.joint_reasons = Counter()
        self.boundary_reasons = Counter()
        self.reparent_budget = Counter()
        self.joint_motion_budget = Counter()
        self.tree_repair = Counter()
        self.reconnection_states = Counter()
        self.tracking_samples = 0
        self.tracking_magnitude = 0.0
        self.sph_magnitude = 0.0
        self.opposed = 0
        self.sph_dominates_along_tracking = 0

    def observe_exploration_overlap(self, dt, *, moving):
        self.exploration_overlap_seconds += dt
        if moving:
            self.moving_exploration_overlap_seconds += dt

    def candidate(self, source, outcome, plan, reasons):
        self.parent_outcomes[f'{source}/{outcome}'] += 1
        if outcome == 'NO_MOTION' and plan is not None:
            self.parent_outcomes[f'no_motion/{plan.reason}'] += 1
        if outcome == 'JOINT_REJECTED':
            self.parent_outcomes.update(f'rejection/{reason}' for reason in reasons)

    def joint_motion_search(self, result):
        self.joint_motion_budget['evaluated'] += result.evaluated
        self.joint_motion_budget['cooperative_evaluated'] += result.cooperative_evaluated
        self.joint_motion_budget['resumed_robot_substeps'] += len(result.resumed_ids)
        self.joint_motion_budget['deferred_by_budget'] += result.deferred

    def risks(self, joint, plans, *, final=False):
        counter = self.final_risk if final else self.risk
        for rid, plan in plans.items():
            _, _, rejections = plan.reason.partition(':')
            reasons = {plan.reason, *rejections.split(',')} | joint.reasons_by_id.get(rid, frozenset())
            counter.update(bfs_risk_categories(reasons))

    def plan(self, runtime, tree, plans, joint, by_id, tracking, sph):
        self.rounds += 1
        self.targets = runtime.target_ids
        self.parent_switches = runtime.parent_switches
        self.tree_repair['parent_links_repaired'] += len(getattr(runtime, 'repaired_parent_ids', ()))
        self.tree_repair['detached'] += len(getattr(runtime, 'newly_detached_ids', ()))
        self.tree_repair['rejoined'] += len(getattr(runtime, 'rejoined_ids', ()))
        self.reconnection_states.update(getattr(runtime, 'reconnection_states', {}).values())
        count = len(tree.connected_ids & runtime.target_ids)
        if self.connected_first is None:
            self.connected_first = count
        self.connected_last = count
        self.connected_max = max(self.connected_max, count)
        self.connected_min = count if self.connected_min is None else min(self.connected_min, count)
        self.boundary.update(runtime.boundary_ids)
        self.exited.update(runtime.exited_ids)
        self.plan_reasons.update(plan.reason.split(':')[0] for plan in plans.values())
        navigating = runtime.active_ids | runtime.junction_approach_ids
        self.plan_reasons['NO_ELIGIBLE_PLAN'] += len(navigating - plans.keys())
        for rid in navigating:
            reasons = joint.reasons_by_id.get(rid, ())
            self.joint_reasons.update(reasons)
            if joint.commands.get(rid, (0, 0)) == (0, 0):
                plan = plans.get(rid)
                plan_reasons = plan.reason.replace(':', ',').split(',') if plan else ()
                self.blocked_risk.update(bfs_risk_categories({*reasons, *plan_reasons}))
                self.stopped_by_id[rid].update(
                    reasons or [plan.reason.split(':')[0] if plan else 'NO_ELIGIBLE_PLAN'])
        self.boundary_reasons.update(by_id[rid].recovery_boundary_reason for rid in runtime.boundary_ids
                                     if not by_id[rid].recovery_boundary_direction_valid
                                     and by_id[rid].recovery_boundary_reason is not None)
        if sph is None:
            return
        for rid, plan in plans.items():
            if (accel := tracking.get(id(plan))) is None:
                continue
            sx, sy = sph[rid].rotate(-by_id[rid].heading_deg)
            tx, ty = accel
            self.tracking_samples += 1
            self.tracking_magnitude += (tx * tx + ty * ty) ** 0.5
            self.sph_magnitude += (sx * sx + sy * sy) ** 0.5
            dot = sx * tx + sy * ty
            self.opposed += dot < 0
            self.sph_dominates_along_tracking += dot < -(tx * tx + ty * ty)

    def integration_attempt(self, result):
        self.physical.update(result['reasons'])

    def displacement(self, rid, before, after, parent_position, marker):
        self.distance[rid] += before.distance_to(after)
        self.marker_progress[rid] += before.distance_to(marker) - after.distance_to(marker)
        if parent_position is not None:
            self.parent_progress[rid] += (
                before.distance_to(parent_position) - after.distance_to(parent_position)
            )

    def report(self, *, now, elapsed, mode, anchor, anchor_phase, jam_count, next_branch,
               robots, runtime, exploration_branch, recovery_active, holding_witness,
               witness_broadcasts, handoff_staged_distance, witness_arrival_radius,
               pending_trigger, recovery_failure, participant_scope_verified=None):
        moved = {rid for rid in self.targets if self.distance[rid] > 1e-6}
        stationary = self.targets - moved
        self.arrived.update(robot.robot_id for robot in robots if robot.robot_id in self.targets
                            and robot.recovery_junction_return_complete)
        tree = runtime.tree.snapshot if runtime is not None else None
        samples = self.tracking_samples
        recently_still = sorted(rid for rid in self.targets - self.arrived
                                if self.distance[rid] - self.previous_report_distance.get(rid, 0.0) <= 1e-6)
        print('[RecoveryRunMetrics] ' + json.dumps({
            'time': now, 'elapsed': elapsed, 'anchor_mode': mode, 'bfs_rounds': self.rounds,
            'robot_sha256': robot_state_digest(robots),
            'exploration_branch': exploration_branch,
            'recovery_branch': runtime.context.branch_id if runtime is not None else None,
            'recovery_session_id': runtime.context.session_id if runtime is not None else None,
            'recovery_root_id': runtime.context.root_id if runtime is not None else None,
            'participant_scope_verified': participant_scope_verified,
            'recovery_active': recovery_active,
            'holding_witness': holding_witness,
            'witness_broadcasts': witness_broadcasts,
            'handoff_staged_distance': handoff_staged_distance,
            'witness_arrival_radius': witness_arrival_radius,
            'pending_recovery_trigger': pending_trigger,
            'recovery_failure': recovery_failure,
            'exploration_overlap_seconds': self.exploration_overlap_seconds,
            'moving_exploration_overlap_seconds': self.moving_exploration_overlap_seconds,
            'anchor_return_phase': anchor_phase, 'jam_transmissions': jam_count,
            'anchor_pose': {'position': tuple(anchor.position), 'heading_deg': anchor.heading_deg,
                            'realized_speed': anchor.velocity.length()},
            'early_opened_branch': next_branch, 'target_count': len(self.targets),
            'connected_target_count': len(tree.connected_ids & self.targets) if tree is not None else None,
            'disconnected_target_count': len(tree.disconnected_ids) if tree is not None else None,
            'junction_approach_count': len(runtime.junction_approach_ids) if runtime is not None else None,
            'root_connected_targets': {'first': self.connected_first, 'min': self.connected_min,
                                       'max': self.connected_max, 'latest': self.connected_last},
            'initial_connected_from_ack': (
                len(runtime.tree.snapshot.connected_ids & runtime.target_ids)
                if runtime is not None and runtime.tree.snapshot is not None and self.rounds == 0 else None),
            'moved_gt_1e-6': len(moved), 'stationary_ids': sorted(stationary),
            'distance_below_1': sum(self.distance[rid] < 1.0 for rid in self.targets),
            'boundary_entered': sorted(self.boundary), 'boundary_entry_count': len(self.boundary),
            'boundary_entry_roles': self.boundary_entry_roles,
            'boundary_entry_triggers': self.boundary_entry_triggers,
            'boundary_moved_count': len(self.boundary_moved),
            'no_movement_since_last_report': recently_still, 'junction_arrived': sorted(self.arrived),
            'junction_arrived_count': len(self.arrived),
            'unrecovered_target_count': len(self.targets - self.arrived),
            'wall_blocked_robot_substeps': self.blocked_risk['WallRisk'],
            'link_blocked_robot_substeps': self.blocked_risk['LinkRisk'],
            'safely_exited': sorted(self.exited), 'parent_switches_total': self.parent_switches,
            'initial_robot_substep_risk': self.risk, 'final_robot_substep_risk': self.final_risk,
            'radio_edge_rejections': self.radio_edge_rejections,
            'parent_candidate_outcomes': self.parent_outcomes, 'reparent_budget': self.reparent_budget,
            'joint_motion_budget': self.joint_motion_budget,
            'tree_repair': self.tree_repair, 'reconnection_robot_substeps': self.reconnection_states,
            'final_plan_reasons': self.plan_reasons, 'final_joint_reasons': self.joint_reasons,
            'boundary_invalid_reasons': self.boundary_reasons,
            'physical_wall_rejections': self.physical['WALL'],
            'physical_integration_attempt_reasons': self.physical,
            'tracking_samples': samples, 'mean_tracking_accel': self.tracking_magnitude / samples if samples else None,
            'mean_sph_accel': self.sph_magnitude / samples if samples else None,
            'opposed_accel_samples': self.opposed, 'sph_cancels_tracking_samples': self.sph_dominates_along_tracking,
            'per_robot': {rid: {'distance': self.distance[rid], 'toward_parent': self.parent_progress[rid],
                                'toward_marker': self.marker_progress[rid],
                                'zero_command_reasons': self.stopped_by_id[rid]}
                          for rid in sorted(self.targets)},
        }, sort_keys=True))
        self.previous_report_distance = dict(self.distance)
