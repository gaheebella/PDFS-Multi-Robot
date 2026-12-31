"""Recovery Tree Parent-following adapter for existing local avoidance.

This module computes a command only. The caller captures local observations
for the same step and must still run the existing physical collision checks.
"""

from dataclasses import dataclass, replace
import math
from types import SimpleNamespace

from .centralized_bfs_local_safety import local_wall_motion_risk
from .centralized_bfs_navigation import compute_parent_following, limit_parent_approach, parent_contact_targets


@dataclass(frozen=True)
class BFSLocalAvoidanceCommand:
    velocity_local: tuple[float, float]
    nominal_velocity_local: tuple[float, float]
    parent_id: int | None
    reason: str
    avoidance_result: object | None
    motion_note: str | None = None
    alternatives: tuple[tuple[float, float], ...] = ()


def compute_bfs_local_avoidance(snapshot, graph_input, robot_id, parent_observation,
                                obstacle_observation, *, observation_generation,
                                robot_radius, recovery_speed, dt, communication_range,
                                safe_communication_range, previous_avoidance_bearing=None,
                                contact_directions=(), physical_wall_risk=None, collect_alternatives=False,
                                navigation_direction=None):
    """Run Parent Following then the existing local avoidance candidate search.

    Obstacles and Parent positions must be freshly sensed in the same local
    frame and generation as the Tree, with link_valid reflecting current LOS
    and direct communication. The caller supplies the existing runtime comm
    range and safety distance. No world map or robot mutation is accepted.
    """
    nominal = compute_parent_following(snapshot, graph_input, robot_id, parent_observation,
                                       robot_radius=robot_radius, recovery_speed=recovery_speed, dt=dt)
    zero = (0.0, 0.0)
    contact = nominal.reason in ('PARENT_STOP_DISTANCE', 'ZERO_PARENT_DIRECTION')
    targets = []
    if navigation_direction is not None and (contact or nominal.reason == 'FOLLOW_PARENT'):
        targets.extend((target, True) for target in parent_contact_targets((navigation_direction,), recovery_speed))
    else:
        if nominal.velocity_local != zero:
            targets.append((nominal.velocity_local, False))
        if recovery_speed > 0 and (contact or nominal.reason == 'FOLLOW_PARENT'):
            targets.extend((target, True) for target in parent_contact_targets(contact_directions, recovery_speed))
    if not targets:
        reason = f'{nominal.reason}:NO_CONTACT_GUIDANCE' if contact and physical_wall_risk is not None else nominal.reason
        return BFSLocalAvoidanceCommand(zero, zero, nominal.parent_id, reason, None)
    if navigation_direction is not None:
        nominal = replace(nominal, velocity_local=targets[0][0])

    from .config import DMLST_AVOIDANCE_COLLISION_MARGIN, DMLST_AVOIDANCE_PREDICTION_TIME
    from .dmlst_collision_avoidance import choose_local_avoidance_velocity
    from .perception import LocalObstacleObservation

    if (not isinstance(obstacle_observation, LocalObstacleObservation)
            or obstacle_observation.robot_id != robot_id
            or type(observation_generation) is not int
            or observation_generation != snapshot.generation):
        return BFSLocalAvoidanceCommand(zero, nominal.velocity_local, nominal.parent_id,
                                       'OBSTACLE_OBSERVATION_INVALID', None)
    for value in (communication_range, safe_communication_range):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError('invalid communication range')
    if safe_communication_range > communication_range:
        raise ValueError('safe communication range exceeds communication range')
    if dt > DMLST_AVOIDANCE_PREDICTION_TIME:
        return BFSLocalAvoidanceCommand(zero, nominal.velocity_local, nominal.parent_id,
                                       'TIMESTEP_EXCEEDS_PREDICTION', None)
    px, py = parent_observation.relative_position_local
    parent_distance = math.hypot(px, py)
    if parent_distance > communication_range:
        return BFSLocalAvoidanceCommand(zero, nominal.velocity_local, nominal.parent_id,
                                       'PARENT_OUT_OF_RANGE', None)
    parent = SimpleNamespace(x=px, y=py)
    if collect_alternatives:
        guide = targets[0][0]
        nearest = min(obstacle_observation.static_obstacles, key=lambda wall: wall.distance, default=None)
        if nearest is not None and nearest.distance <= (
                robot_radius + recovery_speed * DMLST_AVOIDANCE_PREDICTION_TIME):
            start, end = nearest.segment_start_local, nearest.segment_end_local
            tangent = (end.x - start.x, end.y - start.y)
            if sum(a * b for a, b in zip(tangent, guide)) < 0:
                tangent = tuple(-value for value in tangent)
            tangents = (tangent, tuple(-value for value in tangent))
            targets.extend((target, True) for target in parent_contact_targets(tangents, recovery_speed))
        # Link recovery uses the current Parent bearing even when avoidance
        # initially turned the selected command away from it.
        if parent_distance > safe_communication_range:
            targets.extend((target, True) for target in parent_contact_targets(((px, py),), recovery_speed))

    def candidate_risk(velocity):
        if navigation_direction is not None and sum(v * d for v, d in zip(velocity, navigation_direction)) < 0:
            return 'GLOBAL_ROUTE_NO_PROGRESS'
        if release:
            limited = limit_parent_approach(velocity, parent_observation, robot_radius, dt)
            if math.dist(limited, velocity) > 1e-10:
                return 'PARENT_CONTACT_INWARD'
        if physical_wall_risk is not None:
            delta = tuple(value * DMLST_AVOIDANCE_PREDICTION_TIME for value in velocity)
            return local_wall_motion_risk(
                delta, obstacle_observation.static_obstacles, robot_radius + DMLST_AVOIDANCE_COLLISION_MARGIN,
                allow_contact_release=True) or physical_wall_risk(velocity)
        return None

    rejected = set()
    alternatives = {}
    seed_choices = []
    selected = None
    for heading, release in targets:
        def collect(velocity):
            # Keep one fast candidate per bearing sector. The joint search
            # also evaluates slower forms of its previously selected command.
            sector = round(math.degrees(math.atan2(velocity[1], velocity[0])) / 15) % 24
            if math.hypot(*velocity) > math.hypot(*alternatives.get(sector, (0.0, 0.0))):
                alternatives[sector] = velocity

        result = choose_local_avoidance_velocity(
            SimpleNamespace(x=heading[0], y=heading[1]), obstacle_observation, robot_radius=robot_radius,
            parent_relative_position=parent, parent_link_valid=parent_observation.link_valid,
            communication_range=communication_range, safe_communication_range=safe_communication_range,
            previous_avoidance_bearing=previous_avoidance_bearing,
            candidate_risk=candidate_risk if release or physical_wall_risk is not None else None,
            collect_candidate=collect if collect_alternatives else None)
        if result.movement_allowed:
            if collect_alternatives:
                seed_choices.append(result.corrected_velocity_local)
            if selected is None:
                selected = result, heading, release
            if not collect_alternatives:
                break
        else:
            rejected.add(result.stop_reason or 'NO_SAFE_CANDIDATE')
    if selected is None:
        reason = '|'.join(sorted(rejected))
        if contact:
            reason = f'{nominal.reason}:{reason}'
        return BFSLocalAvoidanceCommand(zero, nominal.velocity_local, nominal.parent_id, reason, result)
    result, heading, release = selected
    options = tuple(dict.fromkeys([*seed_choices, *alternatives.values()]))
    vx, vy = result.corrected_velocity_local
    # The legacy safe-range policy can allow an inward candidate from beyond
    # that safety range. Never accept a candidate outside the actual range.
    predicted_distance = math.hypot(px - vx * DMLST_AVOIDANCE_PREDICTION_TIME,
                                    py - vy * DMLST_AVOIDANCE_PREDICTION_TIME)
    if predicted_distance > communication_range:
        return BFSLocalAvoidanceCommand(zero, nominal.velocity_local, nominal.parent_id,
                                       'PARENT_RANGE_EXCEEDED', result)
    if release:
        if navigation_direction is not None:
            return BFSLocalAvoidanceCommand(result.corrected_velocity_local, nominal.velocity_local, nominal.parent_id,
                                            'GLOBAL_ROUTE', result, alternatives=options)
        note = nominal.reason if contact else 'PARENT_APPROACH_LIMIT'
        return BFSLocalAvoidanceCommand(result.corrected_velocity_local, heading, nominal.parent_id,
                                        'PARENT_CONTACT_RELEASE', result, note, options)
    cross = nominal.velocity_local[0] * vy - nominal.velocity_local[1] * vx
    reason = ('AVOIDANCE_TURN' if abs(cross) > 1.0e-9 else
              'AVOIDANCE_SLOW' if result.avoidance_applied else 'FOLLOW_PARENT')
    return BFSLocalAvoidanceCommand(result.corrected_velocity_local, nominal.velocity_local,
                                    nominal.parent_id, reason, result, alternatives=options)
