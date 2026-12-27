"""Independent BFS Parent-following adapter for existing local avoidance.

This module computes a command only. The caller captures local observations
for the same step and must still run the existing physical collision checks.
"""

from dataclasses import dataclass
import math
from types import SimpleNamespace

from .centralized_bfs_navigation import compute_parent_following


@dataclass(frozen=True)
class BFSLocalAvoidanceCommand:
    velocity_local: tuple[float, float]
    nominal_velocity_local: tuple[float, float]
    parent_id: int | None
    reason: str
    avoidance_result: object | None


def compute_bfs_local_avoidance(snapshot, graph_input, robot_id, parent_observation,
                                obstacle_observation, *, observation_generation,
                                robot_radius, recovery_speed, dt, communication_range,
                                safe_communication_range, previous_avoidance_bearing=None):
    """Run BFS following then the existing local avoidance candidate search.

    Obstacles and Parent positions must be freshly sensed in the same local
    frame and generation as the Tree, with link_valid reflecting current LOS
    and direct communication. The caller supplies the existing runtime comm
    range and safety distance. No world map or robot mutation is accepted.
    """
    # Lazy imports retain the standalone tree/navigation import behavior.
    from .config import DMLST_AVOIDANCE_PREDICTION_TIME
    from .dmlst_collision_avoidance import choose_local_avoidance_velocity
    from .perception import LocalObstacleObservation

    nominal = compute_parent_following(snapshot, graph_input, robot_id, parent_observation,
                                       robot_radius=robot_radius, recovery_speed=recovery_speed, dt=dt)
    zero = (0.0, 0.0)
    if nominal.velocity_local == zero:
        return BFSLocalAvoidanceCommand(zero, zero, nominal.parent_id, nominal.reason, None)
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
    target = SimpleNamespace(x=nominal.velocity_local[0], y=nominal.velocity_local[1])
    parent = SimpleNamespace(x=px, y=py)
    result = choose_local_avoidance_velocity(
        target, obstacle_observation, robot_radius=robot_radius,
        parent_relative_position=parent, parent_link_valid=parent_observation.link_valid,
        communication_range=communication_range, safe_communication_range=safe_communication_range,
        previous_avoidance_bearing=previous_avoidance_bearing)
    if not result.movement_allowed:
        return BFSLocalAvoidanceCommand(zero, nominal.velocity_local, nominal.parent_id,
                                       result.stop_reason or 'NO_SAFE_CANDIDATE', result)
    vx, vy = result.corrected_velocity_local
    # The legacy safe-range policy can allow an inward candidate from beyond
    # that safety range. Never accept a candidate outside the actual range.
    predicted_distance = math.hypot(px - vx * DMLST_AVOIDANCE_PREDICTION_TIME,
                                    py - vy * DMLST_AVOIDANCE_PREDICTION_TIME)
    if predicted_distance > communication_range:
        return BFSLocalAvoidanceCommand(zero, nominal.velocity_local, nominal.parent_id,
                                       'PARENT_RANGE_EXCEEDED', result)
    cross = nominal.velocity_local[0] * vy - nominal.velocity_local[1] * vx
    reason = ('AVOIDANCE_TURN' if abs(cross) > 1.0e-9 else
              'AVOIDANCE_SLOW' if result.avoidance_applied else 'FOLLOW_PARENT')
    return BFSLocalAvoidanceCommand(result.corrected_velocity_local, nominal.velocity_local,
                                    nominal.parent_id, reason, result)
