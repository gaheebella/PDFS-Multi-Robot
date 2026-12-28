"""Connectivity-constrained, Robot-local DMLST collision avoidance.

This module is intentionally a pure local computation.  It neither imports a
Robot class nor accepts world positions, a map, a physics grid, or a global
robot collection.  STEP 3 may use its returned velocity command; STEP 2 does
not actuate it.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from .config import (
    DMLST_AVOIDANCE_ANGLE_STEP,
    DMLST_AVOIDANCE_COLLISION_MARGIN,
    DMLST_AVOIDANCE_MAX_ANGLE,
    DMLST_AVOIDANCE_PREDICTION_TIME,
    DMLST_AVOIDANCE_SPEED_RATIOS,
)
from .perception import LocalObstacleObservation


@dataclass(frozen=True)
class LocalAvoidanceResult:
    corrected_velocity_local: tuple[float, float]
    selected_bearing_degrees: float | None
    selected_speed: float
    avoidance_applied: bool
    movement_allowed: bool
    stop_reason: str | None
    minimum_clearance: float | None


def _finite(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _vec(value, name):
    if not hasattr(value, 'x') or not hasattr(value, 'y'):
        raise ValueError(f'{name} must be a local 2D vector')
    x, y = float(value.x), float(value.y)
    if not _finite(x) or not _finite(y):
        raise ValueError(f'{name} must be finite')
    return x, y


def _normalize(angle):
    return ((angle + 180.0) % 360.0) - 180.0


def _dot(first, second):
    return first[0] * second[0] + first[1] * second[1]


def _sub(first, second):
    return first[0] - second[0], first[1] - second[1]


def _scale(vector, value):
    return vector[0] * value, vector[1] * value


def _length(vector):
    return math.hypot(vector[0], vector[1])


def _point_segment_distance(point, start, end):
    segment = _sub(end, start)
    length_squared = _dot(segment, segment)
    if length_squared <= 1.0e-15:
        return _length(_sub(point, start))
    fraction = min(1.0, max(0.0, _dot(_sub(point, start), segment) / length_squared))
    return _length(_sub(point, (start[0] + fraction * segment[0],
                                start[1] + fraction * segment[1])))


def _orientation(first, second, third):
    return ((second[0] - first[0]) * (third[1] - first[1])
            - (second[1] - first[1]) * (third[0] - first[0]))


def _on_segment(first, second, point):
    return (min(first[0], second[0]) <= point[0] <= max(first[0], second[0])
            and min(first[1], second[1]) <= point[1] <= max(first[1], second[1]))


def _segments_intersect(first_start, first_end, second_start, second_end):
    o1 = _orientation(first_start, first_end, second_start)
    o2 = _orientation(first_start, first_end, second_end)
    o3 = _orientation(second_start, second_end, first_start)
    o4 = _orientation(second_start, second_end, first_end)
    epsilon = 1.0e-12
    if ((o1 > epsilon and o2 < -epsilon or o1 < -epsilon and o2 > epsilon)
            and (o3 > epsilon and o4 < -epsilon or o3 < -epsilon and o4 > epsilon)):
        return True
    return ((abs(o1) <= epsilon and _on_segment(first_start, first_end, second_start))
            or (abs(o2) <= epsilon and _on_segment(first_start, first_end, second_end))
            or (abs(o3) <= epsilon and _on_segment(second_start, second_end, first_start))
            or (abs(o4) <= epsilon and _on_segment(second_start, second_end, first_end)))


def _segment_distance(first_start, first_end, second_start, second_end):
    if _segments_intersect(first_start, first_end, second_start, second_end):
        return 0.0
    return min(
        _point_segment_distance(first_start, second_start, second_end),
        _point_segment_distance(first_end, second_start, second_end),
        _point_segment_distance(second_start, first_start, first_end),
        _point_segment_distance(second_end, first_start, first_end),
    )


def _minimum_relative_distance(relative_position, relative_velocity, horizon):
    """Closest distance over [0, horizon] for an observed moving neighbor."""
    velocity_squared = _dot(relative_velocity, relative_velocity)
    if velocity_squared <= 1.0e-15:
        return _length(relative_position)
    closest_time = min(horizon, max(0.0, -_dot(relative_position, relative_velocity)
                                    / velocity_squared))
    return _length((relative_position[0] + relative_velocity[0] * closest_time,
                    relative_position[1] + relative_velocity[1] * closest_time))


def _candidate_angles(max_angle, angle_step):
    values = [0.0]
    index = 1
    while index * angle_step <= max_angle + 1.0e-12:
        offset = index * angle_step
        values.extend((offset, -offset))
        index += 1
    return tuple(values)


def choose_local_avoidance_velocity(
        target_velocity_local, obstacle_observation, *, robot_radius,
        parent_relative_position=None, parent_link_valid=True,
        communication_range, safe_communication_range,
        previous_avoidance_bearing=None,
        max_angle=DMLST_AVOIDANCE_MAX_ANGLE,
        angle_step=DMLST_AVOIDANCE_ANGLE_STEP,
        speed_ratios=DMLST_AVOIDANCE_SPEED_RATIOS,
        prediction_time=DMLST_AVOIDANCE_PREDICTION_TIME,
        collision_margin=DMLST_AVOIDANCE_COLLISION_MARGIN) -> LocalAvoidanceResult:
    """Choose a safe velocity only from robot-local sensing data.

    Neighbor relative velocity is defined as ``other - self`` in the same
    local frame.  Thus candidate self velocity is subtracted exactly once for
    relative-motion prediction.  A missing/invalid Parent link is conservative
    only when a Parent position was supplied; roots can pass ``None``.
    """
    target = _vec(target_velocity_local, 'target velocity')
    if not isinstance(obstacle_observation, LocalObstacleObservation):
        raise TypeError('LocalObstacleObservation is required')
    for value, name in ((robot_radius, 'robot radius'),
                        (communication_range, 'communication range'),
                        (safe_communication_range, 'safe communication range'),
                        (max_angle, 'maximum angle'), (angle_step, 'angle step'),
                        (prediction_time, 'prediction time'),
                        (collision_margin, 'collision margin')):
        if not _finite(value) or value < 0.0:
            raise ValueError(f'invalid {name}')
    if robot_radius <= 0.0 or angle_step <= 0.0 or prediction_time <= 0.0:
        raise ValueError('robot radius, angle step, and prediction time must be positive')
    if max_angle > 180.0 or safe_communication_range > communication_range:
        raise ValueError('invalid local avoidance connectivity bounds')
    ratios = tuple(speed_ratios)
    if not ratios or any(not _finite(ratio) or ratio <= 0.0 or ratio > 1.0 for ratio in ratios):
        raise ValueError('speed ratios must be finite values in (0, 1]')
    if previous_avoidance_bearing is not None and not _finite(previous_avoidance_bearing):
        raise ValueError('previous avoidance bearing must be finite or None')
    if parent_relative_position is not None:
        parent_relative_position = _vec(parent_relative_position, 'parent relative position')
        if not parent_link_valid:
            return LocalAvoidanceResult((0.0, 0.0), None, 0.0, False, False,
                                        'PARENT_LINK_INVALID', None)

    target_speed = _length(target)
    if target_speed <= 1.0e-12:
        return LocalAvoidanceResult((0.0, 0.0), None, 0.0, False, True, None, None)
    target_bearing = math.degrees(math.atan2(target[1], target[0]))
    start = (0.0, 0.0)
    parent_distance = (_length(parent_relative_position)
                       if parent_relative_position is not None else None)
    candidates = []
    rejected = set()

    for angle_offset in _candidate_angles(max_angle, angle_step):
        # Absolute turn is the first ranking key. Larger turns cannot win
        # once a safe candidate exists, but equal-magnitude turns can tie.
        if candidates and abs(angle_offset) > candidates[0][0]:
            break
        bearing = _normalize(target_bearing + angle_offset)
        direction = (math.cos(math.radians(bearing)), math.sin(math.radians(bearing)))
        for ratio in ratios:
            velocity = _scale(direction, target_speed * ratio)
            end = _scale(velocity, prediction_time)
            min_clearance = float('inf')
            safe = True

            for neighbor in obstacle_observation.robot_neighbors:
                relative_position = _vec(neighbor.relative_position, 'neighbor relative position')
                relative_velocity = _vec(neighbor.relative_velocity, 'neighbor relative velocity')
                # r(t) = r0 + (v_other - v_self)t, all in observer-local axes.
                predicted = _minimum_relative_distance(
                    relative_position, _sub(relative_velocity, velocity), prediction_time)
                required = robot_radius * 2.0 + collision_margin
                min_clearance = min(min_clearance, predicted - required)
                initially_contacting = _length(relative_position) < required
                if initially_contacting:
                    end_distance = _length(_sub(
                        (relative_position[0] + relative_velocity[0] * prediction_time,
                         relative_position[1] + relative_velocity[1] * prediction_time), end))
                    if end_distance + 1.0e-12 < _length(relative_position):
                        safe = False
                        rejected.add('ROBOT_CONTACT_WORSENS')
                        break
                elif predicted < required:
                    safe = False
                    rejected.add('ROBOT_COLLISION')
                    break
            if not safe:
                continue

            for obstacle in obstacle_observation.static_obstacles:
                segment_start = _vec(obstacle.segment_start_local, 'obstacle segment start')
                segment_end = _vec(obstacle.segment_end_local, 'obstacle segment end')
                initial_distance = _point_segment_distance(start, segment_start, segment_end)
                predicted = _segment_distance(start, end, segment_start, segment_end)
                required = robot_radius + collision_margin
                min_clearance = min(min_clearance, predicted - required)
                if initial_distance < required:
                    end_distance = _point_segment_distance(end, segment_start, segment_end)
                    if end_distance + 1.0e-12 < initial_distance:
                        safe = False
                        rejected.add('WALL_CONTACT_WORSENS')
                        break
                elif predicted < required:
                    safe = False
                    rejected.add('WALL_COLLISION')
                    break
            if not safe:
                continue

            if parent_relative_position is not None:
                predicted_parent = _length(_sub(parent_relative_position, end))
                if parent_distance > safe_communication_range:
                    if predicted_parent >= parent_distance - 1.0e-12:
                        rejected.add('PARENT_RECONNECT_REQUIRED')
                        continue
                elif predicted_parent > safe_communication_range:
                    rejected.add('PARENT_CONNECTIVITY')
                    continue
                min_clearance = min(min_clearance,
                                    safe_communication_range - predicted_parent)

            switch_penalty = 0
            if previous_avoidance_bearing is not None and angle_offset != 0.0:
                previous_offset = _normalize(previous_avoidance_bearing - target_bearing)
                if previous_offset * angle_offset < 0.0:
                    switch_penalty = 1
            candidates.append((abs(angle_offset), -min_clearance, -ratio,
                               switch_penalty, abs(_normalize(
                                   bearing - previous_avoidance_bearing))
                               if previous_avoidance_bearing is not None else 0.0,
                               velocity, bearing, ratio, min_clearance))

    if not candidates:
        reason = 'NO_SAFE_CANDIDATE'
        if rejected:
            reason += ':' + ','.join(sorted(rejected))
        return LocalAvoidanceResult((0.0, 0.0), None, 0.0, False, False,
                                    reason, None)
    chosen = min(candidates, key=lambda candidate: candidate[:5])
    velocity, bearing, ratio, clearance = chosen[5:]
    applied = abs(_normalize(bearing - target_bearing)) > 1.0e-9 or ratio < 1.0
    return LocalAvoidanceResult(
        corrected_velocity_local=velocity,
        selected_bearing_degrees=bearing,
        selected_speed=_length(velocity),
        avoidance_applied=applied,
        movement_allowed=True,
        stop_reason=None,
        minimum_clearance=clearance,
    )
