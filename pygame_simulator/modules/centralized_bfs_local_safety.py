"""Joint BFS checks using per-robot local observations, never world positions."""
from dataclasses import dataclass, field
import math

from .dmlst_collision_avoidance import _segment_distance


@dataclass(frozen=True)
class JointSafetyResult:
    commands: dict
    blocked_ids: frozenset
    reasons: frozenset
    reasons_by_id: dict = field(default_factory=dict)


def bfs_risk_categories(reasons):
    """Classify concrete local and joint safety rejection reasons for diagnostics."""
    categories = set()
    for reason in reasons:
        if reason in {'WALL_COLLISION', 'WALL_CONTACT_WORSENS',
                      'PIXEL_WALL_ENDPOINT', 'PIXEL_WALL_AXIS'}:
            categories.add('WallRisk')
        elif reason in {'ROBOT_COLLISION', 'ROBOT_CONTACT_WORSENS'}:
            categories.add('RobotCollisionRisk')
        elif reason in {'TREE_LINK', 'POSSIBLE_LINK_OCCLUSION', 'INVALID_PARENT_LINK',
                        'PARENT_LINK_INVALID', 'PARENT_OUT_OF_RANGE', 'PARENT_RANGE_EXCEEDED',
                        'PARENT_RECONNECT_REQUIRED', 'PARENT_CONNECTIVITY'}:
            categories.add('LinkRisk')
        elif reason.startswith(('MISSING_', 'INVALID_', 'LINK_LOS_OUTSIDE_SENSOR',
                                'OBSTACLE_OBSERVATION_INVALID', 'PARENT_OBSERVATION_INVALID',
                                'COLLISION_SENSOR_RANGE', 'TIMESTEP_EXCEEDS_PREDICTION')):
            categories.add('ObservationRisk')
    return categories


def _origin_segment_distance(p, q):
    dx, dy = q[0] - p[0], q[1] - p[1]
    denom = dx * dx + dy * dy
    t = 0.0 if denom == 0 else max(0.0, min(1.0, -(p[0]*dx + p[1]*dy) / denom))
    return math.hypot(p[0] + t*dx, p[1] + t*dy)


def _min_parallelogram_distance(r, a, b):
    p = (r[0] + a[0], r[1] + a[1])
    q = (r[0] + b[0], r[1] + b[1])
    z = (p[0] + b[0], p[1] + b[1])
    det = a[0]*b[1] - a[1]*b[0]
    if abs(det) > 1e-15:
        s = (-r[0]*b[1] + r[1]*b[0]) / det
        t = (-a[0]*r[1] + a[1]*r[0]) / det
        if 0 <= s <= 1 and 0 <= t <= 1:
            return 0.0
    return min(_origin_segment_distance(r, p), _origin_segment_distance(r, q),
               _origin_segment_distance(p, z), _origin_segment_distance(q, z))


@dataclass(frozen=True)
class LocalSafetyObservation:
    robot_id: int
    radius: float
    neighbors: dict
    obstacles: object
    own_velocity_local: tuple = (0.0, 0.0)


def _xy(vector):
    try:
        return float(vector.x), float(vector.y)
    except (AttributeError, TypeError, ValueError, OverflowError):
        return (float('nan'), float('nan'))


def _rotate(vector, degrees):
    angle = math.radians(degrees)
    return (vector[0] * math.cos(angle) - vector[1] * math.sin(angle),
            vector[0] * math.sin(angle) + vector[1] * math.cos(angle))


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _swept_hull(points):
    ordered = sorted(set(points))
    def half(vertices):
        result = []
        for vertex in vertices:
            while len(result) >= 2 and _cross(result[-2], result[-1], vertex) <= 0:
                result.pop()
            result.append(vertex)
        return result
    return half(ordered)[:-1] + half(reversed(ordered))[:-1] if len(ordered) > 1 else ordered


def swept_link_risk(child, parent, observations, commands, dt, comm_range, safe_comm_range):
    """Check all endpoint fractions, including either mover stopping early."""
    child_command = commands.get(child, (0, 0))
    parent_command = commands.get(parent, (0, 0))
    if child_command == parent_command == (0, 0):
        return None  # The caller already verified the live radio edge.
    local = observations.get(child)
    other = None if local is None else local.neighbors.get(parent)
    heading = getattr(other, 'relative_heading', None)
    if heading is None or not math.isfinite(heading):
        return 'MISSING_TREE_OBSERVATION'
    r = _xy(other.relative_position)
    if not all(math.isfinite(v) for v in r):
        return 'MISSING_TREE_OBSERVATION'
    a = tuple(dt * v for v in child_command)
    b = tuple(dt * v for v in _rotate(parent_command, heading))
    initial = math.hypot(*r)
    limit = min(comm_range, max(initial, safe_comm_range))
    end = (r[0] + b[0], r[1] + b[1])
    if any(math.hypot(p[0] - q[0], p[1] - q[1]) > limit + 1e-10
           for p in (r, end) for q in ((0, 0), a)):
        return 'TREE_LINK'
    endpoints = ((0, 0), a, r, end)
    if max(math.hypot(*p) for p in endpoints) > local.obstacles.sensing_range:
        return 'LINK_LOS_OUTSIDE_SENSOR'
    if not local.obstacles.static_obstacles:
        return None
    hull = _swept_hull(endpoints)
    edges = tuple(zip(hull, hull[1:] + hull[:1]))
    for wall in local.obstacles.static_obstacles:
        start, end = _xy(wall.segment_start_local), _xy(wall.segment_end_local)
        if not all(math.isfinite(v) for v in (*start, *end)):
            return 'INVALID_WALL_OBSERVATION'
        if len(hull) >= 3 and any(all(_cross(p, q, v) >= 0 for p, q in edges)
                                  for v in (start, end)):
            return 'POSSIBLE_LINK_OCCLUSION'
        if any(_segment_distance(p, q, start, end) <= 1e-9 for p, q in edges):
            return 'POSSIBLE_LINK_OCCLUSION'
    return None


def motion_safe_radio_graph(graph, observations, commands, *, dt, comm_range,
                            link_risk=None):
    """Filter the live radio graph to links safe for the proposed substep."""
    link_risk = link_risk or swept_link_risk
    safe = {rid: set() for rid in graph}
    reasons = {}
    for first, neighbors in graph.items():
        for second in neighbors:
            if first >= second:
                continue
            reason = link_risk(first, second, observations, commands,
                               dt, comm_range, comm_range)
            if reason:
                reasons[reason] = reasons.get(reason, 0) + 1
            else:
                safe[first].add(second)
                safe[second].add(first)
    return safe, reasons


def validate_local_joint_commands(snapshot, observations, commands, *, dt, comm_range,
                                  safe_comm_range, collision_margin, physical_wall_risk=None,
                                  link_risk=None):
    """Validate candidate combinations in each observer's own coordinate frame.

    Observed relative headings transform *commanded* peers into the observer's
    frame. A non-commanded peer is predicted from its observed relative
    velocity and the observer's own measured velocity; later acceleration is
    not guaranteed. Swept-link LOS tests the convex hull of endpoint motion against
    locally observed wall segments.
    """
    if (not all(math.isfinite(v) for v in (dt, comm_range, safe_comm_range, collision_margin))
            or dt <= 0 or safe_comm_range < 0 or comm_range < safe_comm_range or collision_margin < 0):
        raise ValueError('invalid joint safety inputs')
    if not set(commands) <= observations.keys():
        raise ValueError('missing local observation')
    link_risk = link_risk or swept_link_risk
    result = dict(commands)
    for rid, command in result.items():
        if len(command) != 2 or not all(math.isfinite(v) for v in command):
            raise ValueError('invalid command')
    blocked, reasons = set(), set()
    reasons_by_id = {}
    while True:
        conflicts = set()
        def reject(ids, reason):
            for rid in ids:
                if result.get(rid, (0, 0)) != (0, 0):
                    conflicts.add(rid)
                    reasons_by_id.setdefault(rid, set()).add(reason)
            reasons.add(reason)
        for child in snapshot.connected_ids - {snapshot.root_id}:
            parent = snapshot.parent_by_id[child]
            reason = link_risk(child, parent, observations, result, dt,
                               comm_range, safe_comm_range)
            if reason:
                reject((child, parent), reason)
        for rid, command in tuple(result.items()):
            if command == (0, 0):
                continue
            if physical_wall_risk is not None:
                risk = physical_wall_risk(rid, command)
                if risk:
                    reject((rid,), risk)
            obs = observations[rid]
            delta = (dt*command[0], dt*command[1])
            if math.hypot(*delta) + 2*obs.radius + collision_margin > obs.obstacles.sensing_range:
                reject((rid,), 'COLLISION_SENSOR_RANGE')
            for wall in obs.obstacles.static_obstacles:
                start, end = _xy(wall.segment_start_local), _xy(wall.segment_end_local)
                if not all(math.isfinite(v) for v in (*start, *end)):
                    reject((rid,), 'INVALID_WALL_OBSERVATION')
                elif _segment_distance((0, 0), delta, start, end) < obs.radius + collision_margin:
                    reject((rid,), 'WALL_COLLISION')
            for other in obs.obstacles.robot_neighbors:
                peer = other.robot_id
                peer_command = result.get(peer, (0, 0))
                heading = getattr(other, 'relative_heading', None)
                if peer_command != (0, 0) and (heading is None or not math.isfinite(heading)):
                    reject((rid, peer), 'MISSING_RELATIVE_HEADING')
                    continue
                if peer in result:
                    peer_velocity = _rotate(peer_command, heading or 0.0)
                else:
                    relative_velocity = getattr(other, 'relative_velocity', None)
                    if relative_velocity is None:
                        reject((rid,), 'MISSING_RELATIVE_VELOCITY')
                        continue
                    rv = _xy(relative_velocity)
                    peer_velocity = (rv[0] + obs.own_velocity_local[0],
                                     rv[1] + obs.own_velocity_local[1])
                    if not all(math.isfinite(v) for v in peer_velocity):
                        reject((rid,), 'MISSING_RELATIVE_VELOCITY')
                        continue
                peer_delta = tuple(dt*v for v in peer_velocity)
                relative = _xy(other.relative_position)
                if not all(math.isfinite(v) for v in relative):
                    reject((rid, peer), 'INVALID_ROBOT_OBSERVATION')
                    continue
                if _min_parallelogram_distance(relative, (-delta[0], -delta[1]), peer_delta) < 2*obs.radius + collision_margin - 1e-10:
                    reject((rid, peer), 'ROBOT_COLLISION')
        if not conflicts:
            break
        for rid in conflicts:
            result[rid] = (0.0, 0.0)
        blocked.update(conflicts)
    return JointSafetyResult(result, frozenset(blocked), frozenset(reasons),
                             {rid: frozenset(items) for rid, items in reasons_by_id.items()})
