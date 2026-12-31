"""Joint BFS checks using per-robot local observations, never world positions."""
from bisect import bisect_right
from dataclasses import dataclass, field, replace
from itertools import zip_longest
import math


def _point_segment_distance(point, start, end):
    dx, dy = end[0] - start[0], end[1] - start[1]
    x, y = point[0] - start[0], point[1] - start[1]
    length_squared = dx * dx + dy * dy
    if length_squared <= 1.0e-15:
        return math.hypot(x, y)
    fraction = min(1.0, max(0.0, (x * dx + y * dy) / length_squared))
    return math.hypot(x - fraction * dx, y - fraction * dy)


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


def local_wall_motion_risk(delta, walls, clearance, *, allow_contact_release=False):
    """Check the entire sweep, allowing existing contact only if it never deepens."""
    origin = (0.0, 0.0)
    for wall in walls:
        start, end = _xy(wall.segment_start_local), _xy(wall.segment_end_local)
        if not all(math.isfinite(v) for v in (*start, *end)):
            return 'INVALID_WALL_OBSERVATION'
        swept = _segment_distance(origin, delta, start, end)
        if not allow_contact_release:
            if swept < clearance:
                return 'WALL_COLLISION'
            continue
        initial = _point_segment_distance(origin, start, end)
        if initial <= 1e-12 or (initial < clearance and swept + 1e-12 < initial):
            return 'WALL_CONTACT_WORSENS'
        if initial >= clearance and swept + 1e-12 < clearance:
            return 'WALL_COLLISION'
    return None


@dataclass(frozen=True)
class JointSafetyResult:
    commands: dict
    blocked_ids: frozenset
    reasons: frozenset
    reasons_by_id: dict = field(default_factory=dict)
    blocked_links: frozenset = frozenset()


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


def _link_endpoints(relative, child_step, parent_step):
    return ((0, 0), child_step, relative,
            (relative[0] + parent_step[0], relative[1] + parent_step[1]))


def _link_sweep_distance(endpoints):
    return max(math.dist(a, b) for a in endpoints[:2] for b in endpoints[2:])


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
    endpoints = _link_endpoints(r, a, b)
    if _link_sweep_distance(endpoints) > limit + 1e-10:
        return 'TREE_LINK'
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
                                  link_risk=None, allow_wall_contact_release=False, protected_links=()):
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
    blocked, reasons, blocked_links = set(), set(), set()
    reasons_by_id = {}
    required_links = tuple((rid, snapshot.parent_by_id[rid])
                           for rid in snapshot.connected_ids - {snapshot.root_id}) + tuple(protected_links)
    while True:
        conflicts = set()
        def reject(ids, reason):
            for rid in ids:
                if result.get(rid, (0, 0)) != (0, 0):
                    conflicts.add(rid)
                    reasons_by_id.setdefault(rid, set()).add(reason)
            reasons.add(reason)
        for child, parent in required_links:
            reason = link_risk(child, parent, observations, result, dt,
                               comm_range, safe_comm_range)
            if reason:
                blocked_links.add((child, parent))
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
            wall_risk = local_wall_motion_risk(
                delta, obs.obstacles.static_obstacles, obs.radius + collision_margin,
                allow_contact_release=allow_wall_contact_release)
            if wall_risk:
                reject((rid,), wall_risk)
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
                             {rid: frozenset(items) for rid, items in reasons_by_id.items()},
                             frozenset(blocked_links))


def rotate_recovery_ids(ids, after_id):
    """Continue beyond the last served robot even when the risk set changes."""
    ordered = sorted(ids)
    offset = 0 if after_id is None else bisect_right(ordered, after_id)
    return ordered[offset:] + ordered[:offset]


def recovery_reparent_nodes(robot_id, blocked_links):
    """Include children whose current links prevent this robot from moving."""
    return {robot_id} | {child for child, parent in blocked_links if parent == robot_id}


def recovery_motion_score(snapshot, observations, commands, goals, affected, *, dt, comm_range,
                          baseline, protected_links=()):
    """Rank feasible motion by guidance progress, link slack, wall clearance and change."""
    progress = 0.0
    clearance = comm_range
    cost = 0.0
    edges = {edge for edge in protected_links if any(rid in affected for rid in edge)}
    for rid in affected:
        velocity = commands.get(rid, (0.0, 0.0))
        gx, gy = goals.get(rid, (0.0, 0.0))
        length = math.hypot(gx, gy)
        if length > 1e-12:
            along = (gx * velocity[0] + gy * velocity[1]) / length
            # Credit a tangent step slightly, but do not reward backing away.
            progress += dt * (along + 0.1 * math.hypot(*velocity))
        cost += dt * math.dist(velocity, baseline.get(rid, (0.0, 0.0)))
        delta = tuple(dt * v for v in velocity)
        local = observations[rid]
        for wall in local.obstacles.static_obstacles:
            clearance = min(clearance, _point_segment_distance(
                delta, _xy(wall.segment_start_local), _xy(wall.segment_end_local)) - local.radius)
        parent = snapshot.parent_by_id.get(rid)
        if parent is not None:
            edges.add((rid, parent))
        edges.update((child, rid) for child in snapshot.children_by_id.get(rid, ()))
    slack = comm_range
    for child, parent in sorted(edges):
        other = observations[child].neighbors.get(parent)
        heading = getattr(other, 'relative_heading', None)
        if heading is None or not math.isfinite(heading):
            slack = 0.0
            continue
        child_step = tuple(dt * v for v in commands.get(child, (0, 0)))
        parent_step = tuple(dt * v for v in _rotate(commands.get(parent, (0, 0)), heading))
        slack = min(slack, comm_range - _link_sweep_distance(
            _link_endpoints(_xy(other.relative_position), child_step, parent_step)))
    return round(progress, 9), slack, clearance, -cost


def recovery_parent_selection_key(depth, distance, progress, score, parent_id, *, initial):
    """Order candidates for a single child after the Tree and motion checks."""
    _, slack, clearance, negative_cost = score
    prefix = (depth, distance, -progress, -slack)
    if initial:
        return (*prefix, parent_id)
    return (*prefix, -clearance, -negative_cost, parent_id)


@dataclass(frozen=True)
class JointMotionSearchResult:
    joint: JointSafetyResult
    cursor: int | None
    evaluated: int
    cooperative_evaluated: int
    resumed_ids: frozenset
    deferred: int


def preserve_unresolved_joint_risks(snapshot, before, after, *, protected_links=()):
    """Keep prior stop evidence for commands that the new trial did not resume."""
    stopped = {rid for rid in before.blocked_ids if after.commands.get(rid) == (0, 0)}
    blocked = after.blocked_ids | stopped
    reasons_by_id = dict(after.reasons_by_id)
    for rid in stopped:
        reasons_by_id[rid] = reasons_by_id.get(rid, frozenset()) | before.reasons_by_id.get(rid, frozenset())
    links = {edge for edge in before.blocked_links if stopped.intersection(edge)
             and (snapshot.parent_by_id.get(edge[0]) == edge[1] or edge in protected_links)}
    return replace(after, blocked_ids=blocked, reasons_by_id=reasons_by_id,
                   reasons=frozenset(reason for reasons in reasons_by_id.values() for reason in reasons),
                   blocked_links=after.blocked_links | links)


def search_feasible_joint_motion(snapshot, observations, requested, initial, *, focus_ids,
                                 options_for, goals, check, dt, comm_range, budget, cursor, option_offsets,
                                 protected_links=()):
    """Search one or two incident movers at a time, keeping every accepted command safe."""
    working = dict(initial.commands)
    focuses = rotate_recovery_ids((initial.blocked_ids | focus_ids) & requested.keys(), cursor)
    evaluated = cooperative = served = 0
    cached_options = {}

    def options(rid):
        if rid not in cached_options:
            base = requested[rid]
            slower = [tuple(v * ratio for v in base) for ratio in (0.5, 0.25)]
            entries = tuple(dict.fromkeys([base, *slower, *options_for(rid)]))
            entries = tuple(v for v in entries if v != (0.0, 0.0))
            offset = option_offsets.get(rid, 0) % max(1, len(entries))
            option_offsets[rid] = offset + 1
            cached_options[rid] = entries[offset:] + entries[:offset]
        return cached_options[rid]

    for rid in focuses:
        if evaluated >= budget or served >= max(1, budget // 4):
            break
        cursor, served = rid, served + 1
        related = sorted({parent if child == rid else child for child, parent in initial.blocked_links
                          if rid in (child, parent)} & requested.keys())
        peers = related or sorted((set(snapshot.children_by_id.get(rid, ())) |
                                   {snapshot.parent_by_id.get(rid)}) & requested.keys())
        peer = peers[(snapshot.generation - 1) % len(peers)] if peers else None
        single = ({rid: velocity} for velocity in options(rid))
        pairs = ()
        if peer is not None and (peer_options := options(peer)):
            pairs = ({rid: velocity, peer: peer_options[(2 * i + shift) % len(peer_options)]}
                     for i, velocity in enumerate(options(rid)) for shift in (0, 1))
        best = working
        best_gain = (0.0, 0.0, 0.0, 0.0)
        local_budget = min(8, budget - evaluated)
        used = 0
        for changes in (entry for pair in zip_longest(single, pairs) for entry in pair if entry is not None):
            if used == local_budget:
                break
            if all(working.get(node) == velocity for node, velocity in changes.items()):
                continue
            used += 1
            evaluated += 1
            cooperative += int(len(changes) > 1)
            trial = working | changes
            checked = check(snapshot, trial)
            if checked.blocked_ids:
                continue
            before = recovery_motion_score(snapshot, observations, working, goals, changes,
                                           dt=dt, comm_range=comm_range, baseline=working,
                                           protected_links=protected_links)
            after = recovery_motion_score(snapshot, observations, checked.commands, goals, changes,
                                          dt=dt, comm_range=comm_range, baseline=working,
                                          protected_links=protected_links)
            gain = tuple(round(a - b, 9) for a, b in zip(after, before))
            if gain[0] >= 0 and gain > best_gain:
                best, best_gain = checked.commands, gain
        working = best

    resumed = frozenset(rid for rid in focuses if initial.commands.get(rid, (0, 0)) == (0, 0)
                        and working.get(rid, (0, 0)) != (0, 0))
    joint = preserve_unresolved_joint_risks(
        snapshot, initial, JointSafetyResult(working, frozenset(), frozenset()), protected_links=protected_links)
    return JointMotionSearchResult(joint, cursor, evaluated, cooperative, resumed, len(focuses) - served)
