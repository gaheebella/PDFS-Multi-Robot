"""Conservative joint command checks for synchronous BFS recovery steps."""

from dataclasses import dataclass
import math
from types import SimpleNamespace


@dataclass(frozen=True)
class JointSafetyResult:
    commands: dict
    blocked_ids: frozenset
    reasons: frozenset


def _segment_distance(p, q):
    dx, dy = q[0] - p[0], q[1] - p[1]
    denom = dx * dx + dy * dy
    t = 0.0 if denom == 0 else max(0.0, min(1.0, -(p[0] * dx + p[1] * dy) / denom))
    return math.hypot(p[0] + t * dx, p[1] + t * dy)


def _min_parallelogram_distance(r, a, b):
    """Min |r+s*a+t*b| for independently varying s,t in [0,1]."""
    p = (r[0] + a[0], r[1] + a[1])
    q = (r[0] + b[0], r[1] + b[1])
    z = (p[0] + b[0], p[1] + b[1])
    det = a[0] * b[1] - a[1] * b[0]
    if abs(det) > 1e-15:
        s = (-r[0] * b[1] + r[1] * b[0]) / det
        t = (-a[0] * r[1] + a[1] * r[0]) / det
        if 0 <= s <= 1 and 0 <= t <= 1:
            return 0.0
    return min(_segment_distance(r, p), _segment_distance(r, q),
               _segment_distance(p, z), _segment_distance(q, z))


def validate_joint_commands(snapshot, robots, commands, *, dt, comm_range,
                            safe_comm_range, collision_margin, line_of_sight=None):
    """Stop conflicting commands and recheck until the final combination is safe.

    Each robot may advance any fraction of its planned displacement, including
    zero. This covers sequential integration and an unexpected stop by a BFS
    participant. Non-commanded peers are assumed stationary for this check;
    subsequent external motion is not predicted. Optional LOS checks sample
    only a finite grid of intermediate configurations; they are not a proof
    of uninterrupted visibility between samples.
    """
    if (not all(math.isfinite(v) for v in (dt, comm_range, safe_comm_range, collision_margin))
            or dt <= 0 or safe_comm_range < 0 or comm_range < safe_comm_range or collision_margin < 0):
        raise ValueError('invalid joint safety inputs')
    index = {r.robot_id: r for r in robots}
    if len(index) != len(robots) or not set(commands) <= index.keys():
        raise ValueError('invalid robot inventory')
    positions, radii, world = {}, {}, {}
    for rid, robot in index.items():
        x, y, radius = float(robot.position.x), float(robot.position.y), float(robot.radius)
        heading = float(robot.heading_deg)
        if not all(math.isfinite(v) for v in (x, y, radius, heading)) or radius <= 0:
            raise ValueError('invalid robot state')
        positions[rid], radii[rid] = (x, y), radius
        vx, vy = commands.get(rid, (0.0, 0.0))
        if not math.isfinite(vx) or not math.isfinite(vy):
            raise ValueError('invalid command')
        angle = math.radians(heading)
        world[rid] = (dt * (vx * math.cos(angle) - vy * math.sin(angle)),
                      dt * (vx * math.sin(angle) + vy * math.cos(angle)))
    if not snapshot.participant_ids <= index.keys():
        raise ValueError('missing tree participant')
    result = dict(commands)
    blocked, reasons = set(), set()
    while True:
        conflicts = set()
        for child in snapshot.connected_ids - {snapshot.root_id}:
            parent = snapshot.parent_by_id[child]
            r = (positions[child][0] - positions[parent][0], positions[child][1] - positions[parent][1])
            a, b = world[child], (-world[parent][0], -world[parent][1])
            initial = math.hypot(*r)
            limit = safe_comm_range if initial <= safe_comm_range else min(initial, comm_range)
            maximum = max(math.hypot(r[0] + s*a[0] + t*b[0], r[1] + s*a[1] + t*b[1])
                          for s in (0, 1) for t in (0, 1))
            if maximum > limit + 1e-10:
                conflicts.update(rid for rid in (child, parent) if world[rid] != (0.0, 0.0))
                reasons.add('TREE_LINK')
            if line_of_sight is not None and (world[child] != (0.0, 0.0) or world[parent] != (0.0, 0.0)):
                visible = True
                for s in (0.0, 0.5, 1.0):
                    for t in (0.0, 0.5, 1.0):
                        cp, pp = index[child].position.copy(), index[parent].position.copy()
                        cp.update(positions[child][0] + s*a[0], positions[child][1] + s*a[1])
                        pp.update(positions[parent][0] - t*b[0], positions[parent][1] - t*b[1])
                        c, p = SimpleNamespace(robot_id=child, position=cp), SimpleNamespace(robot_id=parent, position=pp)
                        if not line_of_sight(c, p) or not line_of_sight(p, c):
                            visible = False
                            break
                    if not visible:
                        break
                if not visible:
                    conflicts.update(rid for rid in (child, parent) if world[rid] != (0.0, 0.0))
                    reasons.add('TREE_LINE_OF_SIGHT')
        ids = sorted(index)
        for i, first in enumerate(ids):
            for second in ids[i + 1:]:
                if world[first] == (0.0, 0.0) and world[second] == (0.0, 0.0):
                    continue
                r = (positions[first][0] - positions[second][0], positions[first][1] - positions[second][1])
                a, b = world[first], (-world[second][0], -world[second][1])
                if _min_parallelogram_distance(r, a, b) < radii[first] + radii[second] + collision_margin - 1e-10:
                    conflicts.update(rid for rid in (first, second) if world[rid] != (0.0, 0.0))
                    reasons.add('ROBOT_COLLISION')
        if not conflicts:
            break
        for rid in conflicts:
            world[rid] = (0.0, 0.0)
            result[rid] = (0.0, 0.0)
        blocked.update(conflicts)
    return JointSafetyResult(result, frozenset(blocked), frozenset(reasons))
