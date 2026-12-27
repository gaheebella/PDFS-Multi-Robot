"""Independent local Parent-following commands for a BFS recovery snapshot.

Commands do not move robots. The caller must use current direct observations,
the existing collision avoidance and physics integration, and a physical hold
for nonmoving nodes. No DMLST state is read or modified here.
"""

from dataclasses import dataclass
import math

from .centralized_bfs_recovery import BFSNodeState, BFSRecoveryInput, BFSTreeSnapshot


@dataclass(frozen=True)
class ParentObservation:
    """Direct Parent-relative position in the observing robot's local frame.

    The caller must derive this observation from the same simulation step as
    the graph and supply the Parent's actual configured radius.
    """
    parent_id: int
    relative_position_local: tuple[float, float]
    parent_radius: float
    generation: int
    link_valid: bool


@dataclass(frozen=True)
class ParentFollowingCommand:
    velocity_local: tuple[float, float]
    parent_id: int | None
    reason: str


def _finite_number(value):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value))


def compute_parent_following(snapshot: BFSTreeSnapshot, graph_input: BFSRecoveryInput,
                             robot_id: int, observation: ParentObservation | None, *,
                             robot_radius: float, recovery_speed: float, dt: float):
    """Return a local target velocity, capped at Parent contact for this step.

    Use the runtime Robot radius, DMLST_MAX_SPEED (or the existing recovery
    speed), and physics substep dt. A matching, current graph/tree and direct
    Parent observation are required. The cap assumes a stationary Parent;
    moving obstacles, walls and changed links still require existing avoidance
    and physical collision checks before applying this nominal command.
    """
    def stop(reason, parent=None):
        return ParentFollowingCommand((0.0, 0.0), parent, reason)

    if not isinstance(snapshot, BFSTreeSnapshot) or not isinstance(graph_input, BFSRecoveryInput):
        raise TypeError('expected BFS snapshot and graph input')
    if (not _finite_number(robot_radius) or robot_radius <= 0
            or not _finite_number(recovery_speed) or recovery_speed < 0
            or not _finite_number(dt) or dt <= 0):
        raise ValueError('invalid radius, speed, or timestep')
    if ((snapshot.recovery_session_id, snapshot.branch_id, snapshot.root_id,
         snapshot.participant_ids) != (graph_input.recovery_session_id, graph_input.branch_id,
                                        graph_input.root_id, graph_input.participant_ids)
            or robot_id not in snapshot.participant_ids):
        return stop('SCOPE_MISMATCH')
    state = snapshot.node_state_by_id.get(robot_id)
    if robot_id == snapshot.root_id or state not in (BFSNodeState.LEAF, BFSNodeState.INTERNAL):
        return stop('NOT_CONNECTED_TREE_NODE')
    parent = snapshot.parent_by_id.get(robot_id)
    own_hop = snapshot.hop_by_id.get(robot_id)
    parent_hop = snapshot.hop_by_id.get(parent)
    if (robot_id not in snapshot.connected_ids or parent is None
            or parent not in snapshot.connected_ids
            or parent not in graph_input.connectivity_graph[robot_id]
            or type(own_hop) is not int or type(parent_hop) is not int
            or parent_hop != own_hop - 1
            or robot_id not in snapshot.children_by_id.get(parent, ())):
        return stop('PARENT_LINK_INVALID', parent)
    if (not isinstance(observation, ParentObservation) or snapshot.generation is None
            or observation.generation != snapshot.generation
            or observation.parent_id != parent or observation.link_valid is not True):
        return stop('PARENT_OBSERVATION_INVALID', parent)
    if not _finite_number(observation.parent_radius) or observation.parent_radius <= 0:
        return stop('PARENT_OBSERVATION_INVALID', parent)
    try:
        x, y = observation.relative_position_local
    except (TypeError, ValueError):
        return stop('PARENT_OBSERVATION_INVALID', parent)
    if not _finite_number(x) or not _finite_number(y):
        return stop('PARENT_OBSERVATION_INVALID', parent)
    distance = math.hypot(x, y)
    if not math.isfinite(distance) or distance <= 1.0e-12:
        return stop('ZERO_PARENT_DIRECTION', parent)
    clearance = distance - robot_radius - observation.parent_radius
    if clearance <= 0:
        return stop('PARENT_STOP_DISTANCE', parent)
    speed = min(recovery_speed, clearance / dt)
    if speed <= 0:
        return stop('ZERO_SPEED', parent)
    return ParentFollowingCommand((speed * x / distance, speed * y / distance),
                                  parent, 'FOLLOW_PARENT')


def combine_bfs_sph_velocity(current, target, sph_acceleration, *, dt, max_speed,
                             max_acceleration, parent=None, robot_radius=0.0):
    """Integrate a local target-tracking acceleration and the existing SPH sum.

    The tracking time is the time needed to reach the existing speed limit
    at the existing acceleration limit. The combined acceleration and the
    resulting velocity are bounded by those same physical limits.
    """
    if max_speed <= 0 or max_acceleration <= 0 or dt <= 0:
        raise ValueError('recovery speed, acceleration and timestep must be positive')

    def limit(vector, bound):
        length = math.hypot(*vector)
        return tuple(v * bound / length for v in vector) if length > bound else vector

    tracking = tuple((goal - current_v) * max_acceleration / max_speed
                     for current_v, goal in zip(current, target))
    acceleration = limit(tuple(a + b for a, b in zip(tracking, sph_acceleration)), max_acceleration)
    velocity = limit(tuple(v + a * dt for v, a in zip(current, acceleration)), max_speed)
    if parent is not None:
        px, py = parent.relative_position_local
        distance = math.hypot(px, py)
        if distance > 0:
            # Keep the existing Parent target clearance while admitting
            # lateral/outward SPH motion. This is not a disk collision test.
            ux, uy = px / distance, py / distance
            inward = velocity[0] * ux + velocity[1] * uy
            allowed = max(0.0, distance - robot_radius - parent.parent_radius) / dt
            if inward > allowed:
                excess = inward - allowed
                velocity = (velocity[0] - excess * ux, velocity[1] - excess * uy)
    return velocity, math.hypot(*tracking)
