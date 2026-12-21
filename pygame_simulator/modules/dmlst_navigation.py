"""Robot-local Mid-angle navigation for a ready DMLST.

This is an implementation of the guide selection in Algorithm 4 of Habibi &
McLurkin (2014).  It deliberately has no Robot/world position, map, Anchor, or
estimated Marker-position input.  The caller supplies only this Robot's Hop,
directly observed local bearings (or local relative positions), and valid DMLST
neighbor broadcasts.  This module returns a local velocity command; it never
integrates physics or changes a Robot position.

The paper's angle mean is implemented as a circular vector mean.  A near-zero
resultant (opposed/ambiguous directions) is an additional safety rule: return a
stop command rather than arbitrarily choosing one side of the ±180° boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from .communication import DMLSTNeighborMessage, is_dmlst_message_valid


@dataclass(frozen=True)
class DirectNavigationNeighbor:
    """A directly observed DMLST neighbor in the receiver's local frame.

    Supply either ``relative_bearing_deg`` or the local ``relative_x/y`` pair.
    The message must belong to the same live recovery session.  A relayed
    message without a direct bearing is intentionally unusable as a guide.
    """

    message: DMLSTNeighborMessage
    relative_bearing_deg: float | None = None
    relative_x: float | None = None
    relative_y: float | None = None
    directly_observed: bool = True


@dataclass(frozen=True)
class MidAngleNavigationCommand:
    """A command for ``Robot.dmlst_command_velocity_local`` without actuation."""

    dmlst_command_velocity_local: tuple[float, float]
    target_bearing_deg: float | None
    guide_ids: tuple[int, ...]
    reason: str

    @property
    def is_stop(self):
        return self.dmlst_command_velocity_local == (0.0, 0.0)


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _normalize_bearing(angle_deg):
    """Normalize to [-180, 180), retaining only a Robot-local angle."""
    return ((angle_deg + 180.0) % 360.0) - 180.0


def _bearing_for(neighbor):
    if not neighbor.directly_observed:
        return None
    if _finite(neighbor.relative_bearing_deg):
        return _normalize_bearing(float(neighbor.relative_bearing_deg))
    if _finite(neighbor.relative_x) and _finite(neighbor.relative_y):
        if neighbor.relative_x == 0.0 and neighbor.relative_y == 0.0:
            return None
        return math.degrees(math.atan2(neighbor.relative_y, neighbor.relative_x))
    return None


def _valid_direct_neighbor(neighbor, *, current_time, timeout, session_id, branch_id, root_id):
    return (isinstance(neighbor, DirectNavigationNeighbor)
            and isinstance(neighbor.message, DMLSTNeighborMessage)
            and _bearing_for(neighbor) is not None
            and is_dmlst_message_valid(
                neighbor.message, current_time, timeout, session_id, branch_id, root_id)
            and neighbor.message.hop_valid)


def _circular_difference(first_deg, second_deg):
    """Unsigned shortest difference between two local bearings."""
    return abs(_normalize_bearing(first_deg - second_deg))


def _stop(reason, guide_ids=()):
    return MidAngleNavigationCommand((0.0, 0.0), None, tuple(guide_ids), reason)


def compute_mid_angle_navigation(
        recovery_hop, direct_neighbors, *, session_id, branch_id, root_id,
        current_time, timeout, local_heading_deg=0.0, max_speed=None,
        ambiguity_resultant_epsilon=1.0e-6):
    """Return Algorithm-4 guide-average command in this Robot's local frame.

    All lower-Hop valid direct neighbors are guides.  With exactly one such
    guide, add the valid same-Hop direct neighbor whose bearing is closest to
    that guide.  The selected Parent is not read or privileged.

    ``local_heading_deg`` is a finite local-heading reference supplied by the
    caller.  Bearings are already expressed in that frame, so it is deliberately
    not combined with a world heading here.
    """
    if max_speed is None:
        # Delay this simulator-level import so pure local-navigation tests do
        # not require pygame.  Production callers therefore reuse config.py's
        # DMLST_MAX_SPEED without copying a speed constant into this module.
        from .config import DMLST_MAX_SPEED
        max_speed = DMLST_MAX_SPEED
    if (not _finite(recovery_hop) or recovery_hop != int(recovery_hop)
            or int(recovery_hop) < 0):
        return _stop('INVALID_OWN_HOP')
    if (type(session_id) is not int or type(root_id) is not int
            or not isinstance(branch_id, str) or not branch_id
            or not _finite(current_time) or not _finite(timeout) or timeout < 0
            or not _finite(local_heading_deg)
            or not _finite(max_speed) or max_speed < 0
            or not _finite(ambiguity_resultant_epsilon)
            or not 0 < ambiguity_resultant_epsilon <= 1):
        raise ValueError('invalid local mid-angle navigation inputs')

    valid = [neighbor for neighbor in tuple(direct_neighbors)
             if _valid_direct_neighbor(
                 neighbor, current_time=current_time, timeout=timeout,
                 session_id=session_id, branch_id=branch_id, root_id=root_id)]
    own_hop = int(recovery_hop)
    lower = [neighbor for neighbor in valid if neighbor.message.recovery_hop < own_hop]
    if not lower:
        return _stop('NO_LOWER_HOP_GUIDE')

    guides = list(lower)
    if len(lower) == 1:
        first_bearing = _bearing_for(lower[0])
        same_hop = [neighbor for neighbor in valid
                    if neighbor.message.recovery_hop == own_hop]
        if same_hop:
            # Deterministic ID breaks exact angular ties without making a Parent
            # relationship part of the navigation rule.
            guides.append(min(
                same_hop,
                key=lambda neighbor: (_circular_difference(_bearing_for(neighbor), first_bearing),
                                      neighbor.message.sender_id),
            ))

    x = y = 0.0
    for neighbor in guides:
        radians = math.radians(_bearing_for(neighbor))
        x += math.cos(radians)
        y += math.sin(radians)
    resultant = math.hypot(x, y)
    if resultant <= ambiguity_resultant_epsilon:
        return _stop('AMBIGUOUS_CIRCULAR_MEAN',
                     (neighbor.message.sender_id for neighbor in guides))

    target = _normalize_bearing(math.degrees(math.atan2(y, x)))
    radians = math.radians(target)
    return MidAngleNavigationCommand(
        (max_speed * math.cos(radians), max_speed * math.sin(radians)),
        target, tuple(neighbor.message.sender_id for neighbor in guides),
        'MID_ANGLE',
    )
