from __future__ import annotations

import math

import pygame

from .geometry import normalize_angle


# =========================================================
# Relative Anchor Pose Composition
# =========================================================

def position_in_anchor_frame(
    anchor_relative_position: pygame.Vector2 | None,
    anchor_relative_heading: float | None,
) -> pygame.Vector2 | None:
    """Return this robot's position expressed in the Anchor frame.

    ``anchor_relative_position`` is the Anchor position expressed in this
    robot's local frame and ``anchor_relative_heading`` is
    ``heading_anchor - heading_robot``. Local y is the robot's right-hand
    axis in the screen-coordinate simulator, so Pygame's Cartesian rotation
    sign is inverted when changing frames.
    """

    if (
        anchor_relative_position is None
        or anchor_relative_heading is None
        or not math.isfinite(anchor_relative_heading)
    ):
        return None

    return -anchor_relative_position.rotate(
        -normalize_angle(anchor_relative_heading)
    )


def compose_relative_pose(
    neighbor_relative_position: pygame.Vector2 | None,
    neighbor_relative_heading: float | None,
    neighbor_anchor_position: pygame.Vector2 | None,
    neighbor_anchor_heading: float | None,
) -> tuple[pygame.Vector2, float] | None:
    """Compose a neighbor observation with that neighbor's Anchor pose.

    The returned pair is the Anchor position and heading in the observing
    robot's local frame. It implements the one-hop composition used repeatedly
    for multi-hop estimation. Invalid or incomplete input deliberately yields
    ``None`` so callers do not make a role decision from stale pose data.
    """

    headings = (
        neighbor_relative_heading,
        neighbor_anchor_heading,
    )
    if (
        neighbor_relative_position is None
        or neighbor_anchor_position is None
        or any(
            heading is None or not math.isfinite(heading)
            for heading in headings
        )
    ):
        return None

    anchor_position = (
        neighbor_relative_position
        + neighbor_anchor_position.rotate(
            normalize_angle(neighbor_relative_heading)
        )
    )
    anchor_heading = normalize_angle(
        neighbor_relative_heading + neighbor_anchor_heading
    )

    return anchor_position, anchor_heading


def is_behind_anchor(
    anchor_relative_position: pygame.Vector2 | None,
    anchor_relative_heading: float | None,
) -> bool:
    """Return whether this robot is behind the Anchor in the Anchor frame."""

    position = position_in_anchor_frame(
        anchor_relative_position,
        anchor_relative_heading,
    )
    return position is not None and position.x < 0.0
