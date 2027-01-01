"""Physical geometry for the cyclic two-junction experiment."""

import pygame

from .map_geometry import scale_point, use_multi_junction_geometry


LAYOUT_ID = "cyclic-two-junction-v1"

# Preserve the original Root Junction, Base corridor, and west dead end.
# The central and upper corridors connect the Root to the eastern crossing.
_OUTER_BOUNDARY = tuple(scale_point(point) for point in (
    (208, 39), (618, 39),
    (618, 253), (878, 253), (878, 346), (618, 346),
    (618, 525), (524, 525), (524, 346),
    (302, 346), (302, 500), (208, 500), (208, 346),
    (-52, 346), (-52, 253), (208, 253),
))

_ISLAND_TOP_LEFT = scale_point((302, 133))
_ISLAND_BOTTOM_RIGHT = scale_point((524, 253))
_ISLAND = pygame.Rect(
    _ISLAND_TOP_LEFT,
    (_ISLAND_BOTTOM_RIGHT[0] - _ISLAND_TOP_LEFT[0],
     _ISLAND_BOTTOM_RIGHT[1] - _ISLAND_TOP_LEFT[1]),
)


def activate():
    """Select this layout for the existing simulator's physical adapters."""
    return use_multi_junction_geometry(LAYOUT_ID, _OUTER_BOUNDARY, _ISLAND)
