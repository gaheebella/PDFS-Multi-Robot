"""Simulator-only ordered broad phase for a fixed inventory and position snapshot."""

import math
from operator import attrgetter


class SpatialHashGrid:
    """Index source slots so candidates keep the input order and multiplicity.

    Build a fresh index when the inventory or any indexed position changes.
    """

    def __init__(self, entries, cell_size, *, position_of=attrgetter('position')):
        if not math.isfinite(cell_size) or cell_size < 1.0:
            raise ValueError('cell size must be finite and at least one simulation unit')
        self._entries = tuple(entries)
        self._cell_size = cell_size
        self._buckets = {}
        for index, entry in enumerate(self._entries):
            position = position_of(entry)
            if not (math.isfinite(position.x) and math.isfinite(position.y)):
                # A non-finite input must follow the caller's original checks.
                self._buckets.clear()
                break
            cell = (math.floor(position.x / cell_size), math.floor(position.y / cell_size))
            self._buckets.setdefault(cell, []).append(index)

    def candidates(self, position, radius):
        """Return a conservative square of candidates; the caller tests distance."""
        if (not self._buckets or not isinstance(radius, (int, float))
                or not math.isfinite(radius) or radius < 0
                or not math.isfinite(position.x) or not math.isfinite(position.y)):
            return self._entries

        x, y = position.x, position.y
        # Pad the broad phase at floating-point ties. The original distance
        # comparison still determines membership, including at the boundary.
        padding = 4.0 * max(math.ulp(x), math.ulp(y), math.ulp(radius), math.ulp(self._cell_size))
        reach = radius + padding
        bounds = (x - reach, x + reach, y - reach, y + reach)
        if not all(math.isfinite(value) for value in bounds):
            return self._entries
        left, right, top, bottom = (math.floor(value / self._cell_size) for value in bounds)
        if (right - left + 1) * (bottom - top + 1) >= len(self._entries):
            return self._entries

        indexes = []
        for cell_x in range(left, right + 1):
            for cell_y in range(top, bottom + 1):
                indexes.extend(self._buckets.get((cell_x, cell_y), ()))
        if len(indexes) == len(self._entries):
            return self._entries
        return (self._entries[index] for index in sorted(indexes))
