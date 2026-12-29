"""Causal place search in the current pose-graph coordinate system."""

from itertools import product
from math import floor

from lvi_loop.cadence import DRIFT_RATIO, RADIUS_M, Cadence

OUTER_CELLS = tuple(product(range(-2, 3), repeat=3))
NEIGHBOURS = tuple(product((-1, 0, 1), repeat=3))


def eligible(b, a):
    return b.stamp - a.stamp > 12_000_000_000 and b.length - a.length > 5.0


class PlaceIndex:
    """Index every committed keyframe after any active search. The graph owns all coordinates."""

    def __init__(self, data=None):
        self.cadence = Cadence(data)
        self.cells = {}
        self.last_global = None
        self.last_fix_length = 0.0

    @staticmethod
    def cell(p):
        return tuple(floor(float(x) / RADIUS_M) for x in p)

    def add(self, kid, world, index):
        key = self.cell(world[index[kid]][:3, 3])
        self.cells.setdefault(key, []).append(kid)

    def rebuild(self, history, world, index):
        self.cells.clear()
        for k in history:
            self.add(k, world, index)

    def nearby(self, p, b, history, world, index):
        x, y, z = self.cell(p)
        ids = set()
        for dx, dy, dz in NEIGHBOURS:
            for k in self.cells.get((x + dx, y + dy, z + dz), ()):
                if eligible(b, history[k]):
                    v = world[index[k]][:3, 3] - p
                    if v @ v <= RADIUS_M**2:
                        ids.add(k)
        return ids

    def approach_distance(self, p, b, history, world, index):
        # A scheduling hint only. These IDs never enter the local ranking.
        # Expand at most one extra cell width and reset travel after graph fixes.
        x, y, z = self.cell(p)
        closest, count = float("inf"), 0
        for dx, dy, dz in OUTER_CELLS:
            for k in self.cells.get((x + dx, y + dy, z + dz), ()):
                a = history[k]
                if not eligible(b, a):
                    continue
                travel = b.length - max(a.length, self.last_fix_length)
                limit = RADIUS_M + min(RADIUS_M, travel * DRIFT_RATIO)
                d = world[index[k]][:3, 3] - p
                d2 = float(d @ d)
                if RADIUS_M**2 < d2 <= limit**2:
                    closest = min(closest, d2)
                    count += 1
        return closest**0.5 if count >= 2 else None

    def pools(self, b, history, world, index, pending, last_commit):
        # Local position and all historic positions belong to the same graph epoch.
        p = world[index[b.kid]][:3, 3]
        near = self.nearby(p, b, history, world, index)
        follow = set()
        # A distant detection needs an independent check BEFORE pending expires.
        # Each live hypothesis maps the new local pose to its proposed place.
        for old, current, correction in pending:
            delta = world[index[old.kid]][:3, 3] - world[index[current.kid]][:3, 3]
            if delta @ delta <= RADIUS_M**2:
                continue
            center = (correction @ b.T)[:3, 3]
            follow.update(self.nearby(center, b, history, world, index))
        follow.difference_update(near)
        nearby = bool(near or follow or pending)
        outer = None if nearby else self.approach_distance(p, b, history, world, index)
        period = self.cadence.period(b.stamp, getattr(b, "good", True), nearby, outer)
        bank = []
        if (last_commit is None or b.stamp - last_commit > 10_000_000_000) and (
            self.last_global is None or b.stamp - self.last_global >= period
        ):
            bank = [a for a in history.values() if eligible(b, a)]
            if bank:
                self.last_global = b.stamp
        return sorted(near), sorted(follow), bank
