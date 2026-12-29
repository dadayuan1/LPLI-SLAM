"""Frame-level assignment against an immutable snapshot of the previous map."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class SemanticView:
    label: np.ndarray
    description: np.ndarray


@dataclass(frozen=True)
class SpatialObject:
    points: np.ndarray
    views: tuple


@dataclass(frozen=True)
class Match:
    action: str
    object_id: str | None = None
    score: float | None = None


@dataclass(frozen=True)
class Config:
    weights: tuple
    match_min: float = 0.75
    geometry: str = "max"
    candidate_min: float = 0.56
    rank: str = "score"
    legacy: bool = False
    near_m: float = 0.10

    def __post_init__(self):
        if not 0 < self.near_m <= 0.10:
            raise ValueError("neighbor distance must be in (0, 10 cm]")
        if (
            len(self.weights) != 3
            or min(self.weights) < 0
            or not np.isclose(sum(self.weights), 1, rtol=0, atol=1.0e-10)
        ):
            raise ValueError("expected nonnegative weights summing to 1")
        if (
            not 0 <= self.candidate_min <= self.match_min <= 1
            or self.geometry not in ("max", "forward", "harmonic", "directed")
            or self.rank not in ("score", "center")
        ):
            raise ValueError("invalid association policy")


def measure(x, y, gap_m=0.10, near_m=0.10):
    """Dense local coverage, not a match count divided by the full map size."""
    if not len(x.points) or not len(y.points):
        return None
    a, b = x.points, y.points
    gap = float(np.linalg.norm(np.maximum(0, np.maximum(a.min(0) - b.max(0), b.min(0) - a.max(0)))))
    if gap > gap_m:
        return None
    if len(x.views) != 1 or not y.views:
        raise ValueError("expected one current view and a nonempty history")
    v = x.views[0]
    scores = tuple(
        (float(v.label @ h.label), float(v.description @ h.description)) for h in y.views
    )
    ab = cKDTree(b).query(a)[0]
    ba = cKDTree(a).query(b)[0]
    nf = int((ab <= near_m).sum())
    nb = int((ba <= near_m).sum())
    return dict(
        gap=gap,
        center=float(np.linalg.norm(a.mean(0) - b.mean(0))),
        nf=nf,
        nb=nb,
        current=len(a),
        history=len(b),
        F=nf / len(a),
        B=nb / len(b),
        scores=scores,
    )


def score(p, cfg, *, raw=False):
    f, b = p["F"], p["B"]
    if cfg.geometry == "forward":
        g = f
    elif cfg.geometry == "max":
        g = max(f, b)
    elif cfg.geometry == "directed":
        # For a small current patch, full forward support is sufficient.
        # For a growing patch, discount reverse-only coverage by forward support.
        g = max(f, math.sqrt(f * b))
    else:
        g = 2 * f * b / (f + b) if f + b else 0.0
    wl, wd, wg = cfg.weights
    # Pair both text channels from one observation. Geometry uses the one full voxel bank.
    choices = [
        (wl * a + wd * d + wg * g, i, a, d)
        for i, (a, d) in enumerate(p["scores"])
        if raw or not cfg.legacy or min(a, d) >= cfg.candidate_min
    ]
    if not choices:
        return None
    total, i, a, d = max(choices, key=lambda t: t[0])
    if not raw and not cfg.legacy and total < cfg.candidate_min:
        return None
    return dict(total=total, view=i, label=a, description=d, G=g, center=p["center"])


def assign(pairs, empty, cfg):
    """One claim per observation, followed by one winner per historical ID."""
    claims = {}
    ranked = {}
    result = {}

    def sort_key(p):
        if cfg.rank == "center":
            return p["center"], -p["total"], p["oid"]
        return -p["total"], p["center"], p["oid"]

    for mid, metrics in pairs.items():
        if mid in empty:
            result[mid] = Match("hold")
            continue
        scores = []
        for oid, p in metrics.items():
            hit = score(p, cfg)
            if hit is not None:
                scores.append(dict(oid=oid, **hit))
        scores.sort(key=sort_key)
        ranked[mid] = scores
        if scores:
            claims.setdefault(scores[0]["oid"], []).append((mid, scores[0]))
    taken = set()
    for oid, group in claims.items():
        group.sort(key=lambda item: sort_key(item[1]))
        m, win = group[0]
        tied = len(group) > 1 and (
            win["center"] == group[1][1]["center"]
            if cfg.rank == "center"
            else sort_key(win) == sort_key(group[1][1])
        )
        if not tied and win["total"] >= cfg.match_min:
            result[m] = Match("merge", oid, win["total"])
            taken.add(oid)
    for mid, hits in ranked.items():
        if mid not in result:
            result[mid] = Match("hold" if any(p["oid"] not in taken for p in hits) else "new")
    return result


LEGACY = Config((0.6, 0.4, 0.0), rank="center", legacy=True)
DEFAULT = Config((0.05, 0.50, 0.45), match_min=0.60, geometry="max", near_m=0.06)


def associate_frame(current, history, cfg=DEFAULT):
    pairs = {
        m: {
            oid: p
            for oid, h in history.items()
            if (p := measure(q, h, near_m=cfg.near_m)) is not None
        }
        for m, q in current.items()
    }
    return assign(pairs, {m for m, q in current.items() if not len(q.points)}, cfg)
