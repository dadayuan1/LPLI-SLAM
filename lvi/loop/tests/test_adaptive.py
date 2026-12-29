"""Boundary and isolation checks for loop confirmation. All examples here are synthetic."""

import os
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
from unittest.mock import patch

import numpy as np

tmp = TemporaryDirectory()
os.environ.update(LVI_PROBE_DIR=tmp.name)
from lvi_loop import single_loop as sl
from lvi_loop.visual.world_mp import WorldMPPlace

s = sl.SingleLoop.__new__(sl.SingleLoop)


def kf(k, t):
    return Obj(kid=k, stamp=t, ids=[k], T=np.eye(4))


a, b, c, d = kf(1, 1), kf(101, 20_000_000_000), kf(2, 2), kf(102, 21_000_000_000)
s.history = {1: a, 2: c}
s.selection = None
s.pending = []
assert s._full_options(2, d, {}) == {}
s.pending = [(a, b, np.eye(4))]
assert s._full_options(1, d, {}) == {}
assert s._full_options(2, b, {}) == {}
assert s._full_options(2, kf(102, b.stamp + 10_000_000_001), {}) == {}
assert s._full_options(2, kf(102, b.stamp + 10_000_000_000), {}) == {"confirmation": True}
s.selection = Obj()
assert s._full_options(2, d, {}) == {}
s.selection = None
row = {}
assert s._full_options(2, d, row) == {"confirmation": True} and row["adaptive_eligible"] == [1, 101]
print(
    "PASS first, shared support, expired, current frame, exact 10s boundary and selection are isolated"
)

v = WorldMPPlace.__new__(WorldMPPlace)
v.Tcb = v.Tbc = np.eye(4)


def resolve(n=16, metric=(1.0, 1.0, 3.8, 5.0), hits=10, ncells=3, confirmation=False):
    K = np.diag([128.0, 128.0, 1.0])
    ia = np.arange(n)
    xy = np.zeros((n, 2))
    xy[:, 0] = np.arange(n)
    u = Obj(xy=xy.copy(), K=K)
    w = Obj(xy=xy.copy(), K=K)
    u.xy[len(metric) + (hits - sum(x <= 4 for x in metric)) :, 1] = 3.0
    X = np.c_[xy / 128.0, np.ones(n)]
    X[: len(metric), 1] = np.array(metric) / 128.0
    ids = np.where(ia < len(metric), ia, -1)
    v._pool = lambda *args: (X, ids, np.ones(n, bool), np.eye(4))
    v._held = lambda *args: (np.ones(n, bool), ia % ncells)
    return v._check(u, w, ia, ia, np.eye(4), confirmation=confirmation)


assert not resolve()["accepted_visual"]
r = resolve(confirmation=True)
assert (
    r["holdout_strict"] == [16, 9, 2, 3]
    and r["holdout_fallback"] == [16, 10, 3, 3]
    and r["adaptive_seed"]
)
for kw in [dict(hits=9), dict(ncells=2), dict(metric=(1.0, 2.0, 4.01)), dict(hits=5, n=8)]:
    assert not resolve(confirmation=True, **kw)["accepted_visual"], kw
r = resolve(confirmation=True, n=10, hits=6, metric=(1.0, 1.0, 4.0))
assert r["adaptive_seed"] and r["held_mp_inliers"] == 3
ordinary = dict(hits=12, metric=(1.0, 2.0, 3.0, 3.5))
assert resolve(**ordinary) == resolve(confirmation=True, **ordinary)
print(
    "PASS strict & fallback on same residuals, 4px and 60% inclusive, MP, total and grid minima, strict success unchanged"
)


def post(g=9, n=16, m=2, cells=3, adaptive=True):
    raw = dict(
        accepted_visual=False, held_inliers=g, held_matches=n, held_mp_inliers=m, cells=cells
    )
    row = dict(adaptive_seed=adaptive)
    res = s._post_holdout(raw, row)
    assert not raw["accepted_visual"]
    return res["accepted_visual"]


assert post() and post(11, 20)
assert not any([post(adaptive=False), post(8), post(5, 8), post(m=1), post(cells=2)])
assert not s._post_holdout(dict(accepted_visual=False), dict(retry_adaptive_seed=True))[
    "accepted_visual"
]
assert s._post_holdout(
    dict(accepted_visual=True, held_inliers=11, held_matches=16, held_mp_inliers=1, cells=4),
    dict(adaptive_seed=True),
)["accepted_visual"]
print(
    "PASS LiDAR check at strict pixel gate, 55% inclusive, MP and spatial minima, retry cannot leak"
)
s.graph = Obj(world=[np.eye(4), np.eye(4)])
s.index = {2: 0, 102: 1}


def edge(dist, adaptive=True):
    z = np.eye(4)
    z[0, 3] = dist
    fit = dict(Z=z, hessian=np.eye(6), median_m=0.005, coverage=0.6)
    r = dict(verification="visual", adaptive_seed=adaptive)
    with (
        patch.object(sl, "tree_port", Obj(freeze=lambda *args: None), create=True),
        patch.object(sl, "blocks", return_value=([6],)),
        patch.object(sl, "bidirectional_loss", side_effect=(0.05, 0.01)),
    ):
        item = s.finish_edge(c, d, fit, np.eye(4), r)
    return item, r


assert edge(0.199)[0] is not None
item, r = edge(0.20)
assert item is None and r["reason"] == "adaptive_vote_mismatch"
s.pending = []
assert edge(0.01)[0] is None
assert edge(0.01, False)[0] is not None
print(
    "PASS relaxed candidate must have a separate consistent previous vote at <20 cm, cannot start a new loop"
)
