"""Exercise the real scheduling and independent vote gates with known geometry."""

import os
import tempfile
from types import SimpleNamespace as Obj
from unittest.mock import patch

import numpy as np

tmp = tempfile.TemporaryDirectory()
os.environ["LVI_PROBE_DIR"] = tmp.name
from lvi_loop import single_loop as sl


def setup():
    s = sl.SingleLoop.__new__(sl.SingleLoop)
    s.pending = []
    s.confirm_next = None
    s.selection = None
    s.selection_kfs = 2
    s.distance = 0.0
    s.batch = []
    s.unidirectional_registration = True
    s.graph = Obj(world=[np.eye(4) for i in range(1300)])
    return s


def obs(i, j, dx=0, kind="visual"):
    def kf(n):
        return Obj(kid=n, stamp=n * 600000000, T=np.eye(4), ids=[n])

    z = np.eye(4)
    z[0, 3] = dx
    return 0.01, kf(i), kf(j), sl.Edge(i, j, z, 1.0, 1.0, True), dict(seed="pnp", verification=kind)


def frame(s, k, x, delay=0):
    T = np.eye(4)
    T[0, 3] = x
    with (
        patch.object(sl, "make_scan", return_value=Obj(held=[1])),
        patch.object(sl, "healthy", return_value=True),
    ):
        return s.frame(k, k * 600000000 + delay, T, np.array([[0.0, 1.0, 1.0]])).active_query


def first():
    s = setup()
    assert not frame(s, 1202, 0)
    assert frame(s, 1203, 0.5)
    s.commit([obs(174, 1203)])
    assert s.confirm_next == 1203 and s.selection is None
    return s


s = first()
assert frame(s, 1204, 0.55) and s.batch[0][0] == 1204 and s.confirm_next is None
s.commit([obs(176, 1204)])
assert s.selection.kid == 1204 and s.selection_kfs == 2
assert frame(s, 1205, 1.07) and s.motion_audit["trigger_ref_kf"] == 1204
assert not frame(s, 1206, 1.1)
print("PASS immediate independent vote and preserved grouping")
for i, dx in [(174, 0), (176, 0.22)]:
    s = first()
    assert frame(s, 1204, 0.55)
    s.commit([obs(i, 1204, dx)])
    assert s.confirm_next is None and s.selection is None
    assert not frame(s, 1205, 0.55)
print("PASS shared support and inconsistent correction still rejected, no chained trigger")
s = first()
assert frame(s, 1204, 0.55) and not frame(s, 1205, 0.55)
s = first()
assert not frame(s, 1204, 0.55, 11000000000)
s = setup()
s.commit([obs(174, 1203), obs(176, 1203, 0.2)])
assert not frame(s, 1204, 0.55)
print("PASS empty follow-up, expired evidence, ambiguity")
s = setup()
s.commit([obs(174, 1203, kind="lidar")])
assert frame(s, 1204, 0.55)
s.commit([obs(176, 1204, kind="lidar")])
assert s.selection is None
print("PASS two LiDAR-only votes are insufficient")
