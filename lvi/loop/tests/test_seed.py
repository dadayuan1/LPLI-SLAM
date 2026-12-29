import os
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

tmp = TemporaryDirectory()
os.environ.update(LVI_PROBE_DIR=tmp.name)
from lvi_loop import direct
from lvi_loop import single_loop as sl
from lvi_loop.pose_consensus import check_poses


def pose(t, ang=0.0):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("z", ang, degrees=True).as_matrix()
    T[:3, 3] = [t, 0.0, 0.0]
    return T


def run(values, pending=None, stamps=None):
    positions = {i: pose(*v) for i, v in enumerate(values)}
    if stamps is None:
        stamps = list(range(len(values)))
    return [r["status"] for r in check_poses(positions, stamps, pending or {}).values()]


assert run([(3.0, 0.0)]) == ["single"]
assert run([(3.0, 0.0), (3.05, 1.0), (3.9, -6.0)]) == ["majority", "majority", "pose_split"]
assert run([(0.0, 0.0), (0.4, 1.0)]) == ["pose_split", "pose_split"]
assert run([(0.0, 0.0), (0.4, 1.0)], stamps=[0, 11_000_000_000]) == ["single", "single"]
assert run([(3.0, 0.0)], {0: [(44, 62, pose(3.1, 0.5))]}) == ["short_consistent"]
assert run([(3.0, 0.0)], {0: [(44, 62, pose(4.0, 6.0))]}) == ["short_conflict"]
print("PASS single, majority, split, temporally separate visits, motion consistency and conflict")
s = sl.SingleLoop.__new__(sl.SingleLoop)
s.index = {7: 0, 8: 1, 21: 2}
s.history = {7: Obj(kid=7, stamp=7, ids=[7]), 8: Obj(kid=8, stamp=8, ids=[8])}
a = s.history[7]
b = Obj(kid=21, stamp=21, ids=[21], origins={7: "near", 8: "near"})
s.graph = Obj(raw=[pose(x) for x in [1.0, -1.0, 2.0]], world=[pose(x) for x in [1.0, -1.0, 100.0]])
s.pending = []
s.selection = None


def capture(old, query, T):
    return old, query, None, dict(initial=T, reason="stub")


pnp = pose(1.0, 2.0)
ok = dict(
    T_a_b=pnp,
    accepted_visual=True,
    support_type="metric",
    reason="accepted",
    orb_stats=dict(orb_backend="nodes"),
    train_metric=18,
    train_inliers=15,
    held_matches=12,
    held_inliers=10,
    matches=32,
    cells=4,
)
bad = dict(ok, accepted_visual=False, reason="heldout_geometry")
port = Obj(native={7: pose(1), 8: pose(-1), 21: pose(2)})


def test_group(results, full=bad):
    s.visual = Obj(
        verify=lambda k, f: results[k], full_verification=lambda *args: (full, 1, 2, ([], []))
    )
    rows = []
    s._scheduled_measurements(
        [[k] for k in results],
        b,
        None,
        {},
        rows,
        [],
        [],
        dict(skipped_after_pnp=[], same_group_skips=[]),
    )
    return rows


with (
    patch.object(sl, "register", side_effect=capture) as reg,
    patch.object(sl, "tree_port", port, create=True),
):
    for invalid in [
        bad,
        dict(ok, support_type="epipolar"),
        dict(ok, T_a_b=None),
        dict(ok, T_a_b=np.full((4, 4), np.nan)),
        dict(ok, T_a_b=np.zeros((4, 4))),
    ]:
        (row,) = test_group({7: invalid})
        assert not row["registration_attempted"] and row["reason"] == "pnp_unavailable"
    assert all(row["reason"] == "pose_split" for row in test_group({7: ok, 8: ok}))
    hist = [dict(i=7, j=21, pnp_passed=True, pnp_Z=pnp.tolist())]
    s.visual = Obj(verify=lambda *args: ok)
    s._scheduled_measurements(
        [[8]], b, None, {}, hist, [], [], dict(skipped_after_pnp=[], same_group_skips=[])
    )
    assert hist[-1]["reason"] == "pose_split" and hist[-1]["consistency"]["peers"][0]["i"] == 7
    print("PASS same query, across primary and supplemental batches, conflict rejected")
    reg.assert_not_called()
    for d in (0.0, 0.6, 20.0):
        s.graph.world[2] = pose(d)
        test = test_group({7: ok, 8: dict(ok, T_a_b=pose(3.0, 2.0))})
        assert all(x["consistency"]["support"] == 2 for x in test)
        for result, full, source in [(ok, bad, "nodes"), (bad, ok, "full")]:
            (row,) = test_group({7: result}, full)
            np.testing.assert_array_equal(row["initial"], pnp)
            assert row["pnp_source"] == source and row["pnp_passed"]
    assert reg.call_count == 12
print("PASS no query on invalid/split, raw tree frame comparison, graph drift cannot move seed")
adapter = direct.Adapter(np.eye(4), tmp.name, Obj())
try:
    valid = dict(
        seed="pnp", pnp_passed=True, consistency=dict(pass_gate=True), i=7, j=21, pnp_Z=pnp.tolist()
    )
    for row in [
        dict(seed="odom"),
        dict(valid, j=99),
        dict(valid, pnp_Z=np.eye(4).tolist()),
        dict(valid, consistency=dict(pass_gate=False)),
    ]:
        adapter.row = row
        try:
            adapter.register(a, b, pnp)
        except ValueError:
            pass
        else:
            raise AssertionError("adapter allowed an unauthorized seed")
finally:
    adapter.fits.close()
print("PASS tree adapter rejects odometry, mismatched pair, changed seed and consistency veto")
