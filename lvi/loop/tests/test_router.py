"""Replay connector checks, no ROS topics or graph modifications."""

import json
import os
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

tmp = tempfile.TemporaryDirectory()
os.environ["LVI_PROBE_DIR"] = tmp.name
from lvi_loop import route_probe as rp
from lvi_loop import single_loop as sl


def node(k, t, d):
    return NS(kid=k, stamp=int(t * 1e9), length=d, ids=[k], origins={})


a = node(1, 1, 0)
b = node(41, 21, 30)
h = node(2, 3, 2)
q = node(40, 20, 28)
s = sl.SingleLoop.__new__(sl.SingleLoop)
s.history = {a.kid: a, h.kid: h}
s.selection = None
s.pending = []


def dispatch(k=1, *, verified=False, groups=(), prior=(), status=None, ok=False):
    plan = dict(corridor=dict(candidate=k))
    b.origins = {}
    rows = list(prior)
    seed = dict(
        T_a_b=np.eye(4),
        accepted_visual=ok,
        support_type="metric",
        reason="accepted" if ok else "bad",
        orb_stats=dict(orb_backend="nodes"),
        train_metric=24,
        train_inliers=18,
        held_matches=8,
        held_inliers=7,
        held_mp_inliers=5,
        matches=32,
        cells=4,
    )
    s.visual = NS(
        verify=lambda k, f: seed,
        matcher="hybrid",
        full_verification=lambda *args, **kw: (seed, 1, 1, ([], [])),
    )
    native = {n.stamp: np.eye(4) for n in (a, b, h, q)}
    with (
        patch.object(sl, "tree_port", NS(native=native), create=True),
        patch.object(sl, "register", return_value=(a, b, None, {"reason": "laser_veto"})) as reg,
    ):
        result = [1] if verified else []
        s._corridor_fallback(b, None, groups, rows, result, plan)
        note = plan["corridor"]
        assert note.get("blocked") == status, (note, status)
        assert bool(result) == verified
        if status or k is None:
            assert "attempted" not in note
            reg.assert_not_called()
        else:
            assert (
                not note["verified"] and note["attempted"] == k and rows[-1]["source"] == "corridor"
            )
            if ok:
                reg.assert_called_once()
            else:
                reg.assert_not_called()
        return rows


dispatch(None)
dispatch(999, status="not_history")
dispatch(verified=True, status="already_verified")
dispatch(groups=[[1]], status="duplicate")
dispatch(prior=[dict(i=1)], status="duplicate")
s.selection = NS()
dispatch(status="already_verified")
s.selection = None
s.pending = [(a, q, None)]
dispatch(status="not_independent")
dispatch(2)
s.pending = []
h.stamp = b.stamp - int(12e9)
dispatch(2, status="not_history")
h.stamp = 3_000_000_000
assert dispatch()[0]["reason"] == "pnp_unavailable"
assert dispatch(ok=True)[0]["reason"] == "laser_veto"
print(
    "PASS missing or recent, primary success, duplicate, lookahead and independent gate. Invalid PnP never queries the tree. Laser rejection never becomes a vote."
)
empty = rp.Samples(True)
from examples.corridor import scan

D = [rp.classic_context(scan(k)) for k in range(16)]
assert not rp.corridor_shape(np.zeros((20, 60)))
assert not rp.corridor_shape(np.ones((20, 60)) * 3)
assert sum(rp.corridor_shape(d) for d in D) > len(D) // 2
x = np.array([[[2.0, j, 0], [2.0, j, 1]] for j in range(1, 4)])
for k, d in enumerate(D[:16]):
    empty.append(NS(kid=k, R=np.eye(3), p=np.array([float(k), 0, 0]), xyz=x), d, restart=k == 8)
assert empty.window(8, 6).size == 0 and empty.window(7, 6, True).size == 0
assert empty.window(15, 6).size >= 3
print("PASS shape rejection and segment discontinuities exclude overlapping six-frame windows.")


def playback(n):

    probe = rp.CorridorProbe()
    out = []
    for i in range(n):
        r = NS(
            kid=i,
            stamp=i * 1000000000,
            length=i * 2.0,
            R=np.eye(3),
            p=np.array([i * 2.0, 0.0, 0.0]),
            xyz=x,
            scan=NS(level=np.eye(3)),
        )
        pred = probe.push(r, r, scan(i))
        if "n" in pred:
            assert pred["n"] <= i - 12
        if pred["candidate"] is not None:
            assert pred["candidate"] < i - 12
        out.append({k: v for k, v in pred.items() if not k.endswith("ms")})
    return json.dumps(out, allow_nan=False)


whole = json.loads(playback(56))
assert json.loads(playback(45)) == whole[:45]
print("PASS no future query dependency, young history excluded, checkpoint records JSON-safe.")

# Run the actual dispatch point with stand-ins for the asynchronous sensor I/O.
from unittest.mock import Mock


def connector(enabled=True, cooldown=False, passive=False, success=False):
    t = sl.SingleLoop.__new__(sl.SingleLoop)
    t.previous = None
    t.index = {}
    t.history = {1: a}
    t.last_commit = b.stamp - int(1e9) if cooldown else None
    t.pending = []
    t.selection = None
    t.point_ids = {}
    t.graph = Mock()
    t.visual = Mock()
    t.lines = Mock()
    t.places = Mock()
    t.lines.log.read.return_value = []
    t.line_windows = Mock()
    t.line_windows.db = [b]
    t.corridor = Mock() if enabled else None
    if enabled:
        t.corridor.push.return_value = {"candidate": 1, "active": True}
    t.commit = Mock(return_value=None)
    b.active_query = not passive
    b.search = {}
    b.six = {}
    b.origins = {}
    t.frame = Mock(return_value=b)
    t.propose = Mock(return_value=([], {}))
    calls = []

    def schedule(groups, query, f, rot, rows, retries, valid, plan):
        if groups:
            assert groups == [[1]] and b.origins[1] == "corridor"
            calls.append(1)
            if success:
                valid.append("accepted_by_regular_checks")

    t._scheduled_measurements = schedule
    _, _, _, job = t.observe(b.kid, b.stamp, np.eye(4), np.eye(3), np.zeros((0, 3)))
    if not enabled or passive:
        assert "corridor" not in job
    if cooldown:
        assert job["corridor"]["blocked"] == "cooldown"
    assert len(calls) == int(enabled and not cooldown and not passive)
    if success:
        t.commit.assert_called_once_with(["accepted_by_regular_checks"])
    else:
        t.commit.assert_not_called()


connector(False)
connector(passive=True)
connector(cooldown=True)
connector()
connector(success=True)
print(
    "PASS SingleLoop.observe connector disabled, passive, cooldown, rejection and forward-to-commit branches."
)
