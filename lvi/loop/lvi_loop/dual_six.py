"""Main retrieval: direction-aware aggregation over committed keyframes.

Both traversal directions use equal-width windows. The auxiliary distance-
sampled SC and six-channel descriptors live in route_probe.py.
"""

from collections import deque
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from lvi_loop.line_retrieval import line_scores, reference_scores
from lvi_loop.probe_clock import mark
from lvi_loop.spatial_search import eligible

WIDTH = 6
IDENTITY = np.eye(4)


def valid(x):
    r = np.linalg.norm(x.mean(1)[:, :2], axis=1)
    return (r > 0.7) & (r < 30) & (np.linalg.norm(x[:, 1] - x[:, 0], axis=1) > 0.1)


# Symmetric overlap, deterministic tie-break and longest-line extension.
def fuse(x, src, eps):
    # Symmetric geometrical test on raw endpoints. Longest representative, non-transitive groups.
    if eps == 0 or len(np.unique(src)) < 2:
        return x.copy(), np.arange(len(x)), np.ones(len(x), int)
    d = x[:, 1] - x[:, 0]
    z = np.linalg.norm(d, axis=1)
    d = d / z[:, None]
    a, b = np.triu_indices(len(x), 1)
    good = (src[a] != src[b]) & (np.abs((d[a] * d[b]).sum(1)) >= 0.97)
    a = a[good]
    b = b[good]

    def close(j, k):
        rel = x[k] - x[j, 0, None, :]
        along = (rel * d[j, None, :]).sum(2)
        dis = np.linalg.norm(rel - along[:, :, None] * d[j, None, :], axis=2)
        ov = np.minimum(along.max(1), z[j]) - np.maximum(along.min(1), 0.0)
        return (dis.max(1) <= eps) & (ov >= 0.30 * np.minimum(z[j], z[k]))

    good = close(a, b) & close(b, a)
    a = a[good]
    b = b[good]
    if not len(a):
        return x.copy(), np.arange(len(x)), np.ones(len(x), int)
    adj = {}
    for i, j in zip(a, b):
        adj.setdefault(i, []).append(j)
        adj.setdefault(j, []).append(i)
    assigned = set()
    v = x.copy()
    keep = np.ones(len(x), bool)
    num = np.ones(len(x), int)
    for i in sorted(adj, key=lambda j: (-z[j], -src[j], j)):
        if not keep[i]:
            continue
        assigned.add(i)
        seen = {src[i]}
        group = [i]
        for j in sorted(adj[i], key=lambda j: (-z[j], -src[j], j)):
            if j in assigned or not keep[j] or src[j] in seen:
                continue
            keep[j] = False
            group.append(j)
            seen.add(src[j])
        if len(group) > 1:
            tt = (x[group].reshape(-1, 3) - x[i, 0]) @ d[i]
            v[i] = x[i, 0] + np.array([tt.min(), tt.max()])[:, None] * d[i]
            num[i] = len(group)
    assert num[keep].sum() == len(x)
    return v[keep], np.flatnonzero(keep), num[keep]


@dataclass
class Record:
    kid: int
    stamp: int
    length: float
    R: np.ndarray
    p: np.ndarray
    xyz: np.ndarray
    scan: object
    past: object = None
    subsequent: object = None


def standardized(v):
    return np.clip((v - v.mean()) / max(0.04, v.std()), -2.0, 4.0)


def auxiliary_sc(q, bank):
    """For deciding the line direction only. The main SC has 72 sectors."""
    ft = np.fft.rfft(q.descriptor, axis=1)
    raw = np.empty(len(bank))
    yaw = np.empty(len(bank), dtype=int)
    for a in range(0, len(bank), 48):
        chunk = bank[a : a + 48]
        history = np.stack([h.scan.descriptor for h in chunk])
        products = np.fft.rfft(history, axis=2) * ft.conj()
        scores = np.fft.irfft(products.sum((1, 3)), n=q.descriptor.shape[1], axis=1)
        best = np.argmax(scores, axis=1)
        yaw[a : a + len(chunk)] = best
        raw[a : a + len(chunk)] = scores[np.arange(len(chunk)), best]
    return raw, yaw


class Direction:
    """Keep independent state per search pool. Index shifts count real KFs,
    including group starts. Missing keys are not treated as adjacent places.
    """

    def __init__(self):
        self.recent = deque(maxlen=WIDTH)
        self.path = 0.0
        self.previous = {}
        self.mean = {}
        self.last = None

    def choose(self, k, ids, centers, sc, forward, reverse, cosine):
        peak = int(sc.argmax())
        far = np.linalg.norm(centers - centers[peak], axis=1) >= 10.0
        close = bool(far.any() and sc[peak] - sc[far].max() <= max(0.02, 0.2 * sc.std()))
        weak = bool(sc[peak] - sc.mean() < 2 * max(0.04, sc.std()))
        vote = 0 if weak or close or not abs(cosine) >= np.sqrt(0.5) else int(np.sign(cosine))
        self.recent.append(vote)
        lead = sum(self.recent)
        step = 1 if self.last is None else k - self.last
        assert step > 0
        self.last = k
        v = np.column_stack([standardized(x) for x in (sc, forward, reverse)])
        # Subtract each anchor's running bias before the two path recurrences.
        for n, i in enumerate(ids):
            count, avg = self.mean.get(i, (10, 0.0))
            v[n] -= avg
            self.mean[i] = count + 1, avg + v[n] / (count + 1)
        paths = 0.5 * (v[:, :1] + v[:, 1:])
        discount = 0.9**step
        for n, i in enumerate(ids):
            paths[n, 0] += discount * self.previous.get(i - step, (0.0, 0.0))[0]
            paths[n, 1] += discount * self.previous.get(i + step, (0.0, 0.0))[1]
        self.previous = dict(zip(ids, paths))

        def gap(x):
            mask = np.linalg.norm(centers - centers[x.argmax()], axis=1) >= 10.0
            return x.max() - x[mask].max() if mask.any() else 0.0

        # The old pre-built bank was always available. A 5 m pool can have no
        # competitor 10 m away. Resolve a zero margin by the two path peaks.
        self.path = discount * self.path + gap(paths[:, 0]) - gap(paths[:, 1])
        if abs(lead) >= 3:
            sign, source = int(np.sign(lead)), "motion"
        elif abs(self.path) > 1.0e-12:
            sign, source = int(np.sign(self.path)), "gap"
        else:
            sign = 1 if paths[:, 0].max() >= paths[:, 1].max() else -1
            source = "peak"
        return sign, dict(
            method=source,
            vote=vote,
            lead=lead,
            gap=float(self.path),
            weak=weak,
            close=close,
            step=step,
        )


class DualSix:
    def __init__(self, encode):
        self.encode = encode
        self.db = []
        self.pos = {}
        self.limit = -1
        self.decision = {}
        self.partial = {}

    def window(self, i, w, later=False):
        f = self.db[i]
        lo = i if later else i - w + 1
        assert 1 <= w <= WIDTH and 0 <= lo and lo + w <= len(self.db)
        frames = self.db[lo : lo + w]
        # Input lines are already gravity-levelled in their own body frame.
        raw = np.concatenate(
            [h.xyz if h is f else h.xyz @ (f.R.T @ h.R).T + (h.p - f.p) @ f.R for h in frames]
        )
        src = np.repeat(np.arange(lo, lo + w), [len(h.xyz) for h in frames])
        use = valid(raw)
        merged, _, _ = fuse(raw[use], src[use], 0.01)
        x = merged[valid(merged)]
        result = self.encode(SimpleNamespace(xyz=x), IDENTITY[:3, :3], IDENTITY, compact=True)
        return result, len(x), int(use.sum())

    def push(self, b, xyz, Tbc):
        k = len(self.db)
        if k and (self.db[-1].stamp >= b.stamp or self.db[-1].length > b.length):
            raise ValueError("Unordered line context")
        if b.kid in self.pos:
            raise ValueError("Repeated keyframe")
        self.pos[b.kid] = k
        pts = xyz[np.isfinite(xyz).all(axis=(1, 2))]
        xyz = (pts @ Tbc[:3, :3].T + Tbc[:3, 3]) @ b.scan.level.T
        f = Record(
            b.kid, b.stamp, b.length, b.T[:3, :3] @ b.scan.level.T, b.T[:3, 3].copy(), xyz, b.scan
        )
        self.db.append(f)
        self.partial.clear()
        w = min(WIDTH, k + 1)
        f.past = self.window(k, w)
        # Complete the other end only once all six frames have really arrived.
        if w == WIDTH:
            i = k + 1 - WIDTH
            self.db[i].subsequent = self.window(i, WIDTH, True)
        while self.limit + 1 < k and eligible(b, self.db[self.limit + 1]):
            self.limit += 1
        b.six = dict(six_n=w, six_input=f.past[2], six_lines=f.past[1], six_pools=[])
        return f.past[0]

    def get(self, i, w, later):
        if w == WIDTH:
            h = self.db[i]
            return h.subsequent if later else h.past
        key = (i, w, later)
        if key not in self.partial:
            self.partial[key] = self.window(i, w, later)
        return self.partial[key]

    def compare(self, ids, later):
        k = len(self.db) - 1
        groups = {}
        scores = np.zeros(len(ids))
        windows = []
        for n, i in enumerate(ids):
            # Same frame count on both sides. Do not borrow current samples
            # into a historical window even when KFs are unusually far apart.
            if i > self.limit or i >= k:
                raise ValueError("Ineligible historical frame")
            w = min(
                WIDTH, self.limit - i + 1 if later else i + 1, (k - i + 1) // 2 if later else k - i
            )
            first = i if later else i + 1 - w
            assert first + w - 1 <= self.limit and first + w - 1 < k + 1 - w
            windows.append(w)
            h = self.get(i, w, later)[0]
            if h is not None:
                groups.setdefault(w, []).append((n, h))
        for w, entries in groups.items():
            q = self.get(k, w, False)[0]
            if q is None:
                continue
            ix, bank = zip(*entries)
            vals = line_scores(q, bank)
            near = abs(vals - 0.35) <= 1e-11
            if near.any():
                vals[near] = reference_scores(q, [bank[p] for p in np.flatnonzero(near)])
            scores[list(ix)] = vals
        return scores, np.asarray(windows)

    def rank(self, b, pool, source):
        k = len(self.db) - 1
        assert self.db[k].kid == b.kid and pool
        ids = [self.pos[a.kid] for a in pool]
        mark("six_match")
        past, pw = self.compare(ids, False)
        after, aw = self.compare(ids, True)
        mark("six_choose")
        bank = [self.db[i] for i in ids]
        sc, yaw = auxiliary_sc(b.scan, bank)
        t = int(sc.argmax())
        i = ids[t]

        def bearing(i, end):
            h = self.db[i]
            d = (self.db[end].p - self.db[max(0, i - 2)].p) @ h.R
            return np.arctan2(d[1], d[0]) if np.linalg.norm(d[:2]) >= 0.20 else np.nan

        angle = bearing(k, k) + yaw[t] * 2 * np.pi / 72 - bearing(i, min(i + 2, self.limit))
        sign, meta = self.decision.setdefault(source, Direction()).choose(
            k, ids, np.asarray([h.p for h in bank]), sc, past, after, np.cos(angle)
        )
        s, w = (past, pw) if sign > 0 else (after, aw)
        order = np.argsort(-s, kind="stable")
        ranked = [int(j) for j in order[:4] if s[j] >= 0.35]
        b.six["six_pools"].append(
            dict(
                **meta,
                source=source,
                sign=sign,
                n=len(ids),
                limit=self.db[self.limit].kid,
                full_past=int((pw == WIDTH).sum()),
                full_after=int((aw == WIDTH).sum()),
                full=int((w == WIDTH).sum()),
                top=[dict(kf=pool[j].kid, width=int(w[j]), score=float(s[j])) for j in ranked],
            )
        )
        return ranked
