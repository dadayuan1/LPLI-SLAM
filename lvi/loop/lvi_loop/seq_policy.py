"""Online selection for one extra SC + six-view line candidate.

Sequence numbers count distance-sampled observations, never elapsed seconds.
The route-specific code that decides *when* to offer this candidate has no
access to the ground truth or the later geometrical verification outcome.
"""

from collections import deque

import numpy as np


def standard(x):
    return np.clip((x - x.mean()) / max(0.04, x.std()), -2.0, 4.0)


def visibility(v, k):
    hits = int(v["hits"][k])
    cov = hits / max(1, int(v["occ"][k]))
    sight = int(v["views"][k]) / max(1, int(v["sight"][k]))
    cons = float(v["aligned"][k]) / max(1e-10, float(v["line"][k]))
    shared = hits >= 3 and cov >= 0.5 and sight >= 1 / 3
    opposite = hits >= 5 and cov >= 2 / 3
    return shared or opposite, (shared and cons >= 0.5) or (opposite and cons >= 0.75), sight


class SequencePolicy:
    """Rank one candidate outside the four strongest classical SC matches."""

    def __init__(self):
        self.count = 0
        self.averages = np.zeros((3, 0))
        self.trace = np.zeros((4, 0))
        self.gap = 0.0
        self.history = deque(maxlen=6)
        self.margin_votes = deque(maxlen=6)
        self.bad = deque(maxlen=6)
        self.last_ambiguous = -100

    def update(
        self, sc, yaw, centres, hist_bearing, bearing, forward, reverse, ready=True, breaks=()
    ):
        m = len(sc)
        if m < 5 or m < self.trace.shape[1]:
            raise ValueError("Expected a growing, ordered bank with at least five entries")
        extra = m - self.trace.shape[1]
        if extra:
            self.trace = np.pad(self.trace, ((0, 0), (0, extra)))
            self.averages = np.pad(self.averages, ((0, 0), (0, extra)))
        i = self.count
        self.count += 1
        top = np.argsort(-sc, kind="stable")[:5]
        t = top[0]
        segment = np.searchsorted(breaks, np.arange(m), side="right") if breaks else None

        def peak(z):
            r = z.copy()
            r[top[:4]] = -np.inf
            return int(r.argmax())

        def margin(z):
            k = z.argmax()
            d = np.linalg.norm(centres - centres[k], axis=1) >= 10.0
            if segment is not None:
                d &= segment == segment[k]
            return float(z[k] - z[d].max()) if d.any() else None

        diff = margin(sc)
        weak = bool(sc[t] - sc.mean() < 2 * max(0.04, sc.std()))
        close = bool(diff is not None and diff <= max(0.02, 0.2 * sc.std()))
        self.bad.append(weak and close)
        persistent = len(self.bad) == 6 and sum(self.bad) >= 3
        if persistent:
            self.last_ambiguous = i
        # Release after six consecutive non-persistent observations.
        active = bool(ready and (weak or close) and i - self.last_ambiguous < 6)
        v = np.stack([standard(x) for x in (sc, forward["line"], reverse["line"])]) - self.averages
        self.averages += v / (i + 11)
        c, l, r = v
        z = np.stack([c, c, 0.5 * (c + l), 0.5 * (c + r)])
        for k in breaks:
            if 0 < k < m:
                self.trace[::2, k - 1] = 0.0
                self.trace[1::2, k] = 0.0
        z[::2, 1:] += 0.9 * self.trace[::2, :-1]
        z[1::2, :-1] += 0.9 * self.trace[1::2, 1:]
        self.trace = z
        a, b, f, r = z
        if i:
            self.gap = 0.9 * self.gap + (margin(f) or 0.0) - (margin(r) or 0.0)
        cos = np.cos(bearing + np.deg2rad(6.0 * int(yaw[t])) - hist_bearing[t])
        vote = int(np.sign(cos)) if not (weak or close) and abs(cos) >= np.cos(np.pi / 4) else 0
        self.margin_votes.append(vote)
        net = sum(self.margin_votes)
        sign = int(np.sign(net if abs(net) >= 3 else self.gap))
        j = peak(np.maximum(a, b))
        scdir = int(np.sign(a[j] - b[j]))
        self.history.appendleft(top[:4])
        votes = sum(
            np.any(
                (np.abs(j - scdir * age - p) <= 1)
                & (True if segment is None else segment[p] == segment[j])
            )
            for age, p in enumerate(self.history)
        )
        protected = votes >= 5 and scdir != 0
        u = peak(f if sign > 0 else r)
        h = forward if sign > 0 else reverse
        angle, good, sight = visibility(h, u)
        _, other, other_sight = visibility(h, j)
        distances = np.linalg.norm(centres[top[:4]] - centres[u], axis=1)
        separate = distances.min() >= 10.0 and np.linalg.norm(centres[j] - centres[u]) >= 10.0
        if segment is not None:
            separate = (
                separate and np.all(segment[top[:4]] == segment[u]) and segment[u] == segment[j]
            )
        dup = np.any((np.abs(u - top[:4]) == 1) & (distances < 1.0))
        safe = (
            weak
            and angle
            or (close and good and other and separate and min(sight, other_sight) >= 1 / 3)
        )
        use_line = bool(sign and not protected and safe and not dup)
        w = u if use_line else j
        return dict(
            n=m,
            sc4=top[:4].tolist(),
            sc5=int(top[4]),
            temporal_sc=j,
            seq=w,
            sign=sign,
            mixed=u,
            line_selected=use_line,
            protected=bool(protected),
            peak=float(sc[t]),
            far_gap=diff,
            weak=weak,
            close=close,
            bad_count=int(sum(self.bad)),
            persistent=persistent,
            active=active,
            chosen=w if active else int(top[4]),
        )
