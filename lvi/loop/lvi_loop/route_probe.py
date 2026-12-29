"""Auxiliary distance-sampled retrieval only. All validation stays in SingleLoop."""

import ctypes as ct
from functools import lru_cache
from time import perf_counter

import numpy as np

from lvi_loop._native import load_library
from lvi_loop.dual_six import fuse, valid
from lvi_loop.seq_line_encoder import compare, encode
from lvi_loop.seq_policy import SequencePolicy
from lvi_loop.spatial_search import eligible

STEP_M = 2.0
WIDTH = 6


def corridor_shape(d):
    # SC is leveled and offset by 2 m. Count occupied cells above the
    # sensor, not floor returns. Uncentered moments preserve the sensor origin.
    ring, sector = np.nonzero(d > 2.0)
    if len(ring) < 20:
        return False
    theta = (sector + 0.5) * np.pi / 30
    xy = np.column_stack((np.cos(theta), np.sin(theta))) * ((ring + 0.5) * 1.5)[:, None]
    side, along = (xy @ np.linalg.eigh(xy.T @ xy)[1]).T
    width = np.percentile(abs(side), 80)
    lo, hi = np.percentile(along, [5, 95])
    return bool(width <= 3.0 and lo <= -6.0 and hi >= 6.0 and hi - lo >= 8 * width)


def classic_context(x):
    """Use the frontend returns directly. No second spatial downsample."""
    r = np.hypot(x[:, 0], x[:, 1])
    good = np.isfinite(x).all(1) & (r >= 0.3) & (r <= 30.0)
    x = x[good]
    ring = np.clip(np.ceil(r[good] / 30.0 * 20).astype(int), 1, 20) - 1
    angle = np.degrees(np.arctan2(x[:, 1], x[:, 0])) % 360
    sector = np.clip(np.ceil(angle / 360.0 * 60).astype(int), 1, 60) - 1
    a = np.full((20, 60), -1000.0, np.float32)
    np.maximum.at(a, (ring, sector), x[:, 2] + 2.0)
    a[a == -1000.0] = 0.0
    return a


def sc_features(a):
    a = np.asarray(a, dtype=np.float64)
    if a.shape != (20, 60) or not np.isfinite(a).all():
        raise ValueError("Invalid auxiliary SC")
    mag = np.linalg.norm(a.T, axis=1)
    unit = a.T / np.where(mag > 0, mag, 1.0)[:, None]
    return np.fft.rfft(a.mean(0)), np.r_[unit.ravel(), (mag > 0).astype(float)]


@lru_cache(None)
def native():
    lib = load_library("seq_sc")
    f = lib.compare_sc
    f.argtypes = [ct.c_int] + [ct.c_void_p] * 5
    f.restype = None
    return f


def sc_compare(q, bank):
    fft, field = q
    k = np.stack([x[0] for x in bank])
    shifts = np.argmax(np.fft.irfft(k * fft.conj(), n=60, axis=1), axis=1).astype("i4")
    pointers = np.fromiter((x[1].ctypes.data for x in bank), np.uintp, count=len(bank))
    scores = np.empty(len(bank))
    yaw = np.empty(len(bank), np.uint8)
    native()(len(bank), *[a.ctypes.data for a in (field, pointers, shifts, scores, yaw)])
    return scores, yaw


def direction(records, k, end, start=0):
    r = records[k]
    d = (records[end].p - records[max(start, k - 2)].p) @ r.R
    return np.arctan2(d[1], d[0]) if np.linalg.norm(d[:2]) >= 0.20 else np.nan


class Samples:
    def __init__(self, shape_guard=False):
        self.frames = []
        self.sc = []
        self.full = {}
        self.shape_guard = shape_guard
        self.narrow = []
        self.breaks = []
        self.last_corridor = -100
        self.in_corridor = False
        self.empty = encode(np.empty((0, 2, 3)), np.empty((0, 3)))
        # Partial historical descriptors near the two edges must not grow without bound.
        self.partial = lru_cache(96)(self._window)

    def append(self, record, descriptor, *, restart=False):
        self.frames.append(record)
        self.sc.append(sc_features(descriptor))
        i = len(self.frames) - 1
        if restart:
            self.breaks.append(i)
            self.last_corridor = -100
        if self.shape_guard:
            self.narrow.append(corridor_shape(descriptor))
            since = self.breaks[-1] if self.breaks else 0
            if sum(self.narrow[max(since, i + 1 - WIDTH) :]) >= 3:
                self.last_corridor = i
            self.in_corridor = i - self.last_corridor < WIDTH
        if i >= WIDTH - 1:
            self.full[i, False] = self._window(i, WIDTH, False)
            self.full[i - WIDTH + 1, True] = self._window(i - WIDTH + 1, WIDTH, True)

    def _window(self, i, w, later):
        anchor = self.frames[i]
        start = i if later else i + 1 - w
        assert 0 <= start and start + w <= len(self.frames)
        if (self.shape_guard and not any(self.narrow[start : start + w])) or any(
            start < k < start + w for k in self.breaks
        ):
            return self.empty
        parts = []
        eyes = []
        for j in range(start, start + w):
            r = self.frames[j]
            eye = (r.p - anchor.p) @ anchor.R
            parts.append(r.xyz if j == i else r.xyz @ (anchor.R.T @ r.R).T + eye)
            eyes.append(eye)
        x = np.concatenate(parts)
        src = np.repeat(np.arange(w), [len(z) for z in parts])
        good = valid(x)
        y, representatives, _ = fuse(x[good], src[good], 0.01)
        return encode(y, np.asarray(eyes)[src[good][representatives]])

    def window(self, i, w, later=False):
        return self.full[i, later] if w == WIDTH else self.partial(i, w, later)

    def matched(self, j, history, m, yaw, later):
        assert 0 < m <= len(history.frames) and (history is not self or m <= j + 1 - WIDTH)
        result = {}
        widths = np.minimum(
            min(WIDTH, j + 1), np.arange(m, 0, -1) if later else np.arange(1, m + 1)
        )
        for w in np.unique(widths):
            ix = np.flatnonzero(widths == w)
            bank = [history.window(int(k), int(w), later) for k in ix]
            cols = compare(self.window(j, int(w)), bank, (yaw[ix].astype(int) * 6 + 2) // 5)
            for name, val in cols.items():
                if name not in result:
                    result[name] = np.empty(m, dtype=val.dtype)
                result[name][ix] = val
        return result


class Retriever:
    def __init__(self):
        self.rank = SequencePolicy()

    def run(self, query, history, m):
        j = len(query.frames) - 1
        tic = perf_counter()
        sc, yaw = sc_compare(query.sc[j], history.sc[:m])
        now = perf_counter()
        f, r = [query.matched(j, history, m, yaw, later) for later in (False, True)]
        then = perf_counter()
        h = history.frames
        centres = np.array([z.p for z in h[:m]])
        angle = np.zeros(m)
        k = int(sc.argmax())
        start = query.breaks[-1] if query.breaks else 0
        left = max([0] + [e for e in history.breaks if e <= k])
        right = min([m] + [e for e in history.breaks if e > k])
        angle[k] = direction(h, k, min(k + 2, right - 1), left)
        row = self.rank.update(
            sc,
            yaw,
            centres,
            angle,
            direction(query.frames, j, j, start),
            f,
            r,
            ready=j - start >= 5 and m >= 15,
            breaks=history.breaks,
        )
        row.update(
            sc_ms=1000 * (now - tic),
            lines_ms=1000 * (then - now),
            path_ms=1000 * (perf_counter() - then),
        )
        return row


class CorridorProbe:
    """Sample from normal active KFs, never request extra frontend frames."""

    def __init__(self, shape_guard=True, carry=True):
        self.samples = Samples(shape_guard=shape_guard)
        self.retriever = Retriever()
        self.end = 0
        self.carry = carry
        self.next_at = None

    def push(self, b, record, points):
        start = perf_counter()
        report = {"sampled": False, "active": False, "candidate": None}
        db = self.samples
        if self.next_at is not None and b.length < self.next_at:
            return report
        assert record.kid == b.kid
        restart = bool(
            db.frames
            and (
                b.stamp - db.frames[-1].stamp > 12_000_000_000
                or b.length - db.frames[-1].length > 5 * STEP_M
            )
        )
        if restart:
            self.retriever = Retriever()
        # Carry the excess distance to the next sampling interval, capped at
        # half a step. No pair of adjacent samples may be closer than 1 m.
        credit = (
            min(STEP_M / 2, b.length - self.next_at)
            if self.next_at is not None and self.carry and not restart
            else 0.0
        )
        self.next_at = b.length + STEP_M - credit
        db.append(record, classic_context(points @ b.scan.level.T), restart=restart)
        report["restart"] = restart
        report.update(
            sampled=True, sample_index=len(db.frames) - 1, encode_ms=1000 * (perf_counter() - start)
        )
        if db.shape_guard:
            report.update(narrow=db.narrow[-1], in_corridor=db.in_corridor)
        # Require the ENTIRE historical window to be eligible, including the last sample
        # in an ascending window. No observation shared with the current six samples.
        while self.end < len(db.frames) - WIDTH:
            h = db.frames[self.end]
            if not eligible(b, h):
                break
            self.end += 1
        if db.shape_guard and not db.in_corridor:
            # Do not bridge unrelated segments with a stale temporal prior.
            if self.retriever.rank.count:
                self.retriever = Retriever()
        elif self.end >= 15:
            row = self.retriever.run(db, db, self.end)
            report.update(row)
            if row["active"]:
                k = int(row["seq"])
                w = min(WIDTH, self.end - k if row["sign"] < 0 else k + 1)
                if (
                    db.window(k, w, row["sign"] < 0).size >= 3
                    and db.window(len(db.frames) - 1, w).size >= 3
                ):
                    report["candidate"] = int(db.frames[k].kid)
                else:
                    report["blocked"] = "no_lines"
        report["ms"] = 1000 * (perf_counter() - start)
        return report
