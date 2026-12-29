"""Choose a supplement rate, never accept a loop or modify the filter here."""

from collections import deque
from math import isfinite, sqrt
from statistics import median

RADIUS_M = 5.0
DRIFT_RATIO = 0.01
NS = 1_000_000_000
PERIOD_NS = 10 * NS
STABLE_NS = 15 * NS
WEAK_NS = 4 * NS
BURST_NS = NS
WINDOW = 30
WARMUP = 8
SIGMA_RATIO = 1.5
ROW_RATIO = 0.5
STREAK = 2
MAX_GAP_NS = 5 * NS
HOLD_NS = 3 * NS
MAX_BURST_NS = 10 * NS
REARM_NS = 5 * NS


class AtStamp:
    """Incremental reader of local append-only diagnostics. No ROS wait or stale samples."""

    def __init__(self, path, fields):
        self.path, self.fields = path, fields
        self.offset = 0
        self.cols = None

    def get(self, ns):
        try:
            with self.path.open("rb") as f:
                if self.cols is None:
                    header = f.readline()
                    if not header.endswith(b"\n"):
                        return
                    keys = header.strip().split(b",")
                    if keys[0] != b"stamp_ns":
                        return
                    self.cols = [keys.index(key.encode()) for key in self.fields]
                    self.offset = f.tell()
                f.seek(self.offset)
                while True:
                    line = f.readline()
                    if not line.endswith(b"\n"):
                        return
                    try:
                        stamp = int(line.split(b",", 1)[0])
                    except ValueError:
                        self.offset = f.tell()
                        continue
                    if stamp > ns:
                        return
                    self.offset = f.tell()
                    if stamp == ns:
                        vals = line.split(b",", max(self.cols) + 1)
                        v = tuple(float(vals[c]) for c in self.cols)
                        if all(isfinite(x) and x >= 0 for x in v):
                            return v
                        return
        except (OSError, ValueError, IndexError):
            return


class Cadence:
    """Use past local uncertainty for short-term degradation, place checks for drift."""

    def __init__(self, data=None):
        self.cov = self.rows = None
        if data is not None:
            self.cov = AtStamp(data / "states.csv", [f"P{i}_{i}" for i in range(6)])
            self.rows = AtStamp(data.parent / "replay/residual_sources.csv", ["lidar_rows"])
        self.sigmas = deque(maxlen=WINDOW)
        self.counts = deque(maxlen=WINDOW)
        self.previous = None
        self.clear()

    def clear(self):
        self.misses = self.weak = 0
        self.weak_until = self.burst_until = self.rearm = 0
        self.burst_start = self.outer = None
        self.burst_mode = None

    def boost(self, stamp, mode):
        if stamp < self.rearm:
            return
        if self.burst_start is None:
            self.burst_start = stamp
        self.burst_mode = mode
        self.burst_until = min(stamp + HOLD_NS, self.burst_start + MAX_BURST_NS)

    def period(self, stamp, good, nearby, outer=None):
        if self.previous is not None and stamp - self.previous > MAX_GAP_NS:
            self.clear()
            self.counts.clear()
            self.sigmas.clear()
        self.previous = stamp
        p = self.cov.get(stamp) if self.cov else None
        r = self.rows.get(stamp) if self.rows else None
        sigma = rows = sigma_ratio = row_ratio = None
        # RMS standard deviations are invariant to a rotation of the local frame.
        if p:
            sigma = (sqrt(sum(p[:3]) / 3), sqrt(sum(p[3:]) / 3))
            if min(sigma) > 0:
                if len(self.sigmas) >= WARMUP:
                    sigma_ratio = max(x / median(hist) for x, hist in zip(sigma, zip(*self.sigmas)))
                self.sigmas.append(sigma)
        if r:
            rows = int(r[0])
            if len(self.counts) >= WARMUP:
                ref = median(self.counts)
                if ref > 0:
                    row_ratio = rows / ref
            self.counts.append(rows)
        # A scan can lack planes for re-registration while the front end
        # still has ample constraints. In that case keep the ordinary clock.
        bad = (sigma_ratio is not None and sigma_ratio >= SIGMA_RATIO) or (
            row_ratio is not None and row_ratio <= ROW_RATIO
        )
        self.weak = self.weak + 1 if bad else 0
        if self.weak >= STREAK:
            self.weak_until = stamp + HOLD_NS
        if self.burst_start is not None and stamp >= self.burst_until:
            if self.burst_until == self.burst_start + MAX_BURST_NS:
                self.rearm = self.burst_until + REARM_NS
            self.burst_start = None
            self.burst_until = 0
        # A healthy local estimate can still drift past the 5 m place radius.
        if good and outer is not None and self.outer is not None and outer < self.outer:
            self.boost(stamp, "approach")
        self.outer = outer
        if stamp < self.burst_until:
            mode, period = self.burst_mode, BURST_NS
        elif stamp < self.weak_until:
            mode, period = "weak", WEAK_NS
        elif (
            not nearby
            and good
            and not bad
            and sigma_ratio is not None
            and row_ratio is not None
            and not self.misses
            and outer is None
        ):
            mode, period = "stable", STABLE_NS
        else:
            mode, period = "normal", PERIOD_NS
        self.audit = dict(
            outer_m=outer,
            search_mode=mode,
            period_s=period / NS,
            scan_good=bool(good),
            local_sigma_m=sigma[0] if sigma else None,
            local_sigma_rad=sigma[1] if sigma else None,
            lidar_rows=rows,
            sigma_ratio=sigma_ratio,
            lidar_ratio=row_ratio,
            weak_streak=self.weak,
            prior_near_misses=self.misses,
        )
        return period

    def feedback(self, pairs, committed):
        # The current verification result can only affect future searches.
        if committed:
            self.clear()
            return
        local = [r for r in pairs if r["source"] == "near"]
        failed = (
            len(local) >= 2
            and self.audit["scan_good"]
            and all(r["reason"] == "forward_coarse" for r in local)
        )
        self.misses = self.misses + 1 if failed else 0
        if self.misses >= STREAK:
            self.boost(self.previous, "near_conflict")
