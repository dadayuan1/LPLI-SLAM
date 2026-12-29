"""Use live, canonical world landmarks only after descriptor competition."""

import csv
import json
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from lvi_loop.memory_landmarks import _read_chunk
from lvi_loop.probe_clock import mark
from lvi_loop.visual.place import VisualPlace, inv, project, transform
from lvi_loop.visual.rotation_prior import refine


class CommittedMap:
    """Read each point/alias block once; only earlier KFs can supply XYZ."""

    widths = {"keyframes": 14, "point_observations": 10, "point_aliases": 5}

    def __init__(self, directory, *, marked=False):
        self.root = Path(directory)
        self.offsets = {}
        self.ready = self.retired = None
        self.twc, self.slots, self.links = {}, {}, {}
        self.xyz = np.empty((0, 3))
        self.last = -1
        self.pending = None
        self.uncertain = set()
        self.following = None
        self.stages = {}
        self.marked = marked
        self.removed = []

    def _read_retirements(self, row):
        # In new runs the writer flushes the matching batch before ready.
        # Do not inspect the buffered, unmarked legacy file on this path.
        if self.retired is None:
            self.retired = (self.root / "loop_retired_ids.csv").open()
        fields = self.retired.readline()
        if not fields.endswith("\n"):
            raise ValueError("Missing retirement block before KF commit")
        cols = fields.rstrip("\n").split(",")
        if cols[:4] != [row[c] for c in ("map_id", "kf_id", "stamp_ns", "stage")]:
            raise ValueError("Retirement/commit identity mismatch")
        self.removed.extend(map(int, cols[4:]))

    def _next_commit(self):
        if self.ready is None:
            self.ready = (self.root / "keyframe_ready.csv").open()
            self.records = csv.DictReader(self.ready)
        for row in self.records:
            if row["stage"] not in ("point", "line"):
                continue
            if int(row["map_id"]) != 0:
                raise ValueError("Map epoch changed")
            k = int(row["kf_id"])
            if k <= self.last:
                continue
            m = self.stages.setdefault(k, {})
            if self.marked:
                self._read_retirements(row)
            m[row["stage"]] = row
            if len(m) == 2:
                self.stages.pop(k)
                return k, {
                    key: max(int(r[key + "_end"]) for r in m.values()) for key in self.widths
                }
        raise ValueError("Missing KF commit")

    def _next_replacement(self):
        # The retirement log has no timestamps. Its replacement events have
        # exact counterparts in the watermarked alias log. Only *exclude*
        # invalidations in the uncertain interval; never use the next target.
        if self.retired is None:
            path = self.root / "landmark_retirements.csv"
            if not path.is_file():
                return None
            self.retired = path.open("rb")
            if self.retired.readline().strip() != b"map,type,id,state,replacement":
                raise ValueError("Unknown retirement schema")
        f = self.retired
        while True:
            line = f.readline()
            if not line.endswith(b"\n"):
                if line:
                    f.seek(-len(line), 1)
                return None
            m, kind, i, state, new = line.strip().split(b",")
            if m != b"0" or kind != b"point":
                continue
            if state == b"replaced":
                return int(i), int(new)
            if state != b"invalid":
                raise ValueError(state)
            self.uncertain.add(int(i))

    def _advance_aliases(self, block):
        if self.marked:
            for idx in self.removed:
                self.links.setdefault(idx, -1)
            self.removed.clear()
            for old, new in block[:, 1:3].astype(np.int64).tolist():
                self.links[old] = new
            return
        if self.following is None:
            self.following = self._next_replacement()
        for old, new in block[:, 1:3].astype(np.int64).tolist():
            if self.following != (old, new):
                raise ValueError("Replacement/alias stream mismatch")
            self.links.update(dict.fromkeys(self.uncertain, -1))
            self.uncertain.clear()
            self.links[old] = new
            self.following = self._next_replacement()

    def begin(self, kid, stamp):
        if kid <= self.last or self.pending is not None:
            raise ValueError("Out of order KF or uncommitted point observations")
        while self.last < kid:
            k, end = self._next_commit()
            if k > kid:
                raise ValueError("KF not committed")
            data = {}
            for key, width in self.widths.items():
                arr, self.offsets[key] = _read_chunk(
                    self.root / (key + ".csv"), width, self.offsets.get(key), end[key]
                )
                if len(arr) and np.any(arr[:, 0] != 0):
                    raise ValueError("Map mismatch")
                data[key] = arr
            self._advance_aliases(data["point_aliases"])
            for r in data["keyframes"]:
                pose = np.eye(4)
                pose[:3, :3] = Rotation.from_quat(r[6:10]).as_matrix()
                pose[:3, 3] = r[3:6]
                self.twc[int(r[1])] = (pose, int(r[2]))
            self.last = k
            self.pending = data["point_observations"]
            if k < kid:
                self.finish(None)
        if kid not in self.twc or abs(self.twc[kid][1] - stamp) > 2000:
            raise ValueError("Wrong camera stamp")

    def finish(self, feature):
        rows = self.pending
        self.pending = None
        if len(rows) and np.any(rows[:, 1] != self.last):
            raise ValueError("Unordered KF observation block")
        ids = rows[:, 2].astype(np.int64)
        if len(ids):
            if ids.min() < 0:
                raise ValueError("Negative ID")
            if ids.max() >= len(self.xyz):
                extended = np.full((max(4096, len(self.xyz) * 2, int(ids.max()) + 1), 3), np.nan)
                extended[: len(self.xyz)] = self.xyz
                self.xyz = extended
            self.xyz[ids] = rows[:, 6:9]
        # Only potential retrieval anchors need the ORB index -> MP links.
        if feature is not None:
            if not len(feature.xy):
                # Same fail-closed behavior as the BoW reader on a missed slot.
                self.slots[self.last] = np.empty(0, dtype=np.int64)
                return
            idx = rows[:, 9].astype(np.int64)
            if feature.w <= 1000:
                idx = len(feature.xy) - 1 - idx
            slots = np.full(len(feature.xy), -1, dtype=np.int64)
            if len(idx) and (
                idx.min() < 0
                or idx.max() >= len(slots)
                or np.max(np.abs(feature.xy[idx] - rows[:, 3:5])) > 1e-4
            ):
                raise ValueError("ORB feature order or pixel mismatch")
            slots[idx] = ids
            if np.count_nonzero(slots >= 0) != len(ids):
                raise ValueError("Duplicate ORB index")
            self.slots[self.last] = slots

    def resolve(self, m):
        for _ in range(len(self.links) + 1):
            if m < 0 or m in self.uncertain:
                return -1
            if m not in self.links:
                return m if m < len(self.xyz) else -1
            m = self.links[m]
        raise ValueError("Cyclic alias chain")

    def close(self):
        for f in (self.ready, self.retired):
            if f:
                f.close()


class WorldMPPlace(VisualPlace):
    """Node, full retry and confirmation all go through these same two hooks."""

    def __init__(self, trial, T_BC, **kwargs):
        super().__init__(trial, T_BC, **kwargs)
        self.rotation_mode = os.environ.get("LVI_PNP_ROTATION_PRIOR", "adaptive")
        cfg = json.loads((Path(trial) / "manifest.json").read_text())
        meta = cfg.get("spatial_search", {}).get("pnp", {})
        self.rotation_mode = meta.get("rotation_prior", self.rotation_mode)
        self.mp = CommittedMap(
            Path(cfg["output"]) / "data", marked=meta.get("retirements") == "kf_stage_v1"
        )
        self.lookup = {}

    def start_frame(self, kid, stamp):
        self.lookup.clear()
        self.mp.begin(kid, stamp)

    def _pool(self, a, b, ia, ib):
        # Keep the arrays alive so object identities cannot be recycled by a retry.
        key = (a.kf_id, b.kf_id, id(ia), id(ib))
        if key in self.lookup:
            return self.lookup[key][2]
        if self.mp.last != b.kf_id or a.kf_id >= b.kf_id or self.mp.pending is None:
            raise ValueError("Stale query")
        ids = np.array([self.mp.resolve(m) for m in self.mp.slots[a.kf_id][ia].tolist()], dtype=int)
        points = np.full((len(ia), 3), np.nan)
        good = ids >= 0
        points[good] = self.mp.xyz[ids[good]]
        ids[~np.isfinite(points).all(1)] = -1
        # Prefer the lower Hamming distance when two original IDs resolve to
        # one live landmark. Keep the original ordering and held-out split.
        keep = np.ones(len(ids), bool)
        ix = np.flatnonzero(ids >= 0)
        if len(np.unique(ids[ix])) < len(ix):
            best = {}
            for i in ix:
                d = cv2.norm(a.descriptors[ia[i]], b.descriptors[ib[i]], cv2.NORM_HAMMING)
                if ids[i] in best:
                    dist, prev = best[ids[i]]
                    if d >= dist:
                        keep[i] = False
                        continue
                    keep[prev] = False
                best[ids[i]] = d, i
        ans = (points, ids, keep, inv(self.mp.twc[a.kf_id][0]))
        self.lookup[key] = (ia, ib, ans)
        return ans

    def prefetch_nodes(self, k, b, pool):
        """Dispatch only OpenCV fits. All map and descriptor work stays local."""
        a = self.frames[k]
        ia, ib = self.matches(a, b)
        held, _ = self._held(b, b.xy[ib])
        stats = self.pair_cache[k, b.kf_id][2]
        done = self._verify_pairs(a, b, ia, ib, held, pool)

        def finish():
            result = done()
            result["orb_stats"] = stats
            return result

        return finish

    def _verify_pairs(self, a, b, ia, ib, held, pool=None, *, confirmation=False):
        t0 = perf_counter()
        X, ids, keep, Taw = self._pool(a, b, ia, ib)
        train = np.flatnonzero(keep & ~held & (ids >= 0))
        valid = keep & held
        check = ids[valid & (ids >= 0)]
        if len(np.unique(np.r_[ids[train], check])) != len(train) + len(check):
            raise ValueError("Duplicate or shared landmark")
        audit = {
            "duplicates": int((~keep).sum()),
            "held_2d": int((valid & (ids < 0)).sum()),
            "held_3d": len(check),
            "lookup_ms": 1000 * (perf_counter() - t0),
        }
        result = dict(
            accepted_visual=False,
            T_a_b=None,
            matches=len(ia),
            train_metric=len(train),
            train_inliers=0,
            held_matches=int(valid.sum()),
            held_metric=len(check),
            held_inliers=0,
            held_mp_inliers=None,
            cells=0,
            median_px=None,
            support_type="none",
            world_mp=audit,
        )
        # Even a perfect fit cannot pass the applicable metric holdout test
        # in these cases. Skip only the provably impossible RANSAC calls.
        if len(train) < 12:
            result["reason"] = "insufficient_metric_training"
            return (lambda: result) if pool is not None else result
        if (
            valid.sum() < 6
            or len(check) < (3 if confirmation else 4)
            or len(np.unique(self._held(b, b.xy[ib[valid]])[1])) < 3
        ):
            result["reason"] = "insufficient_holdout_support"
            return (lambda: result) if pool is not None else result
        pixels = b.xy[ib[train]]
        if pool is not None:
            future = pool.submit(self._fit, X[train], pixels, b.K, return_indices=True)
            return lambda: self._finish_fit(a, b, ia, ib, result, train, pixels, future.result())
        fit = self._fit(X[train], pixels, b.K, return_indices=True)
        return self._finish_fit(a, b, ia, ib, result, train, pixels, fit, confirmation=confirmation)

    def _finish_fit(self, a, b, ia, ib, result, train, pixels, fit, *, confirmation=False):
        mark("pnp_fit")
        if fit is None:
            result["reason"] = "pnp_failed"
            return result
        X, ids, _, Taw = self._pool(a, b, ia, ib)
        audit = result["world_mp"]
        valid_count = result["held_matches"]
        T, ix = fit
        old = self.Tbc @ Taw @ inv(T) @ self.Tcb
        # Only raw relative rotation, converted to camera B from the MP world.
        R = self.local_rotation(a.kf_id, b.kf_id)
        prior = self.Tcb[:3, :3] @ R @ self.Tbc[:3, :3] @ Taw[:3, :3]
        start = perf_counter()
        T, s = refine(X[train[ix]], pixels[ix], b.K, T, prior, (b.w, b.h), self.rotation_mode)
        result["rotation_prior"] = dict(s, refine_ms=1000 * (perf_counter() - start))
        z = self.Tbc @ Taw @ inv(T) @ self.Tcb
        result.update(
            self._check(a, b, ia, ib, z, confirmation=confirmation), train_inliers=len(ix)
        )
        result["accepted_visual"] &= result["support_type"] == "metric"
        audit.update(
            inlier_ids=ids[train[ix]].tolist(),
            inlier_pairs=(train[ix] + 1).tolist(),
            free=old.tolist(),
            estimate=z.tolist(),
            passed=result["held_inliers"],
            n=len(train),
            held=valid_count,
            cells=result["cells"],
        )
        if result["accepted_visual"]:
            result["T_a_b"] = z
        result["reason"] = "accepted" if result["accepted_visual"] else "heldout_geometry"
        return result

    def _check(self, a, b, ia, ib, T_ab, *, confirmation=False):
        # Same V24 gates. A historical MP contributes one world-to-current
        # residual. A 2D-only observation can vote for epipolar geometry only.
        X, ids, keep, Taw = self._pool(a, b, ia, ib)
        held, cells = self._held(b, b.xy[ib])
        h = held & keep
        ia, ib, cells = ia[h], ib[h], cells[h]
        metric = ids[h] >= 0
        answer = dict(
            accepted_visual=False,
            held_matches=len(ia),
            held_metric=int(metric.sum()),
            held_inliers=0,
            held_mp_inliers=None,
            cells=0,
            median_px=None,
            support_type="none",
        )
        if len(ia) < 6:
            return answer
        T = self.Tcb @ inv(T_ab) @ self.Tbc
        err = np.full(len(ia), np.nan)
        if metric.any():
            p = transform(T @ Taw, X[h][metric])
            err[metric] = np.where(
                p[:, 2] > 0.2, np.linalg.norm(project(b.K, p) - b.xy[ib[metric]], axis=1), np.inf
            )
        R, t = T[:3, :3], T[:3, 3]
        if np.linalg.norm(t) > 0.015:
            tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
            F = np.linalg.inv(b.K).T @ tx @ R @ np.linalg.inv(a.K)
            x = np.c_[a.xy[ia], np.ones(len(ia))]
            y = np.c_[b.xy[ib], np.ones(len(ib))]
            l1 = x @ F.T
            l2 = y @ F
            e = np.abs(np.einsum("ni,ni->n", y, l1)) / np.sqrt(
                np.maximum((l1[:, :2] ** 2 + l2[:, :2] ** 2).sum(1), 1e-15)
            )
        else:
            rays = np.c_[(a.xy[ia] - a.K[:2, 2]) / np.diag(a.K)[:2], np.ones(len(ia))]
            e = np.linalg.norm(project(b.K, rays @ R.T) - b.xy[ib], axis=1)
        good = (e <= 2.5) & (~metric | (err <= 3.5))
        answer.update(
            held_inliers=int(good.sum()),
            held_mp_inliers=int((metric & good).sum()),
            cells=int(len(np.unique(cells[good]))),
            median_px=float(np.median(np.where(metric, err, e))),
            support_type="metric" if (metric & good).sum() >= 4 else "epipolar",
        )
        answer["accepted_visual"] = bool(
            good.sum() >= 6 and good.mean() >= 0.65 and answer["cells"] >= 3
        )
        # Same held-out correspondences and same fit. Never refit with held-out MPs.
        if confirmation and not (answer["accepted_visual"] and answer["support_type"] == "metric"):
            cover = (e <= 2.5) & (~metric | (err <= 4.0))
            n = int(cover.sum())
            mp = int((metric & cover).sum())
            grid = len(np.unique(cells[cover]))
            answer["holdout_strict"] = [
                len(ia),
                answer["held_inliers"],
                answer["held_mp_inliers"],
                answer["cells"],
            ]
            answer["holdout_fallback"] = [len(ia), n, mp, grid]
            if n >= 6 and 100 * n >= 60 * len(ia) and mp >= 3 and grid >= 3:
                answer.update(
                    accepted_visual=True,
                    support_type="metric",
                    held_inliers=n,
                    held_mp_inliers=mp,
                    cells=grid,
                    adaptive_seed=True,
                )
        return answer

    def close(self):
        self.mp.close()
        super().close()
