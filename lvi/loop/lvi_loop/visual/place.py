"""Causal visual place retrieval using the frozen ORB vocabulary and metric PnP verification."""

import ctypes as ct
import json
import os
import sqlite3
import struct
import weakref
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial import cKDTree

from lvi_loop._native import load_library
from lvi_loop.probe_clock import mark as _tm

VOCAB = os.environ.get("LVI_ORB_VOCAB")


def inv(T):
    M = np.eye(4)
    M[:3, :3] = T[:3, :3].T
    M[:3, 3] = -M[:3, :3] @ T[:3, 3]
    return M


def transform(T, p):
    return p @ T[:3, :3].T + T[:3, 3]


def project(K, p):
    return (p[:, :2] / np.maximum(p[:, 2, None], 1e-5)) * np.diag(K)[:2] + K[:2, 2]


class BagImages:
    """Read the same rectified mono8 /hilti/image exposure entering the frontend."""

    def __init__(self, path):
        path = Path(path)
        if path.is_dir():
            path = path / "full.db3" if (path / "full.db3").is_file() else next(path.glob("*.db3"))
        self.db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
        row = self.db.execute("select id,type from topics where name='/hilti/image'").fetchone()
        if not row or row[1] != "sensor_msgs/msg/Image":
            raise ValueError("Missing mono Image channel")
        self.topic = row[0]

    def read(self, stamp):
        rows = self.db.execute(
            "select timestamp,data from messages where topic_id=? and timestamp between ? and ?",
            (self.topic, int(stamp) - 2000, int(stamp) + 2000),
        ).fetchall()
        if len(rows) != 1:
            raise ValueError(f"Image watermark ambiguous or absent at {stamp}")
        ts, buf = rows[0]
        if buf[:2] != b"\x00\x01":
            raise ValueError("Expected ROS2 little-endian CDR")
        d = memoryview(buf)[4:]

        def u32(off):
            return struct.unpack_from("<I", d, off)[0]

        def align(off):
            return (off + 3) & ~3

        seconds, nanos = struct.unpack_from("<II", d)
        if abs(seconds * 10**9 + nanos - int(ts)) > 2000:
            raise ValueError("Image clock mismatch")
        off = align(12 + u32(8))
        h, w, n = struct.unpack_from("<III", d, off)
        enc = bytes(d[off + 12 : off + 12 + n - 1])
        if enc != b"mono8":
            raise ValueError(f"Expected mono8; got {enc}")
        off = align(off + 12 + n + 1)
        step, length = struct.unpack_from("<II", d, off)
        if length != step * h or step < w:
            raise ValueError("Invalid scanline size")
        return np.frombuffer(d[off + 8 : off + 8 + length], dtype=np.uint8).reshape(h, step)[:, :w]

    def close(self):
        self.db.close()


class DescriptorEngine:
    def __init__(self, vocab):
        if not vocab or not Path(vocab).is_file():
            raise FileNotFoundError(
                "Provide frontend BoW or set LVI_ORB_VOCAB to a TF-IDF/L1 vocabulary"
            )
        self.lib = load_library("orb")
        self.lib.visual_open.argtypes = [ct.c_char_p]
        self.lib.visual_open.restype = ct.c_void_p
        self.lib.visual_close.argtypes = [ct.c_void_p]
        ptr = ct.c_void_p
        self.lib.visual_extract.argtypes = [
            ptr,
            ptr,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ptr,
            ptr,
            ptr,
            ptr,
            ct.POINTER(ct.c_int),
        ]
        self.lib.visual_extract.restype = ct.c_int
        self.handle = self.lib.visual_open(str(vocab).encode())
        if not self.handle:
            raise RuntimeError("Failed to open TF-IDF/L1 ORB vocabulary.")

    def extract(self, im):
        im = np.ascontiguousarray(im, dtype="u1")
        cap = 2000
        xy = np.empty((cap, 2), dtype="f4")
        desc = np.empty((cap, 32), dtype="u1")
        words = np.empty(cap, dtype=np.uint32)
        w = np.empty(cap, dtype=float)
        nw = ct.c_int()
        n = self.lib.visual_extract(
            self.handle,
            im.ctypes.data,
            *im.shape,
            cap,
            xy.ctypes.data,
            desc.ctypes.data,
            words.ctypes.data,
            w.ctypes.data,
            ct.byref(nw),
        )
        if n < 0:
            raise RuntimeError("Failed to compute native ORB descriptors")
        return xy[:n].copy(), desc[:n].copy(), words[: nw.value].copy(), w[: nw.value].copy()

    def close(self):
        if self.handle:
            self.lib.visual_close(self.handle)
        self.handle = None


class ObservedDepths:
    """Append-only metric point depths and pixels, no world poses or landmark geometry."""

    def __init__(self, directory):
        self.path = Path(directory)
        self.offset = {}
        self.headers = {}
        self.rows = defaultdict(dict)
        self.depth = defaultdict(dict)

    def _read(self, table, names, kf, target):
        p = self.path / (table + ".csv")
        if not p.exists():
            return
        with p.open("rb") as f:
            if table not in self.headers:
                first = f.readline()
                if not first.endswith(b"\n"):
                    return
                fields = first.decode().strip().split(",")
                self.headers[table] = [fields.index(c) for c in ("kf_id", "point_id", *names)]
                self.offset[table] = f.tell()
            f.seek(self.offset[table])
            idx = self.headers[table]
            while True:
                row = f.readline()
                if not row.endswith(b"\n"):
                    break
                parts = row.strip().split(b",")
                k = int(parts[idx[0]])
                if k > kf:
                    break
                self.offset[table] = f.tell()
                if k < kf:
                    continue
                j = int(parts[idx[1]])
                target[k][j] = tuple(float(parts[i]) for i in idx[2:])

    def pop(self, kf):
        self._read("point_observations", ["u", "v"], kf, self.rows)
        self._read("point_depths", ["z"], kf, self.depth)
        pixels = self.rows.pop(kf, {})
        depths = self.depth.pop(kf, {})
        return np.asarray(
            [(*pixels[j], *depths[j]) for j in depths.keys() & pixels.keys()], dtype=float
        ).reshape(-1, 3)


@dataclass
class Features:
    kf_id: int
    stamp_ns: int
    K: np.ndarray
    xy: np.ndarray
    descriptors: np.ndarray
    metric: np.ndarray
    words: np.ndarray
    weights: np.ndarray
    w: int
    h: int
    nodes: np.ndarray | None = None

    @cached_property
    def node_order(self):
        return np.argsort(self.nodes, kind="stable").astype(np.uint32)


@lru_cache(maxsize=1)
def _node_kernel():
    lib = load_library("node_match")
    f = lib.orb_node_pairs
    ptr = ct.c_void_p
    f.argtypes = [ct.c_int, ptr, ptr, ptr] * 2 + [ptr, ptr]
    f.restype = ct.c_int
    return f


def _match_nodes(a, b):
    # Prepared features are immutable for the lifetime of a keyframe.
    args = []
    for f in (a, b):
        n = len(f.xy)
        d, ids, index = f.descriptors, f.nodes, f.node_order
        if (
            d.shape != (n, 32)
            or d.dtype != np.uint8
            or ids.shape != (n,)
            or ids.dtype != np.uint32
            or index.shape != (n,)
            or index.dtype != np.uint32
            or n > 50000
            or not all(v.flags.c_contiguous and v.flags.aligned for v in (d, ids, index))
        ):
            raise ValueError("Invalid ORB node data")
        args.extend((n, d.ctypes.data, ids.ctypes.data, index.ctypes.data))
    pairs = np.empty((min(len(a.xy), len(b.xy)), 2), dtype=np.int32)
    stat = np.zeros(2, dtype=np.uint64)
    n = _node_kernel()(*args, pairs.ctypes.data, stat.ctypes.data)
    if n < 0:
        raise RuntimeError(f"ORB node matching failed ({n})")
    return pairs[:n].astype(np.intp), int(stat[0]), int(stat[1])


@lru_cache(maxsize=1)
def _full_kernel():
    f = load_library("orb_full").orb_full_pairs
    ptr = ct.c_void_p
    f.argtypes = [ct.c_int, ptr] * 2 + [ptr, ptr]
    f.restype = ct.c_int
    return f


def _match_full(a, b):
    # Exactly the same bidirectional ratio test as one shared vocabulary
    # node, but without materializing fake IDs and permutations.
    args = []
    for frame in (a, b):
        n = len(frame.xy)
        d = frame.descriptors
        if (
            d.shape != (n, 32)
            or d.dtype != np.uint8
            or n > 50000
            or not d.flags.c_contiguous
            or not d.flags.aligned
        ):
            raise ValueError("Invalid dense ORB descriptors")
        args.extend((n, d.ctypes.data))
    pairs = np.empty((min(len(a.xy), len(b.xy)), 2), dtype=np.int32)
    stat = np.zeros(2, dtype=np.uint64)
    count = _full_kernel()(*args, pairs.ctypes.data, stat.ctypes.data)
    if count < 0:
        raise RuntimeError(f"Dense matching failed ({count})")
    return pairs[:count].astype(np.intp), int(stat[0]), int(stat[1])


class _BowIndex:
    """Native L1 histogram intersection index, owned by one VisualPlace."""

    def __init__(self):
        ptr, size = ct.c_void_p, ct.c_size_t
        try:
            lib = load_library("postings")
            lib.bow_create.argtypes = []
            lib.bow_create.restype = ptr
            lib.bow_destroy.argtypes = [ptr]
            lib.bow_destroy.restype = None
            lib.bow_add.argtypes = [ptr, ct.c_int64, size, ptr, ptr]
            lib.bow_add.restype = ct.c_int
            lib.bow_query.argtypes = [ptr, size, ptr, ptr, size, ptr, size, ptr, ptr]
            lib.bow_query.restype = ct.c_ssize_t
        except (OSError, AttributeError) as exc:
            raise RuntimeError(
                "Cannot load native BoW index. Build with -DLVI_BACKEND=ON or set LVI_BOW_BACKEND=python"
            ) from exc
        self.lib = lib
        self.handle = lib.bow_create()
        if not self.handle:
            raise MemoryError("Failed to create native BoW index")
        self.close = weakref.finalize(self, lib.bow_destroy, self.handle)

    def _arrays(self, feature):
        if not self.close.alive:
            raise RuntimeError("BoW index is closed")
        # Snapshot fields are strided views into an interleaved wire record.
        words = np.require(feature.words, np.uint32, ["C", "A"])
        weights = np.require(feature.weights, np.float64, ["C", "A"])
        if words.ndim != 1 or words.shape != weights.shape:
            raise ValueError("Malformed BoW arrays")
        return words, weights

    def add(self, feature):
        words, weights = self._arrays(feature)
        rc = self.lib.bow_add(
            self.handle, feature.kf_id, len(words), words.ctypes.data, weights.ctypes.data
        )
        if rc == -2:
            raise ValueError("Keyframe already indexed")
        if rc:
            raise MemoryError("Failed to append to native BoW index")

    def query(self, feature, eligible_ids, limit):
        words, weights = self._arrays(feature)
        allowed = np.fromiter(eligible_ids, dtype=np.int64)
        if not len(allowed) or not len(words) or limit == 0:
            return []
        cap = len(allowed) if limit is None or limit < 0 else min(limit, len(allowed))
        ids = np.empty(cap, dtype=np.int64)
        scores = np.empty(cap, dtype=np.float64)
        n = self.lib.bow_query(
            self.handle,
            len(words),
            words.ctypes.data,
            weights.ctypes.data,
            len(allowed),
            allowed.ctypes.data,
            cap,
            ids.ctypes.data,
            scores.ctypes.data,
        )
        if n < 0:
            raise MemoryError("Failed to query native BoW index")
        return list(zip(ids[:n].tolist(), scores[:n].tolist()))[:limit]


class VisualPlace:
    # Older offline studies construct an in-memory postings fixture via __new__.
    _index = None
    rotation_mode = "free"
    local_rotation = None

    def __init__(self, trial_or_bag_path, T_BC, vocab=VOCAB, image_provider=None):
        self.rotation_mode = os.environ.get("LVI_PNP_ROTATION_PRIOR", "free")
        if self.rotation_mode not in ("free", "fixed", "adaptive"):
            raise ValueError("LVI_PNP_ROTATION_PRIOR must be free, fixed or adaptive")
        path = Path(trial_or_bag_path)
        self.depth = None
        if (path / "manifest.json").exists():
            cfg = json.loads((path / "manifest.json").read_text())
            self.depth = ObservedDepths(Path(cfg["output"]) / "data")
            if image_provider is None:
                path = Path(cfg["replay_bag"])
        self.images = BagImages(path) if image_provider is None else image_provider
        cv2.setNumThreads(1)
        self.vocab = vocab
        self.extractor = None  # Only archive replay without a front end needs the dictionary.
        self.Tbc = np.array(T_BC, dtype=float).reshape(4, 4)
        self.Tcb = inv(self.Tbc)
        self.frames = {}
        backend = os.environ.get("LVI_BOW_BACKEND", "native")
        if backend not in ("native", "python"):
            raise ValueError("LVI_BOW_BACKEND must be native or python")
        self._index = _BowIndex() if backend == "native" else None
        if self._index is None:
            self.entries = defaultdict(list)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.matcher = os.environ.get("LVI_ORB_MATCH", "hybrid")
        if self.matcher not in ("hybrid", "nodes", "bf"):
            raise ValueError("LVI_ORB_MATCH must be hybrid, nodes or bf")
        self.pair_cache = {}

    def prepare(self, kf_id, stamp_ns, K, scan_body, depth_samples=None, orb=None):
        K = np.array(K, dtype=float)
        if K.size == 4:
            fx, fy, cx, cy = K.ravel()
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        if K.shape != (3, 3):
            raise ValueError("Expected 3x3 K or (fx,fy,cx,cy)")
        im = self.images.read(stamp_ns)
        h, w = im.shape
        nodes = None
        if orb is None:
            if self.extractor is None:
                self.extractor = DescriptorEngine(self.vocab)
            xy, desc, words, weights = self.extractor.extract(im)
        else:
            if orb.kf_id != kf_id or abs(orb.stamp_ns - stamp_ns) > 2000:
                raise ValueError("Wrong keyframe supplied to visual place recognition")
            # Mono ExtractORB(0,1000) writes in reverse for images within that band.
            # Restore legacy loop RANSAC order only here, never change native feature IDs.
            order = slice(None, None, -1) if w <= 1000 else slice(None)
            # A strided view into a .bow packet pins every field, including
            # the original descriptors. Own only the compact index payload.
            xy = orb.xy[order].copy(order="C")
            desc = orb.desc[order].copy(order="C")
            words, weights = orb.words.copy(), orb.weights.copy()
            _tm("reorder")
            if getattr(orb, "nodes", None) is not None:
                nodes = np.array(orb.nodes[order], dtype=np.uint32, order="C", copy=True)
                if nodes.shape != (len(xy),):
                    raise ValueError("Wrong feature-node count")
        z = np.full(len(xy), np.nan)
        if scan_body is not None and len(xy):
            points = transform(self.Tcb, np.asarray(scan_body).reshape(-1, 3))
            points = points[np.isfinite(points).all(1) & (points[:, 2] > 0.25)]
            uv = project(K, points)
            valid = np.all((uv >= 0) & (uv < [w, h]), axis=1)
            uv = uv[valid]
            points = points[valid]
            if len(uv) >= 3:
                d, j = cKDTree(uv).query(xy, k=3)
                close = d[:, 0] <= 2.0
                support = (d[:, -1] <= 6.0) & (np.ptp(points[j, 2], axis=1) <= 0.08)
                z[support] = np.median(points[j[support], 2], axis=1)
                z[close] = points[j[close, 0], 2]
        _tm("point_scan")
        if depth_samples is None and self.depth is not None:
            depth_samples = self.depth.pop(kf_id)
        if depth_samples is not None and len(depth_samples) and len(xy):
            depth = np.array(depth_samples, dtype=float).reshape(-1, 3)
            depth = depth[np.isfinite(depth).all(1) & (depth[:, 2] > 0.25)]
            if len(depth):
                d, j = cKDTree(depth[:, :2]).query(xy)
                z[d <= 0.75] = depth[j[d <= 0.75], 2]
        metric = np.c_[(xy - K[:2, 2]) / np.diag(K)[:2], np.ones(len(xy))] * z[:, None]
        return Features(int(kf_id), int(stamp_ns), K, xy, desc, metric, words, weights, w, h, nodes)

    def query(self, feature, eligible_ids, limit=5):
        if self._index is not None:
            return self._index.query(feature, eligible_ids, limit)
        allowed = set(eligible_ids)
        scores = defaultdict(float)
        # The distributed vocabulary uses normalized TF-IDF and L1 scoring.
        # Histogram intersection equals 1 - 0.5 * L1 for normalized vectors.
        for word, weight in zip(feature.words, feature.weights):
            for i, w in self.entries.get(int(word), ()):
                if i in allowed:
                    scores[i] += min(weight, w)
        return sorted(scores.items(), key=lambda v: (-v[1], v[0]))[:limit]

    def add(self, feature):
        if feature.kf_id in self.frames:
            raise ValueError("Keyframe already indexed")
        if self._index is not None:
            self._index.add(feature)
        else:
            for word, w in zip(feature.words, feature.weights):
                self.entries[int(word)].append((feature.kf_id, float(w)))
        self.frames[feature.kf_id] = feature

    def matches(self, a, b):
        key = (a.kf_id, b.kf_id)
        if key in self.pair_cache:
            return self.pair_cache[key][:2]
        full = len(a.xy) * len(b.xy)
        grouped = (
            self.matcher in ("nodes", "hybrid")
            and getattr(a, "nodes", None) is not None
            and getattr(b, "nodes", None) is not None
        )
        if grouped:
            pairs, common, distances = _match_nodes(a, b)
        elif min(len(a.xy), len(b.xy)) < 2:
            pairs = np.empty((0, 2), dtype=int)
            common = distances = 0
        else:
            pairs = self.full_pairs(a, b)
            common = 0
            distances = 2 * full
        stats = dict(
            orb_backend="nodes" if grouped else "bf",
            orb_common_nodes=common,
            orb_full_pairs=full,
            orb_distances=distances,
            orb_matches=len(pairs),
        )
        self.pair_cache[key] = pairs[:, 0], pairs[:, 1], stats
        if len(self.pair_cache) > 20:
            self.pair_cache.pop(next(iter(self.pair_cache)))
        return self.pair_cache[key][:2]

    def full_pairs(self, a, b):
        def filtered(x, y):
            return {
                m.queryIdx: m.trainIdx
                for pair in self.bf.knnMatch(x, y, k=2)
                if len(pair) == 2
                for m, n in [pair]
                if m.distance <= 64 and m.distance < 0.8 * n.distance
            }

        forward = filtered(a.descriptors, b.descriptors)
        reverse = filtered(b.descriptors, a.descriptors)
        pairs = np.array(
            [(i, j) for i, j in forward.items() if reverse.get(j) == i], dtype=int
        ).reshape(-1, 2)
        return pairs

    @staticmethod
    def _held(feature, xy):
        cells = np.minimum((xy / np.array([feature.w, feature.h]) * [8, 6]).astype(int), [7, 5])
        return (cells[:, 0] + 2 * cells[:, 1]) % 4 == 0, cells[:, 1] * 8 + cells[:, 0]

    @staticmethod
    def _fit(points, pixels, K, *, return_indices=False):
        if len(points) < 12:
            return None
        cv2.setRNGSeed(831)
        ok, r, t, I = cv2.solvePnPRansac(
            points.astype("f8"),
            pixels.astype("f8"),
            K,
            None,
            iterationsCount=200,
            reprojectionError=2.75,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or I is None or len(I) < 10:
            return None
        i = I.ravel()
        if len(i) / len(points) < 0.40:
            return None
        r, t = cv2.solvePnPRefineLM(points[i], pixels[i].astype("f8"), K, None, r, t)
        T = np.eye(4)
        T[:3, :3] = cv2.Rodrigues(r)[0]
        T[:3, 3] = t.ravel()
        return T, (i if return_indices else len(i))

    def _check(self, a, b, ia, ib, T_ab):
        held, cells = self._held(b, b.xy[ib])
        ia, ib, cells = ia[held], ib[held], cells[held]
        answer = {
            "accepted_visual": False,
            "held_matches": len(ia),
            "held_metric": 0,
            "held_inliers": 0,
            "cells": 0,
            "median_px": None,
            "support_type": "none",
        }
        if len(ia) < 6:
            return answer
        T = self.Tcb @ inv(T_ab) @ self.Tbc  # old camera to query camera
        ea = a.metric[ia]
        eb = b.metric[ib]
        ka = np.isfinite(ea[:, 2])
        kb = np.isfinite(eb[:, 2])
        metric = ka | kb
        err = np.full(len(ia), np.nan)
        if ka.any():
            y = transform(T, ea[ka])
            err[ka] = np.where(
                y[:, 2] > 0.2, np.linalg.norm(project(b.K, y) - b.xy[ib[ka]], axis=1), np.inf
            )
        if kb.any():
            y = transform(inv(T), eb[kb])
            reverse = np.where(
                y[:, 2] > 0.2, np.linalg.norm(project(a.K, y) - a.xy[ia[kb]], axis=1), np.inf
            )
            err[kb] = np.fmax(err[kb], reverse)
        # Essential geometry is used as image-only corroboration of an externally
        # measured metric transform. It cannot measure translation magnitude.
        R = T[:3, :3]
        t = T[:3, 3]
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
            held_metric=int(metric.sum()),
            held_inliers=int(good.sum()),
            cells=int(len(np.unique(cells[good]))),
            median_px=float(np.median(np.where(metric, err, e))),
            support_type="metric" if (metric & good).sum() >= 4 else "epipolar",
        )
        answer["accepted_visual"] = bool(
            good.sum() >= 6 and good.mean() >= 0.65 and answer["cells"] >= 3
        )
        return answer

    def check_transform(self, past_id, feature, T_a_b):
        a = self.frames[past_id]
        ia, ib = self.matches(a, feature)
        T = np.asarray(T_a_b, dtype=float)
        if T.shape != (4, 4) or not np.isfinite(T).all():
            raise ValueError("Expected finite SE(3)")
        return dict(matches=len(ia), **self._check(a, feature, ia, ib, T))

    def verify(self, past_id, feature):
        a = self.frames[past_id]
        b = feature
        ia, ib = self.matches(a, b)
        held, _ = self._held(b, b.xy[ib])
        _tm("orb_pairs")
        answer = self._verify_pairs(a, b, ia, ib, held)
        if (a.kf_id, b.kf_id) in self.pair_cache:
            answer["orb_stats"] = self.pair_cache[a.kf_id, b.kf_id][2]
        return answer

    def full_verification(self, past_id, feature, **options):
        """Fit full descriptor matches separately, using only the configured local rotation prior."""
        a = self.frames[past_id]
        b = feature
        start = perf_counter()
        pairs, _, distances = _match_full(a, b)
        ia, ib = pairs[:, 0], pairs[:, 1]
        held, _ = self._held(b, b.xy[ib])
        match_ms = 1000 * (perf_counter() - start)
        result = self._verify_pairs(a, b, ia, ib, held, **options)
        return result, distances, match_ms, (ia, ib)

    def check_full(self, past_id, feature, pairs, T_a_b):
        ia, ib = pairs
        return dict(matches=len(ia), **self._check(self.frames[past_id], feature, ia, ib, T_a_b))

    def recheck(self, past_id, feature, T_a_b, **options):
        """Recheck one fixed registration, leaving the node match cache intact."""
        result, distances, match_ms, pairs = self.full_verification(past_id, feature, **options)
        visual = self.check_full(past_id, feature, pairs, T_a_b)
        return visual, result, distances, match_ms

    def _verify_pairs(self, a, b, ia, ib, held):
        train = ~held
        ka = train & np.isfinite(a.metric[ia, 2])
        kb = train & np.isfinite(b.metric[ib, 2])
        # Choose the better-supported training direction using only training data.
        forward = ka.sum() >= kb.sum()
        if forward:
            source, target, points, pixels = a, b, a.metric[ia[ka]], b.xy[ib[ka]]
        else:
            source, target, points, pixels = b, a, b.metric[ib[kb]], a.xy[ia[kb]]
        fit = self._fit(points, pixels, target.K, return_indices=True)
        Tcam = None
        prior_stats = None
        if fit is not None:
            T, inliers = fit
            if self.rotation_mode != "free" and self.local_rotation is not None:
                from lvi_loop.visual.rotation_prior import refine

                start = perf_counter()
                R = self.local_rotation(source.kf_id, target.kf_id)
                prior_R = self.Tcb[:3, :3] @ R @ self.Tbc[:3, :3] if R is not None else None
                T, stats = refine(
                    points[inliers],
                    pixels[inliers],
                    target.K,
                    T,
                    prior_R,
                    (target.w, target.h),
                    mode=self.rotation_mode,
                )
                prior_stats = dict(
                    stats,
                    mode=self.rotation_mode,
                    source_kf=source.kf_id,
                    target_kf=target.kf_id,
                    refine_ms=(perf_counter() - start) * 1000,
                )
            Tcam = inv(T) if forward else T
        _tm("pnp_fit")
        answer = dict(
            accepted_visual=False,
            T_a_b=None,
            matches=len(ia),
            train_metric=int(max(ka.sum(), kb.sum())),
            train_inliers=0,
            held_matches=int(held.sum()),
            held_metric=0,
            held_inliers=0,
            cells=0,
            median_px=None,
            support_type="none",
        )
        if Tcam is not None:
            T = self.Tbc @ Tcam @ self.Tcb
            answer.update(self._check(a, b, ia, ib, T), train_inliers=len(inliers))
            if prior_stats is not None:
                answer["rotation_prior"] = prior_stats
            # A PnP-only metric constraint also needs held-out metric corroboration.
            if answer["support_type"] != "metric":
                answer["accepted_visual"] = False
            if answer["accepted_visual"]:
                answer["T_a_b"] = T
        answer["reason"] = (
            "accepted"
            if answer["accepted_visual"]
            else "insufficient_metric_training"
            if max(ka.sum(), kb.sum()) < 12
            else "pnp_failed"
            if fit is None
            else "heldout_geometry"
        )
        return answer

    def close(self):
        if self._index is not None:
            self._index.close()
        if self.extractor is not None:
            self.extractor.close()
        self.images.close()
