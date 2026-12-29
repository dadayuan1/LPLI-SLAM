"""Feed the one-way verifier from the frontend's active ikd-tree.
All points and anchor poses used for NN search live in raw ESIKF odometry.
Do not substitute graph/world or BA-published poses for these anchors.
"""

import copy
import ctypes as ct
import json
import os
import socket
import struct
from pathlib import Path
from time import perf_counter as now
from time import sleep

import numpy as np
from scipy.spatial.transform import Rotation

from lvi_loop._native import load_library
from lvi_loop.laser.retrieval import act, inv

api = load_library("equations")
P = ct.c_void_p
api.planes.argtypes = [P, ct.c_int, P]
api.planes.restype = None
api.system6.argtypes = [P, ct.c_int] + [P] * 7
api.system6.restype = ct.c_int
header = struct.Struct("=iiqqdd")


class Endpoint:
    def __init__(self, path):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(5)
        for _ in range(500):
            try:
                self.sock.connect(path)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                sleep(0.01)
        else:
            raise RuntimeError("FAST-LIO tree endpoint unavailable")
        self.count = 0
        self.reads = 0
        self.wait = 0.0
        self.busy = 0.0
        self.last = 0
        self.epochs = set()
        self.metrics = []

    def read(self, buf):
        p = memoryview(buf).cast("B")
        while len(p):
            n = self.sock.recv_into(p)
            if not n:
                raise ConnectionError("FAST-LIO endpoint closed")
            p = p[n:]

    def reply(self):
        x = bytearray(header.size)
        self.read(x)
        return header.unpack(x)

    def scan(self, stamp):
        for _ in range(300):
            self.sock.sendall(struct.pack("=iiq", 1, 0, stamp))
            status, n, _, key, _, _ = self.reply()
            if status == -1:
                sleep(0.001)
                continue
            if status or not 0 < n <= 50000 or abs(key - stamp) > 2000:
                raise ValueError("missing native scan")
            T = np.empty((4, 4), float)
            raw = np.empty((n, 3), "f")
            self.read(T)
            self.read(raw)
            assert np.isfinite(T).all() and np.isfinite(raw).all()
            return T, raw
        raise RuntimeError(f"Cannot pair native scan {stamp}")

    def query(self, w, reuse=False):

        return self.request(w, reuse, 4)

    def request(self, w, reuse, mode):
        assert w.flags.c_contiguous and w.dtype == np.float32 and w.shape[1] == 3
        self.sock.sendall(struct.pack("=iiq", mode + int(reuse), len(w), 0))
        self.sock.sendall(memoryview(w).cast("B"))
        status, n, version, key, wait, busy = self.reply()
        if status or n != len(w):
            raise ValueError("map changed repeatedly during query")
        buf = bytearray(32)
        self.read(buf)
        reused, chunks, retries, workers = struct.unpack("=qqqq", buf)
        self.metrics.append((n, reused, chunks, retries, workers, busy, wait))
        nn = np.empty((n, 6) if mode == 4 else (n, 5, 4), "f")
        self.read(nn)
        self.count += 1
        self.reads += n
        self.wait += wait
        self.busy += busy
        self.last = key
        self.epochs.add(version)
        return nn


def planes(nn):
    if nn.ndim == 2:
        assert nn.shape[1] == 6 and nn.dtype == np.float32
        return nn
    f = np.empty((len(nn), 6), "f")
    api.planes(nn.ctypes.data, len(nn), f.ctypes.data)
    return f


def held_result(endpoint, ta, held, z, metric):
    p = act(z, held)
    if metric:
        p = p[np.linalg.norm(p, axis=1) < 13.0]
    if not len(p):
        return None if metric else 0.10
    w = np.ascontiguousarray(act(ta, p), "f")
    a = planes(endpoint.query(w))
    raw = a[:, [0, 1, 2, 3, 5]]
    lim = 0.25 if metric else 0.30
    keep = raw[:, 4] <= lim**2
    coeff = raw[keep, :4].astype(float)
    r = abs(np.einsum("ij,ij->i", w[keep].astype(float), coeff[:, :3]) + coeff[:, 3])
    if not metric:
        loss = np.full(len(p), 0.10)
        loss[keep] = np.minimum(0.10, r)
        return float(loss.mean())
    if len(p) < 35 or len(r) < 30:
        return None
    good = r < 0.06
    support = int(good.sum())
    cov = support / len(p)
    med = float(np.median(r))
    if support < 30 or cov < 0.25 or med > 0.025:
        return None
    p = p[keep][good]
    n = coeff[good, :3] @ ta[:3, :3]
    cells = np.floor(p).astype(int)
    cid = (cells[:, 0] + 13) * 676 + (cells[:, 1] + 13) * 26 + cells[:, 2] + 13
    size = np.bincount(cid)
    occupied = np.count_nonzero(size)
    if occupied < 8:
        return None
    J = np.c_[n, np.cross(p, n)]
    H = J.T @ (J * (1.0 / size[cid, None])) / 0.05**2
    diag = np.maximum(np.diag(H), 1e-9) ** -0.5
    lam = np.linalg.eigvalsh(diag[:, None] * H * diag)
    if lam[0] < 0.008 * lam[-1]:
        return None
    return med, cov, H, support, occupied


def evidence(check, line, diag):
    if line["line_status"] == "conflicts":
        return "line_conflict"
    if check["accepted_visual"]:
        return "visual"
    if check["held_matches"] >= 6:
        return "visual_conflict"
    if line["line_status"] == "supports":
        return "lines"
    return "insufficient"


class FixedPlanes:
    """An immutable point/plane association owned by one (history,query) pair.
    Keep every original validation sample in the denominator. Invalid matches
    always contribute 0.10 m, including during graph re-evaluation.
    """

    __slots__ = ("ta", "points", "coef", "key", "count", "version", "stamp", "token")

    def __init__(self, endpoint, a, b, z):
        from hashlib import blake2s

        self.key = (a.kid, b.kid)
        self.ta = a.reference.copy()
        held = b.hold[:: max(1, len(b.hold) // 1200)]
        self.count = len(held)
        if self.count:
            w = np.ascontiguousarray(act(self.ta, act(z, held)), "f")
            f = planes(endpoint.query(w))
            keep = f[:, 5] <= 0.30**2
            self.points = held[keep].copy()
            self.coef = f[keep, :4].astype(float)
        else:
            self.points = np.empty((0, 3))
            self.coef = np.empty((0, 4))
        self.version = endpoint.last
        self.stamp = b.stamp
        h = blake2s(digest_size=10)
        for x in self.ta, self.points, self.coef:
            x.setflags(write=False)
            h.update(x.tobytes())
        self.token = h.hexdigest()

    def evaluate(self, z):
        if not self.count:
            return 0.10
        w = np.ascontiguousarray(act(self.ta, act(z, self.points)), "f")
        r = np.abs(np.einsum("ij,ij->i", w.astype(float), self.coef[:, :3]) + self.coef[:, 3])
        return float((np.minimum(r, 0.10).sum() + 0.10 * (self.count - len(r))) / self.count)


MAX_SEARCH_ROUNDS = 2


class Adapter:
    def __init__(self, bl, dest, endpoint=None):
        self.bl = np.array(bl)
        self.dest = Path(dest)
        if endpoint is None and not os.environ.get("LVI_FRONT_TREE_SOCKET"):
            raise ValueError("Set LVI_FRONT_TREE_SOCKET or supply a tree endpoint")
        self.endpoint = endpoint or Endpoint(os.environ["LVI_FRONT_TREE_SOCKET"])
        self.fits = open(self.dest / "fits.jsonl", "w", buffering=1)
        self.records = 0
        self.native = {}
        self.row = {}
        self.pnp_only = True

    def sample(self, stamp):
        T, scan = self.endpoint.scan(stamp)
        self.native[stamp] = T
        return scan @ self.bl[:3, :3].T + self.bl[:3, 3]

    def close(self):
        self.fits.close()
        e = self.endpoint
        (self.dest / "input_proof.json").write_text(
            json.dumps(
                dict(
                    scans=len(self.native),
                    registration_calls=self.records,
                    front_reused=True,
                    source="FAST-LIO downsampled scan",
                    map="live scan_five, no time selection",
                    batches=e.count,
                    queries=e.reads,
                    busy_ms=e.busy,
                    wait_ms=e.wait,
                    pnp_only=self.pnp_only,
                    verification="postfit_planes_fixed_through_graph",
                ),
                indent=2,
            )
        )
        e.sock.close()

    def register(self, a, b, seed):
        if (
            not self.row.get("pnp_passed")
            or self.row.get("seed") != "pnp"
            or not self.row.get("consistency", {}).get("pass_gate")
            or (self.row.get("i"), self.row.get("j")) != (a.kid, b.kid)
            or not np.array_equal(self.row.get("pnp_Z"), seed)
        ):
            raise ValueError("Tree registration requires this pair’s validated metric PnP pose")
        t = now()
        e = self.endpoint
        e.epochs.clear()
        e.metrics.clear()

        d = dict(
            i=a.kid,
            j=b.kid,
            path="oneway",
            fit_seed="full_pnp" if self.row["pnp_source"] == "full" else "pnp",
            nearest_ms=0.0,
            build_ms=0.0,
            read_ms=0.0,
            plane_ms=0.0,
            system_ms=0.0,
            warp_ms=0.0,
            step_ms=0.0,
            holdout_ms=0.0,
        )
        initial = (e.count, e.reads, e.wait, e.busy)

        def result(reason, fit=None, anchor=a):
            d.update(
                reason=reason,
                reg_wall_ms=1000 * (now() - t),
                batches=e.count - initial[0],
                queries=e.reads - initial[1],
                lock_ms=e.wait - initial[2],
                tree_ms=e.busy - initial[3],
                versions=len(e.epochs),
                map_stamp=e.last,
            )
            self.records += 1
            d["port_batches"] = e.metrics.copy()
            self.fits.write(json.dumps(d) + "\n")
            return anchor, b, fit, dict(d)

        ta = self.native[a.stamp]
        d["read_ms"] = 1000 * (now() - t)
        if not hasattr(b, "training"):
            p = b.scan.train
            b.training = p[np.linalg.norm(p, axis=1) < 13.0]
            b.lidar = (b.training - self.bl[:3, 3]) @ self.bl[:3, :3]
        src = b.training
        n = len(src)
        d["train_n"] = n
        if n < 50:
            return result("forward_coarse")
        T = ta @ seed
        sq = np.ascontiguousarray(np.sum(b.lidar**2, axis=1))
        if np.any(sq == 0):
            return result("forward_coarse")
        gate = np.sqrt(np.sqrt(sq)) / 9
        sr = b.lidar @ self.bl[:3, :3].T
        H = np.empty((6, 6))
        rhs = np.empty(6)
        # A fitted plane is constant while its neighbours are fixed. Its
        # distance, Jacobian, gates, incidence and weight still change with T.
        refresh = True
        d.update(refresh_steps=[], reuse_steps=0)
        for i in range(10):
            d["steps"] = i + 1
            s0 = now()
            p = np.ascontiguousarray(src @ T[:3, :3].T)
            w = np.ascontiguousarray(p + T[:3, 3], "f")
            ray = np.ascontiguousarray(sr @ T[:3, :3].T)
            s1 = now()
            # Keep V37's refresh requests until the search budget is exhausted.
            # Recompute residuals and weights even when using fixed neighbours.
            fresh = (refresh or i == 9) and len(d["refresh_steps"]) < MAX_SEARCH_ROUNDS
            if fresh:
                nn = e.query(w, reuse=i > 0)
                s2 = now()
                f = planes(nn)
                s3 = now()
                d["refresh_steps"].append(i + 1)
            else:
                s2 = s3 = s1
                d["reuse_steps"] += 1
            count = api.system6(
                w.ctypes.data,
                n,
                f.ctypes.data,
                p.ctypes.data,
                ray.ctypes.data,
                sq.ctypes.data,
                gate.ctypes.data,
                H.ctypes.data,
                rhs.ctypes.data,
            )
            s4 = now()
            d["support_final"] = count
            d["warp_ms"] += 1000 * (s1 - s0)
            d["nearest_ms"] += 1000 * (s2 - s1)
            d["plane_ms"] += 1000 * (s3 - s2)
            d["system_ms"] += 1000 * (s4 - s3)
            if count < 50:
                if fresh or len(d["refresh_steps"]) >= MAX_SEARCH_ROUNDS:
                    return result("forward_coarse")
                # Only reject support on a fresh search.
                refresh = True
                continue
            try:
                step = np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                return result("forward_coarse")
            if not np.isfinite(step).all():
                return result("forward_fine")
            T[:3, 3] += step[:3]
            T[:3, :3] = Rotation.from_rotvec(step[3:]).as_matrix() @ T[:3, :3]
            d["step_ms"] += 1000 * (now() - s4)
            small = np.linalg.norm(step[:3]) < 1e-4 and np.linalg.norm(step[3:]) < 1e-4
            if small and i > 0 and (fresh or len(d["refresh_steps"]) == MAX_SEARCH_ROUNDS):
                break
            refresh = small
        assert 1 <= len(d["refresh_steps"]) <= MAX_SEARCH_ROUNDS
        assert d["refresh_steps"][-1] == d["steps"] or len(d["refresh_steps"]) == MAX_SEARCH_ROUNDS
        z = inv(ta) @ T
        d.update(measured_Z=z.tolist(), solve_ms=1000 * (now() - t))
        s = now()
        x = held_result(e, ta, b.hold, z, True)
        d["holdout_ms"] = 1000 * (now() - s)
        if x is None:
            return result("unused_returns_or_weak_geometry")
        med, cov, H, num, occ = x
        d.update(median_m=med, coverage=cov, support_forward=num, cells_forward=occ)
        anchor = copy.copy(a)
        anchor.reference = ta
        return result("geometric_support", dict(Z=z, hessian=H, source="laser", **d), anchor)

    def freeze(self, a, b, z, row):
        # register() returns a fresh shallow copy of the historical anchor.
        # The live KF and the mutable ikd-tree are never used as the cache.
        st = now()
        a.fixed = f = FixedPlanes(self.endpoint, a, b, z)
        row.update(
            planes_token=f.token,
            plane_stamp_ns=f.version,
            held_total=f.count,
            held_valid=len(f.coef),
            freeze_ms=1000 * (now() - st),
        )

    def loss(self, a, b, z):
        if a.fixed.key != (a.kid, b.kid) or a.fixed.stamp != b.stamp:
            raise RuntimeError("fixed validation support does not belong to this pair")
        return a.fixed.evaluate(z)


def bind(sl, bl, dest, endpoint=None):
    """Bind a single frontend for this process before constructing SingleLoop."""
    a = Adapter(bl, dest, endpoint)
    sl.SingleLoop.unidirectional_registration = True
    sl.register = a.register
    sl.bidirectional_loss = a.loss
    sl.evidence = evidence
    sl.tree_port = a
    return a
