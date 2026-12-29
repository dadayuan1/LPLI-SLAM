"""Gravity-leveled polar place retrieval, two-way registration and held-out metric checks."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from lvi_loop.probe_clock import mark as _tm

from .geometry import prepare_filtered
from .registration import Workspace, index

SECTORS = 72
RINGS = 20


def inv(T):
    R = T[:3, :3].T
    U = np.eye(4)
    U[:3, :3] = R
    U[:3, 3] = -R @ T[:3, 3]
    return U


def act(T, p):
    return p @ T[:3, :3].T + T[:3, 3]


def _level(T):
    # Align gravity, preserve body heading. No estimated world position is input.
    R = np.eye(3) if T is None else T[:3, :3]
    x = R[:, 0]
    if np.linalg.norm(x[:2]) < 0.05:
        yaw = np.arctan2(-R[0, 1], R[1, 1])
    else:
        yaw = np.arctan2(x[1], x[0])
    return Rotation.from_rotvec([0.0, 0.0, -yaw]).as_matrix() @ R


def _descriptor(p):
    distance = np.linalg.norm(p[:, :2], axis=1)
    ok = (distance > 0.7) & (distance < 30.0)
    x, y, z = p[ok].T
    # Narrow inner bins preserve the signature of small rooms, wider outside.
    ring = np.minimum((RINGS * np.log1p(distance[ok] / 5.0) / np.log(7.0)).astype(int), RINGS - 1)
    angle = np.arctan2(y, x) % (2 * np.pi)
    sector = np.minimum((angle * SECTORS / (2 * np.pi)).astype(int), SECTORS - 1)
    keys = ring * SECTORS + sector
    n = np.bincount(keys, minlength=RINGS * SECTORS)
    hi = np.full(len(n), -np.inf)
    lo = np.full(len(n), np.inf)
    np.maximum.at(hi, keys, np.clip(z, -4, 4))
    np.minimum.at(lo, keys, np.clip(z, -4, 4))
    used = n > 0
    descriptor = np.zeros((len(n), 3), dtype=np.float32)
    descriptor[used, 0] = 1.0
    descriptor[used, 1] = np.log1p(np.maximum(0.0, hi[used] + 2.0))
    descriptor[used, 2] = np.log1p(hi[used] - lo[used])
    C = descriptor.reshape(RINGS, SECTORS, 3)
    key = C.mean(axis=1).ravel()
    C /= max(np.linalg.norm(C), 1e-12)
    return C, key / max(np.linalg.norm(key), 1e-12)


class LaserScan:
    def __init__(self, points, T_WB=None, *, descriptor=True):
        raw = np.asarray(points, float).reshape(-1, 3)
        original = np.arange(len(raw))
        ok = np.isfinite(raw).all(axis=1)
        raw = raw[ok]
        original = original[ok]
        ok = (np.linalg.norm(raw, axis=1) > 0.6) & (np.linalg.norm(raw, axis=1) < 30.0)
        self.p = raw[ok]
        original = original[ok]
        self.train = self.p[original % 5 != 0]
        self.held = self.p[original % 5 == 0]
        self.level = _level(T_WB)
        _tm("desc_start")
        self.descriptor, self.key = (
            _descriptor(self.p @ self.level.T) if descriptor else (None, None)
        )
        self._planes = None
        self._prepared = False
        self._tree = None

    def planes(self):
        if not self._prepared:
            self._prepared = True
            safe = self.train[np.linalg.norm(self.train, axis=1) < 13.0]
            _tm("plane_prepare")
            self._planes = prepare_filtered(safe)
        return self._planes


def make_scan(points, T_WB=None, *, descriptor=True):
    return LaserScan(points, T_WB, descriptor=descriptor)


def _coarse(anchor, query, initial):
    # Scale-dependent nearest-neighbor capture before the original fine solver.
    U = initial.copy()
    source = query.planes[:: max(1, int(np.ceil(len(query.planes) / 1200)))]
    source_n = query.normals[:: max(1, int(np.ceil(len(query.planes) / 1200)))]
    ws = Workspace(anchor, len(source))
    for radius in (0.85, 0.65, 0.50, 0.35, 0.25):
        x = act(U, source)
        raw, J, r = ws.linearize(x, source_n @ U[:3, :3].T, radius, False)
        if raw < 60 or len(J) < 60:
            return None
        w = np.minimum(1.0, max(0.025, radius * 0.13) / np.maximum(abs(r), 1e-9))
        A = J.T @ (w[:, None] * J)
        s = 1 / np.sqrt(np.maximum(np.diag(A), 1e-12))
        value, axes = np.linalg.eigh(s[:, None] * A * s)
        if value[0] < 0.005 * value[-1]:
            return None
        step = s * (axes @ ((axes.T @ (-s * (J.T @ (w * r)))) / value))
        # Do not jump from this seed to a much more distant repeated structure.
        if np.linalg.norm(step[:3]) > 1.0 or np.linalg.norm(step[3:]) > 0.30:
            return None
        dR = Rotation.from_rotvec(step[3:]).as_matrix()
        U[:3, :3] = dR @ U[:3, :3]
        U[:3, 3] = dR @ U[:3, 3] + step[:3]
    return U


# Reference two-way solver. The online backend uses the frontend plane adapter in direct.py.
def fit(anchor, query, initial, options=None):
    """Return source-to-anchor pose, holdout residuals and fit conditioning."""
    options = options or {}
    rotation = Rotation.from_matrix(initial[:3, :3])
    translation = initial[:3, 3].copy()
    data = query.planes
    if min(len(anchor.planes), len(data)) < 120:
        return None
    held = data[1::5]
    use = np.arange(len(data)) % 5 != 1
    xyz = data[use]
    # Uniform voxel sampling avoids disproportionate weighting of nearby surfaces.
    step = max(1, int(np.ceil(len(xyz) / 3000)))
    xyz = xyz[::step]
    source_normals = query.normals[use][::step]
    ws = Workspace(anchor, len(xyz))
    for radius in (0.25, 0.20, 0.17, 0.15, 0.15):
        y = rotation.apply(xyz) + translation
        raw, J, error = ws.linearize(y, rotation.apply(source_normals), radius, True)
        if raw < 140 or raw < 0.22 * len(y) or len(J) < 120:
            return None
        w = np.minimum(1.0, 0.022 / np.maximum(np.abs(error), 1e-8))
        A = J.T @ (w[:, None] * J)
        diag = np.maximum(A.diagonal(), 1e-8) ** -0.5
        values, axes = np.linalg.eigh(diag[:, None] * A * diag)
        if values[0] < 0.021 or values[0] / values[-1] < 0.008:
            return None
        d = diag * (axes @ ((axes.T @ (-diag * (J.T @ (w * error)))) / values))
        adjustment = Rotation.from_rotvec(d[3:])
        rotation = adjustment * rotation
        translation = adjustment.apply(translation) + d[:3]
        if np.linalg.norm(d) < 2e-4:
            break
    displacement = np.linalg.norm(translation - initial[:3, 3])
    angle = (rotation * Rotation.from_matrix(initial[:3, :3]).inv()).magnitude()
    if displacement > options.get("max_correction_m", 0.12) or angle > 0.065:
        return None

    def cost(rot, move):
        y = rot.apply(held) + move
        idx = ws.tree.query(y, 0.16)
        ok = idx >= 0
        n = anchor.normals[idx[ok]]
        e = np.abs(np.einsum("ni,ni->n", y[ok] - anchor.planes[idx[ok]], n))
        score = np.full(len(held), 0.035)
        score[ok] = np.minimum(e, 0.035)
        return score.mean(), len(e), np.median(e) if len(e) else np.inf

    before, _, _ = cost(Rotation.from_matrix(initial[:3, :3]), initial[:3, 3])
    after, n, med = cost(rotation, translation)
    if n < 40 or n < 0.30 * len(held) or med > 0.016 or after > before + 0.00025:
        return None
    return (
        translation,
        rotation.as_quat(),
        med,
        n,
        before,
        after,
        displacement,
        angle,
        float(values[0] / values[-1]),
    )


def _held_metric(a, b, Z):
    model = a.planes()
    p = act(Z, b.held[:: max(1, int(np.ceil(len(b.held) / 2500)))])
    p = p[np.linalg.norm(p, axis=1) < 13.0]
    if len(p) < 35:
        return None
    idx = index(model).query(p, 0.25)
    k = np.flatnonzero(idx >= 0)
    if len(k) < 30:
        return None
    n = model.normals[idx[k]]
    r = np.abs(np.einsum("ij,ij->i", p[k] - model.planes[idx[k]], n))
    good = r < 0.06
    if good.sum() < 30:
        return None
    support = int(good.sum())
    coverage = support / len(p)
    if coverage < 0.25 or np.median(r) > 0.025:
        return None
    pgood = p[k[good]]
    n = n[good]
    cells = np.floor(pgood / 1.0).astype(int)
    # |p| < 13 bounds each integer cell coordinate in [-13,12].
    cell_id = ((cells[:, 0] + 13) * 26 + (cells[:, 1] + 13)) * 26 + (cells[:, 2] + 13)
    size = np.bincount(cell_id)
    occupied = np.count_nonzero(size)
    if occupied < 8:
        return None
    # One effective independent sample per occupied cubic meter, with a
    # 5-cm consistency scale. Conservative when density and spatial correlation are unknown.
    J = np.c_[n, np.cross(pgood, n)]
    H = J.T @ (J * (1 / size[cell_id, None])) / 0.05**2
    diag = np.maximum(np.diag(H), 1e-9) ** -0.5
    lam = np.linalg.eigvalsh(diag[:, None] * H * diag)
    if lam[0] < 0.008 * lam[-1]:
        return None
    return float(np.median(r)), coverage, H, support, occupied


def geometric_check(old, current, initial):
    """Verify Z_old_current. A passed dict includes a conservative *proxy* information matrix."""
    U = np.asarray(initial, float)
    if (
        U.shape != (4, 4)
        or not np.isfinite(U).all()
        or not np.allclose(U[3], [0, 0, 0, 1])
        or np.linalg.det(U[:3, :3]) <= 0
        or not np.allclose(U[:3, :3].T @ U[:3, :3], np.eye(3), atol=1e-4)
    ):
        raise ValueError("initial must be a valid 4x4 T_anchor_current")
    a, b = old.planes(), current.planes()
    diag = {}
    if a is None or b is None or min(len(a.planes), len(b.planes)) < 140:
        return None, dict(reason="insufficient_planes")
    result = []
    for target, source, seed, name in [(a, b, U, "forward"), (b, a, inv(U), "reverse")]:
        coarse = _coarse(target, source, seed)
        _tm("coarse", name)
        if coarse is None:
            return None, dict(reason=name + "_coarse")
        r = fit(target, source, coarse, {"max_correction_m": 0.30})
        _tm("fine", name)
        if r is None:
            return None, dict(reason=name + "_fine")
        z = np.eye(4)
        z[:3, :3] = Rotation.from_quat(r[1]).as_matrix()
        z[:3, 3] = r[0]
        result.append(z)
        diag[name + "_internal_support"] = int(r[3])
    closure = result[0] @ result[1]
    move = float(np.linalg.norm(closure[:3, 3]))
    angle = float(Rotation.from_matrix(closure[:3, :3]).magnitude())
    diag.update(closure_m=move, closure_rad=angle)
    if move > 0.09 or angle > np.deg2rad(1.5):
        return None, dict(diag, reason="cycle_disagreement")
    Z = result[0]
    acheck = _held_metric(old, current, Z)
    bcheck = _held_metric(current, old, inv(Z))
    _tm("holdout")
    if acheck is None or bcheck is None:
        return None, dict(diag, reason="unused_returns_or_weak_geometry")
    err = max(acheck[0], bcheck[0])
    cover = min(acheck[1], bcheck[1])
    diag.update(
        reason="geometric_support",
        median_m=err,
        coverage=cover,
        support_forward=acheck[3],
        support_reverse=bcheck[3],
        cells_forward=acheck[4],
        cells_reverse=bcheck[4],
    )
    return dict(Z=Z, hessian=acheck[2], source="laser", **diag), diag


@dataclass
class Entry:
    kid: int
    stamp: int
    T: np.ndarray
    length: float
    scan: LaserScan


class LaserLoops:
    def __init__(self):
        self.history = []
        self.last_detection = None
        self.active = []
        self.events = []

    def retrieve(self, scan, eligible, top=4):
        """eligible contains Entry objects. Returns (Entry, descriptor distance, body rotation seed)."""
        if not eligible:
            return []
        selected = sorted(eligible, key=lambda x: -float(x.scan.key @ scan.key))[:20]
        _tm("select20")
        ft = np.fft.rfft(scan.descriptor, axis=1)
        found = []
        for e in selected:
            # Circular correlation. roll(query, k) maps current sectors to old sectors.
            ref = np.fft.rfft(e.scan.descriptor, axis=1)
            values = np.fft.irfft(np.sum(ref * ft.conjugate(), axis=(0, 2)), n=SECTORS)
            k = int(np.argmax(values))
            dist = float(1.0 - values[k])
            if dist > 0.55:
                continue
            Rz = Rotation.from_rotvec([0, 0, 2 * np.pi * k / SECTORS]).as_matrix()
            rotation = e.scan.level.T @ Rz @ scan.level
            found.append((e, dist, rotation))
        _tm("sc_distance")
        unique = []
        for row in sorted(found, key=lambda x: x[1]):
            if all(abs(row[0].stamp - prev[0].stamp) > 3e9 for prev in unique):
                unique.append(row)
                if len(unique) == top:
                    break
        return unique
