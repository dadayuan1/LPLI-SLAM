"""Optional independent ELSED/LBD loop cross-check; never adds a metric graph edge."""

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np

from lvi_loop.probe_clock import mark as _tm

from .place import BagImages, inv, project, transform


@dataclass
class LineFrame:
    kf_id: int
    stamp_ns: int
    K: np.ndarray
    size: np.ndarray
    ends: np.ndarray
    sigma_px: np.ndarray
    xyz: np.ndarray
    sigma_m: np.ndarray
    descriptor_loader: object

    @cached_property
    def descriptors(self):
        # Only a geometrically valid pair needs LBD. No waiting on the writer.
        values = self.descriptor_loader()
        self.descriptor_loader = None
        return values


class CommittedLines:
    def __init__(self, path):
        self.path = path
        self.offset = {}
        self.fields = {}

    def read(self, table, kid, names):
        file = self.path / (table + ".csv")
        out = {}
        if not file.exists():
            return out
        with file.open("rb") as f:
            if table not in self.fields:
                header = f.readline()
                if not header.endswith(b"\n"):
                    return out
                names0 = header.decode().strip().split(",")
                self.fields[table] = [
                    names0.index(c)
                    for c in [
                        "kf_id",
                        "point_id" if table.startswith("point_") else "line_id",
                        *names,
                    ]
                ]
                self.offset[table] = f.tell()
            f.seek(self.offset[table])
            idx = self.fields[table]
            while True:
                line = f.readline()
                if not line.endswith(b"\n"):
                    break
                parts = line.split(b",")
                k = int(parts[idx[0]])
                if k > kid:
                    break
                self.offset[table] = f.tell()
                if k == kid:
                    # IDs only link a measurement to its own keyframe depth.
                    out.setdefault(int(parts[idx[1]]), [float(parts[i]) for i in idx[2:]])
        return out


def keyline(im, p, i):
    a, b = p
    delta = b - a
    length = np.linalg.norm(delta)
    if length < 10:
        return None
    # The same one-direction LBD convention for both images. Choose polarity
    # from local brightness; no loop-pose or inter-frame match is needed.
    normal = np.array([-delta[1], delta[0]]) / length
    t = np.linspace(0.1, 0.9, 13)[:, None]
    xy = a + t * delta
    below = np.rint(np.clip(xy + 2 * normal, 0, [im.shape[1] - 1, im.shape[0] - 1])).astype(int)
    above = np.rint(np.clip(xy - 2 * normal, 0, [im.shape[1] - 1, im.shape[0] - 1])).astype(int)
    polarity = float(
        np.median(im[below[:, 1], below[:, 0]].astype(float) - im[above[:, 1], above[:, 0]])
    )
    if polarity < 0 or (polarity == 0 and tuple(a) > tuple(b)):
        a, b = b, a
        delta = -delta
    k = cv2.line_descriptor_KeyLine()
    k.class_id = i
    k.octave = 0
    k.startPointX = k.sPointInOctaveX = float(a[0])
    k.startPointY = k.sPointInOctaveY = float(a[1])
    k.endPointX = k.ePointInOctaveX = float(b[0])
    k.endPointY = k.ePointInOctaveY = float(b[1])
    k.angle = float(np.arctan2(delta[1], delta[0]))
    k.pt = tuple((a + b) / 2)
    k.response = float(length / max(im.shape))
    k.lineLength = float(length)
    k.numOfPixels = int(max(abs(delta))) + 1
    k.size = float(abs(np.prod(delta)))
    return k


_T = np.linspace(0.1, 0.9, 13)[None, :, None]


def visible_rows(ends):
    # Preserve the scalar norm for exact decisions at the 10 px boundary.
    return np.flatnonzero(
        np.fromiter((np.linalg.norm(b - a) >= 10 for a, b in ends), bool, len(ends))
    )


def line_desc_batch(im, ends, lbd):
    """Original keyline brightness rule, sampled for all eligible lines at once."""
    which = visible_rows(ends)
    if not len(which):
        return np.empty(0, int), np.empty((0, 32), "u1")
    a, b = ends[which].transpose(1, 0, 2)
    delta = b - a
    lengths = np.fromiter((np.linalg.norm(d) for d in delta), float, len(which))
    normal = np.column_stack((-delta[:, 1], delta[:, 0])) / lengths[:, None]
    xy = a[:, None, :] + _T * delta[:, None, :]

    def sample(q):
        k = np.rint(np.clip(q, 0, [im.shape[1] - 1, im.shape[0] - 1])).astype(int)
        return im[k[:, :, 1], k[:, :, 0]].astype(float)

    polarity = np.median(
        sample(xy + 2 * normal[:, None, :]) - sample(xy - 2 * normal[:, None, :]), axis=1
    )
    swap = (polarity < 0) | (
        (polarity == 0) & ((a[:, 0] > b[:, 0]) | ((a[:, 0] == b[:, 0]) & (a[:, 1] > b[:, 1])))
    )
    a[swap], b[swap] = b[swap], a[swap]
    delta[swap] *= -1
    angle = np.arctan2(delta[:, 1], delta[:, 0])
    middle = (a + b) / 2
    num = np.max(abs(delta), axis=1).astype(int) + 1
    area = abs(delta[:, 0] * delta[:, 1])
    keys = []
    for j, i in enumerate(which):
        k = cv2.line_descriptor_KeyLine()
        k.class_id = int(i)
        k.octave = 0
        k.startPointX = k.sPointInOctaveX = float(a[j, 0])
        k.startPointY = k.sPointInOctaveY = float(a[j, 1])
        k.endPointX = k.ePointInOctaveX = float(b[j, 0])
        k.endPointY = k.ePointInOctaveY = float(b[j, 1])
        k.angle = float(angle[j])
        k.pt = tuple(middle[j])
        k.response = float(lengths[j] / max(im.shape))
        k.lineLength = float(lengths[j])
        k.numOfPixels = int(num[j])
        k.size = float(area[j])
        keys.append(k)
    keys, desc = lbd.compute(im, keys)
    return np.array([k.class_id for k in keys], int), desc


def metrics(xyz, shared_sigma, obs, pixel_sigma, K, T):
    x = transform(T, xyz)
    if np.min(x[:, 2]) <= 0.15:
        return None
    uv = project(K, x)
    obs = obs.reshape(2, 2)
    delta = obs[1] - obs[0]
    length = np.linalg.norm(delta)
    direction = delta / length
    normal = np.array([-direction[1], direction[0]])
    e = (uv - obs[0]) @ normal
    ray = uv[1] - uv[0]
    ray_length = np.linalg.norm(ray)
    if ray_length < 3:
        return None
    s = np.sort((uv - obs[0]) @ direction)
    overlap = max(0.0, min(length, s[1]) - max(0.0, s[0])) / min(length, ray_length)
    cosine = abs(delta @ ray / (length * ray_length))
    # A single uncertain 3-D shift is shared by both fitted endpoints.
    # Include independent pixel noise from the measured target segment.
    z = x[:, 2]
    J = np.c_[
        normal[0] * K[0, 0] / z,
        normal[1] * K[1, 1] / z,
        -(normal[0] * K[0, 0] * x[:, 0] + normal[1] * K[1, 1] * x[:, 1]) / z**2,
    ]
    C = shared_sigma**2 * (J @ J.T) + max(0.5, pixel_sigma) ** 2 * np.eye(2)
    chi2 = float(e @ np.linalg.solve(C, e))
    return dict(
        abs_px=float(np.max(abs(e))),
        chi2=chi2,
        cos=cosine,
        overlap=overlap,
        prediction_95_px=float(1.96 * np.max(np.sqrt(np.diag(C)))),
        good=bool(chi2 <= 5.991 and np.max(abs(e)) <= 4 and cosine >= 0.98 and overlap >= 0.25),
    )


class VisualLineCheck:
    submit_descriptors = None

    def __init__(self, trial, T_BC, image_provider=None):
        m = json.loads((Path(trial) / "manifest.json").read_text())
        self.bag = BagImages(m["replay_bag"]) if image_provider is None else image_provider
        self.owns_images = image_provider is None
        self.log = CommittedLines(Path(m["output"]) / "data")
        self.last_kf = -1
        self.Tbc = np.array(T_BC)
        self.Tcb = inv(self.Tbc)
        self.lbd_cache = {}
        self.frames = {}
        self.lbd = cv2.line_descriptor.BinaryDescriptor_createBinaryDescriptor()
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    def prepare(self, kf_id, stamp, K):
        if kf_id in self.frames:
            return self.frames[kf_id]
        if kf_id < self.last_kf:
            raise ValueError("Prepare committed KF line features in timestamp order")
        self.last_kf = kf_id
        im = self.bag.read(stamp)
        K = np.asarray(K, dtype=float)
        if K.size == 4:
            fx, fy, cx, cy = K.ravel()
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        obs = self.log.read("line_observations", kf_id, ["u1", "v1", "u2", "v2", "sigma_px"])
        dep = self.log.read(
            "line_depths",
            kf_id,
            ["ax_cam", "ay_cam", "az_cam", "bx_cam", "by_cam", "bz_cam", "sigma_m"],
        )
        ids = sorted(obs)
        _tm("line_table")
        ends = np.array([obs[i][:4] for i in ids]).reshape(-1, 2, 2)
        which = visible_rows(ends)
        _tm("line_filter")
        ids = [ids[i] for i in which]
        geom = np.array([dep.get(i, [np.nan] * 7) for i in ids]).reshape(-1, 7)
        uv = ends[which]

        # The bridge uses the same image, endpoints and brightness convention.
        # Keep the first row for repeated IDs, then restore sorted-ID order.
        def compute():
            entry = self.lbd_cache.get(kf_id)
            if entry is not None and len(entry) == 4 and abs(entry[0].stamp_ns - stamp) <= 2000:
                rows, raw_uv = entry[2:]
                index = {}
                for n, k in enumerate(rows["id"]):
                    index.setdefault(int(k), n)
                order = np.array([index.get(i, -1) for i in ids], int)
                if np.all(order >= 0) and np.array_equal(raw_uv[order], uv):
                    _tm("lbd_cache_hit", kf_id)
                    return np.ascontiguousarray(rows["d"][order])
            _tm("lbd_cache_miss", kf_id)
            keep, desc = line_desc_batch(im, uv, self.lbd)
            if not np.array_equal(keep, np.arange(len(uv))):
                raise ValueError("unexpected change of LBD row identities")
            return desc

        # The one-way worker submits only the sorted rows of a retrieval
        # anchor. Keep the future's result method, not a closure over im.
        loader = self.submit_descriptors(kf_id, im, uv) if self.submit_descriptors else compute
        state = LineFrame(
            kf_id,
            stamp,
            K,
            np.array([im.shape[1], im.shape[0]]),
            uv,
            np.array([obs[i][4] for i in ids]),
            geom[:, :6].reshape(-1, 2, 3),
            geom[:, 6],
            loader,
        )
        self.frames[kf_id] = state
        return state

    def check(self, i, j, Z):
        a = self.frames[i]
        b = self.frames[j]
        out = dict(
            line_status="insufficient",
            line_matches=0,
            line_metric=0,
            line_inliers=0,
            line_blocks=0,
            line_directions=0,
            line_inlier_blocks=0,
            line_inlier_directions=0,
            line_median_endpoint_px=None,
            line_median_95px=None,
            line_fraction_upper=None,
        )
        if min(len(a.ends), len(b.ends)) < 2:
            return out

        def match(x, y):
            return {
                m.queryIdx: m.trainIdx
                for pair in self.bf.knnMatch(x, y, k=2)
                if len(pair) == 2
                for m, n in [pair]
                if m.distance <= 50 and m.distance < 0.8 * n.distance
            }

        ab = match(a.descriptors, b.descriptors)
        ba = match(b.descriptors, a.descriptors)
        pairs = [(p, q) for p, q in ab.items() if ba.get(q) == p]
        out["line_matches"] = len(pairs)
        Tab = self.Tcb @ np.asarray(Z) @ self.Tbc
        Tba = inv(Tab)
        rows = []
        blocks = set()
        angles = set()
        good_blocks = set()
        good_angles = set()
        for p, q in pairs:
            checked = []
            if np.isfinite(a.sigma_m[p]):
                checked.append(metrics(a.xyz[p], a.sigma_m[p], b.ends[q], b.sigma_px[q], b.K, Tba))
            if np.isfinite(b.sigma_m[q]):
                checked.append(metrics(b.xyz[q], b.sigma_m[q], a.ends[p], a.sigma_px[p], a.K, Tab))
            if not checked:
                continue
            term = b.ends[q][1] - b.ends[q][0]
            cell = tuple(
                np.minimum(np.floor(b.ends[q].mean(0) / b.size * [4, 3]).astype(int), [3, 2])
            )
            angle = int((np.arctan2(term[1], term[0]) % np.pi) / (np.pi / 4)) % 4
            blocks.add(cell)
            angles.add(angle)
            valid = [x for x in checked if x is not None]
            inlier = len(valid) == len(checked) and all(x["good"] for x in valid)
            if inlier:
                good_blocks.add(cell)
                good_angles.add(angle)
            rows.append(
                (
                    inlier,
                    max((x["abs_px"] for x in valid), default=np.inf),
                    max((x["prediction_95_px"] for x in valid), default=np.nan),
                )
            )
        if not rows:
            return out
        n = len(rows)
        inliers = sum(x[0] for x in rows)
        out.update(
            line_metric=n,
            line_inliers=inliers,
            line_blocks=len(blocks),
            line_directions=len(angles),
            line_inlier_blocks=len(good_blocks),
            line_inlier_directions=len(good_angles),
        )
        finite = [r for r in rows if np.isfinite(r[1])]
        if finite:
            out.update(
                line_median_endpoint_px=float(np.median([r[1] for r in finite])),
                line_median_95px=float(np.median([r[2] for r in finite])),
            )
        # Descriptive binomial upper bound; nearby lines can be correlated.
        z = 1.96
        fraction = inliers / n
        upper = (
            fraction
            + z * z / (2 * n)
            + z * np.sqrt(fraction * (1 - fraction) / n + z * z / (4 * n * n))
        ) / (1 + z * z / n)
        out["line_fraction_upper"] = float(upper)
        if (
            n >= 5
            and len(good_blocks) >= 3
            and len(good_angles) >= 2
            and inliers >= 4
            and fraction >= 0.65
        ):
            out["line_status"] = "supports"
        elif n >= 8 and len(blocks) >= 3 and len(angles) >= 2 and upper < 0.5:
            out["line_status"] = "conflicts"
        return out

    def close(self):
        if self.owns_images:
            self.bag.close()
