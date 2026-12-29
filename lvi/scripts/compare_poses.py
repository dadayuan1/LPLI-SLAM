"""Compare two trajectories against an already synchronized reference, at fixed scale."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

FIELDS = ("px", "py", "pz", "qx", "qy", "qz", "qw")


def read(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    times = np.array([int(row["stamp_ns"]) for row in rows], dtype=np.int64)
    data = np.array([[float(row[k]) for k in FIELDS] for row in rows])
    if len(times) < 3 or np.any(np.diff(times) <= 0) or not np.isfinite(data).all():
        raise ValueError(f"Invalid rows or time order in {path}")
    if np.any(abs(np.linalg.norm(data[:, 3:], axis=1)-1) > 1e-3):
        raise ValueError(f"Non-unit quaternion in {path}")
    return times, data


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def metrics(t, estimate, reference):
    p, g = estimate[:, :3], reference[:, :3]
    q, h = (Rotation.from_quat(x[:, 3:]) for x in (estimate, reference))
    a, b = p-p.mean(0), g-g.mean(0)
    u, singular, vt = np.linalg.svd(a.T @ b)
    if singular[1] <= max(1e-12, singular[0]*1e-10):
        raise ValueError("Underdetermined SE(3) alignment")
    rot = Rotation.from_matrix((u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt).T)
    first = h[0] * q[0].inv()
    result = {}
    for label, r, x in (("se3", rot, rot.apply(a)-b),
                        ("first", first, first.apply(p-p[0])-(g-g[0]))):
        distances = np.linalg.norm(x, axis=1)*100
        angles = np.rad2deg((h.inv()*r*q).magnitude())
        result.update({label+"_cm": rms(distances), label+"_deg": rms(angles),
                       label+"_p95_cm": float(np.percentile(distances, 95)),
                       label+"_max_cm": float(max(distances))})
    for step in (1, 5):
        target = t+step*10**9
        right = t.searchsorted(target).clip(0, len(t)-1)
        left = np.maximum(right-1, 0)
        j = np.where(abs(t[right]-target)<abs(t[left]-target), right, left)
        i = np.flatnonzero(abs(t[j]-target)<60_000_000)
        j = j[i]
        key = f"rpe_{step}s"
        result[key+"_pairs"] = len(i)
        if len(i):
            relative = q[i].inv().apply(p[j]-p[i]) - h[i].inv().apply(g[j]-g[i])
            angle = (h[i].inv()*h[j]).inv()*q[i].inv()*q[j]
            result[key+"_cm"] = 100*rms(np.linalg.norm(relative, axis=1))
            result[key+"_deg"] = rms(np.rad2deg(angle.magnitude()))
    return result


def compare(baseline, candidate, reference):
    t, a = read(baseline)
    s, b = read(candidate)
    r, g = read(reference)
    if not np.array_equal(t, s):
        raise ValueError("Trajectory timestamps differ. Refusing to silently drop poses.")
    indices = t.searchsorted(r)
    if indices[-1] == len(t) or not np.array_equal(t[indices], r):
        raise ValueError("Provide synchronized reference times contained in both trajectories")
    old, new = [metrics(r, x[indices], g) for x in (a, b)]
    return dict(rows=len(t), evaluated=len(r), baseline=old, candidate=new,
                delta={key:new[key]-old[key] for key in old if not key.endswith("_pairs")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("baseline", "candidate", "reference"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.candidate, args.reference),
                     indent=2, allow_nan=False))
