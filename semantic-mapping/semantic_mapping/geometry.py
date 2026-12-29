"""Array-based LiDAR geometry for the LAB271 semantic mapping pipeline.

All poses are body-to-world, distances are in metres, times are integer
nanoseconds, and image_shape is (height, width). See docs/geometry.md.
"""
from __future__ import annotations

from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import sqlite3
import struct
from typing import Mapping, Sequence

import cv2
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Scan:
    """Raw XYZ in the LiDAR frame with absolute acquisition times."""

    begin_ns: int
    end_ns: int
    point_ns: np.ndarray
    xyz: np.ndarray


@dataclass(frozen=True)
class Projection:
    """Aligned rows of world XYZ, image (u, v), camera depth and scan ID."""

    xyz: np.ndarray
    uv: np.ndarray
    depth: np.ndarray
    source: np.ndarray
    camera: np.ndarray
    image_shape: tuple[int, int]
    stamps: tuple[int, ...] = ()


@dataclass(frozen=True)
class Cloud:
    """Per-mask point set after plane filtering, sparse recovery and pruning."""

    points: np.ndarray
    clusters: list[np.ndarray]
    kind: str
    audit: dict


def _ns(value: int) -> int:
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        if 0 <= value <= np.iinfo(np.int64).max:
            return int(value)
    raise ValueError("timestamps must be nonnegative int64 nanoseconds")


def _decode_livox(blob: bytes, begin_ns: int, end_ns: int) -> Scan:
    """Decode exactly the ROS 2 little-endian CDR CustomMsg layout used by LAB."""
    if len(blob) < 16 or blob[:4] != b'\x00\x01\x00\x00':
        raise ValueError("expected a little-endian CDR v1 Livox message")
    sec, nsec, length = struct.unpack_from("<iII", blob, 4)
    if nsec >= 10**9 or sec * 10**9 + nsec != end_ns:
        raise ValueError("Livox header stamp differs from bag timestamp")
    # The frame_id includes a NUL. CDR alignment starts after the 4-byte prefix.
    header = 4 + ((12 + length + 7) // 8) * 8
    if not length or len(blob) < header + 20 or blob[16 + length - 1] != 0:
        raise ValueError("invalid Livox header or frame_id")
    base, declared, count = struct.unpack_from("<QI4xI", blob, header)
    start = header + 20
    # Each packed point is 19 bytes, padded to a 20-byte stride between points.
    expected = start + 20 * count - int(count > 0)
    if declared != count or len(blob) != expected:
        raise ValueError("invalid Livox point count or payload length")
    if not count:
        return Scan(begin_ns, end_ns, np.empty(0, np.int64), np.empty((0, 3)))
    offsets = np.ndarray((count,), "<u4", blob, start, strides=(20,)).astype(np.int64)
    if base + int(offsets.max()) > np.iinfo(np.int64).max:
        raise ValueError("Livox point timestamp overflows int64")
    xyz = np.ndarray((count, 3), "<f4", blob, start + 4, strides=(20, 4))
    return Scan(begin_ns, end_ns, base + offsets, xyz)


def read_lab_scans(bag_path: str | Path, exposure_ns: int) -> list[Scan]:
    """Read the three consecutive sweeps ending at exposure_ns from one .db3."""
    stamp = _ns(exposure_ns)
    uri = Path(bag_path).resolve(strict=True).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        topics = db.execute(
            "SELECT id, type, serialization_format FROM topics WHERE name=?",
            ("/livox/exposure_lidar",),
        ).fetchall()
        if len(topics) != 1 or topics[0][1:] != ("livox_ros_driver2/msg/CustomMsg", "cdr"):
            raise ValueError("expected one /livox/exposure_lidar Livox CustomMsg CDR topic")
        records = db.execute(
            "SELECT timestamp, data FROM messages WHERE topic_id=? AND timestamp<=? "
            "ORDER BY timestamp DESC LIMIT 4",
            (topics[0][0], stamp),
        ).fetchall()[::-1]
    if len(records) != 4 or records[-1][0] != stamp:
        raise ValueError("need four Livox records ending exactly at the exposure")
    scans = []
    for (a, _), (b, blob) in zip(records, records[1:]):
        if not 90_000_000 < b - a < 110_000_000:
            raise ValueError("LAB scan interval must be strictly between 90 and 110 ms")
        scans.append(_decode_livox(blob, a, b))
    return scans


def _shape(image_shape) -> tuple[int, int]:
    if len(image_shape) != 2 or any(
        not isinstance(i, (int, np.integer)) or isinstance(i, bool) or i <= 0
        for i in image_shape
    ):
        raise ValueError("expected (height, width) in positive integer pixels")
    return tuple(map(int, image_shape))


def _finite(value, shape, name):
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must have shape {shape} and finite values")
    return array


def _transform(value, name):
    matrix = _finite(value, (4, 4), name)
    rot = matrix[:3, :3]
    if not (
        np.allclose(matrix[3], [0, 0, 0, 1])
        and np.allclose(rot.T @ rot, np.eye(3), atol=1e-5)
        and np.linalg.det(rot) > 0
    ):
        raise ValueError(f"{name} must be a rigid homogeneous transform")
    return matrix


def _body(poses, stamp):
    if stamp not in poses:
        raise ValueError(f"missing body pose at {stamp} ns")
    state = _finite(poses[stamp], (7,), "body pose")
    return Rotation.from_quat(state[3:]), state[:3]


def project_scans(
    scans: Sequence[Scan],
    poses: Mapping[int, Sequence[float]],
    exposure_ns: int,
    T_BL: np.ndarray,
    T_BC: np.ndarray,
    intrinsics: Sequence[float],
    image_shape: tuple[int, int],
    *,
    rotate_180: bool = True,
) -> Projection:
    """Deskew up to three sweeps and project into the exposure camera.

    Poses are [px,py,pz,qx,qy,qz,qw]. Source IDs start at 1 for the oldest
    supplied sweep. Missing endpoint poses skip that sweep, with no extrapolation.
    The exposure pose is mandatory, including for empty inputs.
    """
    stamp = _ns(exposure_ns)
    h, w = _shape(image_shape)
    bl = _transform(T_BL, "T_BL")
    bc = _transform(T_BC, "T_BC")
    fx, fy, cx, cy = _finite(intrinsics, (4,), "intrinsics")
    if min(fx, fy) <= 0 or len(scans) > 3:
        raise ValueError("positive focal lengths and at most three scans required")
    rotation, position = _body(poses, stamp)
    camera = rotation.apply(bc[:3, 3]) + position
    chunks, sources, stamps = [], [], []
    previous = None
    for index, scan in enumerate(scans, 1):
        a, b = _ns(scan.begin_ns), _ns(scan.end_ns)
        if not a < b <= stamp or (previous is not None and a < previous):
            raise ValueError("expected ordered disjoint scans ending by the exposure")
        previous = b
        if a not in poses or b not in poses:
            continue
        times = np.asarray(scan.point_ns)
        raw = np.asarray(scan.xyz, dtype=float)
        if times.ndim != 1 or times.dtype.kind not in "iu" or raw.shape != (len(times), 3):
            raise ValueError("expected integer point_ns[N] and xyz[N,3]")
        if not len(times):
            continue
        if int(times.min()) < 0 or int(times.max()) > np.iinfo(np.int64).max:
            raise ValueError("invalid point timestamps")
        frac = (times.astype(np.int64, copy=False) - a) / (b - a)
        if frac.min() <= -0.001 or frac.max() >= 1.001:
            raise ValueError("point time outside scan bounds")
        ra, pa = _body(poses, a)
        rb, pb = _body(poses, b)
        body = raw @ bl[:3, :3].T + bl[:3, 3]
        delta = Rotation.from_rotvec(frac[:, None] * (ra.inv() * rb).as_rotvec())
        world = ra.apply(delta.apply(body)) + pa + frac[:, None] * (pb - pa)
        chunks.append(world)
        sources.append(np.full(len(raw), index, dtype=int))
        stamps.append(b)
    xyz = np.vstack(chunks) if chunks else np.empty((0, 3))
    source = np.concatenate(sources) if sources else np.empty(0, dtype=int)
    if len(xyz):
        camera_xyz = (rotation.inv().apply(xyz - position) - bc[:3, 3]) @ bc[:3, :3]
    else:
        camera_xyz = xyz
    valid = (camera_xyz[:, 2] > 0.25) & np.isfinite(camera_xyz).all(axis=1)
    xyz, source = xyz[valid], source[valid]
    x, y, z = camera_xyz[valid].T
    pixels = np.column_stack((fx * x / z + cx, fy * y / z + cy))
    if rotate_180:
        pixels = (w - 1, h - 1) - pixels
    pixels = np.rint(pixels)
    inside = (pixels >= 0).all(axis=1) & (pixels < (w, h)).all(axis=1)
    return Projection(
        xyz[inside], pixels[inside].astype(int), z[inside], source[inside],
        camera, (h, w), tuple(stamps),
    )


def by_area(mask: np.ndarray, percent: int = 85) -> tuple[np.ndarray, float]:
    """Select the innermost fraction of pixels, including hole and edge boundaries.

    Historical tie order depends on the OpenCV build and its thread count.
    Configure single-threaded OpenCV in the application before starting work.
    """
    if (
        isinstance(percent, (bool, np.bool_))
        or not isinstance(percent, (int, np.integer))
        or not 0 <= percent <= 100
    ):
        raise ValueError("percent must be an integer in [0,100]")
    src = np.asarray(mask, dtype=bool)
    if src.ndim != 2:
        raise ValueError("expected a 2D mask")
    n = int(src.sum())
    target = (n * int(percent) + 50) // 100
    if not target:
        return np.zeros_like(src), 0.0
    if n == target:
        return src.copy(), 0.0

    x, y, width, height = cv2.boundingRect(np.ascontiguousarray(src, dtype=np.uint8))
    sub = np.pad(src[y:y + height, x:x + width].astype(np.uint8), 1)
    # IPP can change a float32 tie at the inclusion cutoff depending on
    # destination alignment. Keep a contiguous, 64-byte-aligned output.
    storage = np.empty(sub.size + 15, np.float32)
    start = (-storage.ctypes.data % 64) // storage.itemsize
    target_buffer = storage[start:start + sub.size].reshape(sub.shape)
    dist = cv2.distanceTransform(sub, cv2.DIST_L2, cv2.DIST_MASK_PRECISE, dst=target_buffer)
    # Squared distances between pixel centres are integers.
    squared = np.rint(dist.astype(float) ** 2).astype(np.int64)
    cut = np.partition(squared[sub != 0], n - target)[n - target]
    selected = squared > cut
    tied = np.flatnonzero(squared == cut)
    need = target - int(selected.sum())
    # Use the original float32 distances here. Reconstructing them from the
    # rounded integer squares also changes which contour pixels survive ties.
    context = cv2.GaussianBlur(dist, (7, 7), 1.5, borderType=cv2.BORDER_CONSTANT)
    order = np.argsort(-context.ravel()[tied], kind="stable")
    selected.flat[tied[order[:need]]] = True
    keep = np.zeros_like(src)
    keep[y:y + height, x:x + width] = selected[1:-1, 1:-1]
    return keep, float(np.sqrt(cut))


def _voxel_indices(xyz):
    cells = np.floor(xyz / 0.04).astype(int)
    return np.unique(cells, axis=0, return_index=True)[1]


def support(xyz: np.ndarray, visible: np.ndarray) -> list[np.ndarray]:
    """Cluster occupied 4 cm voxels and return representative indices in xyz."""
    ids = np.flatnonzero(visible)
    if len(ids) < 12:
        return []
    ids = ids[_voxel_indices(xyz[ids])]
    points = xyz[ids]
    core = cKDTree(points).query_ball_point(points, 0.14, return_length=True) >= 4
    if not core.any():
        return []
    tree = cKDTree(points[core])
    edges = tree.sparse_distance_matrix(tree, 0.14, output_type="coo_matrix")
    _, groups = connected_components(edges, directed=False)
    distances, nearest = tree.query(points)
    labels = np.where(distances <= 0.14, groups[nearest], -1)
    counts = Counter(labels[labels >= 0])
    return [ids[labels == group] for group, size in counts.most_common() if size >= 12]


def _ransac(xyz, camera, *, threshold=0.05, seed=17, max_trials=500, facing=0.0):
    """Fit a plane from random triplets, then refine its inliers by SVD."""
    if len(xyz) < 12:
        return None
    rng = np.random.default_rng(seed)
    a, b, c = xyz[rng.integers(0, len(xyz), size=(3, max_trials))]
    normals = np.cross(b - a, c - a)
    magnitudes = np.linalg.norm(normals, axis=1)
    valid = magnitudes > 1e-5
    normals = normals[valid] / magnitudes[valid, None]
    offsets = np.sum(normals * a[valid], axis=1)
    ray = camera - np.median(xyz, axis=0)
    ray /= max(np.linalg.norm(ray), 1e-9)
    eligible = np.abs(normals @ ray) >= facing
    normals = normals[eligible]
    offsets = offsets[eligible]
    if not len(normals):
        return None
    ids = np.arange(len(xyz))
    if len(ids) > 1500:
        ids = rng.choice(ids, 1500, replace=False)
    votes = np.sum(np.abs(normals @ xyz[ids].T - offsets[:, None]) <= threshold, axis=1)
    best = np.argmax(votes)
    normal, offset = normals[best], offsets[best]
    for _ in range(4):
        inside = np.abs(xyz @ normal - offset) <= threshold
        if inside.sum() < 12:
            return None
        centroid = xyz[inside].mean(axis=0)
        _, singular, vectors = np.linalg.svd(xyz[inside] - centroid, full_matrices=False)
        if singular[1] < 1e-4:
            return None
        if abs(vectors[-1] @ ray) < facing:
            break
        normal = vectors[-1]
        offset = centroid @ normal
    if normal @ camera < offset:
        normal, offset = -normal, -offset
    return normal, float(offset), np.abs(xyz @ normal - offset) <= threshold


def filter_support(xyz, uv, depth, camera, indices, groups, exterior, *, seed=17, margin=0.15):
    """Return flags on voxel representatives local to indices and a plane audit."""
    live = np.zeros(len(indices), bool)
    audit = {"mode": "unchanged", "planes": []}
    if not groups:
        return live, audit
    ix = np.concatenate(groups)
    live[ix] = True
    sel = indices[ix]
    obj = xyz[sel]
    center = uv[sel].astype(int)
    main = _ransac(obj, camera, seed=seed)
    fraction = float(main[2].mean()) if main is not None else 0.0
    audit["inside_inlier_fraction"] = fraction
    if len(groups) == 1:
        return live, audit
    if fraction >= 0.8:
        # Protect a coherent front face, even when it is flush with the wall.
        normal, offset, _ = main
        for group in groups[1:]:
            distances = xyz[indices[group]] @ normal - offset
            if distances.min() > 0.20 or distances.max() < -0.20:
                live[group] = False
                audit.update(mode="isolated_depth", normal=normal.tolist(), offset=offset)
        return live, audit

    u, v = uv.T
    left, top = center.min(axis=0)
    right, bottom = center.max(axis=0)
    outside = np.flatnonzero(
        exterior
        & (u >= left - 60) & (u <= right + 60)
        & (v >= top - 10) & (v <= bottom + 10)
        & (np.abs(depth - np.median(depth[sel])) < 0.80)
    )
    audit["outside_count"] = original = len(outside)
    # A wall seen on both sides may lie behind a stronger one-sided plane.
    for _ in range(2):
        if len(outside) < 30:
            break
        candidate = _ransac(xyz[outside], camera, facing=0.5, seed=seed)
        if candidate is None:
            break
        normal, offset, inside = candidate
        hit = outside[inside]
        outside = outside[~inside]
        lhs = int((u[hit] < left).sum())
        rhs = int((u[hit] > right).sum())
        signed = obj @ normal - offset
        near = float((np.abs(signed) <= margin).mean())
        behind = float((signed < -margin).mean())
        accepted = bool(
            len(hit) >= max(30, 0.20 * original) and min(lhs, rhs) >= 12
            and near >= 0.50 and behind <= 0.10
        )
        audit["planes"].append(dict(
            normal=normal.tolist(), offset=offset, inliers=len(hit), left=lhs,
            right=rhs, near=near, behind=behind, accepted=accepted,
        ))
        if accepted:
            live[ix[signed <= margin]] = False
            audit["mode"] = "outside_plane"
            break
    return live, audit


def sparse_points(points, visible, sweep, plane):
    """Recover sparse foreground only when an exterior plane was accepted."""
    if plane is None:
        return np.empty((0, 3))
    ids = np.flatnonzero(visible & (points @ plane["normal"] - plane["offset"] > 0.20))
    if len(ids) < 3:
        return np.empty((0, 3))
    pts = points[ids]
    neighbors = cKDTree(pts).query_ball_point(pts, 0.07)
    keep = [
        j for j, group in enumerate(neighbors)
        if len(group) >= 3 and len(np.unique(sweep[ids[group]])) >= 2
    ]
    pts = pts[keep]
    return pts[_voxel_indices(pts)]


def filter_clusters(clouds, *, gap_m=0.50, max_ratio=0.10):
    """Prune clusters that are both small and distant from the largest one."""
    if not (0 <= max_ratio <= 1 and 0 <= gap_m < np.inf):
        raise ValueError("invalid pruning thresholds")
    if not clouds:
        return [], []
    if any(
        p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.isfinite(p).all()
        for p in clouds
    ):
        raise ValueError("each cluster must contain finite XYZ rows")
    sizes = list(map(len, clouds))
    main = int(np.argmax(sizes))
    tree = cKDTree(clouds[main])
    audit = []
    kept = []
    for i, points in enumerate(clouds):
        ratio = sizes[i] / sizes[main]
        distance = float(tree.query(points, k=1)[0].min()) if i != main else 0.0
        drop = bool(sizes[i] < sizes[main] and ratio <= max_ratio and distance > gap_m)
        audit.append(dict(
            cluster=i + 1, main=main + 1, size=sizes[i], ratio=ratio,
            distance_m=distance, drop=drop,
        ))
        if not drop:
            kept.append(points)
    return kept, audit


def prepare_points(
    projection: Projection,
    masks: Mapping[int, np.ndarray],
    *,
    camera: np.ndarray | None = None,
) -> dict[int, Cloud]:
    """Extract clouds for one frame of merged, eligible masks in image coordinates.

    Pass all eligible masks together. Their full silhouettes jointly determine
    which visible points can provide exterior plane evidence.
    """
    shape = _shape(projection.image_shape)
    xyz = np.asarray(projection.xyz, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("expected finite xyz[N,3]")
    count = len(xyz)
    uv = np.asarray(projection.uv)
    if uv.shape != (count, 2) or uv.dtype.kind not in "iu":
        raise ValueError("expected integer pixel coordinates uv[N,2]")
    if np.any(uv < 0) or np.any(uv >= shape[::-1]):
        raise ValueError("pixel outside image bounds")
    depth = _finite(projection.depth, (count,), "depth")
    if np.any(depth <= 0):
        raise ValueError("expected positive camera depths")
    source = np.asarray(projection.source)
    if source.shape != (count,) or source.dtype.kind not in "iu":
        raise ValueError("expected integer scan IDs source[N]")
    cam = _finite(projection.camera if camera is None else camera, (3,), "camera")
    u, v = uv.astype(int, copy=False).T
    nearest = np.full(shape, np.inf)
    np.minimum.at(nearest, (v, u), depth)
    visible = depth <= nearest[v, u] + 0.07
    blocked = np.zeros(shape, dtype=bool)
    initial = {}
    for mid, mask in masks.items():
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != shape:
            raise ValueError(f"mask {mid} does not match image_shape")
        inner, cutoff = by_area(mask)
        ids = np.flatnonzero(inner[v, u])
        groups = support(xyz[ids], visible[ids])
        initial[mid] = ids, groups, int(mask.sum()), int(inner.sum()), cutoff
        if groups:
            blocked |= mask
    distance = cv2.distanceTransform((~blocked).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    exterior = visible & (distance[v, u] > 2)
    clouds = {}
    for mid, (ids, groups, pixels, retained, cutoff) in initial.items():
        before = list(map(len, groups))
        live, planes = filter_support(xyz, uv, depth, cam, ids, groups, exterior)
        initial_live = np.zeros(len(ids), bool)
        for group in groups:
            initial_live[group] = True
        if not np.array_equal(live, initial_live):
            groups = support(xyz[ids], live)
        parts = []
        kind = "normal"
        for group in groups:
            pts = xyz[ids[group]]
            keys = np.floor(pts / 0.04).astype(int)
            parts.append(pts[np.lexsort(keys.T[::-1])])
        if not groups:
            plane = next((item for item in planes["planes"] if item["accepted"]), None)
            pts = sparse_points(xyz[ids], visible[ids], source[ids], plane)
            if len(pts):
                parts = [pts]
                kind = "sparse"
            else:
                kind = "image"
        kept, prune = filter_clusters(parts)
        points = np.vstack(kept) if kept else np.empty((0, 3))
        audit = dict(
            raw_pixels=pixels, pixels=retained, cutoff=cutoff, raw=len(ids),
            pre_counts=before, ransac=planes, kind=kind, sizes=list(map(len, parts)),
            prune=prune, counts=list(map(len, kept)),
        )
        clouds[mid] = Cloud(points, kept, kind, audit)
    return clouds
