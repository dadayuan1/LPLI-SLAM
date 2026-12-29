"""Read immutable online logs, build full-resolution training frames and sparse metric depths."""
import csv
import hashlib
import importlib.util
import json
import sqlite3
import struct
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)


def table(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def rigid(values):
    T = np.eye(4)
    T[:3] = np.asarray(values, dtype=np.float64).reshape(3, 4)
    R = T[:3, :3]
    if (not np.isfinite(T).all() or not np.allclose(R.T @ R, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(R), 1., atol=1e-5)):
        raise ValueError("Invalid SE(3) transform")
    return T


def correction(path, starts):
    """One final absolute map-from-native transform per scan, at a shared epoch."""
    identity = np.repeat(np.eye(4)[None], len(starts), axis=0)
    if not path.exists():
        return 0, identity
    last = None
    with path.open() as f:
        for line in f:
            if line.strip():
                last = line
    if last is None:
        return 0, identity
    update = json.loads(last)
    if update.get('final') is not True or update.get('scan', len(starts)) != len(starts):
        raise ValueError("Missing final loop snapshot. Finish recording or explicitly use --native")
    boundaries, transforms = [], []
    for _, point, scan, *matrix in update['rows']:
        if (type(point) is not int or type(scan) is not int or not 0 <= scan < len(starts)
                or point != starts[scan]
                or (boundaries and scan <= boundaries[-1])):
            raise ValueError("Loop block boundaries do not match the scan table")
        boundaries.append(scan)
        transforms.append(rigid(matrix))
    if boundaries:
        if boundaries[0] != 0:
            raise ValueError("Uncovered prefix in the loop snapshot")
        identity = np.stack(transforms)[np.searchsorted(boundaries, np.arange(len(starts)), side='right') - 1]
    return int(update['epoch']), identity


def read_cloud(path, count):
    """Memory-map 16-byte unmerged returns. Never supervise appearance from point colors."""
    with path.open('rb') as f:
        header = f.read(8192).split(b'end_header\n', 1)
        if len(header) != 2:
            raise ValueError("Missing PLY header")
        lines = header[0].decode('ascii').splitlines()
        if any(x.startswith('comment LPLI-SLAM corrected ') for x in lines):
            raise ValueError("Input must be immutable native points, not pre-corrected geometry")
        props = [x for x in lines if x.startswith('property ')]
        if (lines[:2] != ['ply', 'format binary_little_endian 1.0']
                or props[:3] != ['property float x', 'property float y', 'property float z']
                or len(props) != 7 or any(not x.startswith('property uchar ') for x in props[3:])
                or [int(x.split()[2]) for x in lines if x.startswith('element vertex ')] != [count]):
            raise ValueError("Expected an online 16-byte XYZ PLY")
    offset = len(header[0]) + len(b'end_header\n')
    if count < 1 or path.stat().st_size != offset + count * 16:
        raise ValueError("Incomplete PLY or inconsistent frame table")
    return np.memmap(path, mode='r', dtype='<f4', offset=offset, shape=(count, 4))[:, :3]


def bag_source(path, stack):
    spec = importlib.util.spec_from_file_location(
        'image_cdr', Path(__file__).resolve().parents[2] / 'tools' / 'export_semantic_inputs.py')
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    db = sqlite3.connect((path / 'full.db3').resolve().as_uri() + '?mode=ro&immutable=1', uri=True)
    stack.callback(db.close)
    sensor = common.topic(db, '/hilti/image', 'sensor_msgs/msg/Image')

    def decode(ns):
        data = common.message(db, sensor, ns)
        _, end = common.read_string(data, 12)
        pos = (end + 3) & ~3
        h, w = struct.unpack_from('<II', data, pos)
        encoding, end = common.read_string(data, pos + 8)
        channels = {b'mono8': 1, b'8UC1': 1, b'bgr8': 3, b'rgb8': 3}.get(encoding)
        if not channels or not w or not h or end >= len(data) or data[end] not in (0, 1):
            raise ValueError("Unsupported CDR image")
        pos = (end + 4) & ~3
        step, size = struct.unpack_from('<II', data, pos)
        pos += 8
        if step < w * channels or size != step * h or not 0 <= len(data) - pos - size <= 3:
            raise ValueError("Invalid image buffer")
        img = np.frombuffer(data, np.uint8, size, offset=pos).reshape(h, step)[:, :w * channels]
        if channels == 1:
            return img
        conversion = cv2.COLOR_BGR2GRAY if encoding == b'bgr8' else cv2.COLOR_RGB2GRAY
        return cv2.cvtColor(img.reshape(h, w, 3), conversion)
    return decode


def sparse_depth(xyz, pose, k, shape, near, far):
    """Nearest positive optical-axis depth, no dilation, pinhole or equidistant KB4."""
    h, w = shape
    cam = (xyz - pose[:3, 3]) @ pose[:3, :3]
    cam = cam[np.isfinite(cam).all(axis=1) & (cam[:, 2] >= near) & (cam[:, 2] <= far)]
    xy = cam[:, :2] / cam[:, 2:]
    if len(k) == 8:
        radius = np.linalg.norm(xy, axis=-1)
        theta = np.arctan(radius)
        xy *= (kb_radius(theta, k[4:]) / np.maximum(radius, 1e-12))[:, None]
    xy = xy * k[:2] + k[2:4]
    ok = ((xy >= -.5) & (xy < np.array([w, h]) - .5)).all(axis=1)
    u, v = np.floor(xy[ok] + .5).astype(int).T
    z = np.full((h, w), np.inf, np.float32)
    np.minimum.at(z, (v, u), cam[ok, 2])
    z[~np.isfinite(z)] = 0
    return z


def kb_radius(theta, coeff):
    k1, k2, k3, k4 = coeff
    q = theta**2
    return theta * (1 + q*(k1 + q*(k2 + q*(k3 + q*k4))))


def validate_lens(k, shape):
    if len(k) != 8:
        return
    h, w = shape
    corners = np.array([[0, 0], [w-1, 0], [0, h-1], [w-1, h-1]])
    max_radius = np.linalg.norm((corners - k[2:4]) / k[:2], axis=-1).max()
    curve = kb_radius(np.linspace(0, np.deg2rad(89.), 2049), k[4:])
    end = curve.searchsorted(max_radius)
    if end == len(curve) or np.any(np.diff(curve[:end + 1]) <= 0):
        raise ValueError("Fisheye outside positive optical hemisphere. Rectify or crop first")


def directions(px, k):
    """Camera vectors per unit z, integer pixel centres, x right and y down."""
    xy = (px - k[2:4]) / k[:2]
    if len(k) == 8:
        rd = np.linalg.norm(xy, axis=-1)
        theta = rd.copy()
        k1, k2, k3, k4 = k[4:]
        for _ in range(10):
            q = theta**2
            grad = 1 + q*(3*k1 + q*(5*k2 + q*(7*k3 + q*9*k4)))
            theta -= (kb_radius(theta, k[4:]) - rd) / np.maximum(grad, 1e-8)
        if (not np.isfinite(theta).all() or (theta >= np.pi/2).any() or
                (np.abs(kb_radius(theta, k[4:]) - rd) > 1e-7).any()):
            raise ValueError("Cannot invert fisheye distortion")
        xy *= (np.tan(theta) / np.maximum(rd, 1e-12))[:, None]
    return np.column_stack((xy, np.ones(len(px))))


def from_camera(depth, k, pose):
    y, x = np.nonzero(depth)
    cam = directions(np.column_stack([x, y]), k) * depth[y, x, None]
    return cam @ pose[:3, :3].T + pose[:3, 3]


def load_image(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Image escaped the supplied root")
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None or img.dtype != np.uint8 or img.ndim not in (2, 3):
        raise ValueError(f"Expected an 8-bit image for {name}")
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def prepare(args):
    src = args.cloud
    scans = table(src / 'frames.csv')
    if not scans:
        raise ValueError("No scans")
    summary = None
    if (src / 'summary.json').is_file():
        summary = json.loads((src / 'summary.json').read_text())
        if summary.get('format') == 2 and (not (src / 'complete').exists()
                or int((src / 'complete').read_text()) != len(scans)
                or summary['scans'] != len(scans) or summary['points'] != int(scans[-1]['end_point'])):
            raise ValueError("Incomplete online recording")
        if not args.native and summary.get('corrections', 0) and not (src / 'corrections.jsonl').is_file():
            raise ValueError("Missing recorded loop corrections")
    stamps = np.array([int(r['stamp_ns']) for r in scans], np.int64)
    ends = np.array([int(r['end_point']) for r in scans], np.int64)
    starts = np.r_[0, ends[:-1]]
    if (np.any(np.diff(stamps) <= 0) or np.any(ends < starts)
            or [int(r['scan']) for r in scans] != list(range(1, 1+len(scans)))
            or (ends - starts).tolist() != [int(r['points']) for r in scans]):
        raise ValueError("Inconsistent scan offsets or timestamps")
    xyz = read_cloud(src / 'points.ply', int(ends[-1]))
    epoch, transforms = correction(src / 'corrections.jsonl', starts) if not args.native else (
        0, np.repeat(np.eye(4)[None], len(stamps), axis=0))
    optics = table(args.all_poses or src / 'optics.csv')
    if (args.images and args.images.is_dir() and len({r['stamp_ns'] for r in optics}) < len(optics)
            and not all(r.get('file') for r in optics)):
        raise ValueError("Supply unique image file names for simultaneous cameras")
    if not args.all_poses and [int(r['stamp_ns']) for r in optics] != stamps.tolist():
        raise ValueError("Synchronized optics and scans do not agree")
    if args.all_poses and args.images is None:
        raise ValueError("--all-poses requires --images")
    if not 0 < args.near < args.far or args.tolerance_ms < 0:
        raise ValueError("Invalid range or time tolerance")
    args.out.mkdir(parents=True, exist_ok=False)
    records, seen = [], set()
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    with ExitStack() as stack:
        get_bag = bag_source(args.bag, stack) if args.bag else None
        preview = stack.enter_context((src / 'camera.bin').open('rb')) if args.preview else None
        raw = None
        if args.images and args.images.is_file():
            raw = np.load(args.images, mmap_mode='r', allow_pickle=False)
            if raw.dtype != np.uint8 or raw.ndim != 3 or len(raw) != len(optics):
                raise ValueError("Expected one raw uint8 image per optics row, shape [N,H,W]")
        for row_id, r in enumerate(optics):
            ns = int(r['stamp_ns'])
            j = int(stamps.searchsorted(ns))
            i = min((a for a in (j - 1, j) if 0 <= a < len(stamps)),
                    key=lambda a: abs(int(stamps[a]) - ns))
            scan = scans[i]
            if not args.all_poses and scan.get('has_image', '1').lower() in ('0', 'false', 'no'):
                continue
            name = r.get('camera', '0')
            if (ns, name) in seen:
                raise ValueError("Camera/timestamp pairs must be unique")
            seen.add((ns, name))
            if get_bag:
                img = get_bag(ns)
            elif preview:
                start = int(scans[i-1]['end_photo']) if i else 0
                size = int(scan['end_photo']) - start
                if not 0 < size <= 64 * 1024**2:
                    raise ValueError("Missing or invalid JPEG slice")
                preview.seek(start)
                img = cv2.imdecode(np.frombuffer(preview.read(size), np.uint8), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    raise ValueError("Cannot decode preview")
                img = cv2.flip(img, -1)
            elif raw is not None:
                if r.get('image_id') and int(r['image_id']) != row_id:
                    raise ValueError("Raw stack requires sequential image_id starting at 0")
                img = raw[row_id]
            else:
                img = load_image(args.images, r.get('file') or f'{ns}.png')
            keys = ['fx', 'fy', 'cx', 'cy']
            lens = ['k1', 'k2', 'k3', 'k4']
            if any(r.get(key) for key in lens):
                if not all(r.get(key) for key in lens):
                    raise ValueError("Specify all four equidistant distortion coefficients")
                keys.extend(lens)
            k = np.array([float(r[key]) for key in keys])
            if r.get('width') and r.get('height') and img.shape != (int(r['height']), int(r['width'])):
                raise ValueError("Resolution and calibration disagree")
            if not (np.isfinite(k).all() and np.all(k[:2] > 0)):
                raise ValueError("Invalid camera calibration")
            validate_lens(k, img.shape)
            native = rigid([r[f't{a}{b}'] for a in range(3) for b in range(4)])
            if not args.all_poses and 'px' in scan:
                saved = [float(scan[x]) for x in ('px', 'py', 'pz', 'dx', 'dy', 'dz')]
                actual = np.r_[native[:3, 3], native[:3, 2]] * [1, -1, -1, 1, -1, -1]
                if not np.allclose(saved, actual, atol=1e-5, rtol=0):
                    raise ValueError("Camera and recorded projection come from different runs")
            # Exposure with a separate pose belongs to the block active at its timestamp.
            owner = max(0, int(stamps.searchsorted(ns, side='right')) - 1)
            pose = transforms[owner] @ native
            depth = np.zeros(img.shape, dtype=np.float32)
            delta = int(stamps[i]) - ns
            if abs(delta) <= args.tolerance_ms * 1e6:
                T = transforms[i]
                pts = xyz[starts[i]:ends[i]].astype(np.float64) @ T[:3, :3].T + T[:3, 3]
                depth = sparse_depth(pts, pose, k, img.shape, args.near, args.far)
            # Bound only by valid reprojections and actual camera centres.
            points = np.vstack([pose[:3, 3], from_camera(depth, k, pose)])
            lo, hi = np.minimum(lo, points.min(0)), np.maximum(hi, points.max(0))
            frame = len(records)
            np.savez_compressed(args.out / f'{frame:07d}.npz', image=img, z=depth)
            digest = hashlib.sha256(img.tobytes())
            digest.update(depth.tobytes())
            records.append(dict(stamp_ns=ns, sha256=digest.hexdigest(), camera=name, pose=pose.tolist(), k=k.tolist(),
                                shape=list(img.shape), depth_pixels=int(np.count_nonzero(depth)),
                                nearest_scan_dt_ns=delta))
    if not records or not sum(v['depth_pixels'] for v in records):
        raise ValueError("No synchronized LiDAR supervision. Check calibration and timestamps")
    meta = dict(version=1, epoch=epoch, bounds=[(lo - .25).tolist(), (hi + .25).tolist()],
                source='preview' if args.preview else 'bag' if args.bag else 'images', frames=records)
    (args.out / 'scene.json').write_text(json.dumps(meta, allow_nan=False))
    print(f"Prepared {len(records)} exposures at original resolution, epoch {epoch}")
