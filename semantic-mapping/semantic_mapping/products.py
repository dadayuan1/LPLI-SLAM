"""Map packaging, exact reference comparison and metric point-cloud handoff."""
import colorsys
from pathlib import Path
import numpy as np
from .cache import checked_keys, checked_schema, digest, dump, fingerprint, frame_ids, frames, read
from .mapper import Mapper, VOXEL_M

SUMMARY_KEYS = ("start end frames raw kept roots observations objects single voxels merged "
                "hold_empty hold_other eligible_frames reobserved config").split()


def build(cache, out, config, *, allow_unsealed=False):
    cache, out = Path(cache), Path(out)
    if out.exists():
        raise FileExistsError(out)
    model = Mapper(config)
    manifest = cache / "manifest.json"
    before = fingerprint(cache)
    binding = digest(manifest) if manifest.exists() else None
    for info, observations in frames(cache, allow_unsealed=allow_unsealed):
        model.step(info, observations)
    if before != fingerprint(cache) or binding != (digest(manifest) if manifest.exists() else None):
        raise ValueError("cache changed during map construction")
    out.mkdir(exist_ok=False, parents=True)
    summary = model.save(out)
    dump(out / "inputs.json", dict(manifest_sha256=binding, files=before, voxel_m=VOXEL_M))
    index = {}
    for event in model.events:
        oid = event["oid"]
        if oid is None:
            continue
        obj = index.setdefault(oid, dict(names=[], views=[]))
        if event["name"] not in obj["names"]:
            obj["names"].append(event["name"])
        obj["views"].append(event["tag"])
        obj["voxels"] = event["total"]
    dump(out / "objects.json", index)
    return summary


def verify(actual, reference):
    """Require strict numeric equality including candidate provenance and voxel order."""
    actual, reference = Path(actual), Path(reference)
    if actual.resolve() == reference.resolve():
        raise ValueError("supply two different map directories")
    stats = read(actual / "summary.json")
    expected = read(reference / "summary.json")
    for key in SUMMARY_KEYS:
        if stats[key] != expected[key]:
            raise ValueError(f"summary differs: {key}")
    for file in ("map.json", "candidates.json"):
        left, right = (read(p / file) for p in (actual, reference))
        if left != right:
            if isinstance(left, dict):
                first = next(k for k in sorted(set(left) | set(right))
                             if k not in left or k not in right or left[k] != right[k])
            else:
                first = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b),
                             min(len(left), len(right)))
            raise ValueError(f"{file}: first difference at {first}")
        if len(left) != stats["observations"]:
            raise ValueError(f"{file}: inconsistent observation count")
    with (np.load(actual / "map-voxels.npz", allow_pickle=False) as a,
          np.load(reference / "map-voxels.npz", allow_pickle=False) as b):
        if set(a) != set(b) or len(a.files) != len(b.files) or len(a.files) != 2*stats["objects"]:
            raise ValueError("voxel array names or counts differ")
        for key in a:
            x, y = a[key], b[key]
            if x.dtype != y.dtype or not np.array_equal(x, y):
                raise ValueError(f"voxel array differs: {key}")
    return dict(exact=True, **{k: stats[k] for k in ("frames", "observations", "objects", "voxels")})


def export_ply(directory, output):
    """Write an ASCII PLY with stable instance colors and explicit integer IDs."""
    directory = Path(directory)
    events = read(directory / "map.json")
    ids = sorted({r["oid"] for r in events if r["oid"]})
    total = read(directory / "summary.json")["voxels"]
    vertices = []
    with np.load(directory / "map-voxels.npz", allow_pickle=False) as z:
        if set(z) != {i + suffix for i in ids for suffix in ("_xyz", "_time")}:
            raise ValueError("inconsistent IDs in map")
        for oid in ids:
            if (not oid.startswith("O") or not oid[1:].isdigit()
                    or not 0 < int(oid[1:]) < 2**31 or f"O{int(oid[1:]):03}" != oid):
                raise ValueError(f"noncanonical object ID: {oid}")
            xyz, times = z[oid + "_xyz"], z[oid + "_time"]
            if (xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.shape != times.shape
                    or not np.isfinite(xyz).all() or times.dtype.kind not in "iu"):
                raise ValueError(f"{oid}: invalid voxel data")
            writes = [r for r in events if r["oid"] == oid]
            seen = [r["kf"] for r in writes]
            first, last, count = times.T
            if (not len(xyz) or len(xyz) != writes[-1]["total"] or seen != sorted(set(seen))
                    or np.any(times >= 2**31) or np.any(times < 0)
                    or first.min() != seen[0] or last.max() != seen[-1]
                    or np.any(first > last) or np.any(count < 1) or np.any(count > len(seen))
                    or np.any(count > last-first+1) or not np.isin(times[:, :2], seen).all()
                    or int(count.sum()) != len(xyz) + sum(r["refreshed"] for r in writes)):
                raise ValueError(f"{oid}: invalid history")
            vertices.append((int(oid[1:]), xyz, times))
    if total != sum(len(xyz) for _, xyz, _ in vertices):
        raise ValueError("incorrect map size")
    with Path(output).open("x", encoding="ascii", newline="\n") as stream:
        stream.write(f"ply\nformat ascii 1.0\ncomment world coordinates in metres\nelement vertex {total}\n")
        for typ, names in (("double", "x y z"), ("uchar", "red green blue"),
                           ("int", "object_id first_kf last_kf observations")):
            for name in names.split():
                stream.write(f"property {typ} {name}\n")
        stream.write("end_header\n")
        for identifier, xyz, times in vertices:
            rgb = colorsys.hsv_to_rgb((identifier * 0.61803398875) % 1, .67, .95)
            color = " ".join(str(round(c*255)) for c in rgb)
            for (x, y, z), (first, last, count) in zip(xyz, times, strict=True):
                stream.write(f"{x:.17g} {y:.17g} {z:.17g} {color} {identifier} "
                             f"{first} {last} {count}\n")
    return total


def verify_cache(cache, reference):
    """Check mapping inputs and diagnostics. Compare masks only for two old caches.

    Accept a trusted pre-manifest reference. Ignore archive packaging and extra
    metadata. Historical stamps include available pose endpoints, whereas new
    stamps denote complete sweeps. Compare only the used sweep ends.
    """
    cache, reference = Path(cache), Path(reference)
    if cache.resolve() == reference.resolve():
        raise ValueError("supply two different cache directories")
    ids = frame_ids(cache)
    if ids != frame_ids(reference):
        raise ValueError("keyframes differ")
    schema = checked_schema(cache)
    reference_schema = checked_schema(reference, allow_unsealed=True)
    counts = dict(frames=len(ids), observations=0, points=0, arrays=0, masks_compared=0)
    for k in ids:
        f = f"kf{k:03}"
        x, y = [read(p / (f + ".json")) for p in (cache, reference)]
        for key in ("kf", "raw", "kept", "roots", "source_sha256", "sam_sha256",
                    "aliases", "groups", "events"):
            if x.get(key) != y.get(key):
                raise ValueError(f"{f}: metadata mismatch in {key}")
        if x["lidar"]["detections"] != y["lidar"]["detections"]:
            raise ValueError(f"{f}: sampling diagnostics differ")
        a, b = [r["lidar"]["scans"] for r in (x, y)]
        n = a["scans_used"]
        if (n != b["scans_used"] or (n and a["stamps"][-n:] != b["stamps"][-n:])
                or x.get("map_id", 0) != y.get("map_id", 0)
                or ("exposure_ns" in y and x["exposure_ns"] != y["exposure_ns"])):
            raise ValueError(f"{f}: scan or map mismatch")
        with (np.load(cache / (f + ".npz"), allow_pickle=False) as u,
              np.load(reference / (f + ".npz"), allow_pickle=False) as v):
            actual_keys = checked_keys(f, x["events"], u, schema)
            reference_keys = checked_keys(f, y["events"], v, reference_schema)
            for key in sorted(actual_keys & reference_keys):
                p, q = u[key], v[key]
                if p.dtype != q.dtype or not np.array_equal(p, q):
                    raise ValueError(f"array mismatch: {key}")
                counts["arrays"] += 1
                if key.endswith("_points"):
                    counts["points"] += len(p)
                elif key.endswith("_mask"):
                    counts["masks_compared"] += 1
        counts["observations"] += len(x["events"])
    return dict(exact=True, **counts)
