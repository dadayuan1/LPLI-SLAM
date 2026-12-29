"""Read the LAB exposure packet format and produce sealed, model-free observations."""
import csv
from pathlib import Path

import cv2
import numpy as np
import scipy

from .cache import Observation, digest, dump, read, seal, tag, text_digest
from .geometry import prepare_points, project_scans, read_lab_scans
from .masks import prepare_masks


def _rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def aligned_frames(frames_path, keyframes_path, map_id=0):
    """Bind a single map's keyframe ID *and* timestamp to each exposure."""
    keyframes = {}
    for row in _rows(keyframes_path):
        if int(row["map_id"]) == map_id:
            k = int(row["kf_id"])
            if k in keyframes:
                raise ValueError(f"duplicate keyframe in selected map: {k}")
            keyframes[k] = row
    result = []
    for row in _rows(frames_path):
        k, stamp = int(row["kf_id"]), int(row["image_stamp_ns"])
        if (not 0 <= k < 2**31 or stamp < 0 or k not in keyframes
                or result and (k != result[-1][0]+1 or stamp <= result[-1][1])):
            raise ValueError(f"missing or out-of-order frame {k}")
        pose = keyframes[k]
        offset = stamp - int(pose["stamp_ns"])
        if abs(offset) > 1000 or (row.get("pose_stamp_offset_ns")
                                  and int(row["pose_stamp_offset_ns"]) != offset):
            raise ValueError(f"kf{k:03}: exposure/pose mismatch ({offset} ns)")
        camera = np.array([float(pose[key]) for key in ("tx", "ty", "tz")])
        if not np.isfinite(camera).all():
            raise ValueError("invalid camera center")
        if any(axis in row for axis in "xyz"):
            xyz = np.array([float(row[key]) for key in "xyz"])
            if not np.allclose(xyz, camera, atol=1e-6, rtol=0):
                raise ValueError(f"kf{k:03}: inconsistent recorded camera centers")
            camera = xyz
        result.append((k, stamp, camera))
    if not result:
        raise ValueError("empty frame list")
    return result


def read_states(path):
    states = {}
    for row in _rows(path):
        stamp = int(row["stamp_ns"])
        if stamp in states:
            raise ValueError(f"duplicate body state {stamp}")
        states[stamp] = [float(row[x]) for x in "px py pz qx qy qz qw".split()]
    return states


def prepare_frame(k, bank, response, projection, *, camera=None, vectors=None, model=None):
    """Use explicit paired vectors or a local model. Return JSON metadata and NPZ arrays."""
    if (vectors is None) == (model is None):
        raise ValueError("supply either vectors or a local model")
    if tuple(bank.shape[1:]) != tuple(projection.image_shape):
        raise ValueError("mask grid differs from projected image size")
    masks, roots, info = prepare_masks(k, bank, response)
    if model is not None:
        from .encoders import encode_texts
        vectors = encode_texts(roots, model)
    if set(vectors) != set(masks):
        raise ValueError(f"kf{k:03}: expected exactly one vector pair per eligible root")
    clouds = prepare_points(projection, masks, camera=camera)
    arrays, events, detections = {}, [], {}
    for row in roots:
        mid = row["mask_id"]
        t = tag(k, mid)
        cloud = clouds[mid]
        v = vectors[mid]
        counts = [len(group) for group in cloud.clusters]
        obs = Observation(mid, row["name"], row["description"], cloud.kind, counts,
                          cloud.points, v)
        obs.check()
        events.append(dict(tag=t, kf=k, mask_id=mid, name=obs.name, description=obs.description,
                           counts=counts, kind=obs.kind, prune=cloud.audit["prune"]))
        detections[str(mid)] = {j: x for j, x in cloud.audit.items() if j not in ("prune", "counts")}
        arrays[t + "_vectors"] = v
        arrays[t + "_points"] = cloud.points
    info.update(events=events, lidar=dict(detections=detections,
                scans=dict(scans_used=len(projection.stamps), stamps=list(projection.stamps))))
    return info, arrays


def check_binding(metadata, k, stamp, map_id, sam_hash):
    """Check explicit provenance, including the original archive's scan stamps."""
    stamps = metadata.get("lidar", {}).get("scans", {}).get("stamps", [])
    time = metadata.get("exposure_ns", stamps[-1] if stamps else None)
    if (type(time) is not int or time != stamp or metadata.get("map_id", 0) != map_id
            or metadata.get("kf", k) != k or metadata.get("sam_sha256") != sam_hash
            or (stamps and stamps[-1] != stamp)):
        raise ValueError(f"kf{k:03}: wrong exposure, map, or mask source")


def load_features(path, k, stamp, map_id, meta, response):
    sidecar = path.with_suffix(".json")
    old = read(sidecar) if sidecar.exists() else None
    if old is not None:
        check_binding(old, k, stamp, map_id, meta["sam_sha256"])
        if old.get("source_sha256") != meta["source_sha256"]:
            raise ValueError("annotation digest differs from the archived text cache")
    with np.load(path, allow_pickle=False) as z:
        features = {}
        for key in z.files:
            if not key.endswith("_vectors"):
                continue
            parts = key.split("_")
            if len(parts) != 3 or not parts[1].isdigit():
                raise ValueError(f"unexpected vector key {key}")
            mid = int(parts[1])
            if mid in features or tag(k, mid) + "_vectors" != key:
                raise ValueError(f"duplicate or noncanonical vector key {key}")
            features[mid] = z[key]
        lookup = {item["mask_id"]: item for item in response["items"]}
        signature = text_digest([lookup[mid] for mid in sorted(features)])
        if old is None:
            check_binding(response, k, stamp, map_id, meta["sam_sha256"])
            if "text_sha256" not in z or z["text_sha256"].item() != signature:
                raise ValueError("missing or inconsistent text fingerprint")
        elif text_digest(old["events"]) != signature:
            raise ValueError("archived text differs from root annotations")
    return features


def prepare(*, frames, keyframes, states, calibration, bag, masks, annotations, out,
            vectors=None, model=None, map_id=0):
    if (vectors is None) == (model is None):
        raise ValueError("supply either --vectors or --model")
    sequence = aligned_frames(frames, keyframes, map_id)
    poses = read_states(states)
    cal = read(calibration)
    files = dict(frames=frames, keyframes=keyframes, states=states, calibration=calibration, bag=bag)
    if model is not None:
        files.update({"text/" + str(p.relative_to(model)): p for p in model.rglob("*")
                      if p.is_file() and p.suffix in (".json", ".txt", ".safetensors")})
    inputs = {key: digest(path) for key, path in files.items()}
    out.mkdir(parents=True, exist_ok=False)
    marker = out / ".incomplete"
    marker.touch(exist_ok=False)
    for k, stamp, camera in sequence:
        f = f"kf{k:03}"
        sam = masks / (f + "-masks.npz")
        source = annotations / (f + ".json")
        if not source.is_file():
            source = annotations / f / "原始返回.json"
        response = read(source)
        with np.load(sam, allow_pickle=False) as z:
            bank = z["masks"]
        if bank.dtype != np.bool_ or bank.ndim != 3 or bank.shape[1:] != (540, 720):
            raise ValueError(f"{f}: LAB needs bool masks[N,540,720]")
        features, meta = None, dict(source_sha256=digest(source), sam_sha256=digest(sam))
        if vectors is not None:
            path = vectors / (f + ".npz")
            meta.update(vectors_sha256=digest(path))
            features = load_features(path, k, stamp, map_id, meta, response)
        else:
            check_binding(response, k, stamp, map_id, meta["sam_sha256"])
        if "exposure_ns" in response:
            check_binding(response, k, stamp, map_id, meta["sam_sha256"])
        projection = project_scans(read_lab_scans(bag, stamp), poses, stamp, cal["T_BL"],
                                   cal["T_BC"], cal["intrinsics"], (540, 720))
        if np.linalg.norm(projection.camera - camera) > 0.001:
            raise ValueError(f"{f}: body pose and camera center disagree by more than 1 mm")
        if not projection.stamps or projection.stamps[-1] != stamp:
            raise ValueError(f"{f}: missing scan ending at the exposure")
        info, arrays = prepare_frame(k, bank, response, projection, camera=camera,
                                     vectors=features, model=model)
        info.update(**meta, exposure_ns=stamp, map_id=map_id)
        np.savez_compressed(out / (f + ".npz"), **arrays)
        dump(out / (f + ".json"), info)
    seal(out, dict(map_id=map_id, rotate_180=True, input_sha256=inputs,
                   numpy=np.__version__, scipy=scipy.__version__, opencv=cv2.__version__,
                   opencv_threads=cv2.getNumThreads(),
                   vector_source="supplied" if vectors is not None else "local-model"))
    marker.unlink()
    return len(sequence)
