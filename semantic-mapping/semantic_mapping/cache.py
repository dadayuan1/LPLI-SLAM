"""Portable frame caches. Never unpickle data or silently fill missing frames."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def text_digest(roots):
    fields = [[r["mask_id"], r["name"], r["description"]] for r in roots]
    return sha256(json.dumps(fields, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def tag(k, mid):
    return f"kf{k:03}_{mid:02}"


@dataclass
class Observation:
    mid: int
    name: str
    description: str
    kind: str
    counts: list
    xyz: np.ndarray
    vectors: np.ndarray

    def check(self):
        p, v = self.xyz, self.vectors
        if (type(self.mid) is not int or self.mid < 1
                or any(not isinstance(s, str) or not s.strip() for s in (self.name, self.description))
                or self.kind not in ("normal", "sparse", "image")
                or not isinstance(self.counts, list)
                or any(type(n) is not int or n < 1 for n in self.counts)
                or p.shape != (sum(self.counts), 3) or p.dtype.kind != "f"
                or not np.isfinite(p).all() or np.any(np.abs(p) > 8e7)
                or ((self.kind == "image") != (len(p) == 0))):
            raise ValueError(f"invalid observation #{self.mid}")
        if (v.ndim != 2 or v.shape[0] != 2 or not v.shape[1] or v.dtype.kind != "f"
                or not np.isfinite(v).all()
                or not np.allclose(np.linalg.norm(v, axis=1), 1., rtol=0, atol=2e-5)):
            raise ValueError(f"expected two unit vectors for #{self.mid}")


def frame_ids(directory):
    files = {p.stem for p in directory.glob("kf*.json")}
    if not files or files != {p.stem for p in directory.glob("kf*.npz")}:
        raise ValueError("expected paired kfNNN.json and kfNNN.npz files")
    if any(not re.fullmatch(r"kf[0-9]{3,}", f) for f in files):
        raise ValueError("invalid frame name")
    ids = sorted(int(s[2:]) for s in files)
    if (ids[-1] >= 2**31 or ids[-1] - ids[0] + 1 != len(ids)
            or {f"kf{i:03}" for i in ids} != files):
        raise ValueError("expected contiguous, canonically numbered keyframes")
    return ids


def fingerprint(directory):
    return {p.name: digest(p) for p in sorted(directory.glob("kf*"))
            if p.suffix in (".npz", ".json")}


def seal(directory, provenance):
    frame_ids(directory)
    dump(directory / "manifest.json", dict(schema=2, provenance=provenance,
                                           files=fingerprint(directory)))


def checked_schema(directory, *, allow_unsealed=False):
    manifest = directory / "manifest.json"
    if manifest.is_file():
        data = read(manifest)
        schema = data.get("schema")
        if type(schema) is not int or schema not in (1, 2):
            raise ValueError("unsupported observation cache schema")
        if data.get("files") != fingerprint(directory):
            raise ValueError("frame list or digest differs from manifest")
        return schema
    if (directory / ".incomplete").exists() or not allow_unsealed:
        raise ValueError("missing manifest.json, use --legacy-cache only for trusted archives")
    return None


def checked_keys(frame, rows, arrays, schema):
    """Check the NPZ directory without loading legacy mask pixels."""
    tags = [row["tag"] for row in rows]
    required = {t + suffix for t in tags for suffix in ("_points", "_vectors")}
    keys = set(arrays.files)
    if len(keys) == len(arrays.files) and len(required) == 2 * len(tags):
        if schema != 1 and keys == required:
            return keys
        if schema != 2 and keys == required | {t + "_mask" for t in tags}:
            return keys
    raise ValueError(f"{frame}: wrong array keys")


def frames(directory, *, allow_unsealed=False):
    """Read an entire sequence in chronological order. Legacy input requires opt-in."""
    directory = Path(directory)
    ids = frame_ids(directory)
    schema = checked_schema(directory, allow_unsealed=allow_unsealed)
    signature = None
    for k in ids:
        frame = f"kf{k:03}"
        info = read(directory / (frame + ".json"))
        rows = info["events"]
        if (type(info["kf"]) is not int or info["kf"] != k or not isinstance(rows, list)
                or any(type(info[key]) is not int for key in ("raw", "kept", "roots"))
                or not info["raw"] >= info["kept"] >= info["roots"] >= len(rows)):
            raise ValueError(f"{frame}: invalid keyframe or counts")
        observations, seen = [], set()
        with np.load(directory / (frame + ".npz"), allow_pickle=False) as arrays:
            checked_keys(frame, rows, arrays, schema)
            for e in rows:
                m, t = e["mask_id"], e["tag"]
                if (type(m) is not int or m in seen or m > info["raw"]
                        or e["kf"] != k or t != tag(k, m)):
                    raise ValueError(f"{frame}: duplicate or inconsistent mask ID")
                seen.add(m)
                obs = Observation(m, e["name"], e["description"], e["kind"], e["counts"],
                                  arrays[t + "_points"], arrays[t + "_vectors"])
                obs.check()
                current = obs.vectors.dtype, obs.vectors.shape[1]
                if signature is not None and signature != current:
                    raise ValueError(f"{t}: inconsistent embedding dimensions or precision")
                signature = current
                observations.append(obs)
        yield info, observations
