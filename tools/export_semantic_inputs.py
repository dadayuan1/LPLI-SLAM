"""Join LAB LVI keyframes to raw images and exposure lidar by integer nanoseconds."""
import argparse
from contextlib import closing
import csv
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import struct
import subprocess
import sys
import tempfile

import cv2
import numpy as np


EXPORT = Path(__file__).resolve().parents[1] / "lvi" / "scripts" / "export_trajectory.py"


def topic(db, name, msg_type):
    rows = db.execute("SELECT id, type, serialization_format FROM topics WHERE name=?",
                      (name,)).fetchall()
    if len(rows) != 1 or rows[0][1:] != (msg_type, "cdr"):
        raise ValueError(f"expected one CDR topic {name} of type {msg_type}")
    return rows[0][0]


def message(db, topic_id, stamp, *, header_only=False):
    column = "substr(data,1,12)" if header_only else "data"
    rows = db.execute(f"SELECT {column} FROM messages WHERE topic_id=? AND timestamp=? LIMIT 2",
                      (topic_id, stamp)).fetchall()
    if len(rows) != 1:
        raise ValueError(f"expected exactly one message on topic {topic_id} at {stamp}")
    data = rows[0][0]
    if not isinstance(data, bytes) or data[:2] != b"\x00\x01":
        raise ValueError("expected little-endian CDR")
    sec, ns = struct.unpack_from("<iI", data, 4)
    if ns >= 10**9 or sec * 10**9 + ns != stamp:
        raise ValueError(f"header and exposure time disagree on topic {topic_id} at {stamp}")
    return data


def read_string(data, offset):
    count, = struct.unpack_from("<I", data, offset)
    start = offset + 4
    end = start + count
    if count < 1 or end > len(data) or data[end - 1]:
        raise ValueError("invalid CDR string")
    return data[start:end - 1], end


def decode_lab_image(data):
    # sensor_msgs/Image: Header, height, width, encoding, endian, step, data.
    _, end = read_string(data, 12)
    pos = (end + 3) & ~3
    height, width = struct.unpack_from("<II", data, pos)
    encoding, end = read_string(data, pos + 8)
    if (height, width) != (540, 720) or encoding not in (b"mono8", b"8UC1"):
        raise ValueError("only 720x540 monochrome LAB images are supported")
    if end >= len(data) or data[end] not in (0, 1):
        raise ValueError("invalid image endian flag")
    pos = (end + 1 + 3) & ~3
    step, size = struct.unpack_from("<II", data, pos)
    pos += 8
    if step < width or size != step * height or not 0 <= len(data) - pos - size <= 3:
        raise ValueError("invalid image stride or buffer size")
    return np.frombuffer(data, np.uint8, count=size, offset=pos).reshape(height, step)[:, :width]


def cameras(run, path, map_id):
    # Reuse the LVI exporter's T_WB @ T_BC and unique state matching rules.
    result = subprocess.run([sys.executable, "-B", str(EXPORT), str(run), str(path)],
                            capture_output=True, text=True)
    if result.returncode:
        reason = result.stderr.strip().splitlines()
        raise ValueError(reason[-1] if reason else "LVI export failed")
    with path.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(r["map_id"]) == map_id]
    if not rows:
        raise ValueError(f"no committed keyframes in map {map_id}")
    prev = None
    for row in rows:
        k = int(row["kf_id"])
        if not 0 <= k < 2**31 or (prev is not None and k != prev + 1):
            raise ValueError(f"non-contiguous keyframes in map {map_id} at {k}")
        prev = k
    return rows


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def inventory(run, bag, folder, map_id):
    # Use fixed local filenames. Never open a path supplied by the manifest.
    inputs = ("keyframes.csv", "states.csv", "calibration.json")
    outputs = ("frames.csv", "cameras.csv")
    images = {p.name: digest(p) for p in sorted((folder / "raw").glob("*.png"))}
    return dict(map_id=map_id, keyframes=len(images), pose="native T_WC",
                sha256={name: digest(run / "data" / name) for name in inputs},
                tables={name: digest(folder / name) for name in outputs},
                raw=images, bag_sha256=digest(bag))


def verify_annotations(folder, current):
    """Check the completed annotate templates against this exact export."""
    with (folder / "frames.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tag = f"kf{int(row['kf_id']):03}"
            path = folder / "annotations" / (tag + ".json")
            record = json.loads(path.read_text(encoding="utf-8"))
            expected = dict(frame=tag, exposure_ns=int(row["image_stamp_ns"]),
                            map_id=current["map_id"], image_sha256=current["raw"][tag + ".png"],
                            sam_sha256=digest(folder / "masks" / (tag + "-masks.npz")))
            if not isinstance(record, dict):
                raise ValueError(f"{tag}: invalid annotation")
            for key, value in expected.items():
                if type(record.get(key)) is not type(value) or record[key] != value:
                    raise ValueError(f"{tag}: annotation mismatch for {key}")


def verify(run, bag, folder, map_id):
    saved = json.loads((folder / "source.json").read_text(encoding="utf-8"))
    current = inventory(run, bag, folder, map_id)
    if not isinstance(saved, dict) or current.keys() != saved.keys():
        raise ValueError("invalid handoff manifest")
    for key, value in current.items():
        if saved[key] != value:
            if isinstance(value, dict) and isinstance(saved[key], dict):
                for name in sorted(value.keys() | saved[key].keys()):
                    if value.get(name) != saved[key].get(name):
                        raise ValueError(f"handoff mismatch: {key}/{name}")
            raise ValueError(f"handoff mismatch: {key}")
    if (folder / "annotations").exists():
        verify_annotations(folder, current)
    print(f"Verified map {map_id} and {current['keyframes']} keyframes against source.json")


def checked_bag(run, bag):
    if (run / "exit-code.txt").read_text().strip() != "0":
        raise ValueError("incomplete run")
    if (run / "manifest.json").is_file():
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or manifest.get("profile", "lab") != "lab":
            raise ValueError("select a LAB run")
    bag = bag.resolve(strict=True)
    if not bag.is_file() or any(Path(str(bag) + s).exists() for s in ("-wal", "-journal")):
        raise ValueError("expected one finalized SQLite bag file")
    return bag


def export(run, bag, out, map_id):
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"destination already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        rows = cameras(run, Path(temp) / "all.csv", map_id)
        stage = Path(temp) / "export"
        raw = stage / "raw"
        stage.mkdir(mode=0o700)
        raw.mkdir()
        with (stage / "cameras.csv").open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with closing(sqlite3.connect(bag.as_uri() + "?mode=ro", uri=True)) as db, \
                (stage / "frames.csv").open("x", newline="", encoding="utf-8") as f:
            db.execute("BEGIN")
            image = topic(db, "/hilti/image", "sensor_msgs/msg/Image")
            lidar = topic(db, "/livox/exposure_lidar", "livox_ros_driver2/msg/CustomMsg")
            writer = csv.writer(f)
            writer.writerow("image kf_id image_stamp_ns pose_stamp_offset_ns x y z".split())
            for row in rows:
                k, stamp = int(row["kf_id"]), int(row["stamp_ns"])
                message(db, lidar, stamp, header_only=True)
                pixels = decode_lab_image(message(db, image, stamp))
                name = f"kf{k:03}.png"
                if not cv2.imwrite(str(raw / name), pixels):
                    raise OSError(f"could not write {name}")
                writer.writerow([name, k, stamp, 0, row["tx"], row["ty"], row["tz"]])
        source = inventory(run, bag, stage, map_id)
        (stage / "source.json").write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
        if out.exists() or out.is_symlink():
            raise FileExistsError(f"destination already exists: {out}")
        stage.rename(out)
    print(f"map {map_id}: {len(rows)} keyframes, images and lidar timestamps matched")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="finished LVI replay directory")
    parser.add_argument("--bag", type=Path, required=True, help="matching LAB exposure .db3 file")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="new private output directory")
    action.add_argument("--verify", type=Path, help="verify an existing export before mapping")
    parser.add_argument("--map-id", type=int, default=0)
    args = parser.parse_args()
    try:
        bag = checked_bag(args.run, args.bag)
        if args.verify is not None:
            verify(args.run, bag, args.verify, args.map_id)
        else:
            export(args.run, bag, args.out, args.map_id)
    except (OSError, ValueError, KeyError, TypeError, OverflowError, sqlite3.Error,
            struct.error, cv2.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    os.umask(0o077)
    main()
