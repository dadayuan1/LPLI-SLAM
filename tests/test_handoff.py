"""Exercise the real localization-to-map CLIs on a tiny synthetic ROS 2 bag."""
from contextlib import closing
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import stat
import struct
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SEMANTICS = ROOT / "semantic-mapping"
STEP = 100_000_000
STAMPS = [1_650_000_000_000_000_043 + i * STEP for i in range(5)]
KEYS = STAMPS[-2:]
K = (400.0, 400.0, 360.0, 270.0)
LE_CDR = b"\x00\x01\x00\x00"


def header(stamp, frame, alignment):
    name = frame.encode("ascii") + b"\x00"
    data = struct.pack("<iII", *divmod(stamp, 10**9), len(name)) + name
    return data + bytes(-len(data) % alignment)


def pixels(stamp):
    # An asymmetric pattern distinguishes exposures and detects inadvertent rotation.
    raw = np.zeros((540, 720), np.uint8)
    raw[5:31, 70:90] = STAMPS.index(stamp) + 1
    raw[280:358, 345:458] = 170
    return raw


def image(stamp, *, stamp_offset=0, padding=0):
    raw = pixels(stamp)
    payload = np.pad(raw, ((0, 0), (0, padding)), constant_values=255)
    data = header(stamp + stamp_offset, "rig/cam0", 4)
    data += struct.pack("<III", *raw.shape, 6) + b"mono8\0" + bytes([0])
    data += bytes(-len(data) % 4)
    return LE_CDR + data + struct.pack("<II", payload.strides[0], payload.size) + payload.tobytes()


def lidar(stamp):
    # With a stationary rig, the second keyframe should revisit the same 36 cells.
    data = header(stamp, "lidar", 8)
    data += struct.pack("<QIB3xI", stamp - STEP, 36, 1, 36)
    for i in range(36):
        x, y = 0.60 + 0.05 * (i % 6), 0.18 + 0.05 * (i // 6)
        data += struct.pack("<IfffBBBx", i * 1_000_000, x, y, 3.2, 80, 0, 0)
    return LE_CDR + data[:-1]  # CDR adds padding only between points.


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields.split())
        writer.writerows(rows)


class TestHandoff(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run_dir = self.root / "run"
        self.data = self.run_dir / "data"
        self.data.mkdir(parents=True)
        (self.run_dir / "exit-code.txt").write_text("0\n")
        bc = np.eye(4)
        bc[0, 3] = 0.5
        cal = dict(T_BL=np.eye(4).tolist(), T_BC=bc.tolist(), intrinsics=K)
        (self.data / "calibration.json").write_text(json.dumps(cal))
        write_csv(self.data / "states.csv", "stamp_ns px py pz qx qy qz qw",
                  [[t, 10, -3, 1, 0, 0, 0, 1] for t in STAMPS])
        write_csv(self.data / "keyframes.csv", "map_id kf_id stamp_ns tx ty tz qx qy qz qw fx fy cx cy",
                  [[0, k, t - 43, 10.5, -3, 1, 0, 0, 0, 1, *K] for k, t in enumerate(KEYS)])
        self.out = self.root / "export"
        self.bag = self.root / "synthetic #1.db3"
        with closing(sqlite3.connect(self.bag)) as db:
            db.executescript("""
                CREATE TABLE topics(id INTEGER PRIMARY KEY, name TEXT, type TEXT,
                                    serialization_format TEXT);
                CREATE TABLE messages(id INTEGER PRIMARY KEY, topic_id INTEGER,
                                      timestamp INTEGER, data BLOB);
                INSERT INTO topics VALUES(2, '/hilti/image', 'sensor_msgs/msg/Image', 'cdr');
                INSERT INTO topics VALUES(5, '/livox/exposure_lidar',
                                          'livox_ros_driver2/msg/CustomMsg', 'cdr');
            """)
            for t in STAMPS:
                db.executemany("INSERT INTO messages(topic_id,timestamp,data) VALUES(?,?,?)",
                               [(2, t, image(t, padding=8 if t == KEYS[-1] else 0)), (5, t, lidar(t))])
            db.commit()

    def invoke(self, cwd, *args, success=True):
        result = subprocess.run([sys.executable, "-B", *map(str, args)], cwd=cwd,
                                capture_output=True, text=True, timeout=40)
        if success:
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        else:
            self.assertNotEqual(result.returncode, 0, "invalid input was accepted")
            self.assertNotIn("Traceback", result.stderr)

    def export(self, map_id=0, success=True):
        existed = self.out.exists()
        self.invoke(ROOT, "tools/export_semantic_inputs.py", "--run", self.run_dir,
                    "--bag", self.bag, "--out", self.out, "--map-id", map_id, success=success)
        if not success and not existed:
            self.assertFalse(self.out.exists(), "partial export was published on error")

    def verify(self, map_id=0, success=True):
        self.invoke(ROOT, "tools/export_semantic_inputs.py", "--run", self.run_dir,
                    "--bag", self.bag, "--verify", self.out, "--map-id", map_id, success=success)

    def test_private_export_and_verification(self):
        self.export()
        self.assertEqual(stat.S_IMODE(self.out.stat().st_mode), 0o700)
        before = {p: p.read_bytes() for p in self.out.rglob("*") if p.is_file()}
        self.verify()
        self.assertEqual(before, {p: p.read_bytes() for p in self.out.rglob("*") if p.is_file()})
        other = self.root / "second"
        self.invoke(ROOT, "tools/export_semantic_inputs.py", "--run", self.run_dir,
                    "--bag", self.bag, "--verify", self.out, "--out", other, success=False)
        self.assertFalse(other.exists())

    def test_existing_directory_is_preserved(self):
        self.out.mkdir()
        self.export(success=False)
        self.assertEqual(list(self.out.iterdir()), [])
        existing = self.out / "frames.csv"
        existing.write_bytes(b"existing user file")
        self.export(success=False)
        self.assertEqual(list(self.out.iterdir()), [existing])
        self.assertEqual(existing.read_bytes(), b"existing user file")

    def test_verify_rejects_changes_to_any_bound_file(self):
        self.export()
        self.verify()
        files = [self.data / name for name in ("states.csv", "keyframes.csv", "calibration.json")]
        files.extend(self.out / name for name in ("frames.csv", "cameras.csv",
                                                  "raw/kf000.png", "raw/kf001.png"))
        files.append(self.bag)
        for path in files:
            with self.subTest(file=path.name):
                original = path.read_bytes()
                try:
                    if path == self.bag:
                        # Keep the database valid and both exported exposures unchanged.
                        with closing(sqlite3.connect(path)) as db:
                            db.execute("PRAGMA user_version = 7")
                            db.commit()
                    elif path.suffix == ".png":
                        changed = cv2.imread(str(path), 0)
                        changed[0, 0] ^= 1
                        self.assertTrue(cv2.imwrite(str(path), changed))
                    else:
                        # A trailing newline preserves the parsed JSON/CSV values.
                        path.write_bytes(original + b"\n")
                    self.assertNotEqual(original, path.read_bytes())
                    self.verify(success=False)
                finally:
                    path.write_bytes(original)
        self.verify()

    def export_with_annotations(self):
        original = self.bag.read_bytes()
        self.export()
        source = json.loads((self.out / "source.json").read_text())
        self.assertEqual((source["map_id"], source["keyframes"]), (0, 2))
        for name in ("states.csv", "keyframes.csv", "calibration.json"):
            expected = hashlib.sha256((self.data / name).read_bytes()).hexdigest()
            self.assertEqual(source["sha256"][name], expected)
        cameras = read_csv(self.out / "cameras.csv")
        frames = read_csv(self.out / "frames.csv")
        self.assertEqual([int(r["stamp_ns"]) for r in cameras], KEYS)
        self.assertEqual([int(r["kf_stamp_ns"]) for r in cameras], [t - 43 for t in KEYS])
        self.assertEqual([int(r["image_stamp_ns"]) for r in frames], KEYS)
        self.assertEqual([int(r["kf_id"]) for r in frames], [0, 1])
        for name in ("masks", "annotations", "vectors"):
            (self.out / name).mkdir()
        for k, frame in enumerate(frames):
            tag = f"kf{k:03}"
            self.assertEqual(int(frame["pose_stamp_offset_ns"]), 0)
            self.assertEqual(Path(frame["image"]).name, tag + ".png")
            self.assertFalse(Path(frame["image"]).is_absolute())
            np.testing.assert_allclose([float(frame[a]) for a in "xyz"], [10.5, -3, 1])
            raw = self.out / "raw" / f"{tag}.png"
            np.testing.assert_array_equal(cv2.imread(str(raw), 0), pixels(KEYS[k]))
            # LAB mask coordinates are rotated by 180 degrees relative to the raw image.
            masks = np.zeros((1, 540, 720), bool)
            masks[0, 182:260, 262:375] = True
            bank = self.out / "masks" / f"{tag}-masks.npz"
            np.savez_compressed(bank, masks=masks)
            item = dict(mask_id=1, name="panel", description="flat square", extent="whole",
                        semantic_layer="object", relation="none", parent_mask_id=None)
            response = dict(frame=tag, map_id=0, exposure_ns=KEYS[k], items=[item],
                            image_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
                            sam_sha256=hashlib.sha256(bank.read_bytes()).hexdigest())
            (self.out / "annotations" / f"{tag}.json").write_text(json.dumps(response))
            text = json.dumps([[1, item["name"], item["description"]]], separators=(",", ":"))
            np.savez(self.out / "vectors" / f"{tag}.npz",
                     text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                     **{tag + "_01_vectors": np.eye(2, dtype=np.float32)})
        self.verify()
        self.assertEqual(self.bag.read_bytes(), original)

    def test_annotation_binding(self):
        self.export_with_annotations()
        path = self.out / "annotations" / "kf001.json"
        original = json.loads(path.read_text())
        first = self.out / "raw" / "kf000.png"
        wrong = dict(frame="kf000", map_id=1, exposure_ns=KEYS[1] + 1,
                     image_sha256=hashlib.sha256(first.read_bytes()).hexdigest(),
                     sam_sha256="0" * 64)
        for field, value in wrong.items():
            with self.subTest(field=field):
                path.write_text(json.dumps({**original, field: value}))
                self.verify(success=False)
        path.write_text(json.dumps(original))
        self.verify()
        bank = self.out / "masks" / "kf001-masks.npz"
        np.savez_compressed(bank, masks=np.zeros((1, 540, 720), bool))
        self.verify(success=False)

    def test_two_exposures_to_one_object(self):
        original = self.bag.read_bytes()
        self.export_with_annotations()
        cache, output = self.root / "cache", self.root / "map"
        self.invoke(SEMANTICS, "-m", "semantic_mapping", "prepare",
                    "--frames", self.out / "frames.csv", "--keyframes", self.out / "cameras.csv",
                    "--states", self.data / "states.csv", "--calibration", self.data / "calibration.json",
                    "--bag", self.bag, "--masks", self.out / "masks", "--map-id", "0",
                    "--annotations", self.out / "annotations", "--vectors", self.out / "vectors",
                    "--out", cache)
        for frame in ("kf000", "kf001"):
            with np.load(cache / f"{frame}.npz", allow_pickle=False) as data:
                self.assertEqual(set(data.files), {frame + "_01_points", frame + "_01_vectors"})
            self.assertTrue((self.out / "masks" / f"{frame}-masks.npz").is_file())
        self.invoke(SEMANTICS, "-m", "semantic_mapping", "build", "--cache", cache, "--out", output)
        summary = json.loads((output / "summary.json").read_text())
        self.assertEqual([summary[k] for k in ("frames", "observations", "objects", "merged")],
                         [2, 2, 1, 1])
        self.assertEqual(summary["voxels"], 36)
        self.assertEqual(summary["reobserved"], 36)
        with np.load(output / "map-voxels.npz", allow_pickle=False) as data:
            np.testing.assert_allclose(data["O001_xyz"].min(axis=0), [10.60, -2.82, 4.2])
            np.testing.assert_array_equal(data["O001_time"], np.tile([0, 1, 2], (36, 1)))
        self.assertEqual(self.bag.read_bytes(), original)

    def test_explicit_map_with_reused_keyframe_id(self):
        path = self.data / "keyframes.csv"
        entries = read_csv(path)
        entries[1].update(map_id="7", kf_id="0")
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(entries[0]))
            writer.writeheader()
            writer.writerows(entries)
        self.export(map_id=7)
        self.verify(map_id=7)
        self.verify(map_id=0, success=False)
        self.assertEqual([r["map_id"] for r in read_csv(self.out / "cameras.csv")], ["7"])
        frames = read_csv(self.out / "frames.csv")
        self.assertEqual([(int(r["kf_id"]), int(r["image_stamp_ns"])) for r in frames],
                         [(0, STAMPS[-1])])
        actual = cv2.imread(str(self.out / "raw" / "kf000.png"), 0)
        np.testing.assert_array_equal(actual, pixels(STAMPS[-1]))

    def test_wrong_header_timestamp(self):
        with closing(sqlite3.connect(self.bag)) as db:
            db.execute("UPDATE messages SET data=? WHERE topic_id=2 AND timestamp=?",
                       (image(KEYS[-1], stamp_offset=1), KEYS[-1]))
            db.commit()
        self.export(success=False)

    def test_truncated_image_payload(self):
        with closing(sqlite3.connect(self.bag)) as db:
            db.execute("UPDATE messages SET data=? WHERE topic_id=2 AND timestamp=?",
                       (image(KEYS[0])[:-1], KEYS[0]))
            db.commit()
        self.export(success=False)

    def test_duplicate_lidar_exposure(self):
        with closing(sqlite3.connect(self.bag)) as db:
            db.execute("INSERT INTO messages(topic_id,timestamp,data) VALUES (5,?,?)",
                       (KEYS[-1], lidar(KEYS[-1])))
            db.commit()
        self.export(success=False)

    def test_lidar_near_exposure_is_not_an_exact_match(self):
        with closing(sqlite3.connect(self.bag)) as db:
            db.execute("UPDATE messages SET timestamp=? WHERE topic_id=5 AND timestamp=?",
                       (KEYS[0] - 1, KEYS[0]))
            db.commit()
        self.export(success=False)

    def test_duplicate_image_exposure(self):
        with closing(sqlite3.connect(self.bag)) as db:
            db.execute("INSERT INTO messages(topic_id,timestamp,data) VALUES (2,?,?)",
                       (KEYS[0], image(KEYS[0])))
            db.commit()
        self.export(success=False)

    def test_unknown_map(self):
        self.export(map_id=7, success=False)

    def test_incomplete_run(self):
        (self.run_dir / "exit-code.txt").write_text("1\n")
        self.export(success=False)


if __name__ == "__main__":
    unittest.main()
