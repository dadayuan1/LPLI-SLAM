"""Generate a synthetic room at known poses and feed the online mapper's log reader."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import struct
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "online-mapping"))
from cloud import Recording, capture

FRAMES = 48
ROOM = ((-7, -3, -1.35), (3, 3, 1.9))
BOXES = [
    ((-6.6, -2.7, -1.35), (-5.9, 1.5, .7)),
    ((-5.7, -2.3, -1.35), (-4.6, -1.3, -.5)),
    ((-4.1, 1.8, -1.35), (-1.5, 2.6, -.45)),
    ((.2, -2.8, -1.35), (.7, -2, 1.7)),
    ((1, .4, -1.35), (2.6, 2.3, -.4)),
    ((1.6, .9, -.4), (2.2, 1.5, .25)),
]


def cast(origin, rays, rotation):
    """Measure along each ray up to the nearest wall or box."""
    direction = rays @ rotation.T
    inv = 1 / np.where(np.abs(direction) < 1e-9, 1e-9, direction)

    def bounds(box):
        a, b = [(p - origin) * inv for p in box]
        return np.minimum(a, b).max(axis=1), np.maximum(a, b).min(axis=1)

    _, depth = bounds(ROOM)
    paint = np.full(len(rays), 160)
    for i, box in enumerate(BOXES):
        near, far = bounds(box)
        mask = (near > 0) & (near <= far) & (near < depth)
        depth[mask] = near[mask]
        paint[mask] = 65 + i * 23
    x, y, z = (origin + depth[:, None] * direction).T
    floor = z < -1.349
    paint[floor] = 92
    paint += 30 * ((np.floor(x*2) + np.floor(y*2) + np.floor(z*2)).astype(int) % 2)
    paint[(np.abs(z) < .08) & (x < -5)] = 55
    return (rays * depth[:, None]).astype("<f4"), paint.astype("u1")


def record(folder):
    run = folder / "run"
    data = run / "data"
    data.mkdir(parents=True)
    (run / "exit-code.txt").write_text("0\n")
    cfg = json.loads((ROOT / "lvi/loop/examples/manifest.json").read_text())
    cfg.update(profile="synthetic", replay_bag=str(run), feedback=False)
    (run / "manifest.json").write_text(json.dumps(cfg))
    # Inverted camera, as in the indoor viewer. Body axes point forward, left, up.
    cal = dict(T_BL=np.eye(4).tolist(), intrinsics=[400, 400, 360, 270],
               T_BC=[[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    (data / "calibration.json").write_text(json.dumps(cal))
    stamps = [(10 + i) * 100_000_000 for i in range(FRAMES)]
    lines = "".join(f"{stamp}\n" for stamp in stamps)
    (run / "stamps.txt").write_text("0\n" + lines)
    (data / "posterior_map_pipeline.csv").write_text("stamp_ns\n" + lines)
    v, u = np.mgrid[:270, :360].reshape(2, -1)
    camera = np.column_stack([np.ones(len(u)), (u-180)/200, (v-135)/200])
    pitch, yaw = np.mgrid[-.76:.76:48j, -np.pi:np.pi:401j][:, :, :-1].reshape(2, -1)
    laser = np.column_stack([np.cos(yaw), np.sin(yaw), np.tan(pitch)])
    with (closing(sqlite3.connect(run / "full.db3")) as db,
          (folder / "deskew.raw").open("xb") as raw, (folder / "index.csv").open("x") as idx,
          (data / "states.csv").open("x") as poses):
        db.executescript("""
            CREATE TABLE topics(id, name, type, serialization_format);
            INSERT INTO topics VALUES(1,'/hilti/image','sensor_msgs/msg/Image','cdr');
            CREATE TABLE messages(topic_id,timestamp,data);
        """)
        idx.write("stamp_ns,count,bytes,copy_ns,received_ns\n")
        poses.write("stamp_ns,px,py,pz,qx,qy,qz,qw\n")
        for i, stamp in enumerate(stamps):
            angle = 2 * np.pi * i / FRAMES
            c, s = np.cos(angle), np.sin(angle)
            rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            pos = np.array([-2 + 1.3*c, .85*s, 0.])
            poses.write(f"{stamp},{pos[0]},{pos[1]},0,0,0,{np.sin(angle/2)},{np.cos(angle/2)}\n")
            xyz, strength = cast(pos, laser, rotation)
            raw.write(xyz.tobytes())
            raw.write(strength.astype("<f4").tobytes())
            idx.write(f"{stamp},{len(xyz)},{raw.tell()},0,0\n")
            _, shade = cast(pos, camera, rotation)
            pixels = cv2.resize(shade.reshape(270, 360), (720, 540))
            # Little-endian ROS 2 mono8 CDR with a null-terminated empty frame_id.
            payload = (b"\0\1\0\0" + struct.pack("<iII4xIII", *divmod(stamp, 10**9), 1, 540, 720, 6)
                       + b"mono8\0\0\0" + struct.pack("<II", 720, pixels.size) + pixels.tobytes())
            db.execute("INSERT INTO messages VALUES(1,?,?)", (stamp, payload))
        db.commit()
        (folder / "io.done").write_text(f"{raw.tell()}\n")
    return run, len(laser)*FRAMES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New recording outside this repository")
    args = parser.parse_args()
    dest = args.destination.resolve()
    if dest.is_relative_to(ROOT) or dest.exists() or args.destination.is_symlink():
        parser.error("Choose a new directory outside the repository")
    cv2.setNumThreads(1)
    with TemporaryDirectory() as tmp:
        run, points = record(Path(tmp))
        rec = Recording(dest, profile="synthetic", limit=points)
        rec.log_rate = 5
        with closing(rec.photo):
            capture(run, rec)
    loaded = Recording(dest, replay=True)
    with closing(loaded.photo):
        summary = json.loads((dest / "summary.json").read_text())
        if (len(loaded.rows) != FRAMES or summary["images"] != FRAMES
                or summary["points"] != points or not 0 < summary["direct"] <= summary["gray"] <= points):
            raise RuntimeError("Incomplete synthetic recording")
        print(f'Synthetic room: {FRAMES} scans, {points} points, {summary["gray"]} with gray values')


if __name__ == "__main__":
    main()
