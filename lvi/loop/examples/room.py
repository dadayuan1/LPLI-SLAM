"""Synthetic frontend for SingleLoop. An analytic room replaces the external ikd-tree."""

import json
import socket
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace

import numpy as np

from lvi_loop import direct, single_loop
from lvi_loop.visual.keyframe_bow import Snapshot

# Two disjoint revisits, then two KFs to drain the selection window.
X = [0.0, 0.65, 2.0, 4.0, 2.0, 0.0, 0.65, 1.5, 2.5]
K = [360.0, 360.0, 320.0, 240.0]
BOX = np.array([6.0, 5.0, 4.0])


def pose(k):
    t = np.eye(4)
    t[0, 3] = X[k] + (0.16 if k >= 5 else 0.0)
    return t


def stamp(k):
    return (1 + 3 * k) * 10**9


def room():
    rng = np.random.default_rng(777)
    points = rng.uniform(-0.94, 0.94, (2400, 3))
    points[np.arange(len(points)), np.arange(len(points)) % 3] = rng.choice(
        [-1.0, 1.0], len(points)
    )
    return points * BOX


def serve(listener):
    points = room()
    with listener.accept()[0] as sock, sock.makefile("rb") as stream:
        while request := stream.read(16):
            code, n, ts = struct.unpack("=iiq", request)
            if code == 1:
                k = (ts // 10**9 - 1) // 3
                xyz = (points - [X[k], 0, 0]).astype("f")
                sock.sendall(
                    struct.pack("=iiqqdd", 0, len(xyz), 0, ts, 0.0, 0.0)
                    + pose(k).tobytes()
                    + xyz.tobytes()
                )
                continue
            assert code in (4, 5) and 0 < n <= 50000
            xyz = np.frombuffer(stream.read(12 * n), dtype="f").reshape(n, 3)
            distance = BOX - abs(xyz)
            axis = abs(distance).argmin(axis=1)
            idx = np.arange(n)
            plane = np.zeros((n, 6), "f")
            plane[idx, axis] = -np.sign(xyz[idx, axis])
            plane[:, 3] = BOX[axis]
            plane[:, 5] = distance[idx, axis] ** 2
            sock.sendall(
                struct.pack("=iiqqdd4q", 0, n, 1, 1, 0.0, 0.0, 0, 1, 0, 1) + plane.tobytes()
            )


def initialize(root):
    data = root / "data"
    data.mkdir()
    cfg = json.loads(Path(__file__).with_name("manifest.json").read_text())
    cfg["output"] = str(root)
    (root / "manifest.json").write_text(json.dumps(cfg))
    heads = {
        "keyframes": "map_id,kf_id,stamp_ns,x,y,z,qx,qy,qz,qw,r0,r1,r2,r3",
        "point_observations": "map_id,kf_id,point_id,u,v,sigma_px,x,y,z,idx",
        "point_aliases": "map_id,old,new,kf_id,stamp_ns",
        "point_depths": "map_id,kf_id,point_id,z,r0,r1,r2,r3,r4,r5",
        "line_aliases": "map_id,old,new,kf_id,stamp_ns",
        "line_observations": "map_id,kf_id,line_id,u1,v1,u2,v2,sigma_px,ax,ay,az,bx,by,bz",
        "line_depths": "map_id,kf_id,line_id,ax_cam,ay_cam,az_cam,bx_cam,by_cam,bz_cam,sigma_m,r0,r1,r2,r3,r4,r5,r6",
    }
    heads["keyframe_ready"] = "map_id,kf_id,stamp_ns,stage," + ",".join(k + "_end" for k in heads)
    for key, head in heads.items():
        (data / (key + ".csv")).write_text(head + "\n")
    return data


def commit(data, k, retire=False):
    def append(name, values):
        with (data / (name + ".csv")).open("a") as f:
            print(*values, sep=",", file=f)

    key = {5: 0, 6: 1}.get(k, k)
    rng = np.random.default_rng(100 + key)
    xy = np.array([(40 + x * 80, 40 + y * 80) for y in range(6) for x in range(8)], dtype="f")
    n = len(xy)
    desc = rng.integers(0, 256, (n, 32), dtype="u1")
    append("keyframes", [0, k, stamp(k), X[k], 0, 0, 0, 0, 0, 1, 0, 0, 0, 0])
    for i, ((u, v), z) in enumerate(zip(xy, rng.uniform(2.0, 3.9, n))):
        append(
            "point_observations",
            [0, k, n * k + i, u, v, 1.0, X[k] + (u - K[2]) * z / K[0], (v - K[3]) * z / K[1], z, i],
        )
        append("point_depths", [0, k, n * k + i, z, 0, 0, 0, 0, 0, 0])
    for i, (u, v) in enumerate(xy[9:39:3]):
        uv = np.array([[u, v], [u + 56, v + (-1) ** i * 32]])
        ends = np.column_stack(((uv - K[2:]) / K[:2], np.ones(2))) * 3.0
        append(
            "line_observations",
            [0, k, 10 * k + i, *uv.ravel(), 1.0, *(ends + [X[k], 0, 0]).ravel()],
        )
        append("line_depths", [0, k, 10 * k + i, *ends.ravel(), 0.01, 0, 0, 0, 0, 0, 0, 0])
    tables = (data / "keyframe_ready.csv").read_text().splitlines()[0].split(",")[4:]
    ends = [(data / (name.removesuffix("_end") + ".csv")).stat().st_size for name in tables]
    for stage in ("point", "line"):
        marker = [0, k, stamp(k), stage]
        removed = list(range(2 * n)) if retire and k == 5 and stage == "point" else []
        append("loop_retired_ids", marker + removed)
        append("keyframe_ready", marker + ends)
    return Snapshot(
        k,
        stamp(k),
        xy,
        desc,
        np.array([key], dtype="u4"),
        np.ones(1),
        "ok",
        np.arange(n, dtype="u4") // 8,
    )


def image(stamp_ns):
    return np.random.default_rng(819).integers(0, 256, (480, 640), dtype="u1")


def run(retire=False):
    with TemporaryDirectory() as tmp, socket.socket(socket.AF_UNIX) as listener:
        root = Path(tmp)
        data = initialize(root)
        path = str(root / "tree.sock")
        listener.bind(path)
        listener.listen(1)
        thread = Thread(target=serve, args=(listener,), daemon=True)
        thread.start()
        port = direct.bind(single_loop, np.eye(4), root, direct.Endpoint(path))
        images = SimpleNamespace(read=image, close=lambda: None)
        loop = single_loop.SingleLoop(root, np.eye(4), image_provider=images)
        loop.graph.batch_enabled = True
        pairs = []
        events = []
        jobs = []
        try:
            for k in range(len(X)):
                orb = commit(data, k, retire)
                scan = port.sample(stamp(k))
                C, event, rows, job = loop.observe(k, stamp(k), pose(k), K, scan, [], orb=orb)
                pairs.extend(rows)
                jobs.append(job)
                if event:
                    events.append(event)
            assert loop.flush_selection() is None
            np.testing.assert_array_equal(loop.graph.raw, [pose(i) for i in range(len(X))])
            return dict(
                indexed=len(loop.history),
                tree_batches=port.endpoint.count,
                events=events,
                pairs=pairs,
                jobs=jobs,
                correction=C,
                world=np.array(loop.graph.world),
            )
        finally:
            loop.visual.close()
            port.close()
            thread.join(timeout=2)
            assert not thread.is_alive()


if __name__ == "__main__":
    result = run()
    print(
        json.dumps(
            dict(
                indexed=result["indexed"],
                tree_batches=result["tree_batches"],
                checks=[(r["i"], r["j"], r["reason"]) for r in result["pairs"]],
                closures=[e["checked_pairs"] for e in result["events"]],
                map_from_odom_x_m=float(result["correction"][0, 3]),
            ),
            indent=2,
        )
    )
