"""Optional ROS 2 smoke test. Inject messages directly into the sidecar callbacks."""

import json
import os
import socket
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

import numpy as np

from examples import room
from lvi_loop.visual import keyframe_bow as wire


def write_bow(folder, k, orb):
    p = np.zeros(len(orb.xy), wire.POINT)
    p["uv"], p["desc"] = orb.xy, orb.desc
    w = np.zeros(len(orb.words), wire.WORD)
    w["id"], w["weight"] = orb.words, orb.weights
    header = wire.HEADER.pack(2, 0, k, orb.stamp_ns, len(p), len(w))
    with (folder / "export.csv").open("a") as stream:
        print(k, orb.stamp_ns, 0, sep=",", file=stream)
    (folder / f"{k % 64}.bow").write_bytes(header + p.tobytes() + w.tobytes() + orb.nodes.tobytes())


def smoke(root, listener, source="local_ba"):
    os.environ.update(
        ROS_LOCALHOST_ONLY="1",
        ROS_DOMAIN_ID="106",
        ROS_LOG_DIR=str(root / "log"),
        LVI_FRONT_TREE_SOCKET=str(root / "tree.sock"),
    )
    from lvi_loop import lazy_reader, sidecar

    listener.bind(os.environ["LVI_FRONT_TREE_SOCKET"])
    listener.listen(1)
    thread = Thread(target=room.serve, args=(listener,), daemon=True)
    thread.start()
    data = room.initialize(root)
    manifest = root / "manifest.json"
    cfg = json.loads(manifest.read_text())
    cfg["loop"]["pose_source"] = source
    if source == "native":
        cfg["frames"] = len(room.X)
        (root / "stamps.txt").write_text("0\n" + "".join(f"{room.stamp(i)}\n" for i in range(len(room.X))))
    manifest.write_text(json.dumps(cfg))
    calibration = dict(intrinsics=room.K, T_BL=np.eye(4).tolist(), T_BC=np.eye(4).tolist())
    (data / "calibration.json").write_text(json.dumps(calibration))
    folder = root / "control/kf_bow"
    folder.mkdir(parents=True)
    stream = root / "native_states.csv"
    stream.write_text("raw,stamp_ns,px,py,pz,qx,qy,qz,qw\n")
    sidecar.rclpy.init()
    try:
        node = sidecar.Sidecar(root)
        for k in range(len(room.X)):
            ts = room.stamp(k)
            x = float(room.pose(k)[0, 3])
            with stream.open("a") as f:
                print(k, ts, x, 0, 0, 0, 0, 0, 1, sep=",", file=f)
            orb = room.commit(data, k)
            write_bow(folder, k, orb)
            local = sidecar.PoseStamped()
            local.header.stamp.sec = ts // 10**9
            local.header.frame_id = "odom"
            local.pose.position.x = x
            local.pose.orientation.w = 1.0
            # Only the timestamp on PointCloud2 is used. The scan comes over AF_UNIX.
            node.on_cloud(sidecar.PointCloud2(header=local.header))
            node.on_image(
                sidecar.Image(
                    header=local.header,
                    height=480,
                    width=640,
                    step=640,
                    encoding="mono8",
                    data=room.image(ts).tobytes(),
                )
            )
            if source == "native":
                from nav_msgs.msg import Odometry

                msg = Odometry(header=local.header)
                msg.pose.pose = local.pose
                bridge = Odometry()
                bridge.header.stamp.sec = ts // 10**9 - 1
                bridge.pose.pose.orientation.w = 1.0
                node.on_native(bridge)
                assert node.nposes == k
                node.on_native(msg)
            else:
                node.on_pose(local)
            node.poll()
        (node.out / "STOP").touch()
        node.run()
    finally:
        sidecar.rclpy.try_shutdown()
    thread.join(timeout=2)
    assert not thread.is_alive()
    status = json.loads((node.out / "run.json").read_text())
    assert status["kfs"] == 9 and not status["dropped"] and status["guard_epochs"] == 1
    info = json.loads((node.out / "memory.json").read_text())
    assert not info["history_feedback"] and info["archive_error"] is None
    view = lazy_reader.load(root)
    assert view.scan(0).shape == (2400, 3)
    assert len(view.trajectory()[0]) == 9
    print("PASS ROS 2 callbacks, snapshots, worker drain, guarded epoch, archive and lazy reader")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp, socket.socket(socket.AF_UNIX) as listener:
        smoke(Path(tmp), listener, *sys.argv[1:])
