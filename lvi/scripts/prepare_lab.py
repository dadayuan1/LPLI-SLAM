"""Convert a local Hilti 2021 LAB Survey 2 ROS1 bag to the exposure replay contract."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.rosbag2 import Writer
from rosbags.typesys import Stores, get_typestore, get_types_from_msg
from scipy.spatial.transform import Rotation
import yaml

from settings import check_sensor

ROOT = Path(__file__).resolve().parents[1]
CAM = "/alphasense/cam0/image_raw"
IMU = "/alphasense/imu"
LASER = "/os_cloud_node/points"
INPUTS = {CAM: "sensor_msgs/msg/Image", IMU: "sensor_msgs/msg/Imu", LASER: "sensor_msgs/msg/PointCloud2"}
CLOUD = "livox_ros_driver2/msg/CustomMsg"
# Four-byte CDR alignment between points. The final record has no trailing padding.
POINT = np.dtype(dict(names=["t", "x", "y", "z", "i", "tag", "ring"],
                      formats=["<u4", "<f4", "<f4", "<f4", "u1", "u1", "u1"],
                      offsets=[0, 4, 8, 12, 16, 17, 18], itemsize=20))


def lab_profile(path):
    sensors = yaml.safe_load(path.read_text())["sensors"]

    def mount(sensor, parent):
        node = sensors[sensor]
        if node["parent"] != parent:
            raise ValueError(f"Expected {parent} as parent of {sensor}")
        ext = node["extrinsics"]
        q = np.array(ext["quaternion"], dtype=float)
        if q.shape != (4,) or not np.isclose(q @ q, 1.0, atol=1e-5):
            raise ValueError(f"Invalid xyzw quaternion for {sensor}")
        m = np.eye(4)
        m[:3, :3] = Rotation.from_quat(q).as_matrix()
        m[:3, 3] = ext["translation"]
        if not np.isfinite(m).all():
            raise ValueError(f"Invalid extrinsics for {sensor}")
        return m

    lens = sensors["cam0"]["intrinsics"]
    p = lens["parameters"]
    if lens["type"] != "KannalaBrandt" or p["image_size"] != [1440, 1080]:
        raise ValueError("Expected Hilti 2021 cam0 calibration at 1440 x 1080")
    k = np.array([[p["fx"], 0, p["cx"]], [0, p["fy"], p["cy"]], [0, 0, 1.]], dtype=float)
    d = np.array([p[f"k{i}"] for i in range(1, 5)], dtype=float)
    if not np.isfinite(d).all():
        raise ValueError("Invalid distortion coefficients")
    bc = mount("cam0", "imu")
    bl = mount("os_lidar", "imu") @ mount("os_sensor", "os_lidar")
    profile = json.loads((ROOT / "config/sensors/lab.json").read_text())
    cal = profile["calibration"]
    cal.pop("example_only")
    cal.update(dataset="Hilti 2021 LAB_Survey_2", T_BL=bl.tolist(), T_BC=bc.tolist(),
               T_CL=(np.linalg.inv(bc) @ bl).tolist(),
               intrinsics=[float(p[key])/2 for key in ("fx", "fy", "cx", "cy")],
               noise_source="Nominal example variances, not measured IMU noise")
    check_sensor(profile)
    rect = k.copy()
    rect[:2] *= .5
    maps = cv2.fisheye.initUndistortRectifyMap(k, d, np.eye(3), rect, (720, 540), cv2.CV_16SC2)
    return profile, maps


def lidar_points(msg, stamp):
    fields = {f.name: f for f in msg.fields}
    names = ["x", "y", "z", "intensity", "t", "ring"]
    if (msg.is_bigendian or msg.header.frame_id != "os_sensor"
            or any(k not in fields or fields[k].count != 1 or fields[k].datatype != t
                   for k, t in zip(names, (7, 7, 7, 7, 6, 2)))
            or msg.row_step < msg.point_step * msg.width or len(msg.data) != msg.row_step * msg.height):
        raise ValueError("Expected little-endian Ouster XYZ, intensity, t (ns) and ring")
    dtype = np.dtype(dict(names=names, formats=["<f4"]*4 + ["<u4", "u1"],
                          offsets=[fields[k].offset for k in names], itemsize=msg.point_step))
    raw = np.ndarray((msg.height, msg.width), dtype=dtype, buffer=msg.data,
                     strides=(msg.row_step, msg.point_step)).reshape(-1)
    xyz = np.column_stack([raw[k] for k in names[:3]])
    ok = np.isfinite(xyz).all(axis=1) & (np.linalg.norm(xyz, axis=1) > .1)
    if not np.any(ok) or not np.isfinite(raw["intensity"][ok]).all() or np.any(raw["ring"][ok] >= 64):
        raise ValueError("Empty scan or invalid return")
    return stamp + raw["t"][ok].astype(np.int64), xyz[ok], raw["intensity"][ok], raw["ring"][ok]


def pack(store, head, begin, end, scans):
    slices = []
    for scan in scans:
        mask = (scan[0] >= begin) & (scan[0] < end)
        if mask.any():
            slices.append(tuple(col[mask] for col in scan))
    if not slices or not 0 < end - begin <= 200_000_000:
        raise ValueError(f"Missing points or invalid exposure interval ending at {end}")
    times, xyz, intensity, ring = [np.concatenate(parts) for parts in zip(*slices)]
    order = np.argsort(times)
    points = np.zeros(len(times), dtype=POINT)
    points["t"] = times[order] - begin
    points["x"], points["y"], points["z"] = xyz[order].T
    points["i"] = np.clip(intensity[order], 0, 255)
    points["tag"], points["ring"] = 16, ring[order]
    msg = store.types[CLOUD](head, begin, len(points), 0, np.zeros(3, dtype=np.uint8), [])
    payload = bytearray(store.serialize_cdr(msg, CLOUD))
    payload[-4:] = len(points).to_bytes(4, "little")
    payload.extend(points.tobytes()[:-1])
    return payload, len(points)


def convert(bag, dst, maps, limit):
    src = get_typestore(Stores.ROS1_NOETIC)
    store = get_typestore(Stores.ROS2_HUMBLE)
    for key in ("CustomPoint", "CustomMsg"):
        msg = (ROOT / "src/livox/msg" / (key + ".msg")).read_text()
        store.register(get_types_from_msg(msg, "livox_ros_driver2/msg/" + key))

    def header(stamp, name):
        time = store.types["builtin_interfaces/msg/Time"](*divmod(stamp, 10**9))
        return store.types["std_msgs/msg/Header"](time, name)

    scans, images = deque(), deque()
    last = latest = frames = point_count = imu_count = first_imu = last_imu = finish = 0
    with Reader(bag) as reader, Writer(dst, version=8) as writer:
        topics = [c for c in reader.connections if c.topic in INPUTS]
        if {c.topic: c.msgtype for c in topics} != INPUTS or len(topics) != len(INPUTS):
            raise ValueError("Expected one cam0, Alphasense IMU and Ouster connection")
        lidar = writer.add_connection("/livox/exposure_lidar", CLOUD, typestore=store)
        cam = writer.add_connection("/hilti/image", INPUTS[CAM], typestore=store)
        imu = writer.add_connection(IMU, INPUTS[IMU], typestore=store)
        for c, _, raw in reader.messages(connections=topics):
            msg = src.deserialize_ros1(raw, c.msgtype)
            stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
            if c.topic == IMU:
                if stamp <= last_imu:
                    raise ValueError("Unordered IMU timestamps")
                first_imu = first_imu or stamp
                last_imu = stamp
                writer.write(imu, stamp, store.ros1_to_cdr(raw, c.msgtype))
                imu_count += 1
            elif c.topic == CAM:
                if (stamp <= last or (msg.width, msg.height) != (1440, 1080)
                        or msg.encoding not in ("mono8", "8UC1") or msg.step < msg.width):
                    raise ValueError("Expected ordered, full resolution mono8 cam0 images")
                if last:
                    pixels = msg.data.reshape(msg.height, msg.step)[:, :msg.width]
                    # Preserve the exposure boundary offset used by the original LAB replay.
                    images.append((last + 1024, stamp, cv2.remap(pixels, *maps, cv2.INTER_LINEAR)))
                last = stamp
            else:
                scan = lidar_points(msg, stamp)
                scans.append(scan)
                latest = max(latest, int(scan[0].max()))
            while images and latest >= images[0][1] and frames != limit:
                start, end, img = images.popleft()
                if not first_imu or first_imu >= end:
                    raise ValueError("No IMU before first exposure")
                packed, n = pack(store, header(end, "os_sensor"), start, end, scans)
                image = store.types[INPUTS[CAM]](header(end, "cam0"), 540, 720, "mono8", 0, 720, img.ravel())
                writer.write(lidar, end, packed)
                writer.write(cam, end, store.serialize_cdr(image, INPUTS[CAM]))
                scans = deque(s for s in scans if s[0].max() >= end)
                frames += 1
                point_count += n
                finish = end
                if frames % 100 == 0:
                    print(f"Converted {frames} exposures", flush=True)
            if frames == limit and last_imu > finish:
                break
            if len(images) > 40 or len(scans) > 40:
                raise ValueError("Missing sensor stream or inconsistent source clocks")
    if frames < 23 or (limit and frames != limit) or (not limit and images) or last_imu <= finish:
        raise ValueError("Incomplete recording or missing trailing IMU data")
    if not (dst / "full.db3").is_file():
        raise ValueError("Expected SQLite output full.db3")
    return dict(exposures=frames, points=point_count, imu=imu_count, last_stamp_ns=finish)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, help="Number of exposure pairs (at least 23), default all")
    args = parser.parse_args()
    target = args.out.absolute()
    if args.frames is not None and args.frames < 23:
        parser.error("--frames must be at least 23")
    if target.exists() or target.is_symlink() or target.resolve().is_relative_to(ROOT.parent):
        parser.error("Choose a new output directory outside this repository")
    os.umask(0o077)
    cv2.setNumThreads(1)
    profile, maps = lab_profile(args.calibration)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "lab"
        (stage / "profiles").mkdir(parents=True)
        summary = convert(args.bag, stage / "full", maps, args.frames)
        (stage / "profiles/lab.json").write_text(json.dumps(profile, indent=2, allow_nan=False) + "\n")
        (stage / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        stage.rename(target)
    print(json.dumps(summary))
    print("Using dataset geometry with nominal IMU noise. Validate noise before accuracy comparisons.")


if __name__ == "__main__":
    main()
