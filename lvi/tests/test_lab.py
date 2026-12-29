"""Offline LAB importer tests. Uses the optional rosbags environment, no real data."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import struct
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from rosbags.rosbag1 import Writer
from rosbags.typesys import Stores, get_typestore, get_types_from_msg

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_lab as lab


def make_bag(path):
    store = get_typestore(Stores.ROS1_NOETIC)
    cls = store.types
    vector = cls["geometry_msgs/msg/Vector3"](0., 0., 1.)
    quat = cls["geometry_msgs/msg/Quaternion"](0., 0., 0., 1.)
    cov = np.zeros(9)
    pixels = np.full(1080*1440, 128, dtype=np.uint8)
    fields = [cls["sensor_msgs/msg/PointField"](name, offset, dtype, 1)
              for name, offset, dtype in zip(("x", "y", "z", "intensity", "t", "ring"),
                                              (0, 4, 8, 12, 16, 20), (7, 7, 7, 7, 6, 2))]
    # Unordered returns include points on both time boundaries and one too early.
    raw = b"".join(struct.pack("<ffffIB3x", 2., 3., 1., 270., t, 3)
                   for t in [80_000_000, 100_000_000, 1023, 1024])
    with Writer(path) as writer:
        conn = {name: writer.add_connection(name, kind, typestore=store)
                for name, kind in lab.INPUTS.items()}

        def send(topic, stamp, msg):
            writer.write(conn[topic], stamp, store.serialize_ros1(msg, lab.INPUTS[topic]))

        for i in range(24):
            t = (10+i) * 100_000_000

            def header(frame, stamp=t):
                clock = cls["builtin_interfaces/msg/Time"](*divmod(stamp, 10**9))
                return cls["std_msgs/msg/Header"](i, clock, frame)

            send(lab.CAM, t, cls[lab.INPUTS[lab.CAM]](header("cam0"), 1080, 1440, "mono8", 0, 1440, pixels))
            if i < 23:
                cloud = cls[lab.INPUTS[lab.LASER]](header("os_sensor"), 1, 4, fields, False,
                                                   24, len(raw), np.frombuffer(raw, np.uint8), True)
                send(lab.LASER, t, cloud)
            imu = cls[lab.INPUTS[lab.IMU]](header("imu", t+1), quat, cov, vector, cov, vector, cov)
            send(lab.IMU, t+1, imu)


class TestLAB(unittest.TestCase):
    def test_convert(self):
        with TemporaryDirectory() as temp:
            base = Path(temp)
            params = dict(fx=800, fy=810, cx=720, cy=540, k1=0, k2=0, k3=0, k4=0, image_size=[1440, 1080])

            def sensor(parent, x):
                return dict(parent=parent, extrinsics=dict(quaternion=[0, 0, 0, 1], translation=[x, 0, 0]))

            sensors = dict(cam0=sensor("imu", .2), os_lidar=sensor("imu", .5), os_sensor=sensor("os_lidar", .1))
            sensors["cam0"]["intrinsics"] = dict(type="KannalaBrandt", parameters=params)
            path = base / "calibration.yaml"
            path.write_text(json.dumps(dict(sensors=sensors)))
            profile, maps = lab.lab_profile(path)
            cal = profile["calibration"]
            self.assertEqual(cal["intrinsics"], [400, 405, 360, 270])
            self.assertAlmostEqual(cal["T_CL"][0][3], .4)
            self.assertIn("Nominal", cal["noise_source"])
            bag = base / "test.bag"
            make_bag(bag)
            summary = lab.convert(bag, base / "full", maps, None)
            self.assertEqual(summary, dict(exposures=23, imu=24, points=46, last_stamp_ns=3_300_000_000))
            store = get_typestore(Stores.ROS2_HUMBLE)
            for key in ("CustomPoint", "CustomMsg"):
                msg = (lab.ROOT / "src/livox/msg" / (key + ".msg")).read_text()
                store.register(get_types_from_msg(msg, "livox_ros_driver2/msg/" + key))
            with closing(sqlite3.connect(base / "full/full.db3")) as db:
                for name, typ, data in db.execute("SELECT name,type,data FROM messages JOIN topics "
                                                  "ON topic_id=topics.id WHERE timestamp=1100000000"):
                    decoded = store.deserialize_cdr(data, typ)
                    if name == "/livox/exposure_lidar":
                        self.assertEqual([p.offset_time for p in decoded.points], [0, 80_000_000-1024])
                        self.assertEqual(decoded.points[-1].reflectivity, 255)
                    else:
                        self.assertEqual((decoded.width, decoded.height), (720, 540))
                        self.assertEqual(decoded.data[270*720+360], 128)
            sensors["os_sensor"]["parent"] = "wrong"
            path.write_text(json.dumps(dict(sensors=sensors)))
            with self.assertRaises(ValueError):
                lab.lab_profile(path)

    def test_missing_points(self):
        with self.assertRaises(ValueError):
            lab.pack(None, None, 1000, 2000, [])


if __name__ == "__main__":
    lab.cv2.setNumThreads(1)
    unittest.main()
