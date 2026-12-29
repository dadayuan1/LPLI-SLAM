"""Synthetic LAB geometry tests. No project data, ROS runtime or network needed."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import struct
import tempfile
import unittest

import cv2
import numpy as np

from semantic_mapping.geometry import (
    Projection, Scan, by_area, filter_clusters, prepare_points,
    project_scans, read_lab_scans, support,
)


POSE = (0, 0, 0, 0, 0, 0, 1)
K = (10, 10, 20, 15)
SHAPE = (31, 41)
STEP = 100_000_000
START = 1_600_000_000_000_000_007  # Absolute ns beyond exact float64 integer range.


def livox(stamp, *, frame=b"test_sensor", count=2):
    """Independent encoding of a header and two points with inter-point padding."""
    payload = struct.pack("<iII", *divmod(stamp, 10**9), len(frame) + 1) + frame + b"\0"
    payload += bytes(-len(payload) % 8)
    payload += struct.pack("<QIB3sI", stamp - STEP, count, 1, b"\0\0\0", 2)
    payload += struct.pack("<IfffBBBx", 3, 0, 0, 3, 64, 0, 1)
    payload += struct.pack("<IfffBBB", STEP - 1, 1, 2, 3, 128, 0, 3)
    return b"\x00\x01\x00\x00" + payload


class BagTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "synthetic #1.db3"
        self.stamp = START + 3 * STEP
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript("""
                CREATE TABLE topics(id INTEGER, name TEXT, type TEXT, serialization_format TEXT);
                INSERT INTO topics VALUES (
                    5, '/livox/exposure_lidar', 'livox_ros_driver2/msg/CustomMsg', 'cdr'
                );
                CREATE TABLE messages(topic_id INTEGER, timestamp INTEGER, data BLOB);
            """)
            for i in range(5):
                stamp = START + i * STEP
                payload = livox(stamp, frame=b"f" * (4 * i)) if i else b"boundary"
                db.execute("INSERT INTO messages VALUES(5,?,?)", (stamp, payload))
            db.execute("INSERT INTO messages VALUES(1,?,?)", (self.stamp - 10, b"other"))
            db.commit()

    def change(self, sql, arg):
        with closing(sqlite3.connect(self.path)) as db:
            db.execute(sql, (arg, self.stamp))
            db.commit()

    def test_exact_window_unaligned_cdr_and_ns(self):
        before = self.path.read_bytes()
        scans = read_lab_scans(self.path, self.stamp)
        self.assertEqual(before, self.path.read_bytes())
        self.assertEqual(len(scans), 3)
        for i, scan in enumerate(scans):
            self.assertEqual(scan.begin_ns, START + i * STEP)
            self.assertEqual(scan.end_ns, scan.begin_ns + STEP)
            self.assertEqual(scan.point_ns.dtype, np.int64)
            np.testing.assert_array_equal(scan.point_ns, [scan.begin_ns + 3, scan.end_ns - 1])
            np.testing.assert_array_equal(scan.xyz, [[0, 0, 3], [1, 2, 3]])

    def test_missing_record_or_exposure(self):
        for stamp in (self.stamp + 1, self.stamp - STEP):
            with self.assertRaisesRegex(ValueError, "four Livox"):
                read_lab_scans(self.path, stamp)
        self.change("UPDATE messages SET timestamp=? WHERE timestamp=?", self.stamp + 10_000_000)
        with self.assertRaisesRegex(ValueError, "interval"):
            read_lab_scans(self.path, self.stamp + 10_000_000)

    def test_reject_mismatched_payload(self):
        for payload in (
            livox(self.stamp, count=1),
            livox(self.stamp)[:-1],
            livox(self.stamp - 1),
            b"\x00\x00" + livox(self.stamp)[2:],
        ):
            self.change("UPDATE messages SET data=? WHERE timestamp=?", payload)
            with self.assertRaises(ValueError):
                read_lab_scans(self.path, self.stamp)

    def test_wrong_message_type(self):
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("UPDATE topics SET type='sensor_msgs/msg/PointCloud2'")
            db.commit()
        with self.assertRaisesRegex(ValueError, "CustomMsg"):
            read_lab_scans(self.path, self.stamp)


class ProjectTests(unittest.TestCase):
    def test_motion_bl_bc_and_image_orientation(self):
        end = START + STEP
        poses = {START: POSE, end: (2, 0, 0, 0, 0, np.sqrt(0.5), np.sqrt(0.5))}
        bl, bc = np.eye(4), np.eye(4)
        bl[0, 3] = 1
        bc[1, 3] = 1
        # Body rotates 90 degrees around z while translating two metres.
        scan = Scan(START, end, np.array([START + STEP // 2]), np.array([[np.sqrt(2) - 1, 0, 2]]))
        p = project_scans([scan], poses, end, bl, bc, K, SHAPE)
        np.testing.assert_allclose(p.xyz, [[2, 1, 2]], atol=1e-12)
        np.testing.assert_allclose(p.camera, [1, 0, 0], atol=1e-12)
        np.testing.assert_array_equal(p.uv, [[15, 20]])
        np.testing.assert_allclose(p.depth, [2], atol=1e-12)
        plain = project_scans([scan], poses, end, bl, bc, K, SHAPE, rotate_180=False)
        np.testing.assert_array_equal(plain.uv, [[25, 10]])

    def test_missing_endpoint_pose_preserves_sweep_id(self):
        stamps = [START + i * STEP for i in range(4)]
        scans = [
            Scan(a, b, np.array([b]), np.array([[0, 0, 1]]))
            for a, b in zip(stamps, stamps[1:])
        ]
        poses = {t: POSE for t in stamps[2:]}
        p = project_scans(scans, poses, stamps[-1], np.eye(4), np.eye(4), K, SHAPE)
        self.assertEqual(p.stamps, (stamps[-1],))
        np.testing.assert_array_equal(p.source, [3])
        with self.assertRaisesRegex(ValueError, "missing body"):
            project_scans(scans, {}, stamps[-1], np.eye(4), np.eye(4), K, SHAPE)

    def test_edge_rounding_depth_and_invalid_points(self):
        xyz = np.array([[0.05, 0, 1], [2, 0, 1], [3, 0, 1], [0, 0, 0.25], [np.nan, 1, 2]])
        scan = Scan(0, STEP, np.zeros(len(xyz), dtype=int), xyz)
        p = project_scans([scan], {0: POSE, STEP: POSE}, STEP, np.eye(4), np.eye(4), K, SHAPE)
        np.testing.assert_array_equal(p.uv, [[20, 15], [0, 15]])
        np.testing.assert_array_equal(p.xyz, xyz[:2])

    def test_missing_scans_leave_image_only(self):
        p = project_scans([], {STEP: POSE}, STEP, np.eye(4), np.eye(4), K, SHAPE)
        self.assertEqual(p.xyz.shape, (0, 3))
        self.assertEqual(p.uv.shape, (0, 2))
        self.assertEqual(p.stamps, ())
        cloud = prepare_points(p, {7: np.ones(SHAPE, bool)})[7]
        self.assertEqual(cloud.kind, "image")
        self.assertEqual(cloud.points.shape, (0, 3))
        self.assertEqual(cloud.clusters, [])

    def test_bad_inputs(self):
        scan = Scan(0, STEP, np.array([-1]), np.array([[0, 1, 2]]))
        with self.assertRaises(ValueError):
            project_scans([scan], {0: POSE, STEP: POSE}, STEP, np.eye(4), np.eye(4), K, SHAPE)
        wrong = Scan(0, STEP, np.array([STEP * 2]), scan.xyz)
        with self.assertRaisesRegex(ValueError, "bounds"):
            project_scans([wrong], {0: POSE, STEP: POSE}, STEP, np.eye(4), np.eye(4), K, SHAPE)
        mirror = np.diag([-1, 1, 1, 1])
        with self.assertRaisesRegex(ValueError, "rigid"):
            project_scans([], {STEP: POSE}, STEP, mirror, np.eye(4), K, SHAPE)


def grid(nx, ny, z, offset=0.0):
    return np.array([(offset + i * 0.05, j * 0.05, z) for i in range(nx) for j in range(ny)])


def wall_scene():
    """Two thick, disconnected patches on a plane, with a tiny foreground return."""
    rows, pixels = [], []
    for x, u in [(-0.45, 60), (0.25, 105)]:
        rows.extend(np.vstack([grid(5, 5, z, x) for z in (1.91, 2.0, 2.09)]))
        pixels.extend([(u + i % 5, 35 + i // 5) for i in range(75)])
    for x, u in [(-0.9, 25), (0.8, 140)]:
        rows.extend(grid(4, 4, 2, x))
        pixels.extend([(u + i % 4, 35 + i // 4) for i in range(16)])
    rows.extend([[0, 0.1, 1.7], [0.015, 0.1, 1.7], [0.045, 0.1, 1.7]])
    pixels.extend([(85, 40), (86, 40), (87, 40)])
    xyz = np.asarray(rows)
    source = np.ones(len(rows), dtype=int)
    source[-1] = 2
    shape = (80, 170)
    mask = np.zeros(shape, bool)
    mask[15:65, 45:125] = True
    return Projection(xyz, np.array(pixels), xyz[:, 2], source, np.zeros(3), shape), mask


class MaskTests(unittest.TestCase):
    def test_area_uses_aligned_output_even_when_heap_offsets_change(self):
        from unittest.mock import patch

        original = cv2.distanceTransform
        seen = []

        def record(*args, **kwargs):
            result = original(*args, **kwargs)
            self.assertTrue(np.shares_memory(result, kwargs["dst"]))
            seen.append(result.ctypes.data % 64)
            return result

        with patch.object(cv2, "distanceTransform", side_effect=record):
            for side in range(30, 48):
                by_area(np.ones((side, side + 3), bool))
        self.assertEqual(seen, [0] * 18)

    def test_area_exact_holes_border_and_ties(self):
        src = np.ones((15, 16), dtype=bool)
        src[6:9, 6:10] = False
        orig = src.copy()
        for percentage in (0, 30, 85, 100):
            inner, _ = by_area(src, percentage)
            self.assertEqual(int(inner.sum()), (int(src.sum()) * percentage + 50) // 100)
            self.assertFalse((inner & ~src).any())
            np.testing.assert_array_equal(inner, by_area(src, percentage)[0])
        np.testing.assert_array_equal(orig, src)
        inner, _ = by_area(src, 30)
        self.assertFalse(inner[0].any())
        self.assertFalse(inner[5, 6:10].any())
        self.assertEqual(by_area(np.ones((1, 10)))[0].sum(), 9)
        for p in (False, -1, 85.5, 101):
            with self.assertRaises(ValueError):
                by_area(src, p)

    def test_contour_boundary_without_global_thread_changes(self):
        # Integer sloping edges force a large tied contour at 85% area.
        y, x = np.indices((192, 192))
        mask = ((x >= abs(y - 96) // 12) & (x < 192 - y // 12)
                & (y >= x // 12) & (y < 192 - (192 - x) // 12))
        self.addCleanup(cv2.setNumThreads, cv2.getNumThreads())
        cv2.setNumThreads(1)
        inner, cutoff = by_area(mask)
        self.assertEqual(cv2.getNumThreads(), 1)
        self.assertEqual(int(inner.sum()), 27164)
        self.assertEqual(cutoff, np.sqrt(50))
        self.assertFalse((inner & ~mask).any())
        # IPP may break ties differently with another allocation or thread count.
        # Only pixels tied at the cutoff may flip, never the total area.
        distances = cv2.distanceTransform(
            np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )[1:-1, 1:-1]
        squared = np.rint(distances.astype(float) ** 2)
        self.assertTrue(inner[squared > 50].all())
        self.assertFalse(inner[squared < 50].any())
        self.assertTrue(inner[squared == 50].any())
        self.assertFalse(inner[squared == 50].all())
        cv2.setNumThreads(2)
        threads = cv2.getNumThreads()
        other, other_cutoff = by_area(mask)
        self.assertEqual(cv2.getNumThreads(), threads)
        self.assertEqual(int(other.sum()), int(inner.sum()))
        self.assertEqual(cutoff, other_cutoff)
        self.assertFalse((inner ^ other)[squared != 50].any())

    def test_components_and_voxel_representatives(self):
        a, b = grid(3, 4, 1), grid(4, 4, 1, 2)
        xyz = np.vstack((a, b, a, grid(3, 3, 1, 4)))
        groups = support(xyz, np.ones(len(xyz), bool))
        self.assertEqual(list(map(len, groups)), [16, 12])
        np.testing.assert_array_equal(xyz[groups[0]], b)
        np.testing.assert_array_equal(groups[1], np.arange(12))

    def test_visibility_and_occluded_points(self):
        xyz = np.vstack((grid(4, 3, 1), grid(4, 3, 1.08)))
        xyz[0, 2] = 1.07
        uv = np.tile([20, 15], (len(xyz), 1))
        p = Projection(xyz, uv, xyz[:, 2], np.ones(len(xyz), int), np.zeros(3), SHAPE)
        cloud = prepare_points(p, {2: np.ones(SHAPE, bool)})[2]
        self.assertEqual(cloud.kind, "normal")
        self.assertEqual(cloud.audit["raw"], 24)
        self.assertEqual(cloud.audit["counts"], [12])
        np.testing.assert_array_equal(cloud.points, xyz[:12])
        json.dumps(cloud.audit, allow_nan=False)

    def test_main_plane_removes_isolated_depth(self):
        xyz = np.vstack((grid(10, 10, 2), grid(3, 4, 1.5)))
        uv = np.array([(8 + i % 14, 7 + i // 14) for i in range(len(xyz))])
        p = Projection(xyz, uv, xyz[:, 2], np.ones(len(xyz), int), np.zeros(3), SHAPE)
        cloud = prepare_points(p, {7: np.ones(SHAPE, bool)})[7]
        self.assertEqual(cloud.audit["pre_counts"], [100, 12])
        self.assertEqual(cloud.audit["ransac"]["mode"], "isolated_depth")
        np.testing.assert_array_equal(cloud.points, xyz[:100])

    def test_wall_removal_and_sparse_recovery_need_two_scans(self):
        projection, mask = wall_scene()
        cloud = prepare_points(projection, {1: mask})[1]
        self.assertEqual(cloud.audit["pre_counts"], [75, 75])
        self.assertEqual(cloud.audit["ransac"]["mode"], "outside_plane")
        self.assertEqual(cloud.kind, "sparse")
        np.testing.assert_array_equal(cloud.points, projection.xyz[[-3, -1]])
        projection.source[-1] = 1
        single = prepare_points(projection, {1: mask})[1]
        self.assertEqual(single.kind, "image")
        self.assertEqual(single.points.shape, (0, 3))

    def test_blocking_is_joint_and_order_independent(self):
        projection, mask = wall_scene()
        second = np.zeros_like(mask)
        second[15:65, 10:43] = True
        for masks in ({1: mask, 2: second}, {2: second, 1: mask}):
            cloud = prepare_points(projection, masks)[1]
            self.assertEqual(cloud.kind, "normal")
            self.assertEqual(cloud.audit["ransac"]["outside_count"], 16)
            self.assertEqual(cloud.audit["counts"], [75, 75])

    def test_prune_strict_gap_inclusive_ratio_and_tied_main(self):
        main = np.zeros((20, 3))
        a, b, c = np.full((2, 3), [0.5, 0, 0]), np.full((2, 3), [0.51, 0, 0]), np.ones((3, 3))
        kept, audit = filter_clusters([a, main, b, c, main + 3])
        self.assertEqual([d["drop"] for d in audit], [False, False, True, False, False])
        self.assertTrue(all(d["main"] == 2 for d in audit))
        self.assertEqual(len(kept), 4)

    def test_invalid_projection_and_mask(self):
        projection, mask = wall_scene()
        with self.assertRaisesRegex(ValueError, "mask"):
            prepare_points(projection, {1: mask[:2]})
        projection.uv[1, 0] = -1
        with self.assertRaisesRegex(ValueError, "pixel"):
            prepare_points(projection, {1: mask})


if __name__ == "__main__":
    unittest.main()
