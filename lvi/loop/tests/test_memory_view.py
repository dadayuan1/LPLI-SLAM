"""In-memory snapshot validation. Run directly with Python's unittest runner."""

import io
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np

from lvi_loop.memory_view import build_memory_view


def pose(x, y=0.0, rotated=False):
    m = np.eye(4)
    m[:2, 3] = (x, y)
    if rotated:
        m[:2, :2] = [[0.0, -1.0], [1.0, 0.0]]
    return m


class Landmarks:
    def geometry(self, kids, kf_native):
        np.testing.assert_array_equal(kids, [7, 19])
        np.testing.assert_array_equal(kf_native, [pose(1), pose(3)])
        return dict(
            point_ids=np.array([9]),
            point_owner=np.array([0]),
            point_local=np.array([[[1.0, 2.0, 3.0]]], dtype="f4"),
            line_ids=np.array([8]),
            line_owner=np.array([1]),
            line_local=np.array([[[0.0, 0.0, 1.0], [4.0, 3.0, 1.0]]], dtype="f4"),
        )


def inputs():
    cloud = np.array([[0.0, 1.0, 0.0], [2.0, 3.0, 0.0]], dtype="f4")
    cloud.setflags(write=False)
    return dict(
        kids=[7, 19],
        stamps=[100, 300],
        world=np.stack([pose(20, 0, True), pose(50)]),
        epoch=3,
        raw=np.arange(10, 15),
        stamp_ns=np.arange(5) * 100,
        native=np.stack([pose(i) for i in range(5)]),
        published=np.stack([pose(2 * i) for i in range(5)]),
        scans=(cloud, cloud.copy()),
        landmarks=Landmarks(),
    )


class MemoryViewTest(unittest.TestCase):
    def test_trajectory_and_geometry(self):
        # No file names, npz handles or scan readers are needed to build or read.
        with (
            patch("builtins.open", side_effect=AssertionError("unexpected file access")),
            patch("numpy.fromfile", side_effect=AssertionError("unexpected scan read")),
        ):
            view = build_memory_view(**inputs())
            np.testing.assert_array_equal(view.data["raw"], [11, 12, 13, 14])
            np.testing.assert_allclose(
                view.data["frame_world"], [pose(20, 0, True), pose(20, 2, True), pose(50), pose(52)]
            )
            np.testing.assert_array_equal(
                view.data["kf_correction"] @ [pose(1), pose(3)], view.data["kf_world"]
            )
            np.testing.assert_array_equal(view.identities("point"), [9])
            np.testing.assert_array_equal(view.identities("line"), [8])
            np.testing.assert_array_equal(view.geometry("point"), [[[18.0, 1.0, 3.0]]])
            np.testing.assert_array_equal(
                view.geometry("line"), [[[50.0, 0.0, 1.0], [54.0, 3.0, 1.0]]]
            )
            self.assertEqual(view.timing_ms["materialize"], 0.0)
            expected = (view.scan(0), view.scan(1), view.geometry("point"), view.geometry("line"))
            np.testing.assert_array_equal(expected[0], [[19.0, 0.0, 0.0], [17.0, 2.0, 0.0]])
            np.testing.assert_array_equal(expected[1], [[50.0, 1.0, 0.0], [52.0, 3.0, 0.0]])
            view.materialize()
            actual = (view.scan(0), view.scan(1), view.geometry("point"), view.geometry("line"))
            for x, y in zip(expected, actual):
                np.testing.assert_array_equal(x, y)
                self.assertFalse(x.flags.writeable or y.flags.writeable)
            self.assertGreater(view.timing_ms["materialize"], 0.0)
            self.assertAlmostEqual(
                view.timing_ms["total"], view.timing_ms["build"] + view.timing_ms["materialize"]
            )

    def test_frozen_epoch_and_archive(self):
        source = inputs()
        view = build_memory_view(**source)
        self.assertIs(view.scans[0], source["scans"][0])
        source["scans"][1][:] = 100
        source["world"][:] = 0
        source["raw"][:] = 0
        np.testing.assert_array_equal(view.scan(1)[0], [50.0, 1.0, 0.0])
        self.assertEqual(view.data["raw"][0], 11)
        with self.assertRaises(TypeError):
            view.data["raw"] = None
        with self.assertRaises(ValueError):
            view.data["kf_world"][0, :, :] = 0
        with self.assertRaises(ValueError):
            view.scans[1][0, :] = 0
        with ThreadPoolExecutor(max_workers=4) as pool:
            clouds = list(pool.map(lambda _: view.materialize().scan(1), range(8)))
        self.assertTrue(all(x is clouds[0] for x in clouds))
        out = io.BytesIO()
        np.savez(out, scan_root="example", **view.data)
        out.seek(0)
        with np.load(out) as saved:
            for key, value in view.data.items():
                np.testing.assert_array_equal(saved[key], value)

    def test_reject_bad_anchor(self):
        for changes in (
            {"kids": [7, 7]},
            {"stamps": [100, 301]},
            {"scans": ()},
            {"stamp_ns": [0, 100, 100, 300, 400]},
            {"native": np.eye(4)},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                build_memory_view(**dict(inputs(), **changes))


if __name__ == "__main__":
    unittest.main()
