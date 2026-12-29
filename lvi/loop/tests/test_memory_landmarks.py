from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from lvi_loop.memory_landmarks import MemoryLandmarks


class TestLandmarks(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.cache = MemoryLandmarks(self.path)
        self.widths = dict(
            point_observations=10, line_observations=14, point_aliases=5, line_aliases=5
        )
        for name, n in self.widths.items():
            self.write(name, ",".join(str(i) for i in range(n)) + "\n")

    def write(self, name, text):
        with (self.path / (name + ".csv")).open("a") as f:
            f.write(text)

    def ready(self, k):
        ends = {n + "_end": (self.path / (n + ".csv")).stat().st_size for n in self.widths}
        return SimpleNamespace(kf_id=k, map_id=0, **ends)

    def test_new_neighbor_ranking_replaces_earlier_votes(self):
        self.write(
            "joint_neighbors",
            "kf,neighbor,rank,p,l,pa,la,score,selected\n"
            "27,5,0,0,0,1,1,1,1\n27,7,1,0,0,1,1,1,1\n27,8,2,0,0,1,1,1,1\n",
        )
        self.cache.ingest(self.ready(27))
        self.assertEqual(self.cache.neighbors(27), (5, 7, 8))
        self.write(
            "joint_neighbors",
            "27,7,0,0,0,1,1,1,1\n27,7,1,0,0,1,1,1,1\n27,4,2,0,0,1,1,1,1\n27,6,3,0,0,1,1,1,0\n",
        )
        self.cache.ingest(self.ready(28))
        self.assertEqual(self.cache.neighbors(27), (7, 4))

    def test_committed_prefix_and_freeze(self):
        self.write("point_observations", "0,0,9,31,18,2,1,2,3,17\n")
        self.write("line_observations", "0,1,200,1,2,3,4,1,10,11,12,13,14,15\n")
        self.write("point_aliases", "0,9,12,0,1234567800000000000\n")
        self.write(
            "joint_neighbors", "kf,neighbor,rank,p,l,pa,la,score,selected\n1,0,1,1,0,1,1,1,1\n1,7"
        )
        m0 = self.ready(0)
        self.write("point_observations", "0,1,25,32,19,2,4,5,6,24\n")
        self.write("point_aliases", "0,12,16,1,1111\n0,16,25,1,1112\n")
        self.cache.ingest(m0)
        view = self.cache.freeze()
        self.assertEqual(self.cache.rows(0, "line").shape, (0, 14))
        self.assertFalse(self.cache.rows(0, "point").flags.writeable)
        with self.assertRaises(KeyError):
            self.cache.rows(1, "line")
        self.write("joint_neighbors", ",0,2,1,1,1,1,1\n1,4,2,1,1,1,1,1,0\n")
        self.cache.ingest(self.ready(1))
        # Removing the entire handoff directory must not affect any read API.
        for f in self.path.iterdir():
            f.unlink()
        first = view.geometry([0], np.eye(4)[None])
        np.testing.assert_array_equal(first["point_ids"], [12])
        np.testing.assert_array_equal(first["point_local"], [[[1, 2, 3]]])
        self.assertEqual(first["line_local"].shape, (0, 2, 3))
        self.assertEqual(self.cache.neighbors(1), (7, 0))
        self.assertEqual(self.cache.rows(1, "line")[0, 2], 200)
        self.assertEqual(self.cache.rows(1, "point")[0, 2], 25)
        full = self.cache.freeze()
        np.testing.assert_array_equal(
            full.resolve("point", [9, 12, 16, 25, 99]), [25, 25, 25, 25, 99]
        )
        poses = np.repeat(np.eye(4)[None], 2, axis=0)
        poses[1, :3, 3] = [2, 1, 1]
        g = full.geometry([0, 1], poses)
        np.testing.assert_array_equal(g["point_ids"], [25])
        np.testing.assert_array_equal(g["point_owner"], [1])
        np.testing.assert_array_equal(g["point_local"], [[[2, 4, 5]]])
        np.testing.assert_array_equal(g["line_local"], [[[8, 10, 11], [11, 13, 14]]])

    def test_partial_commit_retry_and_sparse_ids(self):
        self.write("point_observations", "0,0,10000000000,1,2,3,1,2,3,4\n")
        self.write("point_aliases", "0,10000000000,20000000000,0,234\n")
        self.write("line_aliases", "0,30000000000,40000000000,0,")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.cache.ingest(self.ready(0))
        self.write("line_aliases", "1234\n")
        self.cache.ingest(self.ready(0))
        self.assertEqual(len(self.cache.rows(0, "point")), 1)
        v = self.cache.freeze()
        np.testing.assert_array_equal(v.geometry([0], np.eye(4)[None])["point_ids"], [20000000000])
        np.testing.assert_array_equal(v.resolve("line", [30000000000, 6]), [40000000000, 6])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.cache.ingest(self.ready(0))

    def test_alias_cycle_and_reassignment(self):
        self.write("point_aliases", "0,5,4,0,1\n0,4,5,0,1\n")
        self.cache.ingest(self.ready(0))
        old = self.cache.freeze()
        self.write("point_aliases", "0,4,9,1,1\n")
        self.cache.ingest(self.ready(1))
        with self.assertRaisesRegex(ValueError, "cyclic"):
            old.resolve("point", [5])
        np.testing.assert_array_equal(self.cache.freeze().resolve("point", [5, 4]), [9, 9])


import unittest

unittest.main()
