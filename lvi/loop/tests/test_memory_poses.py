import tempfile
import unittest
from pathlib import Path
from threading import Timer

import numpy as np

from lvi_loop.memory_poses import PoseStream


class PoseStreamTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.native = self.folder / "native_states.csv"
        self.live = self.folder / "realtime_states.csv"
        header = "raw,stamp_ns,px,py,pz,qx,qy,qz,qw\n"
        self.native.write_text(header + "4,100,1,0,0,0,0,0,1\n5,200,2,0,0,0,0,0,1\n")
        self.live.write_text(header + "4,100,3,0,0,0,0,0,1\n5,200,4,0,0,0,0,0,1\n")
        self.stream = PoseStream(self.folder)

    def test_prefix_readonly_and_independent_of_archive(self):
        self.stream.through(100)
        prefix = self.stream.freeze()
        self.assertEqual([list(x) for x in prefix[:2]], [[4], [100]])
        with self.assertRaises(KeyError):
            self.stream.native_pose(200)
        # Corrupt the committed prefix in place. A second pass must not reread it.
        with self.native.open("r+b") as f:
            f.write(b"!" * self.native.read_bytes().index(b"5,200"))
        self.stream.through(None)
        self.native.unlink()
        self.live.unlink()
        raw, stamps, native, output = self.stream.freeze()
        self.assertEqual(len(prefix[0]), 1)
        np.testing.assert_array_equal(raw, [4, 5])
        np.testing.assert_array_equal(stamps, [100, 200])
        np.testing.assert_array_equal(native[:, 0, 3], [1, 2])
        np.testing.assert_array_equal(output[:, 0, 3], [3, 4])
        for a in (*prefix, raw, stamps, native, output, self.stream.native_pose(200)):
            self.assertFalse(a.flags.writeable)

    def test_delayed_last_line_and_retry_after_timeout(self):
        slow = PoseStream(self.folder, timeout=0.01)
        slow.through(100)
        self.live.write_bytes(self.live.read_bytes()[:-1])
        with self.assertRaisesRegex(TimeoutError, "realtime_states.csv"):
            slow.through(200)
        self.assertEqual(list(slow.freeze()[0]), [4])
        self.stream.through(100)

        def finish():
            with self.live.open("ab") as f:
                f.write(b"\n")

        task = Timer(0.02, finish)
        task.start()
        self.addCleanup(task.join)
        self.stream.through(200)
        slow.through(200)
        np.testing.assert_array_equal(self.stream.freeze()[3], slow.freeze()[3])

    def test_native_only_and_order(self):
        self.live.unlink()
        self.stream.through(200)
        self.stream.through(200)
        self.stream.through(None)
        _, _, native, output = self.stream.freeze()
        np.testing.assert_array_equal(native, output)
        with self.assertRaisesRegex(ValueError, "backwards"):
            self.stream.through(100)

    def test_mismatched_streams(self):
        self.stream.through(100)
        self.live.write_bytes(self.live.read_bytes().replace(b"5,200", b"6,200"))
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.stream.through(200)
        with self.assertRaisesRegex(ValueError, "missing stamp"):
            self.stream.through(150)
        self.assertEqual(list(self.stream.freeze()[1]), [100])


unittest.main()
