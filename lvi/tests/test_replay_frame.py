"""The loop replay fallback must not approximate or silently mix exposures."""
from contextlib import closing
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "loop"))
from lvi_loop.replay_frame import read_exposure


class TestReplayFrame(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder / "full.db3"
        self.stamp = 1629728522532767108
        t = SimpleNamespace(sec=self.stamp // 10**9, nanosec=self.stamp % 10**9)
        self.msg = SimpleNamespace(header=SimpleNamespace(stamp=t), width=2, height=1,
                                   step=3, data=b"ab0", encoding="mono8")
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript("""
                CREATE TABLE topics (id, name, type, serialization_format);
                CREATE TABLE messages (topic_id, timestamp, data);
                INSERT INTO topics VALUES(1, '/hilti/image', 'sensor_msgs/msg/Image', 'cdr');
                INSERT INTO topics VALUES(2, '/other', 'sensor_msgs/msg/Image', 'cdr');
            """)
            db.executemany("INSERT INTO messages VALUES(?,?,?)",
                           [(1, self.stamp, b"frame"), (2, self.stamp, b"wrong")])
            db.commit()

    def decode(self, data):
        self.assertEqual(data, b"frame")
        return self.msg

    def test_exact_and_read_only(self):
        before = self.path.read_bytes()
        self.assertIs(read_exposure(self.folder, self.stamp, self.decode), self.msg)
        self.assertEqual(before, self.path.read_bytes())

    def test_live_or_nearby_never_substituted(self):
        self.assertIsNone(read_exposure(None, self.stamp, self.decode))
        self.assertIsNone(read_exposure(self.folder, self.stamp + 1, self.decode))

    def test_clock_and_payload_checked(self):
        self.msg.header.stamp.nanosec += 1
        with self.assertRaisesRegex(ValueError, "header"):
            read_exposure(self.folder, self.stamp, self.decode)
        self.msg.header.stamp.nanosec -= 1
        self.msg.data = b"a"
        with self.assertRaisesRegex(ValueError, "Invalid"):
            read_exposure(self.folder, self.stamp, self.decode)

    def test_duplicate_fails(self):
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("INSERT INTO messages VALUES(1,?,?)", (self.stamp, b"other"))
            db.commit()
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            read_exposure(self.folder, self.stamp, self.decode)


if __name__ == "__main__":
    unittest.main()
