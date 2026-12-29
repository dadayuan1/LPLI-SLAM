"""Append-only in-memory copies of the native and published frame trajectories."""

from pathlib import Path
from threading import Lock
from time import monotonic, sleep

import numpy as np
from scipy.spatial.transform import Rotation


def _line(stream, deadline, optional=False):
    start = stream.tell()
    while True:
        line = stream.readline()
        if line.endswith(b"\n") or (not line and optional):
            return line
        if monotonic() >= deadline:
            raise TimeoutError(f"pose not committed in {stream.name} at byte {start}")
        sleep(0.001)
        stream.seek(start)


def _rows(path, cursor, target, deadline, final):
    """Stage only complete new rows. Advance the cursor after both streams agree."""
    offset, cols = cursor
    keys, poses = [], []
    with path.open("rb") as f:
        if offset:
            f.seek(offset)
        else:
            fields = _line(f, deadline).decode().strip().split(",")
            cols = [
                fields.index(k)
                for k in ("raw", "stamp_ns", "px", "py", "pz", "qx", "qy", "qz", "qw")
            ]
        while True:
            line = _line(f, deadline, optional=target is None)
            if not line:
                break
            values = line.rstrip().split(b",")
            raw, stamp = int(values[cols[0]]), int(values[cols[1]])
            keys.append((raw, stamp))
            poses.append([float(values[i]) for i in cols[2:]])
            if target is not None and stamp >= target:
                if stamp != target:
                    raise ValueError(f"missing stamp {target} in {path.name}, got {stamp}")
                if final and _line(f, deadline, optional=True):
                    raise ValueError(f"extra rows in {path.name}")
                break
        return keys, poses, (f.tell(), cols)


class PoseStream:
    """One sequential writer. Concurrent readers only see a committed prefix."""

    def __init__(self, source, timeout=0.5):
        self.source = Path(source)
        self.timeout = timeout
        self._cursor = (0, None)
        self._live_cursor = (0, None)
        self._index = {}
        self._chunks = []
        self._lock = Lock()

    def through(self, stamp):
        """Include the exact requested frame, or drain both streams on shutdown."""
        if self._index and stamp is not None:
            last = next(reversed(self._index))
            if stamp == last:
                return
            if stamp < last:
                raise ValueError("backwards pose watermark")
        deadline = monotonic() + self.timeout
        keys, native, cur = _rows(
            self.source / "native_states.csv", self._cursor, stamp, deadline, False
        )
        live = self.source / "realtime_states.csv"
        live_cur = self._live_cursor
        if live.exists() or live_cur[0]:
            if self._index and not live_cur[0]:
                raise ValueError("published pose stream appeared after initial native-only input")
            target = keys[-1][1] if keys else None
            paired, output, live_cur = _rows(live, live_cur, target, deadline, stamp is None)
            if paired != keys:
                raise ValueError("native and published raw/stamp_ns mismatch")
        else:
            output = native
        if not keys:
            return
        raw, ns = np.asarray(keys, dtype=np.int64).T
        if (
            np.any(np.diff(raw) <= 0)
            or np.any(np.diff(ns) <= 0)
            or (
                self._chunks
                and (raw[0] <= self._chunks[-1][0][-1] or ns[0] <= self._chunks[-1][1][-1])
            )
        ):
            raise ValueError("out-of-order pose rows")
        rows = np.asarray([native, output], dtype=float)
        if not np.isfinite(rows).all():
            raise ValueError("non-finite pose")
        poses = np.tile(np.eye(4), (2, len(keys), 1, 1))
        poses[:, :, :3, 3] = rows[:, :, :3]
        poses[:, :, :3, :3] = (
            Rotation.from_quat(rows[:, :, 3:].reshape(-1, 4)).as_matrix().reshape(2, -1, 3, 3)
        )
        poses.setflags(write=False)
        with self._lock:
            self._chunks.append((raw, ns, poses[0], poses[1]))
            self._index.update(zip(ns, poses[0]))
            self._cursor, self._live_cursor = cur, live_cur

    def native_pose(self, stamp):
        with self._lock:
            return self._index[stamp]

    def freeze(self):
        with self._lock:
            chunks = tuple(self._chunks)
        if not chunks:
            raise ValueError("empty pose history")
        data = tuple(np.concatenate(a) for a in zip(*chunks))
        for a in data:
            a.setflags(write=False)
        return data
