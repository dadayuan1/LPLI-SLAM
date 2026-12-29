"""One in-memory map generation. No filesystem access on build, read or materialization."""

from threading import Lock
from time import perf_counter_ns
from types import MappingProxyType

import numpy as np

from lvi_loop.probe_clock import mark as _tm


def _freeze(x):
    x.setflags(write=False)
    return x


def _local_scan(x):
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError("expected an N x 3 keyframe scan")
    # Already frozen scans belong to the append-only history and can be shared
    # across generations. Never change or retain a producer's writable buffer.
    return _freeze(x.copy()) if x.flags.writeable else x


def _world_scan(local, T):
    xyz = local @ T[:3, :3].T
    xyz += T[:3, 3]
    return _freeze(xyz)


class MemoryView:
    """Read a frozen map, optionally keeping the transformed arrays for reuse."""

    def __init__(self, data, scans, timing):
        self._data = MappingProxyType({k: _freeze(v) for k, v in data.items()})
        self._scans = scans
        self._timing = MappingProxyType(timing)
        self._cache = None
        self._lock = Lock()

    @property
    def data(self):
        return self._data

    @property
    def scans(self):
        return self._scans

    @property
    def timing_ms(self):
        cache = self._cache
        return self._timing if cache is None else cache["timing"]

    def scan(self, index):
        cache = self._cache
        if cache is not None:
            return cache["scans"][index]
        return _world_scan(self._scans[index], self._data["kf_world"][index])

    def identities(self, kind):
        return self._data[kind + "_ids"]

    def geometry(self, kind):
        if kind not in ("point", "line"):
            raise KeyError(kind)
        cache = self._cache
        if cache is not None:
            return cache[kind]
        poses = self._data["kf_world"][self._data[kind + "_owner"]]
        xyz = np.einsum("nij,nkj->nki", poses[:, :3, :3], self._data[kind + "_local"])
        xyz += poses[:, None, :3, 3]
        return _freeze(xyz)

    def materialize(self):
        """Compute world geometry once. Concurrent readers never see a partial cache."""
        with self._lock:
            if self._cache is None:
                t0 = perf_counter_ns()
                world = self._data["kf_world"]
                scans = tuple(_world_scan(x, T) for x, T in zip(self._scans, world))
                t1 = perf_counter_ns()
                _tm("view_lidar_world", len(scans))
                points = self.geometry("point")
                t2 = perf_counter_ns()
                _tm("view_point_world", len(points))
                lines = self.geometry("line")
                t3 = perf_counter_ns()
                _tm("view_line_world", len(lines))
                elapsed = (t3 - t0) / 1e6
                timing = dict(
                    self._timing,
                    lidar=(t1 - t0) / 1e6,
                    point=(t2 - t1) / 1e6,
                    line=(t3 - t2) / 1e6,
                    materialize=elapsed,
                    total=self._timing["build"] + elapsed,
                )
                self._cache = dict(
                    scans=scans, point=points, line=lines, timing=MappingProxyType(timing)
                )
        return self


def build_memory_view(
    kids, stamps, world, epoch, raw, stamp_ns, native, published, scans, landmarks
):
    """Build from an already committed prefix. Poses, scans and IDs share KF ordering."""
    start = perf_counter_ns()
    kids = np.array(kids, dtype=np.int64, copy=True)
    stamps = np.array(stamps, dtype=np.int64, copy=True)
    world = np.array(world, dtype=np.float64, copy=True)
    raw = np.asarray(raw)
    stamp_ns = np.asarray(stamp_ns, dtype=np.int64)
    native = np.asarray(native, dtype=np.float64)
    published = np.asarray(published, dtype=np.float64)
    n = len(kids)
    if (
        not n
        or kids.shape != (n,)
        or len(np.unique(kids)) != n
        or stamps.shape != (n,)
        or np.any(np.diff(stamps) <= 0)
        or world.shape != (n, 4, 4)
        or len(scans) != n
    ):
        raise ValueError("inconsistent keyframe history")
    if (
        stamp_ns.ndim != 1
        or raw.shape != stamp_ns.shape
        or np.any(np.diff(stamp_ns) <= 0)
        or native.shape != (len(raw), 4, 4)
        or published.shape != native.shape
    ):
        raise ValueError("inconsistent frame history")
    ix = np.searchsorted(stamp_ns, stamps)
    if ix[-1] >= len(stamp_ns) or not np.array_equal(stamp_ns[ix], stamps):
        raise ValueError("missing keyframe timestamp")
    if not all(np.isfinite(p).all() for p in (world, native, published)):
        raise ValueError("non-finite pose")

    # Map landmarks follow native odometry. Trajectory corrections are relative
    # to the pose actually submitted to the graph (possibly refined by BA).
    kf_native = native[ix]
    changes = world @ np.linalg.inv(published[ix])
    frames = slice(ix[0], None)
    owner = np.searchsorted(stamps, stamp_ns[frames], side="right") - 1
    data = dict(
        epoch=np.asarray(int(epoch)),
        kf_ids=kids,
        kf_stamp_ns=stamps,
        kf_world=world,
        kf_correction=world @ np.linalg.inv(kf_native),
        raw=raw[frames].copy(),
        frame_world=changes[owner] @ published[frames],
    )
    poses_end = perf_counter_ns()
    _tm("view_poses", len(raw))
    data.update(landmarks.geometry(kids, kf_native))
    for kind, width in [("point", 1), ("line", 2)]:
        ids, owners, local = (data[kind + suffix] for suffix in ("_ids", "_owner", "_local"))
        if (
            ids.ndim != 1
            or owners.shape != ids.shape
            or local.shape != (len(ids), width, 3)
            or np.any(owners < 0)
            or np.any(owners >= n)
        ):
            raise ValueError("invalid " + kind + " anchors")
    landmarks_end = perf_counter_ns()
    _tm("view_landmarks", len(kids))
    scans = tuple(_local_scan(x) for x in scans)
    data["scan_points"] = np.fromiter(map(len, scans), dtype=np.int64, count=n)
    _tm("view_scans", len(kids))
    build = (perf_counter_ns() - start) / 1e6
    timing = dict(
        poses=(poses_end - start) / 1e6,
        landmarks=(landmarks_end - poses_end) / 1e6,
        build=build,
        total=build,
        lidar=0.0,
        point=0.0,
        line=0.0,
        materialize=0.0,
    )
    return MemoryView(data, scans, timing)
