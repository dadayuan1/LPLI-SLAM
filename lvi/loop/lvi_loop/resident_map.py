"""Resident history for live loop closure. Only the ingress and archival edges touch files."""

import json
import os
import warnings
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic_ns
from types import MappingProxyType

import numpy as np

from lvi_loop.memory_landmarks import MemoryLandmarks, _read_chunk
from lvi_loop.memory_poses import PoseStream
from lvi_loop.memory_view import build_memory_view
from lvi_loop.probe_clock import mark as _tm


@dataclass(frozen=True)
class HistoryWindow:
    """The exact committed observations, scan references and native poses for one closure."""

    ids: tuple
    native: dict
    scans: dict
    observations: dict
    landmarks: object


@dataclass(frozen=True)
class Generation:
    kids: tuple
    stamps: tuple
    world: np.ndarray
    epoch: int
    frames: tuple
    scans: tuple
    landmarks: object
    final: bool

    def build(self):
        return build_memory_view(
            self.kids, self.stamps, self.world, self.epoch, *self.frames, self.scans, self.landmarks
        ).materialize()


class ResidentMap:
    """Single KF writer. Readers hold immutable references, including across later commits."""

    def __init__(self, source):
        self.data = Path(source) / "data"
        self.landmarks = MemoryLandmarks(self.data)
        self.poses = PoseStream(Path(source))
        self.stamps = {}
        self.scans = {}
        self.images = {}
        self.orb = {}
        self.depth = {"point": {}, "line": {}}
        self.offset = {}

    def ingest(self, marker, stamp, scan, image, orb):
        kid = marker.kf_id
        if kid in self.stamps or abs(marker.stamp_ns - stamp) > 2000:
            raise ValueError("inconsistent historical keyframe")
        if self.stamps and self.stamps[next(reversed(self.stamps))] >= stamp:
            raise ValueError("out of order historical timestamps")
        if (
            scan.dtype != np.dtype("<f4")
            or scan.ndim != 2
            or scan.shape[1] != 3
            or not np.isfinite(scan).all()
        ):
            raise ValueError("bad KF body scan")
        if orb is not None and (orb.kf_id != kid or abs(orb.stamp_ns - stamp) > 2000):
            raise ValueError("wrong ORB snapshot")
        self.poses.through(stamp)
        self.landmarks.ingest(marker)
        for kind, width in [("point", 10), ("line", 17)]:
            key = kind + "_depths"
            rows, self.offset[key] = _read_chunk(
                self.data / (key + ".csv"),
                width,
                self.offset.get(key),
                getattr(marker, key + "_end"),
            )
            for k in np.unique(rows[:, 1]):
                part = rows[(rows[:, 0] == 0) & (rows[:, 1] == k)]
                if int(k) in self.depth[kind]:
                    part = np.concatenate((self.depth[kind][int(k)], part))
                part.setflags(write=False)
                self.depth[kind][int(k)] = part
        # The producer transfers ownership. No second copy of the mono image or scan.
        scan.setflags(write=False)
        image.setflags(write=False)
        self.scans[kid] = scan
        self.images[kid] = image
        self.orb[kid] = orb
        self.stamps[kid] = stamp

    def birth_samples(self, kid):
        # Last row per ID, retaining the order of the ORB observation stream.
        p = self.landmarks.rows(kid, "point")
        z = self.depth["point"].get(kid)
        if not len(p) or z is None or not len(z):
            return np.empty((0, 3))
        keys, i = np.unique(z[::-1, 2], return_index=True)
        _, j = np.unique(p[::-1, 2], return_index=True)
        px = p[np.sort(len(p) - 1 - j)]
        where = np.minimum(np.searchsorted(keys, px[:, 2]), len(keys) - 1)
        keep = keys[where] == px[:, 2]
        return np.column_stack((px[keep, 3:5], z[::-1, 3][i[where[keep]]]))

    def read(self, table, kid, names):
        """VisualLineCheck interface, preserving its first-row-per-ID convention."""
        if table == "line_depths":
            rows = self.depth["line"].get(kid, ())
            fields = ("ax_cam", "ay_cam", "az_cam", "bx_cam", "by_cam", "bz_cam", "sigma_m")
        elif table in ("point_observations", "line_observations"):
            rows = self.landmarks.rows(kid, table.split("_")[0])
            fields = ("u1", "v1", "u2", "v2", "sigma_px") if table.startswith("line") else ()
        else:
            raise KeyError(table)
        if tuple(names) != fields:
            raise ValueError("unexpected fields in " + table)
        result = {}
        for row in rows:
            result.setdefault(int(row[2]), row[3 : 3 + len(fields)].tolist())
        return result

    def window(self, event):
        i, j = event["i"], event["j"]
        nearby = self.landmarks.neighbors(i)
        _tm("read_neighbors", i)
        kids = (
            i,
            *(
                k
                for k in nearby
                if k in self.stamps and self.stamps[k] < self.stamps[j] - 12_000_000_000
            ),
        )
        kids = kids[:6]
        return HistoryWindow(
            kids,
            MappingProxyType({k: self.poses.native_pose(self.stamps[k]) for k in (*kids, j)}),
            MappingProxyType({k: self.scans[k] for k in kids}),
            MappingProxyType(
                {
                    (k, name): self.landmarks.rows(k, name)
                    for k in kids
                    for name in ("point", "line")
                }
            ),
            self.landmarks.freeze(),
        )

    def freeze(self, graph_index, world, epoch, final=False):
        kids = tuple(self.stamps)
        if len(graph_index) != len(kids) or any(graph_index[k] != i for i, k in enumerate(kids)):
            raise ValueError("graph and resident keyframes disagree")
        poses = np.array(world, dtype=np.float64, copy=True)
        poses.setflags(write=False)
        return Generation(
            kids,
            tuple(self.stamps.values()),
            poses,
            epoch,
            self.poses.freeze(),
            tuple(self.scans.values()),
            self.landmarks.freeze(),
            final,
        )

    def counts(self):
        bow = Counter(o.status if o is not None else "not_provided" for o in self.orb.values())
        return dict(
            keyframes=len(self.stamps),
            scans=len(self.scans),
            scan_points=sum(map(len, self.scans.values())),
            images=len(self.images),
            bow_snapshots=bow["ok"] + bow["empty"],
            bow_status=dict(bow),
            scan_bytes=sum(x.nbytes for x in self.scans.values()),
            image_bytes=sum(x.nbytes for x in self.images.values()),
            depth_rows={k: sum(map(len, v.values())) for k, v in self.depth.items()},
        )


class Archive:
    """Called only on the archive worker. The live view never reads these files."""

    def __init__(self, folder):
        self.scans = Path(folder) / "scans"
        self.dest = Path(folder) / "history"
        self.scans.mkdir(exist_ok=True)
        self.dest.mkdir(exist_ok=True)

    def scan(self, stamp, points):
        path = self.scans / f"{stamp}.bin"
        tmp = path.with_suffix(".part")
        points.tofile(tmp)
        tmp.replace(path)

    def snapshot(self, data, record):
        name = "map-epoch-%d%s.npz" % (record["epoch"], "-final" if record["final"] else "")
        for dest in (self.dest / name, self.dest / "current.json"):
            with NamedTemporaryFile(dir=self.dest, delete=False) as f:
                try:
                    if dest.suffix == ".npz":
                        np.savez(f, scan_root="../scans", **data)
                    else:
                        f.write(json.dumps(dict(snapshot=name)).encode())
                    f.flush()
                    os.fsync(f.fileno())
                    os.replace(f.name, dest)
                except BaseException:
                    Path(f.name).unlink(missing_ok=True)
                    raise


class LiveMap:
    """Separate CPU and archive workers. Publication is a single generation swap."""

    def __init__(self, archive=None):
        self.archive = archive
        self.archive_error = None
        self.active = None
        self.records = []
        self._jobs = deque()
        self._writes = deque()
        self._build = ThreadPoolExecutor(1, thread_name_prefix="map-geometry")
        self._io = ThreadPoolExecutor(1, thread_name_prefix="map-archive")

    @staticmethod
    def _drain(queue, wait=False):
        while queue and (wait or queue[0].done()):
            queue.popleft().result()

    def _write(self, fn, *args):
        # The archive is an independent sink. Never publish a file-backed snapshot
        # with a missing scan, and never discard the in-RAM map on an I/O error.
        if self.archive_error is not None:
            return
        try:
            fn(*args)
        except OSError as exc:
            self.archive_error = str(exc)
            warnings.warn("History archive stopped: " + self.archive_error, RuntimeWarning)

    def scan(self, stamp, points):
        self._drain(self._jobs)
        self._drain(self._writes)
        if self.archive is not None and self.archive_error is None:
            self._writes.append(self._io.submit(self._write, self.archive.scan, stamp, points))

    def submit(self, generation):
        self._drain(self._jobs)
        _tm("snapshot_submit", generation.final)
        self._jobs.append(self._build.submit(self._publish, generation, monotonic_ns()))

    def _publish(self, generation, start):
        _tm("view_start", generation.final)
        view = generation.build()
        _tm("view_done", generation.final)
        self.active = view
        ready = monotonic_ns()
        _tm("view_switch", generation.final, ready)
        record = dict(
            epoch=generation.epoch,
            final=generation.final,
            last_kf=generation.kids[-1],
            keyframes=len(generation.kids),
            points=len(view.identities("point")),
            lines=len(view.identities("line")),
            lidar_points=int(view.data["scan_points"].sum()),
            timing_ms=dict(view.timing_ms),
            start_ns=start,
            ready_ns=ready,
            submit_to_ready_ms=(ready - start) / 1e6,
        )
        self.records.append(record)
        if self.archive is not None and self.archive_error is None:
            self._writes.append(
                self._io.submit(self._write, self.archive.snapshot, view.data, record)
            )

    def close(self):
        self._build.shutdown(wait=True)
        self._io.shutdown(wait=True)
        self._drain(self._jobs, wait=True)
        self._drain(self._writes, wait=True)
