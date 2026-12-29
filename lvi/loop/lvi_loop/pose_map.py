"""One-way loop back end. A commit copies poses, never a coordinate array of a map."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from time import monotonic_ns
from types import MappingProxyType

import cv2
import numpy as np

from lvi_loop.probe_clock import mark
from lvi_loop.resident_map import LiveMap, ResidentMap
from lvi_loop.visual.lines import line_desc_batch


def readonly(value):
    arr = np.asarray(value)
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True)
class PoseVersion:
    data: object
    scans: tuple
    landmarks: object
    chunks: tuple
    started: int

    def frames(self):
        # Only a request for poses or visual geometry pays for flattening.
        return tuple(readonly(np.concatenate(x)) for x in zip(*self.chunks))

    @cached_property
    def reader(self):
        from lvi_loop.lazy_reader import LazyReader

        return LazyReader(self.data, self.scans, self.landmarks, self.frames)


class LocalArchive(ResidentMap):
    """Immutable prefixes from the single KF writer, no mutable front-end handles."""

    def __init__(self, source):
        super().__init__(source)
        self.landmarks.geometry_only = True

    def release(self, kid):
        # Descriptors are owned by the retrieval index. The compact map view
        # needs only geometry, frontend aliases, scans and the pose stream.
        self.images.pop(kid)
        self.orb.pop(kid)
        for rows in self.depth.values():
            rows.pop(kid, None)
        self.landmarks.release_observations(kid)

    def freeze(self, graph_index, world, epoch, final=False):
        start = monotonic_ns()
        kids = tuple(self.stamps)
        if (
            not kids
            or len(kids) != len(graph_index)
            or any(graph_index[k] != i for i, k in enumerate(kids))
        ):
            raise ValueError("graph and resident keyframes disagree")
        poses = np.array(world, dtype=np.float64, copy=True)
        if poses.shape != (len(kids), 4, 4) or not np.isfinite(poses).all():
            raise ValueError("invalid graph poses")
        chunks = tuple(self.poses._chunks)
        data = dict(
            kf_ids=kids,
            kf_stamp_ns=tuple(self.stamps.values()),
            kf_world=poses,
            epoch=epoch,
            final=final,
            last_frame_stamp_ns=chunks[-1][1][-1],
            format_version=2,
        )
        for kind in ("point", "line"):
            for suffix in ("observations", "aliases"):
                name = kind + "_" + suffix
                data[name + "_end"] = self.landmarks._offset[name]
        # Stored arrays are immutable. Freeze references and byte watermarks, never
        # flatten point, line, pose or scan payloads during a loop.
        return PoseVersion(
            MappingProxyType({k: readonly(v) for k, v in data.items()}),
            tuple(self.scans.values()),
            self.landmarks.freeze(),
            chunks,
            start,
        )


class PoseMap(LiveMap):
    """Swap the pose table under the same lock as map_from_odom. Archive afterwards."""

    def swap(self, version):
        self.active = version
        return monotonic_ns()

    def persist(self, version, ready):
        d = version.data
        final = bool(d["final"])
        mark("view_switch", final, ready)
        elapsed = (ready - version.started) / 1e6
        record = dict(
            epoch=int(d["epoch"]),
            final=final,
            last_kf=int(d["kf_ids"][-1]),
            keyframes=len(d["kf_ids"]),
            start_ns=version.started,
            ready_ns=ready,
            submit_to_ready_ms=elapsed,
            timing_ms=dict(poses=elapsed, total=elapsed),
            format="lazy_pose_table_v2",
            transformed_at_commit=dict(lidar=0, point=0, line=0, frames=0),
        )
        self.records.append(record)
        if self.archive is not None and self.archive_error is None:
            self._writes.append(self._io.submit(self._write, self.archive.snapshot, d, record))

    def submit(self, version):
        self.persist(version, self.swap(version))


class ReadOnlyLBD:
    """One descriptor task per indexed KF, no image closure after completion."""

    def __init__(self):
        self.extractor = cv2.line_descriptor.BinaryDescriptor_createBinaryDescriptor()
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="loop-lbd")
        self.jobs = deque()

    def submit(self, k, image, uv):
        while self.jobs and self.jobs[0].done():
            self.jobs.popleft().result()
        job = self.pool.submit(self.compute, k, image, uv)
        self.jobs.append(job)
        return job.result

    def compute(self, k, image, uv):
        mark("lbd_readonly_begin", k)
        keep, desc = line_desc_batch(image, uv, self.extractor)
        if not np.array_equal(keep, np.arange(len(uv))):
            raise ValueError("LBD changed committed line order")
        mark("lbd_readonly_end", k)
        return desc

    def close(self):
        self.pool.shutdown(wait=True)
        while self.jobs:
            self.jobs.popleft().result()
