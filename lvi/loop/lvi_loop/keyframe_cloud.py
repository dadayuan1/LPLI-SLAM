"""Separate loop scan from a single full, deskewed FAST-LIO body scan."""

from collections import OrderedDict

import numpy as np


class KeyframeCloud:
    def __init__(self, T_BL, resolution, match_stride, export_stride):
        self.transform = np.asarray(T_BL)
        self.resolution = resolution
        self.match_stride = match_stride
        self.export_stride = export_stride
        self.messages = OrderedDict()

    def receive(self, msg):
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        self.messages[stamp] = msg
        while len(self.messages) > 20:
            self.messages.popitem(last=False)

    def get(self, stamp):
        if self.messages:
            key = min(self.messages, key=lambda k: abs(k - stamp))
            if abs(key - stamp) <= 2000:
                return self.messages[key]
        return None

    def sample(self, msg):
        fields = [(f.name, f.offset, f.datatype) for f in msg.fields[:3]]
        if (
            msg.header.frame_id != "body"
            or msg.height != 1
            or msg.is_bigendian
            or fields != [("x", 0, 7), ("y", 4, 7), ("z", 8, 7)]
        ):
            raise ValueError("Unexpected FAST-LIO deskewed cloud layout")
        body = np.ndarray((msg.width, 3), "<f4", msg.data, strides=(msg.point_step, 4))[
            :: self.match_stride
        ]
        body = body[np.isfinite(body).all(axis=1)]
        if not len(body):
            raise ValueError("Empty deskewed loop scan")
        rot, trans = self.transform[:3, :3], self.transform[:3, 3]
        lidar = (body - trans) @ rot
        cells = np.floor(lidar / self.resolution).astype(np.int64)
        # PCL VoxelGrid orders cells with x as the fastest-changing coordinate.
        order = np.lexsort(cells.T)
        ordered = cells[order]
        starts = np.r_[0, 1 + np.flatnonzero(np.any(ordered[1:] != ordered[:-1], axis=1))]
        sizes = np.diff(np.r_[starts, len(order)])
        centroids = np.add.reduceat(body[order].astype(np.float64), starts, axis=0) / sizes[:, None]
        return np.asarray(centroids[:: self.export_stride], dtype="<f4")
