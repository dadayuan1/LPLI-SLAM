"""Shared state and geometric utilities for the single-keyframe backend."""

import numpy as np
from scipy.spatial.transform import Rotation

from lvi_loop.laser.retrieval import LaserLoops, act
from lvi_loop.pose_graph import PoseGraph, inverse
from lvi_loop.visual.place import VisualPlace


def angle(T):
    return np.linalg.norm(Rotation.from_matrix(T[:3, :3]).as_rotvec())


def cells(points):
    return set(map(tuple, np.floor(points[::4] / 0.8).astype(int)))


def validation_loss(anchor, query, Z):
    model = anchor.scan.planes()
    p = act(Z, query.hold[:: max(1, len(query.hold) // 1200)])
    d, ix = model.tree.query(p, distance_upper_bound=0.3)
    ok = np.isfinite(d)
    loss = np.full(len(p), 0.10)
    loss[ok] = np.minimum(
        0.10, abs(np.einsum("ij,ij->i", p[ok] - model.planes[ix[ok]], model.normals[ix[ok]]))
    )
    return loss.mean()


def bidirectional_loss(a, b, Z):
    return 0.5 * (validation_loss(a, b, Z) + validation_loss(b, a, inverse(Z)))


class AdaptiveLoop:
    def __init__(self, trial, T_BC, image_provider):
        self.visual = getattr(self, "visual_type", VisualPlace)(
            trial, T_BC, image_provider=image_provider
        )
        self.graph = PoseGraph()
        self.laser = LaserLoops()
        self.history = {}
        self.index = {}
        self.batch = []
        self.pending = []
        self.distance = 0.0
        self.last_ns = None
        self.previous = None
