"""Fit and verify relative poses between overlapping historical LiDAR scans."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


def voxel_centroids(points, resolution):
    cells = np.floor(points / resolution).astype(np.int32)
    _, index, size = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    return np.stack(
        [np.bincount(index, weights=points[:, axis]) / size for axis in range(3)], axis=1
    )


@dataclass
class Scan:
    points: np.ndarray
    planes: np.ndarray
    normals: np.ndarray
    tree: cKDTree
