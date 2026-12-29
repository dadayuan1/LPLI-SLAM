"""Bitwise compatible centroid ordering and parallel local plane estimation."""

import ctypes as ct
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.spatial import cKDTree

from lvi_loop._native import load_library
from lvi_loop.loop_align import Scan
from lvi_loop.loop_align import voxel_centroids as _reference

_group = load_library("fast_geometry").centroids
_group.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_double, ct.c_void_p]
_group.restype = ct.c_int


def voxel_centroids(points, resolution):
    p = np.asarray(points)
    if (
        p.ndim == 2
        and p.shape[1] == 3
        and len(p) <= 65536
        and p.dtype in (np.dtype("float64"), np.dtype("float32"))
    ):
        p = np.require(p, requirements=["C", "A"])
        out = np.empty(p.shape, dtype=np.float64)
        n = _group(p.ctypes.data, len(p), p.itemsize, resolution, out.ctypes.data)
        if n >= 0:
            return out[:n]
    return _reference(p, resolution)


# Keep identical cKDTree tie handling and LAPACK eigenvectors (incl. signs).
# Split by row only. Each worker writes to its own slice in retrieval order.
_workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="plane")


def _rows(x, tree, lo, hi, valid, normals):
    ids = tree.query(x[lo:hi], k=14)[1]
    y = x[ids]
    centered = y - y.mean(1, keepdims=True)
    value, vec = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered / 14)
    valid[lo:hi] = (
        (value[:, 0] < 0.0009) & (value[:, 1] > 0.004) & (value[:, 0] < 0.08 * value[:, 1])
    )
    normals[lo:hi] = vec[:, :, 0]


def prepare_filtered(safe):
    # LaserScan.train has already passed the strict 0.6 m lower limit.
    # Group once for both the 140-cell check and the centroid calculation.
    if len(safe) < 140:
        return None
    x = voxel_centroids(safe, 0.125)
    n = len(x)
    if n < 140:
        return None
    tree = cKDTree(x)
    valid = np.empty(n, bool)
    normals = np.empty_like(x)
    if n < 1000:
        _rows(x, tree, 0, n, valid, normals)
    else:
        step = (n + 2) // 3
        futures = [
            _workers.submit(_rows, x, tree, i, min(n, i + step), valid, normals)
            for i in range(step, n, step)
        ]
        _rows(x, tree, 0, step, valid, normals)
        for f in futures:
            f.result()
    planes = x[valid]
    return Scan(x, planes, normals[valid], cKDTree(planes))
