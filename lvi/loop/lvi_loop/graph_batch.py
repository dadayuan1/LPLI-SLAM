"""Vectorized SE(3) edge blocks with the same robust loss, anchor and line search."""

import ctypes as ct

import numpy as np
from scipy.sparse import bsr_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from lvi_loop._native import load_library
from lvi_loop.probe_clock import mark as _tm


# Use the pre-existing CSC upper triangle directly. The fixed first node and
# original damping make this SPD. Keep the scalar sparse solver as fallback.
def _load_cholmod():
    try:
        fn = load_library("graph_spd").solve_spd
    except (OSError, AttributeError):
        return None
    fn.argtypes = [ct.c_int] + [ct.c_void_p] * 5 + [ct.c_int]
    fn.restype = ct.c_int
    return fn


_cholmod = _load_cholmod()
_path = load_library("chain").chain
_path.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 3
_path.restype = ct.c_int


def solve_normal(h, rhs, chain):
    if (
        _cholmod is not None
        and h.data.dtype == np.float64
        and rhs.dtype == np.float64
        and h.indptr.dtype == np.int32
        and h.indices.dtype == np.int32
        and h.has_canonical_format
        and rhs.ndim == 1
        and len(rhs) == h.shape[0]
        and all(a.flags.c_contiguous for a in (rhs, h.indptr, h.indices, h.data))
    ):
        out = np.empty_like(rhs)
        if (
            _cholmod(
                len(rhs),
                h.indptr.ctypes.data,
                h.indices.ctypes.data,
                h.data.ctypes.data,
                rhs.ctypes.data,
                out.ctypes.data,
                int(chain),
            )
            and np.isfinite(out).all()
        ):
            _tm("solver_cholmod")
            return out
    _tm("solver_spsolve")
    return spsolve(h, rhs)


def skew3(v):
    a = np.zeros((len(v), 3, 3))
    a[:, 2, 1], a[:, 0, 2], a[:, 1, 0] = v.T
    return a - a.transpose(0, 2, 1)


class BatchedEdges:
    def __init__(self, edges):
        self.i = np.array([e.i for e in edges])
        self.j = np.array([e.j for e in edges])
        self.cols = np.stack([self.i, self.j], 1).ravel()
        self.keep = self.cols > 0
        self.ptr = np.r_[0, np.cumsum(self.keep.reshape(-1, 2).sum(1))]
        self.z = np.array([e.z for e in edges])
        self.Rzt = self.z[:, :3, :3].transpose(0, 2, 1)
        self.loop = np.array([e.loop for e in edges], bool)
        self.scale = np.repeat(1 / np.array([[e.sigma_t, e.sigma_r] for e in edges]), 3, axis=1)
        self.whiteners = [(i, e.whitener) for i, e in enumerate(edges) if hasattr(e, "whitener")]

    def residuals(self, x):
        Ri = x[self.i, :3, :3].transpose(0, 2, 1)
        dp = np.einsum("ijk,ik->ij", Ri, x[self.j, :3, 3] - x[self.i, :3, 3])
        w = Rotation.from_matrix(self.Rzt @ Ri @ x[self.j, :3, :3]).as_rotvec()
        r = np.concatenate([dp - self.z[:, :3, 3], w], axis=1) * self.scale
        for k, W in self.whiteners:
            r[k] = W @ r[k]
        return r, Ri, dp, w

    def cost(self, x):
        norm = np.linalg.norm(self.residuals(x)[0], axis=1)
        return np.where(self.loop & (norm > 3), 3 * (norm - 1.5), 0.5 * norm**2).sum()

    def linearize(self, x, blocks=False):
        r, Ri, dp, w = self.residuals(x)
        a = np.linalg.norm(w, axis=1)
        c = 1 / 12 + a * a / 720
        ok = a >= 1.0e-4
        h = a[ok] / 2
        c[ok] = (1 - h / np.tan(h)) / (a[ok] ** 2)
        W = skew3(w)
        D = np.eye(3) + c[:, None, None] * (W @ W)
        J = np.zeros((len(r), 2, 6, 6))
        J[:, 0, :3, :3] = -Ri
        J[:, 1, :3, :3] = Ri
        J[:, 0, :3, 3:] = skew3(dp)
        J[:, 0, 3:, 3:] = -(D - 0.5 * W) @ self.Rzt
        J[:, 1, 3:, 3:] = D + 0.5 * W
        J *= self.scale[:, None, :, None]
        for k, whiten in self.whiteners:
            J[k] = whiten @ J[k]
        wt = np.sqrt(3 / np.maximum(3, np.linalg.norm(r[self.loop], axis=1)))
        J[self.loop] *= wt[:, None, None, None]
        r[self.loop] *= wt[:, None]
        if blocks:
            return np.ascontiguousarray(J), np.ascontiguousarray(r)
        data = J.reshape(-1, 6, 6)[self.keep]
        mat = bsr_matrix(
            (data, self.cols[self.keep] - 1, self.ptr), shape=(6 * len(r), 6 * (len(x) - 1))
        )
        return mat.tocsr(), r.ravel()


def solve(edges, x):
    b = BatchedEdges(edges)
    # A chain with one closure has bounded block bandwidth after elimination.
    chain = np.count_nonzero(b.j - b.i != 1) <= 1
    path = (
        len(edges) == len(x)
        and np.array_equal(b.i[:-1], np.arange(len(x) - 1))
        and np.array_equal(b.j[:-1], np.arange(1, len(x)))
        and 0 <= b.i[-1] < b.j[-1] < len(x)
    )
    _tm("graph_data")
    start = cost = b.cost(x)
    _tm("graph_cost")
    for iteration in range(6):
        step = None
        if path:
            J, r = b.linearize(x, True)
            _tm("jacobian", iteration)
            out = np.empty((len(x) - 1, 6))
            if (
                _path(
                    len(x),
                    int(b.i[-1]),
                    int(b.j[-1]),
                    J.ctypes.data,
                    r.ctypes.data,
                    out.ctypes.data,
                )
                and np.isfinite(out).all()
            ):
                step = out
                _tm("hessian", iteration)
                _tm("solver_chain")
        if step is None:
            J, r = b.linearize(x)
            _tm("jacobian", iteration)
            h = (J.T @ J).tocsc()
            h.setdiag(h.diagonal() + 1e-8)
            h.sum_duplicates()
            _tm("hessian", iteration)
            step = solve_normal(h, -(J.T @ r), chain).reshape(-1, 6)
        _tm("solve", iteration)
        if not np.isfinite(step).all():
            break
        trial = x.copy()
        previous = cost
        for alpha in (1.0, 0.5, 0.25, 0.125):
            trial[1:, :3, 3] = x[1:, :3, 3] + alpha * step[:, :3]
            trial[1:, :3, :3] = (
                x[1:, :3, :3] @ Rotation.from_rotvec(alpha * step[:, 3:]).as_matrix()
            )
            trial_cost = b.cost(trial)
            if trial_cost <= cost:
                x = trial
                cost = trial_cost
                break
        _tm("step", iteration)
        if previous - cost < 1.0e-8:
            break
    return x, start, cost, iteration
