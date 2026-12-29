"""Exact single-threaded correspondences for the original point-to-plane solver."""

import ctypes as ct
import weakref
from collections import OrderedDict

import numpy as np

from lvi_loop._native import load_library

_lib = load_library("_registration")
P = ct.c_void_p
I = ct.c_int
_lib.build.argtypes = [P, P, I]
_lib.build.restype = P
_lib.release.argtypes = [P]
_lib.release.restype = None
_lib.query.argtypes = [P, P, I, ct.c_double, P]
_lib.query.restype = I
_lib.assemble.argtypes = [P, P, P, P, P, I, I, P, P, ct.POINTER(I)]
_lib.assemble.restype = I


class Index:
    def __init__(self, model):
        self.model = model
        self.pts = np.ascontiguousarray(model.planes, np.float64)
        self.normals = np.ascontiguousarray(model.normals, np.float64)
        order = np.ascontiguousarray(model.tree.indices, dtype=np.int64)
        if (
            order.shape != (len(self.pts),)
            or self.pts.shape != self.normals.shape
            or self.pts.shape[1:] != (3,)
        ):
            raise ValueError("Invalid registration model")
        self.ptr = _lib.build(self.pts.ctypes.data, order.ctypes.data, len(order))
        if not self.ptr:
            raise MemoryError("Cannot allocate registration tree")
        weakref.finalize(self, _lib.release, self.ptr)

    def query(self, x, r, ids=None):
        x = np.ascontiguousarray(x, np.float64)
        if x.shape[1:] != (3,):
            raise ValueError("Expected rows of xyz")
        if ids is None:
            ids = np.empty(len(x), np.int64)
        elif (
            ids.shape != (len(x),)
            or ids.dtype != np.int64
            or not ids.flags.c_contiguous
            or not ids.flags.writeable
        ):
            raise ValueError("Incompatible index buffer")
        if _lib.query(self.ptr, x.ctypes.data, len(x), r, ids.ctypes.data):
            rows = np.flatnonzero(ids == -2)
            d, j = self.model.tree.query(x[rows], distance_upper_bound=r)
            ids[rows] = np.where(np.isfinite(d), j, -1)
        return ids


# The loop worker owns the immutable scans. Limit the auxiliary index cache;
# weak finalizers free the packed C++ trees when their last user completes.
_cache = OrderedDict()


def index(m):
    key = id(m)
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]
    result = Index(m)
    _cache[key] = result
    if len(_cache) > 64:
        _cache.popitem(last=False)
    return result


class Workspace:
    def __init__(self, model, n):
        self.tree = index(model)
        self.J = np.empty((n, 6))
        self.r = np.empty(n)
        self.ids = np.empty(n, np.int64)
        self.count = ct.c_int()

    def linearize(self, x, norm, radius, fine):
        x = np.ascontiguousarray(x, np.float64)
        norm = np.ascontiguousarray(norm, np.float64)
        if norm.shape != x.shape:
            raise ValueError("Normals must align with xyz")
        ids = self.tree.query(x, radius, self.ids)
        t = self.tree
        n = _lib.assemble(
            x.ctypes.data,
            norm.ctypes.data,
            ids.ctypes.data,
            t.pts.ctypes.data,
            t.normals.ctypes.data,
            len(x),
            fine,
            self.J.ctypes.data,
            self.r.ctypes.data,
            ct.byref(self.count),
        )
        return self.count.value, self.J[:n], self.r[:n]
