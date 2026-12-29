"""Cyclic correlation of nonempty cells, in the same ring and direction conventions as line_context."""

import ctypes as ct
from functools import lru_cache

import numpy as np

from lvi_loop._native import load_library


@lru_cache(maxsize=1)
def native_kernel():
    lib = load_library("sparse_lines")
    fn = lib.line_similarity
    fn.argtypes = [ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p]
    fn.restype = ct.c_int
    return fn


class PolarLines:
    __slots__ = ("layout", "pointer", "shape")

    def __init__(self, field):
        rings, sectors, channels = field.shape
        if channels != 4 or not rings or not sectors:
            raise ValueError("Expected rings x sectors x 4")
        self.shape = field.shape
        r, s = np.nonzero(np.any(field != 0.0, axis=2))
        v = np.empty(rings + 1 + 5 * len(r), dtype=np.float64)
        v[0] = 0
        v[1 : rings + 1] = np.cumsum(np.bincount(r, minlength=rings))
        cells = v[rings + 1 :].reshape(-1, 5)
        cells[:, 0] = s
        cells[:, 1:] = field[r, s]
        v.flags.writeable = False
        self.layout = v
        self.pointer = v.ctypes.data

    def spectrum(self):
        rings = self.shape[0]
        field = np.zeros(self.shape)
        r = np.repeat(np.arange(rings), np.diff(self.layout[: rings + 1]).astype(int))
        cells = self.layout[rings + 1 :].reshape(-1, 5)
        field[r, cells[:, 0].astype(int)] = cells[:, 1:]
        return np.fft.rfft(field, axis=1)


def line_scores(query, bank):
    if not bank:
        return np.empty(0)
    if any(a.shape != query.shape for a in bank):
        raise ValueError("Incompatible polar grids")
    addresses = np.fromiter((a.pointer for a in bank), np.uintp, count=len(bank))
    out = np.empty(len(bank), dtype=np.float64)
    rings, sectors, _ = query.shape
    if native_kernel()(
        rings, sectors, query.pointer, addresses.ctypes.data, len(bank), out.ctypes.data
    ):
        raise MemoryError("Line correlation failed")
    return out


def reference_scores(query, bank):
    corr = np.einsum(
        "irsc,rsc->is", np.stack([a.spectrum() for a in bank]), query.spectrum().conj()
    )
    return np.fft.irfft(corr, n=query.shape[1], axis=1).max(1)


def line_top(query, bank):
    scores = line_scores(query, bank)
    order = np.argsort(-scores, kind="stable")
    # The sum order differs from the FFT. Recheck just the near-tied or
    # threshold-adjacent candidates in the original floating-point order.
    near = np.zeros(len(scores), bool)
    for i in order[:4]:
        if scores[i] < 0.35 - 1e-11:
            break
        tie = np.abs(scores - scores[i]) <= 1e-11
        if tie.sum() > 1 or abs(scores[i] - 0.35) <= 1e-11:
            near |= tie
    if near.any():
        scores[near] = reference_scores(query, [bank[i] for i in np.flatnonzero(near)])
        order = np.argsort(-scores, kind="stable")
    return [int(i) for i in order[:4] if scores[i] >= 0.35]
