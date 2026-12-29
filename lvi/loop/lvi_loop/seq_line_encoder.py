"""Six-channel 3-D line descriptors for a gravity-aligned, fused window.

Inputs x and eyes share the window anchor's level frame. Each retained line
carries its own source viewpoint. Yaw indices rotate the query to the bank
in 72 sectors (5 degrees per sector). Both sides must use equal window widths.
"""

import ctypes as ct
from functools import lru_cache

import numpy as np

from lvi_loop._native import load_library


class _Grid:
    """Sparse row offsets, occupancy, directions of observation, then 7-tuples."""

    __slots__ = ("size", "_data", "_spectrum")

    def __init__(self, size, field, occ, sight):
        self.size = int(size)
        ring, sector = np.nonzero(np.any(field != 0.0, axis=2))
        data = np.empty(165 + len(ring) * 7, np.float64)
        data[:21] = np.searchsorted(ring, np.arange(21))
        data[21:93] = occ
        data[93:165] = sight
        cells = data[165:].reshape(-1, 7)
        cells[:, 0] = sector
        cells[:, 1:] = field[ring, sector]
        data.flags.writeable = False
        self._data = data
        self._spectrum = None

    def dense(self):
        grid = np.zeros((20, 72, 6))
        cells = self._data[165:].reshape(-1, 7)
        rows = np.repeat(np.arange(20), np.diff(self._data[:21]).astype(int))
        grid[rows, cells[:, 0].astype(int)] = cells[:, 1:]
        return grid

    def spectrum(self):
        if self._spectrum is None:
            self._spectrum = np.fft.rfft(self.dense(), axis=1)
        return self._spectrum


def _sector(p):
    return (
        np.floor((np.arctan2(p[:, 1], p[:, 0]) % (2 * np.pi)) * 72 / (2 * np.pi)).astype(int) % 72
    )


def encode(x, eyes):
    """Encode N x 2 x 3 segments and their N x 3 representative viewpoints."""
    x = np.asarray(x, dtype=np.float64)
    eyes = np.asarray(eyes, dtype=np.float64)
    if x.ndim != 3 or x.shape[1:] != (2, 3) or eyes.shape != (len(x), 3):
        raise ValueError("Expected x[N,2,3] and eyes[N,3]")
    field = np.zeros((20, 72, 6))
    occ, sight = np.zeros((2, 72), dtype=np.uint8)
    mid = x.mean(1)
    diff = x[:, 1] - x[:, 0]
    length = np.linalg.norm(diff, axis=1)
    rho = np.linalg.norm(mid[:, :2], axis=1)
    keep = (rho > 0.7) & (rho < 30.0) & (length > 0.1) & np.isfinite(x).all((1, 2))
    keep &= np.isfinite(eyes).all(1)
    size = keep.sum()
    if size < 3:
        return _Grid(size, field, occ, sight)

    # Give each line unit mass before cropping. Match the frozen implementation's
    # separate endpoint and midpoint forms at angular and radial bin boundaries.
    length, diff = length[keep], diff[keep]
    counts = np.clip(np.ceil(length / 0.35).astype(int), 2, 12)
    source = np.repeat(np.arange(size), counts)
    t = (0.5 + np.arange(len(source)) - np.repeat(counts.cumsum() - counts, counts)) / counts[
        source
    ]
    edges = x[keep]
    points = edges[source, 0] * (1.0 - t[:, None]) + edges[source, 1] * t[:, None]
    r = np.linalg.norm(points[:, :2], axis=1)
    valid = (r > 0.7) & (r < 30.0)
    occ[_sector(points[valid])] = 1
    sight[_sector((points - eyes[keep][source])[valid])] = 1

    points = mid[keep][source] + (t - 0.5)[:, None] * diff[source]
    r = np.linalg.norm(points[:, :2], axis=1)
    valid = (r > 0.7) & (r < 30.0)
    source, points, r = source[valid], points[valid], r[valid]
    direction = (diff / length[:, None])[source]
    weight = 1.0 / counts[source]
    theta = np.arctan2(points[:, 1], points[:, 0])
    cs, sn = np.cos(theta), np.sin(theta)
    a = cs * direction[:, 0] + sn * direction[:, 1]
    b = cs * direction[:, 1] - sn * direction[:, 0]
    z = direction[:, 2]
    # Symmetric outer product in the local radial/tangential/vertical basis.
    root2 = np.sqrt(2.0)
    values = np.column_stack((a * a, b * b, z * z, root2 * a * b, root2 * a * z, root2 * b * z))
    rr = 20 * np.log1p(r / 5) / np.log(7) - 0.5
    ss = theta * (72 / (2 * np.pi)) - 0.5
    i, j = np.floor(rr).astype(int), np.floor(ss).astype(int)
    for dr, wr in ((0, 1 - (rr - i)), (1, rr - i)):
        for ds, ws in ((0, 1 - (ss - j)), (1, ss - j)):
            np.add.at(
                field, (np.clip(i + dr, 0, 19), (j + ds) % 72), values * (wr * ws * weight)[:, None]
            )
    field = field + 0.5 * np.roll(field, 1, 1) + 0.5 * np.roll(field, -1, 1)
    field /= max(1e-9, np.linalg.norm(field))
    return _Grid(size, field, occ, sight)


@lru_cache(maxsize=1)
def _kernel():
    try:
        lib = load_library("seq_line_kernel")
    except OSError:
        return None
    fn = lib.seq_line_correlate
    fn.argtypes = [ct.c_int] + [ct.c_void_p] * 6
    fn.restype = None
    return fn


def _numpy_compare(query, bank, yaw, line, aligned, counts):
    """Portable FFT path when the optional sparse kernel is absent."""
    spectrum = query.spectrum().conj()
    footprint = query._data[21:165].reshape(2, 72).astype(bool)
    pad = np.logical_or.reduce([np.roll(footprint, t, 1) for t in range(-2, 3)])
    for start in range(0, len(bank), 48):
        group = bank[start : start + 48]
        section = slice(start, start + len(group))
        y = yaw[section].astype(int)
        spectra = np.stack([a.spectrum() for a in group])
        cross = np.einsum("nrsd,rsd->ns", spectra, spectrum)
        c = np.fft.irfft(cross, n=72)
        line[section] = c.max(1)
        around = (y[:, None] + np.arange(-2, 3)) % 72
        aligned[section] = np.maximum(0.0, np.take_along_axis(c, around, 1).max(1))
        observed = np.stack([a._data[21:165].reshape(2, 72) for a in group]).astype(bool)
        projected = pad[:, (np.arange(72) - y[:, None]) % 72].transpose(1, 0, 2)
        counts[section, :2] = np.sum(observed & projected, axis=2)
        counts[section, 2:] = observed.sum(axis=2)


def compare(q, bank, yaw):
    """Return arrays in bank order. Yaw is the signed or wrapped SC shift in 72 bins."""
    if not isinstance(bank, (list, tuple)):
        bank = tuple(bank)
    n = len(bank)
    yaw = np.asarray(yaw)
    if yaw.shape != (n,) or (n and yaw.dtype.kind not in "iu"):
        raise ValueError("Expected one integer 72-sector yaw shift per bank entry")
    if not isinstance(q, _Grid) or any(not isinstance(h, _Grid) for h in bank):
        raise TypeError("Expected a query and bank returned by encode()")
    y = np.ascontiguousarray(yaw % 72, dtype=np.uint8)
    line = np.empty(n, np.float64)
    aligned = np.empty(n, np.float32)
    counts = np.empty((n, 4), np.uint8)
    kernel = _kernel()
    if n and kernel is not None:
        addresses = np.fromiter((h._data.ctypes.data for h in bank), np.uintp, count=n)
        kernel(
            n,
            q._data.ctypes.data,
            addresses.ctypes.data,
            y.ctypes.data,
            line.ctypes.data,
            aligned.ctypes.data,
            counts.ctypes.data,
        )
    elif n:
        _numpy_compare(q, bank, y, line, aligned, counts)
    return dict(
        line=line,
        aligned=aligned,
        hits=counts[:, 0],
        views=counts[:, 1],
        occ=counts[:, 2],
        sight=counts[:, 3],
    )
