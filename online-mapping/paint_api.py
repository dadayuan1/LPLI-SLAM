"""Calibrated online shading with immutable native point coordinates and epochs."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np


MAX_POINTS = (4*1024*1024 - 32)//16  # Shared ring slot minus its atomic header.


def require(ok):
    if not ok:
        raise ValueError('Invalid scan, calibration, point range or correction table')


@lru_cache(None)
def build(kind='paint'):
    require(kind == 'paint')
    p, i, q = ct.c_void_p, ct.c_int, ct.c_uint
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)/'paint.so'
        subprocess.run(['c++', '-std=c++17', '-O3', '-march=native', '-fPIC', '-shared',
                        str(Path(__file__).with_name('paint.cpp')), '-o', str(path)], check=True)
        lib = ct.CDLL(str(path))
    lib.paint_create.argtypes, lib.paint_create.restype = [], p
    lib.paint_free.argtypes, lib.paint_free.restype = [p], None
    lib.paint_step.argtypes = [p, p, i, p, p, p, p, p, p, i, p, i, q,
                               ct.POINTER(p), ct.POINTER(i), ct.POINTER(p)]
    lib.paint_step.restype = i
    return lib


def floats(x, shape):
    a = np.ascontiguousarray(x, dtype=np.float32)
    require(a.shape == shape and np.isfinite(a).all())
    return a


def pairs(pointer, count):
    if not count:
        return np.empty((0, 2), '<u4')
    # Do not expose the native scratch space to asynchronous logging threads.
    raw = (ct.c_uint32*(2*count)).from_address(pointer.value)
    return np.ctypeslib.as_array(raw).reshape(-1, 2).copy()


class Paint:
    """One writer per recording. Do not mutate or unmap published point ranges.

    The C++ index reads XYZ directly from earlier slices of the PLY mapping.
    Keep every range at its original address, including across correction events.
    Each loop snapshot supplied to add() must be a new immutable dictionary.
    All event point IDs are absolute, 0-based and valid even for black pixels.
    """
    def __init__(self, cal):
        bc = np.asarray(cal['T_BC'], dtype=np.float64)
        bl = np.asarray(cal['T_BL'], dtype=np.float64)
        require(bc.shape == bl.shape == (4, 4))
        self.lidar = np.linalg.inv(bc) @ bl
        self.extr = floats(self.lidar[:3], (3, 4))
        self.intr = floats(cal['intrinsics'], (4,))
        require(min(self.intr[:2]) > 0 and 0 <= self.intr[2] < 720 and 0 <= self.intr[3] < 540)
        self.lib = build('paint')
        self.handle = self.lib.paint_create()
        if not self.handle:
            raise MemoryError('Point index')
        self._owners = []
        self._starts = [0]
        self._table = np.empty((0, 15), '<f8')
        self._snapshot = None
        self._checked = 0

    def close(self):
        if self.handle:
            self.lib.paint_free(self.handle)
            self.handle = None
            self._owners.clear()

    def _epoch(self, correction):
        if correction is not self._snapshot:
            table = np.array(correction['rows'] if correction is not None else [],
                             dtype='<f8', order='C', copy=True)
            if not table.size:
                table = np.empty((0, 15), '<f8')
            if len(table):
                require(table.ndim == 2 and table.shape[1] == 15 and len(table) < 1_000_000
                        and np.isfinite(table).all() and np.all(table[0, 1:3] == 0)
                        and np.all(table[:, 1:3] == np.floor(table[:, 1:3]))
                        and np.all(np.diff(table[:, 1]) >= 0)
                        and np.all(np.diff(table[:, 2]) > 0))
                rotations = table[:, 3:].reshape(-1, 3, 4)[:, :, :3]
                require(np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-4)
                        and np.all(np.linalg.det(rotations) > 0))
            self._table, self._snapshot, self._checked = table, correction, 0
        # Reject a mismatched snapshot before projecting history. A display
        # worker may have already received the next scan while shading lags.
        while self._checked < len(self._table):
            row = self._table[self._checked]
            if row[2] >= len(self._starts):
                break
            require(self._starts[int(row[2])] == row[1])
            self._checked += 1
        return self._table

    def add(self, xyz, camera, photo, dst, correction=None, budget=144000, world_ready=False):
        """Shade one full sweep. A laser-only sweep is indexed for a future image.

        With world_ready=True, dst already contains the permanent native XYZ.
        In that mode xyz is ignored and may be None.
        Return (direct_count, history_events, current_events) without writing dst.
        Otherwise initialize dst, store direct colors there, and return
        (direct_count, history_events). Event arrays are uint32 [point_id, gray].
        """
        require(isinstance(dst, np.ndarray) and dst.ndim == 2)
        count = len(dst)
        if world_ready:
            xyz = None
        else:
            xyz = np.ascontiguousarray(xyz, dtype=np.float32)
            require(xyz.shape == (count, 3))
        camera = np.asarray(camera, dtype=np.float64)
        require(self.handle and count <= MAX_POINTS
                and camera.shape == (4, 4) and np.isfinite(camera).all()
                and isinstance(budget, (int, np.integer)) and 0 <= budget <= 144000
                and dst.shape == (count, 16) and dst.dtype == np.uint8
                and dst.flags.c_contiguous and (world_ready or dst.flags.writeable)
                and dst.ctypes.data % 4 == 0)
        if photo is not None:
            photo = np.ascontiguousarray(photo, dtype=np.uint8)
            require(photo.shape == (540, 720))
        world = floats((camera @ self.lidar)[:3], (3, 4))
        cam = np.ascontiguousarray(np.linalg.inv(camera)[:3], dtype=np.float64)
        require(np.isfinite(cam).all())
        table = self._epoch(correction)
        historical, n, current = ct.c_void_p(), ct.c_int(), ct.c_void_p()
        self._owners.append(dst)
        direct = self.lib.paint_step(
            self.handle, None if xyz is None else xyz.ctypes.data, count, world.ctypes.data, self.extr.ctypes.data,
            cam.ctypes.data, self.intr.ctypes.data, None if photo is None else photo.ctypes.data,
            dst.ctypes.data, int(world_ready), table.ctypes.data, len(table), int(budget),
            ct.byref(historical), ct.byref(n), ct.byref(current))
        if not 0 <= direct <= count or not 0 <= n.value <= budget:
            self.close()
            raise RuntimeError('Could not integrate scan')
        self._starts.append(self._starts[-1]+count)
        updates = pairs(historical, n.value)
        if world_ready:
            return direct, updates, pairs(current, direct)
        return direct, updates
