"""Call the matched OpenCV implementation through contiguous typed arrays."""
import ctypes
from contextlib import contextmanager
from pathlib import Path

import numpy as np

_library = ctypes.CDLL(str(Path(__file__).with_name('librevisit_kernels.so')))
_prepare = _library.prepare_revisit_exposure
_release = _library.release_revisit_exposure
_track = _library.track_revisit
_solve = _library.solve_revisit_normal
_u8 = np.ctypeslib.ndpointer(dtype=np.uint8, flags='C_CONTIGUOUS')
_i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
_f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
_f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
_prepare.argtypes = [_u8, ctypes.c_int, ctypes.c_int]
_prepare.restype = ctypes.c_void_p
_release.argtypes = [ctypes.c_void_p]
_release.restype = None
_track.argtypes = [_u8, ctypes.c_void_p, _f64, _f32, ctypes.c_int, _f32, _u8]
_track.restype = ctypes.c_int
_solve.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _f64, ctypes.c_int, ctypes.c_int, _i32,
                   _i32, _f64, _f64, _i32, ctypes.c_int, ctypes.c_double, _f64]
_solve.restype = ctypes.c_int


@contextmanager
def exposure_pyramid(image):
    current = np.ascontiguousarray(image)
    height, width = current.shape
    pyramid = _prepare(current, width, height)
    if not pyramid:
        raise RuntimeError('Cannot build current exposure pyramid')
    try:
        yield pyramid
    finally:
        _release(pyramid)


def tracks(anchor, current, homography, pixels):
    positions = np.ascontiguousarray(pixels, dtype=np.float32)
    measured = np.empty_like(positions)
    accepted = np.empty(len(positions), dtype=np.uint8)
    rc = _track(np.ascontiguousarray(anchor), current, np.ascontiguousarray(homography, dtype=np.float64),
                positions, len(positions),
                measured, accepted)
    if rc != 0:
        raise RuntimeError('OpenCV failed during live revisit tracking')
    return measured, np.flatnonzero(accepted)


def solve_normal(base, visual, target, groups, group_count, robust_norm, state):
    base.sort_indices()
    rc = _solve(base.shape[0], base.nnz, base.indptr, base.indices, base.data,
                visual.shape[0], visual.nnz, visual.indptr, visual.indices, visual.data,
                target, groups, group_count, robust_norm, state)
    if rc != 0:
        raise RuntimeError('Anchored revisit graph normal matrix is not positive definite')
