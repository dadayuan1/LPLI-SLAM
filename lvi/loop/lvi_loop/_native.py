"""Load only project libraries built locally by CMake."""

import ctypes
import os
from pathlib import Path


def load_library(name):
    root = Path(__file__).resolve().parents[1]
    folder = Path(os.environ.get("LVI_LIB_DIR", root / "build" / "lib"))
    path = folder.resolve() / f"{name}.so"
    try:
        return ctypes.CDLL(str(path))
    except OSError as exc:
        raise OSError(
            f"Cannot load {path}. Check the CMake profile and LVI_LIB_DIR. {exc}"
        ) from exc
