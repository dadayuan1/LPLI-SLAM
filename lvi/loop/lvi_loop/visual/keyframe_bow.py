"""Immutable keyframe feature snapshots produced by adapters/keyframe_bow.cpp."""

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HEADER = struct.Struct("<6q")
POINT = np.dtype([("uv", "<f4", 2), ("desc", "u1", 32)])
WORD = np.dtype([("id", "<u4"), ("reserved", "<u4"), ("weight", "<f8")])
NODE = np.dtype("<u4")
NO_NODE = np.iinfo(NODE).max


@dataclass(frozen=True)
class Snapshot:
    kf_id: int
    stamp_ns: int
    xy: np.ndarray
    desc: np.ndarray
    words: np.ndarray
    weights: np.ndarray
    status: str
    nodes: np.ndarray | None = None


def decode(data, map_id, kf_id, stamp_ns):
    if len(data) < HEADER.size:
        raise ValueError("header")
    version, mid, kid, ns, n, m = HEADER.unpack_from(data)
    if version not in (1, 2) or (mid, kid) != (map_id, kf_id) or abs(ns - stamp_ns) > 2000:
        raise ValueError("identity")
    node_offset = HEADER.size + n * POINT.itemsize + m * WORD.itemsize
    if not (0 <= m <= n <= 50000) or len(data) != node_offset + (
        n * NODE.itemsize if version == 2 else 0
    ):
        raise ValueError("size")
    p = np.frombuffer(data, POINT, n, HEADER.size)
    words = np.frombuffer(data, WORD, m, HEADER.size + n * POINT.itemsize)
    ids, weights = words["id"], words["weight"]
    if not np.isfinite(p["uv"]).all():
        raise ValueError("coordinates")
    if m and (
        np.any(ids[1:] <= ids[:-1])
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or abs(weights.sum() - 1) > 1e-6
    ):
        raise ValueError("vocabulary")
    nodes = np.frombuffer(data, NODE, n, node_offset) if version == 2 else None
    return Snapshot(kid, ns, p["uv"], p["desc"], ids, weights, "ok" if m else "empty", nodes)


def read(folder, map_id, kf_id, stamp_ns):
    try:
        data = (Path(folder) / f"{kf_id % 64}.bow").read_bytes()
        return decode(data, map_id, kf_id, stamp_ns)
    except (OSError, ValueError) as exc:
        # Do not match a stale frame, load the vocabulary, or re-extract on a miss.
        status = "missing" if isinstance(exc, OSError) else str(exc)
        p = np.empty(0, POINT)
        w = np.empty(0, WORD)
        return Snapshot(kf_id, stamp_ns, p["uv"], p["desc"], w["id"], w["weight"], status)
