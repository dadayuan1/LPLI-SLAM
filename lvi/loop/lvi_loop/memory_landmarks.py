"""Incremental KF handoff. Published views contain only immutable in-memory arrays."""

from pathlib import Path
from threading import Lock
from types import MappingProxyType

import numpy as np

_WIDTH = {"point": 10, "line": 14}


def _read_chunk(path, columns, start, end=None):
    """Read one newly committed byte range, never parsing an earlier KF again."""
    if start is not None and end == start:
        return np.empty((0, columns)), end
    with path.open("rb", buffering=0) as f:
        if start is None:
            # The first marker may commit just a column header.
            header = f.readline()
            if not header.endswith(b"\n"):
                if end is None:
                    return np.empty((0, columns)), None
                raise ValueError(f"incomplete header: {path.name}")
            if header.count(b",") != columns - 1:
                raise ValueError(f"unexpected columns: {path.name}")
            start = f.tell()
        else:
            f.seek(start)
        if end is None:  # joint_neighbors has no byte watermark
            raw = f.read()
            raw = raw[: raw.rfind(b"\n") + 1]
            end = start + len(raw)
        else:
            if end < start:
                raise ValueError(f"backwards commit: {path.name}")
            raw = f.read(end - start)
            if len(raw) != end - start or (raw and not raw.endswith(b"\n")):
                raise ValueError(f"incomplete commit: {path.name}")
    if not raw:
        return np.empty((0, columns)), end
    rows = np.fromstring(raw.strip().replace(b"\n", b","), dtype=np.float64, sep=",")
    if rows.size != columns * raw.count(b"\n") or not np.isfinite(rows).all():
        raise ValueError(f"invalid committed rows: {path.name}")
    return rows.reshape(-1, columns), end


def _lookup(keys, values, query):
    """Integer lookup with -1 for unknown IDs. Bound allocation for sparse runs."""
    if not len(keys):
        return np.full(query.shape, -1, dtype=np.int64)
    top = int(keys.max())
    if top <= max(4096, 8 * len(keys)):
        index = np.full(top + 1, -1, dtype=np.int64)
        np.put(index, keys, values)
        if not query.size or query.max() <= top:
            return index[query]
        dst = np.full(query.shape, -1, dtype=np.int64)
        ok = query <= top
        dst[ok] = index[query[ok]]
        return dst
    distinct, last = np.unique(keys[::-1], return_index=True)
    i = np.minimum(np.searchsorted(distinct, query), len(distinct) - 1)
    return np.where(distinct[i] == query, values[::-1][last[i]], -1)


def _last(indices):
    """Sorted identities and the last observing row, in original commit order."""
    if indices.size and indices.max() <= max(4096, 8 * indices.size):
        pos = np.full(int(indices.max()) + 1, -1, dtype=np.int64)
        np.put(pos, indices, np.arange(len(indices)))
        unique = np.flatnonzero(pos >= 0)
        return unique, pos[unique]
    unique, rev = np.unique(indices[::-1], return_index=True)
    return unique, len(indices) - 1 - rev


class LandmarksView:
    """A frozen prefix. No writer state, file access or per-landmark Python loop."""

    def __init__(self, rows, aliases):
        self._rows = MappingProxyType({k: tuple(v) for k, v in rows.items()})
        self._aliases = MappingProxyType({k: tuple(v) for k, v in aliases.items()})

    def coord_start(self, kind):
        # Compact rows retain map, KF and landmark IDs followed by XYZ.
        chunks = self._rows[kind]
        if chunks and chunks[0].shape[1] == (6 if kind == "point" else 9):
            return 3
        return 6 if kind == "point" else 8

    def resolve(self, kind, ids):
        ids = np.asarray(ids, dtype=np.int64)
        if np.any(ids < 0):
            raise ValueError("negative landmark ID")
        blocks = self._aliases[kind]
        if not blocks:
            return ids.copy()
        pairs = np.concatenate(blocks)
        # Keep the most recently committed target per source. Resolve the directed
        # alias forest with pointer doubling, detecting cycles even of length two.
        source, at = _last(pairs[:, 0])
        target = pairs[at, 1]
        nxt = _lookup(source, np.arange(len(source)), target)
        for _ in range(len(source).bit_length() + 1):
            live = np.flatnonzero(nxt >= 0)
            if not live.size:
                break
            parent = nxt[live]
            target[live] = target[parent]
            nxt[live] = nxt[parent]
        else:
            raise ValueError("cyclic " + kind + " alias")
        resolved = _lookup(source, target, ids)
        return np.where(resolved < 0, ids, resolved)

    def geometry(self, kids, kf_native):
        """Return the same latest-observer point/line geometry as build_view."""
        kids = np.asarray(kids, dtype=np.int64)
        native = np.asarray(kf_native, dtype=np.float64)
        if (
            kids.ndim != 1
            or native.shape != (len(kids), 4, 4)
            or np.any(kids < 0)
            or len(np.unique(kids)) != len(kids)
        ):
            raise ValueError("invalid KF identities or native pose array")
        result = {}
        for kind, dim in [("point", 1), ("line", 2)]:
            start = self.coord_start(kind)
            chunks = self._rows[kind]
            if chunks:
                obs_kf = np.concatenate([a[:, 1] for a in chunks], dtype=np.int64, casting="unsafe")
                obs_id = np.concatenate([a[:, 2] for a in chunks], dtype=np.int64, casting="unsafe")
                row_owner = _lookup(kids, np.arange(len(kids)), obs_kf)
                # Overlapping commits can include future or dropped KFs.
                if np.any(row_owner < 0):
                    active = np.flatnonzero(row_owner >= 0)
                    ids, pos = _last(self.resolve(kind, obs_id[active]))
                    picked = active[pos]
                else:
                    ids, picked = _last(self.resolve(kind, obs_id))
                owner = row_owner[picked]
                coords = np.concatenate([a[:, start : start + dim * 3] for a in chunks])
                xyz = np.take(coords, picked, axis=0).reshape(-1, dim, 3)
                xyz -= np.take(native[:, None, :3, 3], owner, axis=0)
                rot = np.take(native[:, :3, :3], owner, axis=0)
                local = np.einsum("nji,nkj->nki", rot, xyz).astype("f4")
            else:
                ids = np.empty(0, dtype=np.int64)
                owner = np.empty(0, dtype=np.int64)
                local = np.empty((0, dim, 3), dtype="f4")
            result.update({kind + "_ids": ids, kind + "_owner": owner, kind + "_local": local})
        return result


class MemoryLandmarks:
    """One ingestion writer and concurrent per-KF and frozen-snapshot readers."""

    geometry_only = False

    def __init__(self, data):
        self.data = Path(data)
        self._offset = {}
        self._observations = {k: [] for k in _WIDTH}
        self._aliases = {k: [] for k in _WIDTH}
        self._rows = {k: {} for k in _WIDTH}
        self._neighbors = {}
        self._committed = set()
        self._lock = Lock()

    def ingest(self, marker):
        """Ingest the second ready marker for a KF. Publish all streams together."""

        def field(key):
            return int(getattr(marker, key) if hasattr(marker, key) else marker[key])

        kid = field("kf_id")
        if field("map_id") != 0 or kid < 0 or kid in self._committed:
            raise ValueError("invalid or duplicate KF commit")
        updates = {}
        offsets = {}
        for kind, width in _WIDTH.items():
            for suffix, n in [("observations", width), ("aliases", 5)]:
                key = kind + "_" + suffix
                arr, offsets[key] = _read_chunk(
                    self.data / (key + ".csv"), n, self._offset.get(key), field(key + "_end")
                )
                if np.any(arr[:, 0] != 0):
                    arr = arr[arr[:, 0] == 0]
                index = arr[:, 1:3]
                if (
                    np.any(index < 0)
                    or np.any(index >= 2**53)
                    or np.any(index != index.astype(np.int64))
                ):
                    raise ValueError("invalid or inexact integer ID in " + key)
                if suffix == "aliases":
                    arr = index.astype(np.int64)
                arr.setflags(write=False)
                updates[kind, suffix] = arr
        path = self.data / "joint_neighbors.csv"
        neighbor_rows = ()
        if not self.geometry_only and path.exists():
            neighbor_rows, offsets["joint_neighbors"] = _read_chunk(
                path, 9, self._offset.get("joint_neighbors")
            )
        with self._lock:
            for kind in _WIDTH:
                rows = updates[kind, "observations"]
                aliases = updates[kind, "aliases"]
                if len(rows):
                    if self.geometry_only:
                        xyz = rows[:, 6:9] if kind == "point" else rows[:, 8:14]
                        packed = np.concatenate((rows[:, :3], xyz), axis=1)
                        packed.setflags(write=False)
                        self._observations[kind].append(packed)
                    else:
                        self._observations[kind].append(rows)
                    ks = np.unique(rows[:, 1])
                    for k in ks:
                        if self.geometry_only and int(k) in self._committed:
                            continue
                        block = rows if len(ks) == 1 else rows[rows[:, 1] == k]
                        old = self._rows[kind].get(int(k))
                        if old is not None:
                            block = np.concatenate((old, block))
                        block.setflags(write=False)
                        self._rows[kind][int(k)] = block
                if len(aliases):
                    self._aliases[kind].append(aliases)
            for r in neighbor_rows:
                k, neighbor, rank = map(int, r[:3])
                current = self._neighbors.setdefault(k, {})
                # A new ranked list supersedes earlier co-visibility votes for k.
                if rank == 0 and 0 in current:
                    current.clear()
                current[rank] = neighbor if r[8] == 1 and neighbor != k else None
            self._offset.update(offsets)
            self._committed.add(kid)

    def release_observations(self, kid):
        if not self.geometry_only:
            raise RuntimeError("cannot discard observations on a feedback path")
        with self._lock:
            for by_kf in self._rows.values():
                by_kf.pop(kid, None)

    def rows(self, kid, kind):
        with self._lock:
            if kid not in self._committed:
                raise KeyError("uncommitted KF")
            rows = self._rows[kind].get(kid)
            if rows is None:
                rows = np.empty((0, _WIDTH[kind]))
                rows.setflags(write=False)
            return rows

    def neighbors(self, kid):
        with self._lock:
            ranked = self._neighbors.get(kid, {})
            return tuple(dict.fromkeys(ranked[r] for r in sorted(ranked) if ranked[r] is not None))

    def freeze(self):
        with self._lock:
            return LandmarksView(self._observations, self._aliases)
