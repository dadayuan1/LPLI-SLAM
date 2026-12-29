"""Query one immutable graph epoch. No geometry work runs at publication time.

The default IDs agree with MemoryView: follow frontend map aliases and retain
the last committed observer of each ID. Optional cross-loop aliases select the
surviving historical geometry only when the alias file matches this epoch.
"""

import argparse
import hashlib
import json
from pathlib import Path
from threading import RLock
from types import MappingProxyType
from typing import NamedTuple

import numpy as np

from lvi_loop.memory_landmarks import _WIDTH, LandmarksView, _last, _lookup, _read_chunk


def _freeze(a):
    a.setflags(write=False)
    return a


def _readonly(value):
    a = np.asarray(value)
    return _freeze(a.copy()) if a.flags.writeable else a


def _ints(values):
    x = np.atleast_1d(values)
    if x.ndim != 1 or (len(x) and (x.dtype.kind not in "iu" or np.any(x < 0))):
        raise ValueError("expected nonnegative integer IDs")
    return x.astype(np.int64, copy=False)


def _locate(index, keys):
    positions = np.searchsorted(index, keys)
    ok = positions < len(index)
    ok[ok] = index[positions[ok]] == keys[ok]
    if not ok.all():
        raise KeyError(int(keys[~ok][0]))
    return positions


class _DiskScans:
    def __init__(self, root, stamps):
        self.root, self.stamps = root, stamps

    def __len__(self):
        return len(self.stamps)

    def __getitem__(self, ix):
        path = self.root / f"{self.stamps[ix]}.bin"
        if path.stat().st_size % 12:
            raise ValueError(f"incomplete scan: {path}")
        return np.fromfile(path, "<f4").reshape(-1, 3)


def _disk_kind(folder, data, kind):
    # Consume only the requested kind, up to this version's byte watermarks.
    def read(name, width):
        key = kind + "_" + name
        a, _ = _read_chunk(folder / (key + ".csv"), width, None, int(data[key + "_end"]))
        a = a[a[:, 0] == 0]
        ids = a[:, 1:3]
        if np.any(ids < 0) or np.any(ids >= 2**53) or np.any(ids != ids.astype(np.int64)):
            raise ValueError("invalid landmark IDs in " + key)
        return _freeze(a)

    rows = read("observations", _WIDTH[kind])
    aliases = read("aliases", 5)[:, 1:3].astype(np.int64)
    return LandmarksView({kind: (rows,)}, {kind: (aliases,) if len(aliases) else ()})


class Selection(NamedTuple):
    ids: np.ndarray
    anchors: np.ndarray
    xyz: np.ndarray


class _Index:
    """Compact integer index per kind. Never transform unselected coordinates."""

    def __init__(self, view, kind, kids, cross):
        chunks = view._rows[kind]
        self.start = view.coord_start(kind)
        self.width = 1 if kind == "point" else 2
        self.chunks = chunks
        self.end = np.cumsum([len(c) for c in chunks], dtype=np.int64)

        def column(blocks, i):
            return (
                np.concatenate([c[:, i] for c in blocks], dtype=np.int64, casting="unsafe")
                if blocks
                else np.empty(0, dtype=np.int64)
            )

        owner = _lookup(kids, np.arange(len(kids)), column(chunks, 1))
        valid = np.flatnonzero(owner >= 0)
        observed = column(chunks, 2)[valid]
        # Resolve all IDs once, including old aliases absent from observations.
        aliases = np.unique(column(view._aliases[kind], 0))
        remap = view.resolve(kind, np.concatenate((observed, aliases)))
        self.sources = aliases
        self.targets = remap[len(valid) :]
        ids, pos = _last(remap[: len(valid)])
        self.cross = cross
        if cross:
            keep = ~np.isin(ids, list(cross))
            ids, pos = ids[keep], pos[keep]
        self.ids = _freeze(ids)
        self.rows = valid[pos]
        self.owner = owner[self.rows]
        self.by_kf = np.argsort(self.owner, kind="stable")
        self.offsets = np.r_[0, np.cumsum(np.bincount(self.owner, minlength=len(kids)))]

    def select(self, ids, anchor):
        if ids is None:
            if anchor is None:
                return slice(None)
            return self.by_kf[self.offsets[anchor] : self.offsets[anchor + 1]]
        keys = _ints(ids).copy()
        pos = np.searchsorted(self.sources, keys)
        hit = pos < len(self.sources)
        hit[hit] = self.sources[pos[hit]] == keys[hit]
        keys[hit] = self.targets[pos[hit]]
        if self.cross:
            keys = np.asarray([self.cross.get(int(k), k) for k in keys], dtype=np.int64)
        ix = _locate(self.ids, keys)
        return ix if anchor is None else ix[self.owner[ix] == anchor]

    def coords(self, ix):
        rows = self.rows[ix]
        xyz = np.empty((len(rows), 3 * self.width))
        if len(rows):
            chunks = np.searchsorted(self.end, rows, side="right")
            order = np.argsort(chunks, kind="stable")
            splits = 1 + np.flatnonzero(np.diff(chunks[order]))
            for group in np.split(order, splits):
                n = chunks[group[0]]
                start = self.end[n - 1] if n else 0
                xyz[group] = self.chunks[n][
                    rows[group] - start, self.start : self.start + xyz.shape[1]
                ]
        return xyz.reshape(len(rows), self.width, 3)


class LazyReader:
    """Read by *KF ID*, not array ordinal. Frames must supply a frozen prefix."""

    def __init__(self, data, scans, landmarks, frames, *, cross_aliases=None):
        self.data = MappingProxyType({k: _readonly(v) for k, v in data.items()})
        self.kids, self.ns, self.world = (
            self.data[k] for k in ("kf_ids", "kf_stamp_ns", "kf_world")
        )
        self._position = {int(k): i for i, k in enumerate(self.kids)}
        n = len(self.kids)
        if (
            not n
            or len(self._position) != n
            or np.any(self.kids < 0)
            or self.ns.shape != (n,)
            or np.any(np.diff(self.ns) <= 0)
            or self.world.shape != (n, 4, 4)
            or not np.isfinite(self.world).all()
            or len(scans) != n
            or int(self.data["last_frame_stamp_ns"]) < self.ns[-1]
        ):
            raise ValueError("inconsistent keyframe epoch")
        self._scans, self._source, self._frames = scans, landmarks, frames
        self._lock = RLock()
        self._index = {}
        self._poses = None
        self._cross = cross_aliases or {}

    def scan(self, kf_id):
        """Transform only this KF's local body cloud into global coordinates."""
        ix = self._position[kf_id]
        a, T = self._scans[ix], self.world[ix]
        if a.ndim != 2 or a.shape[1] != 3 or not np.isfinite(a).all():
            raise ValueError("bad body scan")
        return _freeze(a @ T[:3, :3].T + T[:3, 3])

    def _pose_arrays(self):
        with self._lock:
            if self._poses is None:
                raw, stamp, native, published = self._frames()
                tail = int(self.data["last_frame_stamp_ns"])
                if (
                    stamp.ndim != 1
                    or raw.shape != stamp.shape
                    or native.shape != (len(raw), 4, 4)
                    or published.shape != native.shape
                    or np.any(np.diff(raw) <= 0)
                    or np.any(np.diff(stamp) <= 0)
                ):
                    raise ValueError("inconsistent frame history")
                ix = _locate(stamp, self.ns)
                end = _locate(stamp, np.array([tail]))[0] + 1
                sl = slice(ix[0], end)
                if not np.isfinite(native[ix]).all() or not np.isfinite(published[sl]).all():
                    raise ValueError("non-finite pose")
                self._poses = raw[sl], stamp[sl], native[ix], published[sl], ix - ix[0]
            return self._poses

    def trajectory(self, raw=None):
        """Return (raw, global_pose), from first KF through the frozen tail."""
        numbers, stamp, _, published, key = self._pose_arrays()
        ix = slice(None) if raw is None else _locate(numbers, _ints(raw))
        owners = np.searchsorted(self.ns, stamp[ix], side="right") - 1
        unique, inverse = np.unique(owners, return_inverse=True)
        # The graph consumed the published pose, which may include local BA.
        C = self.world[unique] @ np.linalg.inv(published[key[unique]])
        return _readonly(numbers[ix]), _freeze(C[inverse] @ published[ix])

    def frame(self, raw):
        return self.trajectory([raw])[1][0]

    def _get(self, kind):
        if kind not in _WIDTH:
            raise KeyError(kind)
        with self._lock:
            if kind not in self._index:
                view = self._source
                if isinstance(view, Path):
                    view = _disk_kind(view, self.data, kind)
                self._index[kind] = _Index(view, kind, self.kids, self._cross.get(kind))
            return self._index[kind]

    def identities(self, kind, anchor=None):
        idx = self._get(kind)
        if anchor is None:
            return idx.ids
        return _freeze(idx.ids[idx.select(None, self._position[anchor])])

    def landmarks(self, kind, ids=None, anchor=None, *, all=False):
        """Selection(ids, anchors, xyz). XYZ has shape (N,1,3) or (N,2,3)."""
        if ids is None and anchor is None and not all:
            raise ValueError("specify ids, anchor, or explicitly request all=True")
        idx = self._get(kind)
        ix = idx.select(ids, None if anchor is None else self._position[anchor])
        owner = idx.owner[ix]
        # Native -> body -> graph, preserving the 12b float32 rounding boundary.
        T = self._pose_arrays()[2][owner]
        xyz = idx.coords(ix) - T[:, None, :3, 3]
        local = np.einsum("nji,nkj->nki", T[:, :3, :3], xyz).astype("f4")
        W = self.world[owner]
        world = np.einsum("nij,nkj->nki", W[:, :3, :3], local)
        world += W[:, None, :3, 3]
        return Selection(_freeze(idx.ids[ix]), _freeze(self.kids[owner]), _freeze(world))

    def geometry(self, kind, ids=None, anchor=None, *, all=False):
        return self.landmarks(kind, ids, anchor, all=all).xyz


def load(source, file=None, *, cross_aliases=False):
    """Open an archived epoch. No scan or CSV is opened until first use."""
    source = Path(source)
    folder = source / "loop/history"
    if file is None:
        file = json.loads((folder / "current.json").read_text())["snapshot"]
    file = Path(file)
    if not file.is_absolute() and file.parent == Path("."):
        file = folder / file
    with np.load(file, allow_pickle=False) as archive:
        data = {
            k: _freeze(archive[k])
            for k in archive.files
            if k
            in {
                "kf_ids",
                "kf_stamp_ns",
                "kf_world",
                "epoch",
                "final",
                "last_frame_stamp_ns",
                "point_observations_end",
                "line_observations_end",
                "point_aliases_end",
                "line_aliases_end",
            }
        }
    cross = {"point": {}, "line": {}}
    if cross_aliases:
        meta = json.loads((file.parent / "cross_aliases.json").read_text())
        digest = hashlib.sha256(data["kf_world"].tobytes()).hexdigest()
        if (
            meta["epoch"] != int(data["epoch"])
            or meta["last_kf"] != int(data["kf_ids"][-1])
            or meta.get("digest") != digest
        ):
            raise ValueError("cross-loop aliases belong to another graph version")
        for pair in meta["pairs"]:
            if pair["reason"] == "merged":
                cross[pair["kind"]][pair["new"]] = pair["old"]

    def frames():
        from lvi_loop.memory_poses import PoseStream

        stream = PoseStream(source)
        stream.through(int(data["last_frame_stamp_ns"]))
        return stream.freeze()

    scans = _DiskScans(source / "loop/scans", data["kf_stamp_ns"])
    return LazyReader(data, scans, source / "data", frames, cross_aliases=cross)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="replay output directory")
    p.add_argument("--snapshot", help="snapshot filename under loop/history or full path")
    p.add_argument(
        "--cross-aliases", action="store_true", help="apply validated global cross-loop merges"
    )
    p.add_argument("--out", type=Path, help="save query arrays to NPZ instead of printing JSON")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("scan").add_argument("kf", type=int)
    sub.add_parser("frame").add_argument("raw", type=int, nargs="+")
    for k in _WIDTH:
        flags = sub.add_parser(k).add_mutually_exclusive_group(required=True)
        flags.add_argument("--ids", type=int, nargs="+")
        flags.add_argument("--anchor", type=int)
        flags.add_argument("--all", action="store_true")
    sub.add_parser("trajectory")
    a = p.parse_args()
    r = load(a.source, a.snapshot, cross_aliases=a.cross_aliases)
    if a.cmd == "scan":
        result = dict(kf_id=a.kf, xyz=r.scan(a.kf))
    elif a.cmd in ("frame", "trajectory"):
        raw, T = r.trajectory(getattr(a, "raw", None))
        result = dict(raw=raw, frame_world=T)
    else:
        result = r.landmarks(a.cmd, a.ids, a.anchor, all=a.all)._asdict()
    result.update(epoch=int(r.data["epoch"]), final=bool(r.data["final"]))
    if a.out:
        with a.out.open("xb") as f:
            np.savez(f, **result)
    else:
        print(json.dumps(result, default=lambda x: x.tolist()))


if __name__ == "__main__":
    main()
