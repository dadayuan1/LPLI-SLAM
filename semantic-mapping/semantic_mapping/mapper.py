"""Causal association and object-local 4 cm voxel histories."""
from dataclasses import asdict
import numpy as np
from .association import DEFAULT, SemanticView, SpatialObject, assign, measure, score
from .cache import tag, dump

VOXEL_M = 0.04


class Landmark:
    def __init__(self, k, mid):
        self.origin = [k, mid]
        self.xyz = np.empty((0, 3), dtype=np.float64)
        self.times = np.empty((0, 3), dtype=np.int32)
        self.owner = np.empty(0, dtype=np.int64)
        self.views = []
        self.tags = []

    def insert(self, k, obs):
        """Retain each cell's first sample. Count a touched cell once per frame."""
        n = len(self.xyz)
        points = np.vstack((self.xyz, obs.xyz))
        keys = np.floor(points / VOXEL_M).astype(np.int32)
        _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        old = first < n
        if old.sum() != n:
            raise RuntimeError("duplicate historical voxel")
        times = np.empty((len(first), 3), dtype=np.int32)
        times[old] = self.times[first[old]]
        times[~old] = [k, k, 1]
        seen = np.zeros(len(first), bool)
        seen[inverse.reshape(-1)[n:]] = True
        refresh = seen & old & (times[:, 1] != k)
        times[refresh, 1] = k
        times[refresh, 2] += 1
        # Preserve cluster order, then lexicographic voxel order within each cluster.
        start = int(self.owner[-1]) + 1 if n else 0
        clusters = np.repeat(np.arange(start, start + len(obs.counts)), obs.counts)
        owners = np.concatenate((self.owner, clusters))[first]
        order = np.argsort(owners, kind="stable")
        self.owner, self.xyz, self.times = owners[order], points[first[order]], times[order]
        self.views.append(SemanticView(*obs.vectors))
        self.tags.append(tag(k, obs.mid))
        return dict(new_voxels=len(first) - n, refreshed=int(refresh.sum()),
                    written_sizes=obs.counts, origin=self.origin, total=len(first))


class Mapper:
    def __init__(self, config=DEFAULT):
        self.config = config
        self.objects = {}
        self.events = []
        self.trace = {}
        self.stats = []
        self.signature = None

    def step(self, info, observations):
        k = info["kf"]
        if (type(k) is not int or not 0 <= k < 2**31
                or self.stats and self.stats[-1]["kf"] + 1 != k):
            raise ValueError("keyframes must be consecutive and increasing")
        if len({o.mid for o in observations}) != len(observations):
            raise ValueError("duplicate mask ID")
        for obs in observations:
            obs.check()
            sig = obs.vectors.shape, obs.vectors.dtype
            if self.signature is not None and self.signature != sig:
                raise ValueError("mixed embedding dimensions or precision")
            self.signature = sig
        # All claims must see exactly the same pre-frame geometry and text.
        bounds = {oid: (o.xyz.min(0), o.xyz.max(0)) for oid, o in self.objects.items()}
        pairs, nearest, empty = {}, {}, set()
        for obs in observations:
            m = obs.mid
            evidence = self.trace[tag(k, m)] = {}
            pairs[m] = {}
            if not len(obs.xyz):
                empty.add(m)
                continue
            q = SpatialObject(obs.xyz, (SemanticView(*obs.vectors),))
            lo, hi = obs.xyz.min(0), obs.xyz.max(0)
            for oid, (a, b) in bounds.items():
                gap = float(np.linalg.norm(np.maximum(0, np.maximum(lo-b, a-hi))))
                if m not in nearest or gap < nearest[m]["gap"]:
                    nearest[m] = dict(oid=oid, gap=gap)
                if gap > 0.10:
                    continue
                obj = self.objects[oid]
                p = measure(q, SpatialObject(obj.xyz, tuple(obj.views)), near_m=self.config.near_m)
                pairs[m][oid] = p
                hit = score(p, self.config)
                raw = hit or score(p, self.config, raw=True)
                evidence[oid] = dict(**{j: v for j, v in p.items() if j not in ("scores", "center")}, **raw,
                                     eligible=hit is not None, source=obj.tags[raw["view"]],
                                     first=obj.tags[0], last=obj.tags[-1])
        choices = assign(pairs, empty, self.config)
        used = set()
        for obs in observations:
            m = obs.mid
            hit = choices[m]
            oid = hit.object_id
            if hit.action == "new":
                oid = f"O{len(self.objects)+1:03}"
                self.objects[oid] = Landmark(k, m)
            action, route = {"merge": ("融合", "direct"), "hold": ("暂缓", "hold"),
                             "new": ("新建", "new" if self.stats else "seed")}[hit.action]
            row = dict(kf=k, mask_id=m, tag=tag(k, m), oid=oid, score=hit.score,
                       name=obs.name, description=obs.description, counts=obs.counts,
                       kind=obs.kind, decision=action, route=route)
            if m in nearest:
                row["nearest_box"] = nearest[m]
            if oid is not None:
                if oid in used:
                    raise RuntimeError("two writes to a single object in one frame")
                used.add(oid)
                row.update(self.objects[oid].insert(k, obs))
            self.events.append(row)
        self.stats.append({key: info[key] for key in ("kf", "raw", "kept", "roots")}
                          | dict(observations=len(observations)))

    def save(self, directory):
        if not self.stats:
            raise ValueError("no input frames")
        arrays = {}
        for oid, obj in self.objects.items():
            arrays[oid+"_xyz"] = obj.xyz
            arrays[oid+"_time"] = obj.times
        counts = {key: sum(row[key] for row in self.stats)
                  for key in ("raw", "kept", "roots", "observations")}
        summary = dict(start=self.stats[0]["kf"], end=self.stats[-1]["kf"], frames=len(self.stats),
                       **counts, objects=len(self.objects),
                       single=sum(len(o.tags) == 1 for o in self.objects.values()),
                       voxels=sum(len(o.xyz) for o in self.objects.values()),
                       merged=sum(r["route"] == "direct" for r in self.events),
                       hold_empty=sum(not r["counts"] for r in self.events),
                       hold_other=sum(bool(r["counts"]) and not r["oid"] for r in self.events),
                       eligible_frames=sum(r["observations"] > 0 for r in self.stats),
                       reobserved=sum(r.get("refreshed", 0) for r in self.events),
                       config=asdict(self.config))
        if sum(int(o.times[:, 2].sum()) for o in self.objects.values()) != (
                summary["voxels"] + summary["reobserved"]):
            raise RuntimeError("voxel refresh accounting mismatch")
        dump(directory / "map.json", self.events)
        dump(directory / "candidates.json", self.trace)
        dump(directory / "frames.json", self.stats)
        np.savez_compressed(directory / "map-voxels.npz", **arrays)
        dump(directory / "summary.json", summary)
        return summary
