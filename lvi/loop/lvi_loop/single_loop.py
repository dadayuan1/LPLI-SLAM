"""Single-scan loop closure with disjoint confirmation and fixed support."""

import os
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from lvi_loop.adaptive_loop import AdaptiveLoop, angle, bidirectional_loss, cells
from lvi_loop.dual_six import DualSix
from lvi_loop.laser.geometry import voxel_centroids
from lvi_loop.laser.retrieval import RINGS, SECTORS, act, geometric_check, make_scan
from lvi_loop.line_retrieval import PolarLines
from lvi_loop.pose_consensus import EXTRA_BATCH, check_poses
from lvi_loop.pose_graph import Edge, blocks, inverse, skew
from lvi_loop.probe_clock import mark as _tm
from lvi_loop.route_probe import CorridorProbe
from lvi_loop.spatial_search import PlaceIndex, eligible
from lvi_loop.visual.lines import VisualLineCheck
from lvi_loop.visual.world_mp import WorldMPPlace

tree_port = None  # direct.bind() installs one read-only tree client per process.


def line_context(frame, level, Tbc, *, compact=False):
    """Axial line orientation relative to radial direction. Reversing endpoints has no effect."""
    x = frame.xyz
    x = x[np.isfinite(x).all(axis=(1, 2))]
    if len(x) < 3:
        return None
    x = (x @ Tbc[:3, :3].T + Tbc[:3, 3]) @ level.T
    d = x[:, 1] - x[:, 0]
    m = x.mean(1)
    r = np.linalg.norm(m[:, :2], axis=1)
    ok = (r > 0.7) & (r < 30) & (np.linalg.norm(d, axis=1) > 0.1)
    if ok.sum() < 3:
        return None
    d = d[ok]
    m = m[ok]
    r = r[ok]
    yaw = np.arctan2(m[:, 1], m[:, 0])
    a = np.arctan2(d[:, 1], d[:, 0]) - yaw
    v = d[:, 2] ** 2 / np.sum(d * d, axis=1)
    c = np.zeros((RINGS, SECTORS, 4))
    ring = np.minimum(RINGS - 1, (RINGS * np.log1p(r / 5) / np.log(7)).astype(int))
    sector = np.floor(yaw * SECTORS / (2 * np.pi)).astype(int) % SECTORS
    np.add.at(c, (ring, sector), np.c_[1 - v, (1 - v) * np.cos(2 * a), (1 - v) * np.sin(2 * a), v])
    c = c + 0.5 * np.roll(c, 1, 1) + 0.5 * np.roll(c, -1, 1)
    c = c / max(1e-9, np.linalg.norm(c))
    return PolarLines(c) if compact else np.fft.rfft(c, axis=1)


def healthy(scan):
    model = scan.planes()
    if model is None or len(model.planes) < 140:
        return False
    return np.linalg.eigvalsh(model.normals.T @ model.normals)[0] >= 0.015 * len(model.planes)


def entry(k, ns, T, length, scan, ids):
    return SimpleNamespace(kid=k, stamp=ns, T=T, length=length, scan=scan, hold=scan.held, ids=ids)


def rescue(anchor):
    # Never feed either frame's validation samples back into the fit.
    if not anchor.extra:
        return None
    if hasattr(anchor, "rescued"):
        return anchor.rescued
    support = [anchor.scan.train]
    ids = [anchor.kid]
    for kid, T, scan in anchor.extra[-2:]:
        support.append(act(inverse(anchor.T) @ T, scan.train))
        ids.append(kid)
    scan = make_scan(voxel_centroids(np.concatenate(support), 0.15), anchor.T, descriptor=False)
    scan.held = anchor.scan.held
    anchor.rescued = (
        entry(anchor.kid, anchor.stamp, anchor.T, anchor.length, scan, ids)
        if healthy(scan)
        else None
    )
    return anchor.rescued


def register(a, b, U):
    reason = "degenerate"
    if a.good and b.good:
        fit, diag = geometric_check(a.scan, b.scan, U)
        reason = diag["reason"]
        if fit is not None or reason not in (
            "insufficient_planes",
            "unused_returns_or_weak_geometry",
        ):
            return a, b, fit, dict(diag, path="single")

    # Try the failing side first. Never build the other side if a cached
    # failure already rules out the pair. A good single scan stays eligible.
    def unavailable(e):
        return not e.good and (not e.extra or getattr(e, "rescued", False) is None)

    if unavailable(a) or unavailable(b):
        return a, b, None, dict(reason=reason, path="no_safe_rescue")
    if not b.good:
        bb = rescue(b)
        if bb is None:
            return a, b, None, dict(reason=reason, path="no_safe_rescue")
        aa = rescue(a) or (a if a.good else None)
    else:
        aa = rescue(a) or (a if a.good else None)
        if aa is None:
            return a, b, None, dict(reason=reason, path="no_safe_rescue")
        bb = rescue(b) or b
    if aa is None or (aa is a and bb is b):
        return a, b, None, dict(reason=reason, path="no_safe_rescue")
    fit, diag = geometric_check(aa.scan, bb.scan, U)
    return aa, bb, fit, dict(diag, path="neighbours", primary=reason)


def evidence(check, line, diag):
    if line["line_status"] == "conflicts":
        return "line_conflict"
    if check["accepted_visual"]:
        return "visual"
    if check["held_matches"] >= 6:
        return "visual_conflict"
    if line["line_status"] == "supports":
        return "lines"
    # Missing pixels alone are not a reason to accept an edge.
    strong = (
        diag["coverage"] >= 0.40
        and diag["median_m"] < 0.016
        and min(diag["cells_forward"], diag["cells_reverse"]) >= 25
        and diag["closure_m"] < 0.04
        and diag["closure_rad"] < np.deg2rad(0.8)
    )
    return "lidar" if strong else "insufficient"


def validated_pnp(result):
    # Only a held-out, metric visual estimate may initialize a map query.
    z = result.get("T_a_b")
    if (
        not result.get("accepted_visual")
        or result.get("support_type") != "metric"
        or result.get("reason") != "accepted"
        or z is None
    ):
        return None
    z = np.asarray(z, dtype=float)
    if z.shape != (4, 4) or not np.isfinite(z).all():
        return None
    if (
        not np.allclose(z[3], [0, 0, 0, 1])
        or np.linalg.det(z[:3, :3]) <= 0
        or not np.allclose(z[:3, :3].T @ z[:3, :3], np.eye(3), atol=1.0e-5)
    ):
        return None
    return z


def agrees(z, seed):
    if seed is None:
        return True
    D = inverse(z) @ seed
    return np.linalg.norm(D[:3, 3]) <= 0.25 and angle(D) <= np.deg2rad(5)


def separate(a, q, old, current):
    return (
        0 < q.stamp - current.stamp <= 10_000_000_000
        and abs(a.stamp - old.stamp) <= 10_000_000_000
        and (set(a.ids) | set(q.ids)).isdisjoint(set(old.ids) | set(current.ids))
    )


def group_rank(scores, history, world, index, ids):
    groups = []
    for k in sorted(scores, key=lambda k: (-scores[k], k)):
        a = history[k]
        for group in groups:
            h = group[0]
            common = len(ids[k] & ids[h])
            close = np.linalg.norm(world[index[k]][:3, 3] - world[index[h]][:3, 3]) < 1.0
            if close and (common >= 12 or abs(a.stamp - history[h].stamp) < 1.2e9):
                group.append(k)
                break
        else:
            groups.append([k])
    # Never count two members of one neighbourhood as two distinct places.
    return groups[:4]


class SingleLoop(AdaptiveLoop):
    visual_type = WorldMPPlace
    compact_lines = True
    # The older bidirectional registrar retries on two neighbouring scans.
    # The one-way map registrar never calls rescue() or reuses a fitted plane.
    unidirectional_registration = False

    def __init__(self, trial, T_BC, image_provider=None):
        if tree_port is None:
            raise RuntimeError(
                "Call direct.bind(single_loop, T_BL, output) before constructing SingleLoop"
            )
        super().__init__(trial, T_BC, image_provider)
        self.lines = VisualLineCheck(trial, T_BC, image_provider or self.visual.images)
        # Only the raw, causal local pose stream can seed the rotation prior.
        # Never pass an optimized world pose, an earlier loop, or its translation.
        self.visual.local_rotation = self._local_rotation
        self.point_ids = {}
        self.last_commit = None
        self.places = PlaceIndex(self.lines.log.path)
        self.line_windows = DualSix(line_context)
        self.corridor = CorridorProbe() if os.environ.get("LVI_SC_SEQUENCE", "1") == "1" else None
        self.selection = None
        self.confirm_next = None
        self.selection_kfs = 2
        self.selection_report = {}

    def _local_rotation(self, source_kf, target_kf):
        raw = self.graph.raw
        i, j = self.index[source_kf], self.index[target_kf]
        return raw[j][:3, :3].T @ raw[i][:3, :3]

    def _active_query(self, T, points):
        # Only motion relative to the start of this group can request a query.
        # Index insertions, including hold frames, never move this reference.
        if not self.batch:
            self.occupied = cells(points)
            self.motion_audit = dict(trigger_ref_kf=None, trigger_reason="bootstrap")
            return False
        ref_id, ref_T, _ = self.batch[0]
        D = inverse(ref_T) @ T
        vox = cells(act(D, points))
        shift = float(np.linalg.norm(D[:3, 3]))
        turn = angle(D)
        hits = len(vox & self.occupied)
        size = max(1, len(vox))
        reasons = [
            why
            for why, yes in (
                ("translation", shift > 0.45),
                ("rotation", turn > np.deg2rad(10)),
                ("overlap", hits < 0.55 * size),
            )
            if yes
        ]
        self.motion_audit = dict(
            trigger_ref_kf=ref_id,
            trigger_shift_m=shift,
            trigger_turn_deg=float(np.rad2deg(turn)),
            trigger_overlap=hits / size,
            trigger_reason="+".join(reasons) or "hold",
        )
        _tm("overlap")
        return bool(reasons)

    def frame(self, k, ns, T, points):
        _tm("scan_begin")
        _tm("group_begin")
        # A confirmation query does not consume the normal group's anchor.
        grouped = self._active_query(T, points)
        source = self.confirm_next
        self.confirm_next = None
        extra = (
            source is not None
            and self.selection is None
            and any(
                prev.kid == source and 0 < ns - prev.stamp <= 10_000_000_000
                for _, prev, _ in self.pending
            )
        )
        active = grouped or extra
        if extra:
            self.motion_audit.update(
                confirmation_source_kf=source,
                normal_trigger=self.motion_audit["trigger_reason"],
                trigger_reason="confirm_next"
                if not grouped
                else self.motion_audit["trigger_reason"],
            )
        _tm("anchor_scan")
        scan = make_scan(points, T)
        _tm("scan")
        b = entry(k, ns, T, self.distance, scan, [k])
        b.active_query = active
        b.audit = ([], [])
        b.search = {}
        _tm("plane_start")
        b.extra = [] if self.unidirectional_registration else self.batch[-2:]
        if grouped:
            self.batch = []
            self.occupied = None
        elif not self.batch or (not self.unidirectional_registration and len(self.batch) < 5):
            # The old two-way path can reuse the same training array for rescue.
            support = (
                None if self.unidirectional_registration else SimpleNamespace(train=scan.train)
            )
            self.batch.append((k, T.copy(), support))
        # In one-way registration this test only schedules active queries.
        # The target is taken from the historical map when actually retrieved.
        b.good = healthy(scan) if active or not self.unidirectional_registration else None
        if self.unidirectional_registration:
            scan._planes = None
            scan._prepared = False
            scan.p = None
            if not active:
                b.hold = None
        return b

    def _rank(self, b, f, eligible, source):
        _tm("eligible", len(eligible))
        hits = self.laser.retrieve(b.scan, eligible, top=4)
        _tm("laser_rank")
        rotations = {e.kid: R for e, _, R in hits}
        votes = {e.kid: 1 / (r + 1) for r, (e, _, _) in enumerate(hits)}
        word_hits = self.visual.query(f, [e.kid for e in eligible], limit=4)
        for r, (k, _) in enumerate(word_hits):
            votes[k] = votes.get(k, 0) + 1 / (r + 1)
        _tm("word_rank")
        pool = eligible
        ranked = self.line_windows.rank(b, pool, source)
        for rank, n in enumerate(ranked):
            k = pool[n].kid
            votes[k] = votes.get(k, 0) + 0.35 / (rank + 1)
        _tm("line_rank")
        audit = (word_hits, [pool[i].kid for i in ranked])
        return (
            group_rank(votes, self.history, self.graph.world, self.index, self.point_ids),
            rotations,
            audit,
        )

    def propose(self, b, f):
        start = perf_counter()
        near, follow, bank = self.places.pools(
            b, self.history, self.graph.world, self.index, self.pending, self.last_commit
        )
        groups = []
        rotations = {}
        seen = set()
        b.audit = ([], [])
        b.origins = {}
        # Keep the local top groups intact even on global ticks. Each pass uses
        # the existing three rankings and tests at most two members per group.
        for source, pool in (
            ("near", [self.history[k] for k in near]),
            ("follow", [self.history[k] for k in follow]),
            ("global", bank),
        ):
            if not pool:
                continue
            ranked, rot, audit = self._rank(b, f, pool, source)
            if not seen:
                b.audit = audit
            for group in ranked:
                fresh = [k for k in group[:2] if k not in seen]
                if not fresh:
                    continue
                for k in fresh:
                    b.origins[k] = source
                    if k in rot:
                        rotations[k] = rot[k]
                groups.append(fresh)
                seen.update(fresh)
        b.search = dict(
            **self.places.cadence.audit,
            near_count=len(near),
            near_ids=near,
            follow_count=len(follow),
            follow_ids=follow,
            global_query=bool(bank),
            global_count=len(bank),
            search_ms=1000 * (perf_counter() - start),
        )
        return groups, rotations

    def _can_skip_neighbours(self, item):
        # A PnP seed alone is never evidence. Only skip co-located fallbacks
        # after all normal single-edge checks and any available prior vote.
        _, a, q, e, row = item
        if row.get("seed") != "pnp" or row["verification"] != "visual":
            return False
        if self.pending or self.selection is not None:
            corr, votes, need = self.independent_votes(a, q, e, row.copy())
            if len(votes) < need:
                return False
            w = self.selection
            if w is not None:
                if abs(a.stamp - w.history_stamp) > 10_000_000_000:
                    return False
                delta = inverse(w.correction @ q.T) @ (corr @ q.T)
                if np.linalg.norm(delta[:3, 3]) >= 0.20 or angle(delta) >= np.deg2rad(3):
                    return False
        return True

    def _check_seeds(self, prepared, b, prior=()):
        # Single-visit comparisons are made in the same frame as register().
        poses = {}
        stamps = {}
        previous = {}
        native = tree_port.native
        # Keep distinct hypotheses from earlier passes of this very query.
        # A batch boundary cannot turn an earlier split into a singleton.
        for old in prior:
            if old["j"] != b.kid or not old.get("pnp_passed"):
                continue
            k = old["i"]
            stamps[k] = self.history[k].stamp
            poses[k] = native[stamps[k]] @ np.asarray(old["pnp_Z"])
        for row, seed, _ in prepared:
            if seed is None:
                continue
            k = row["i"]
            h = self.history[k]
            stamps[k] = h.stamp
            poses[k] = native[h.stamp] @ seed
            previous[k] = []
            for a, q, _ in self.pending:
                if not separate(h, b, a, q):
                    continue
                # A rejected hypothesis cannot seed a new scan. Use only the
                # *measured* previous edge and a short increment as a veto.
                short = inverse(native[q.stamp]) @ native[b.stamp]
                previous[k].append((a.kid, q.kid, native[a.stamp] @ q.vote_Z @ short))
        checks = check_poses(poses, stamps, previous)
        for row, seed, _ in prepared:
            if seed is None:
                continue
            audit = checks[row["i"]]
            row["consistency"] = audit
            if not audit["pass_gate"]:
                row.update(
                    reason=audit["status"],
                    registration_attempted=False,
                    batches=0,
                    queries=0,
                    reg_wall_ms=0.0,
                )

    def _scheduled_measurements(self, groups, b, f, rot, rows, retries, valid, plan, verified=None):
        _tm("seed_begin")
        prepared = []
        for group in groups:
            for k in group[:2]:
                row = dict(
                    i=k,
                    j=b.kid,
                    stamp_i=self.history[k].stamp,
                    stamp_j=b.stamp,
                    group=group,
                    source=b.origins[k],
                )
                tic = perf_counter()
                node = verified[k] if verified is not None else self.visual.verify(k, f)
                row["node_ms"] = 1000 * (perf_counter() - tic)
                seed, pairs = self._prepare_seed(k, f, row, retries, node, b)
                prepared.append((row, seed, pairs))
        plan["adaptive_checks"] = [
            dict(
                i=r["i"],
                seed=r["adaptive_seed"],
                strict=r.get("holdout_strict"),
                fallback=r.get("holdout_fallback"),
                reason=r["full_pnp"],
            )
            for r, _, _ in prepared
            if r.get("adaptive_eligible")
        ]
        plan["tested_seeds"] = len(prepared)
        plan["pnp_seeds"] = [r["i"] for r, z, _ in prepared if z is not None]
        plan["precheck_full_ms"] = sum(r.get("full_ms", 0.0) for r, _, _ in prepared)
        plan["precheck_full_count"] = sum("full_ms" in r for r, _, _ in prepared)
        tic = perf_counter()
        self._check_seeds(prepared, b, rows)
        plan["consensus_ms"] = 1000 * (perf_counter() - tic)
        plan["consensus_rejected"] = [
            r["i"] for r, z, _ in prepared if z is not None and not r["consistency"]["pass_gate"]
        ]
        plan["seed_checks"] = [
            dict(i=r["i"], status=r["consistency"]["status"], support=r["consistency"]["support"])
            for r, z, _ in prepared
            if z is not None
        ]
        _tm("seed_done")
        done = set()
        winners = []
        # Preserve the node-first ordering and the old same-place skip rule.
        for row, seed, pairs in sorted(prepared, key=lambda p: p[0].get("node_pnp") != "accepted"):
            k = row["i"]
            group = row["group"]
            if group[0] in done:
                plan["same_group_skips"].append(k)
                continue
            if seed is None and winners:
                T = self.graph.world[self.index[k]]
                if all(
                    abs(self.history[k].stamp - a.stamp) <= 10_000_000_000
                    and np.linalg.norm(T[:3, 3] - self.graph.world[self.index[a.kid]][:3, 3]) <= 2.5
                    for a in winners
                ):
                    plan["skipped_after_pnp"].append(k)
                    continue
            rows.append(row)
            if seed is None or not row["consistency"]["pass_gate"]:
                continue
            if "started" in plan and "before_tree_ms" not in plan:
                plan["before_tree_ms"] = 1000 * (perf_counter() - plan["started"])
            _tm("candidate", k)
            item = self._register_seed(k, b, f, row, retries, seed, pairs)
            _tm("candidate_done", k)
            if item is not None:
                valid.append(item)
                done.add(group[0])
                if self._can_skip_neighbours(item):
                    winners.append(item[1])
        plan["pnps_cleared"] = [a.kid for a in winners]

    def _retry_failed(self, retries, valid, f):
        if valid or not retries:
            return
        passed = set()
        for k, row, a, q, fit, pred in retries:
            group_id = row["group"][0]
            if group_id in passed:
                continue
            _tm("retry_begin", k)
            item = self.retry_visual(k, row, a, q, fit, pred, f)
            _tm("retry_end", k)
            if item is not None:
                valid.append(item)
                passed.add(group_id)

    def _supplement(self, groups, b, f, rows, valid, plan):
        # Reuse only the original, causally retrieved pools. A full descriptor
        # retry is never scheduled for shared or expired history.
        _tm("seed_begin")
        tic = perf_counter()
        original = {k for group in groups for k in group}
        pool = (set(b.search.get("near_ids", ())) | set(b.search.get("follow_ids", ()))) - original
        extra = plan["extra"] = dict(
            pool=len(pool),
            ranked=[],
            excluded=[],
            batches=[],
            attempted=[],
            full_ms=0.0,
            full_count=0,
            consensus_ms=0.0,
            ranking_ms=0.0,
        )
        ranking = []
        for k in sorted(pool):
            h = self.history[k]
            allowed = [a for a, q, _ in self.pending if separate(h, b, a, q)]
            if not allowed:
                extra["excluded"].append(k)
                continue
            # Ranking does not inspect held-out residuals or reference poses.
            ia, _ = self.visual.matches(self.visual.frames[k], f)
            ranking.append((-len(ia), min(abs(h.stamp - a.stamp) for a in allowed), k))
        ordered = [k for _, _, k in sorted(ranking)]
        extra["ranked"] = ordered
        extra["ranking_ms"] = 1000 * (perf_counter() - tic)
        extra["node_check_ms"] = 0.0
        extra["omitted_after_success"] = []
        _tm("seed_done")
        if ordered:
            # Workers fit immutable arrays only. Read the resulting poses in
            # deterministic score order and leave two-stage acceptance intact.
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="pnp-extra") as workers:
                _tm("seed_begin")
                t = perf_counter()
                futures = {k: self.visual.prefetch_nodes(k, f, workers) for k in ordered}
                extra["node_check_ms"] += 1000 * (perf_counter() - t)
                _tm("seed_done")
                self._extra_batches(ordered, futures, b, f, extra, rows, valid, tic)
        extra["wall_ms"] = 1000 * (perf_counter() - tic)

    def _extra_batches(self, ordered, futures, b, f, extra, rows, valid, tic):
        winners = []
        for n in range(0, len(ordered), EXTRA_BATCH):
            _tm("seed_begin")
            started = perf_counter()
            checked = {}
            for k in ordered[n : n + EXTRA_BATCH]:
                node = futures[k]()
                # Keep every node seed, including competing locations. A winner
                # only cancels expensive fallbacks inside the old visit gate.
                if (
                    winners
                    and validated_pnp(node) is None
                    and all(
                        abs(self.history[k].stamp - a.stamp) <= 10_000_000_000
                        and np.linalg.norm(
                            self.graph.world[self.index[k]][:3, 3]
                            - self.graph.world[self.index[a.kid]][:3, 3]
                        )
                        <= 2.5
                        for a in winners
                    )
                ):
                    extra["omitted_after_success"].append(k)
                    continue
                checked[k] = node
            batch = list(checked)
            extra["node_check_ms"] += 1000 * (perf_counter() - started)
            _tm("seed_done")
            if not batch:
                continue
            for k in batch:
                b.origins[k] = "near_extra"
            extra["attempted"].extend(batch)
            audit = dict(same_group_skips=[], skipped_after_pnp=[], started=tic)
            retries = []
            self._scheduled_measurements(
                [[k] for k in batch], b, f, {}, rows, retries, valid, audit, checked
            )
            self._retry_failed(retries, valid, f)
            del audit["started"]
            if "before_tree_ms" in audit and "before_tree_ms" not in extra:
                extra["before_tree_ms"] = audit["before_tree_ms"]
            extra["batches"].append(audit)
            extra["full_ms"] += audit["precheck_full_ms"]
            extra["full_count"] += audit["precheck_full_count"]
            extra["consensus_ms"] += audit["consensus_ms"]
            winners = [x[1] for x in valid if self._can_skip_neighbours(x)]

    def _full_options(self, k, b, row, prefix=""):
        # Previous evidence must predate the query and use distinct supporting KFs.
        if self.selection is None:
            for old, current, _ in reversed(self.pending):
                if separate(self.history[k], b, old, current):
                    row[prefix + "adaptive_eligible"] = [old.kid, current.kid]
                    return dict(confirmation=True)
        return {}

    @staticmethod
    def _audit_full(row, result, prefix=""):
        if prefix + "adaptive_eligible" in row:
            row[prefix + "adaptive_seed"] = bool(result.get("adaptive_seed"))
            for key in ("holdout_strict", "holdout_fallback"):
                if key in result:
                    row[prefix + key] = result[key]

    @staticmethod
    def _post_holdout(visual, row, prefix=""):
        # The LiDAR pose is always checked at 3.5 px. Only the very same
        # full-match fit admitted by the fallback can use the lower ratio.
        if not row.get(prefix + "adaptive_seed"):
            return visual
        n = visual["held_matches"]
        g = visual["held_inliers"]
        mp = visual["held_mp_inliers"] or 0
        row[prefix + "holdout_post"] = [n, g, mp, visual["cells"]]
        relaxed = (
            not visual["accepted_visual"]
            and g >= 6
            and 100 * g >= 55 * n
            and mp >= 2
            and visual["cells"] >= 3
        )
        row[prefix + "adaptive_post"] = bool(relaxed)
        return dict(visual, accepted_visual=True) if relaxed else visual

    def _prepare_seed(self, k, f, row, retries, result, b):
        row.update(result.get("orb_stats", {}))
        if "world_mp" in result:
            row["world_mp"] = result["world_mp"]
        if "rotation_prior" in result:
            row["rotation_prior"] = result["rotation_prior"]
        row.update(
            node_pnp=result.get("reason"),
            node_metric=result.get("train_metric"),
            node_inliers=result.get("train_inliers"),
            node_held_count=result.get("held_matches"),
            node_held_inliers=result.get("held_inliers"),
            node_held_mp_inliers=result.get("held_mp_inliers"),
        )
        seed = validated_pnp(result)
        pairs = None
        source = "nodes" if row.get("orb_backend") == "nodes" else "full"
        # Node matches stay strict. Only full ORB rechecks may qualify.
        if seed is None and retries is not None and source == "nodes":
            tic = perf_counter()
            result, distances, ms, pairs = self.visual.full_verification(
                k, f, **self._full_options(k, b, row)
            )
            self._audit_full(row, result)
            seed = validated_pnp(result)
            source = "full"
            row.update(
                full_pnp=result["reason"],
                full_train=result["train_metric"],
                full_train_inliers=result["train_inliers"],
                full_matches=result["matches"],
                full_held=result["held_matches"],
                full_inliers=result["held_inliers"],
                full_held_mp_inliers=result.get("held_mp_inliers"),
                full_cells=result["cells"],
                full_world_mp=result.get("world_mp"),
                full_prior=result.get("rotation_prior"),
                full_match_ms=ms,
                full_ms=1000 * (perf_counter() - tic),
            )
        row.update(pnp_passed=seed is not None, pnp_source=source)
        if seed is None:
            row.update(
                seed="none",
                reason="pnp_unavailable",
                registration_attempted=False,
                batches=0,
                queries=0,
                reg_wall_ms=0.0,
            )
            return None, None
        row.update(seed="pnp", pnp_Z=seed.tolist())
        return seed, pairs

    def _register_seed(self, k, b, f, row, retries, seed, pairs):
        row["registration_attempted"] = True
        _tm("prior")
        tree_port.row = row
        a, q, fit, diag = register(self.history[k], b, seed)
        _tm("registration")
        row.update(diag)
        if fit is None:
            return
        z = fit["Z"]
        # Graph prediction is only the uncorrected baseline for the loss test.
        pred = inverse(self.graph.world[self.index[k]]) @ self.graph.world[self.index[b.kid]]
        visual = (
            self.visual.check_transform(k, f, z)
            if pairs is None
            else self.visual.check_full(k, f, pairs, z)
        )
        if pairs is not None:
            visual = self._post_holdout(visual, row)
        _tm("visual_check")
        line = self.lines.check(k, b.kid, z)
        _tm("line_check")
        gate = evidence(visual, line, diag)
        row.update(
            verification=gate,
            held_visual=visual["held_matches"],
            visual_inliers=visual["held_inliers"],
            line_matches=line["line_matches"],
            line_inliers=line["line_inliers"],
            line_status=line["line_status"],
        )
        if gate not in ("visual", "lines", "lidar"):
            row["reason"] = gate
            if (
                pairs is None
                and retries is not None
                and gate in ("visual_conflict", "insufficient")
                and row.get("orb_backend") == "nodes"
                and agrees(z, seed)
            ):
                retries.append((k, row, a, q, fit, pred))
            return
        if not agrees(z, seed):
            row["reason"] = "sensor_disagreement"
            return
        return self.finish_edge(a, q, fit, pred, row)

    def retry_visual(self, k, row, a, q, fit, pred, f):
        # Keep the validated seed, one-way scan fit, line veto and held-out split.
        retry_start = perf_counter()
        z = fit["Z"]
        visual, result, distances, match_ms = self.visual.recheck(
            k, f, z, **self._full_options(k, q, row, "retry_")
        )
        self._audit_full(row, result, "retry_")
        visual = self._post_holdout(visual, row, "retry_")
        if "world_mp" in result:
            row["retry_world_mp"] = result["world_mp"]
        if "rotation_prior" in result:
            row["retry_rotation_prior"] = result["rotation_prior"]
        seed = result.get("T_a_b")
        status = "visual" if visual["accepted_visual"] else "heldout_geometry"
        if not agrees(z, seed):
            status = "sensor_disagreement"
        retry_elapsed = 1000 * (perf_counter() - retry_start)
        row.update(
            retry_reason=row["reason"],
            node_held=row["held_visual"],
            node_visual_inliers=row["visual_inliers"],
            retry_status=status,
            retry_used=status == "visual",
            retry_held=visual["held_matches"],
            retry_inliers=visual["held_inliers"],
            retry_matches=visual["matches"],
            retry_cells=visual["cells"],
            retry_distances=distances,
            orb_retry_ms=match_ms,
            retry_ms=retry_elapsed,
            retry_pnp=seed is not None,
            retry_pnp_status=result["reason"],
            retry_Z=z.tolist(),
        )
        # A smaller set of full matches must not soften a rejection into a LiDAR-only edge.
        if status != "visual":
            return
        row.update(
            verification="visual",
            held_visual=visual["held_matches"],
            visual_inliers=visual["held_inliers"],
        )
        return self.finish_edge(a, q, fit, pred, row)

    def finish_edge(self, a, q, fit, pred, row):
        i, j = self.index[a.kid], self.index[q.kid]
        z = fit["Z"]
        gate = row["verification"]
        tree_port.freeze(a, q, z, row)
        fixed_start = perf_counter()
        before = bidirectional_loss(a, q, pred)
        after = bidirectional_loss(a, q, z)
        row["fixed_eval_ms"] = 1000 * (perf_counter() - fixed_start)
        _tm("loss")
        B = np.eye(6)
        B[3:, 3:] = z[:3, :3]
        B[:3, 3:] = skew(z[:3, 3]) @ z[:3, :3]
        H = B.T @ fit["hessian"] @ B
        geom_cov = np.linalg.inv(H)
        cov = geom_cov + np.diag(
            [max(0.02, 2 * fit["median_m"]) ** 2] * 3 + [np.deg2rad(0.5) ** 2] * 3
        )
        e = Edge(i, j, z, 1.0, 1.0, True)
        e.whitener = np.linalg.cholesky(np.linalg.inv(cov)).T
        score = np.linalg.norm(blocks(e, self.graph.world[i], self.graph.world[j])[0]) ** 2
        row.update(before_m=before, after_m=after, score=score)
        if score <= 12.592:
            row["reason"] = "below_registration_noise"
            return
        if before - after < (0.003 if gate == "lidar" else 0.001):
            row["reason"] = "no_reserved_scan_gain"
            return
        # The same hold-out Hessian uses one effective sample per occupied
        # cubic metre at 5 cm. Rank by the worst marginal rotation axis before
        # adding the common graph floor. This is a relative cost, not a probability.
        angular = float(np.rad2deg(np.sqrt(np.linalg.eigvalsh(geom_cov[3:, 3:])[-1])))
        risk = angular * (fit["median_m"] / 0.05) / np.sqrt(fit["coverage"])
        if not np.isfinite(risk):
            row["reason"] = "invalid_quality"
            return
        if row.get("adaptive_seed") or row.get("retry_adaptive_seed"):
            # Do not let a weak result become a new first vote, block the
            # neighbour search or enter the selection window on its own.
            _, votes, need = self.independent_votes(a, q, e, row)
            row["adaptive_consistent"] = self.selection is None and len(votes) >= need
            if not row["adaptive_consistent"]:
                row["reason"] = "adaptive_vote_mismatch"
                return
        row.update(
            angular_sigma_deg=angular,
            quality_cost=float(risk),
            reason="verified",
            history_ids=a.ids,
            query_ids=q.ids,
        )
        return after, a, q, e, row

    def independent_votes(self, a, q, e, row):
        corr = self.graph.world[e.i] @ e.z @ inverse(q.T)
        votes = []
        row["vote_checks"] = []
        used = set(a.ids) | set(q.ids)
        for old, current, c in reversed(self.pending):
            touched = set(old.ids) | set(current.ids)
            check = dict(i=old.kid, j=current.kid)
            row["vote_checks"].append(check)
            if used & touched:
                check.update(reason="shared_support", shared_ids=sorted(used & touched))
                continue
            if not separate(a, q, old, current):
                check["reason"] = "outside_window"
                continue
            D = inverse(c @ q.T) @ (corr @ q.T)
            dist = float(np.linalg.norm(D[:3, 3]))
            rot = angle(D)
            check.update(delta_m=dist, delta_deg=float(np.rad2deg(rot)), reason="inconsistent")
            if dist < 0.20 and rot < np.deg2rad(3):
                check["reason"] = "consistent"
                votes.insert(0, (old, current))
                used.update(touched)
        need = 2 if row["verification"] == "lidar" else 1
        return corr, votes, need

    def commit(self, valid):
        valid.sort(key=lambda v: v[0])
        loss, a, q, e, row = valid[0]

        # A measurement maps query coordinates into its own history frame.
        # Compare the resulting world poses of this query. This test does not
        # create votes: independent_votes still requires another query frame.
        def ambiguous(best, edge):
            if len(valid) < 2:
                return False
            pose = self.graph.world[edge.i] @ edge.z
            for other_loss, _, _, other, _ in valid:
                if other is edge or other_loss >= best + 0.008:
                    continue
                if other.j != edge.j:
                    raise ValueError("mixed query frames")
                delta = inverse(pose) @ (self.graph.world[other.i] @ other.z)
                distance = float(np.linalg.norm(delta[:3, 3]))
                rotation = float(angle(delta))
                # Only numerical round-off is tolerated at the two boundaries.
                if not (distance <= 0.10 + 1.0e-12 and rotation <= np.deg2rad(1.0) + 1.0e-12):
                    return True
            return False

        if ambiguous(loss, e):
            row["reason"] = "ambiguous_place"
            return
        if getattr(self, "selection", None) is not None:
            # Compare only independently re-confirmed measurements of the same visit.
            window = self.selection
            for loss2, a2, q2, e2, r2 in valid:
                if ambiguous(loss2, e2) or abs(a2.stamp - window.history_stamp) > 10_000_000_000:
                    r2["reason"] = "outside_selection"
                    continue
                c2, v2, n2 = self.independent_votes(a2, q2, e2, r2)
                diff = inverse(window.correction @ q2.T) @ (c2 @ q2.T)
                if np.linalg.norm(diff[:3, 3]) >= 0.20 or angle(diff) >= np.deg2rad(3):
                    r2["reason"] = "other_correction"
                    continue
                if len(v2) < n2:
                    r2["reason"] = "not_disjoint"
                    continue
                self._queue(a2, q2, e2, r2, v2[-n2:])
            return
        corr, votes, need = self.independent_votes(a, q, e, row)
        # The best-scoring pair may re-use the previous history scan. Only
        # replace it with a separately validated, consistent pair of the same
        # modality. Never use two matches from this query as separate votes.
        if (
            len(votes) < need
            and any(c["reason"] == "shared_support" for c in row["vote_checks"])
            and not any(c["reason"] == "inconsistent" for c in row["vote_checks"])
        ):
            for loss2, a2, q2, e2, r2 in valid[1:]:
                if loss2 >= loss + 0.008:
                    break
                if (
                    q.kid != q2.kid
                    or r2["verification"] != row["verification"]
                    or ambiguous(loss2, e2)
                ):
                    continue
                corr2, votes2, need2 = self.independent_votes(a2, q2, e2, r2)
                if len(votes2) < need2:
                    continue
                diff = inverse(corr @ q.T) @ (corr2 @ q2.T)
                if np.linalg.norm(diff[:3, 3]) >= 0.20 or angle(diff) >= np.deg2rad(3):
                    continue
                row.update(reason="duplicate_support_alternative", alternative_history=a2.kid)
                r2.update(replaced_history=a.kid, alternative_gap_m=loss2 - loss)
                a, q, e, row, corr, votes, need = a2, q2, e2, r2, corr2, votes2, need2
                break
        if len(votes) < need:
            q.vote_Z = e.z.copy()
            # Arm only when the first unambiguous verified pair enters an
            # empty pending window. A repeated match must not extend the burst.
            if not self.pending:
                self.confirm_next = q.kid
            self.pending.append((a, q, corr))
            row["reason"] = "await_disjoint_confirmation"
            return
        if not getattr(self, "selection_kfs", 0):
            return self._apply(a, q, e, row, votes[-need:], q.stamp)
        self.selection = SimpleNamespace(
            kid=q.kid, index=e.j, stamp=q.stamp, history_stamp=a.stamp, correction=corr, choices=[]
        )
        # One new prior only. Never use two matches from this KF as separate votes.
        q.vote_Z = e.z.copy()
        self.pending.append((a, q, corr))
        self._queue(a, q, e, row, votes[-need:])
        row["reason"] = "window_confirmed"

    def _queue(self, a, q, e, row, votes):
        row["reason"] = "window_candidate"
        self.selection.choices.append((a, q, e, row.copy(), votes))

    def _resolve(self, kid, ns, flush=False):
        window = self.selection
        waited = self.index[kid] - window.index
        if not flush and waited < self.selection_kfs:
            return
        self.selection = None
        start = perf_counter()
        entries = window.choices
        fields = (
            "i",
            "j",
            "quality_cost",
            "coverage",
            "median_m",
            "angular_sigma_deg",
            "visual_inliers",
            "held_visual",
            "line_inliers",
            "verification",
            "support_forward",
            "cells_forward",
            "path",
            "before_m",
            "after_m",
        )
        audit = [
            dict({k: r[k] for k in fields}, Z=e.z.tolist(), selected=False, status="not_preferred")
            for a, q, e, r, v in entries
        ]
        event = None
        # Independent checks, graph consistency and post-graph holdout are
        # still mandatory. Rejecting the best candidate restores the old graph.
        for idx in sorted(range(len(entries)), key=lambda n: (audit[n]["quality_cost"], n)):
            a, q, e, r, v = entries[idx]
            event = self._apply(a, q, e, r, v, ns)
            audit[idx].update(status=r["reason"], selected=event is not None)
            if event is not None:
                break
        report = dict(
            confirmed_kf=window.kid,
            confirmed_stamp=window.stamp,
            commit_kf=kid,
            commit_stamp=ns,
            selection_wait_kfs=waited,
            flush=flush,
            selection=audit,
            selection_resolve_ms=1000 * (perf_counter() - start),
        )
        self.selection_report = dict(
            selection_candidates=len(entries),
            selection_origin=window.kid,
            selection_wait_kfs=waited,
            selection_ms=report["selection_resolve_ms"],
        )
        if event is not None:
            event.update(report)
        else:
            self.pending.clear()
            self.selection_report["selection_rejected"] = audit
        return event

    def _reindex(self):
        self.places.last_fix_length = self.distance
        self.places.rebuild(self.history, self.graph.world, self.index)

    def flush_selection(self):
        """At end of input, score only KFs actually received. No synthetic nodes."""
        if getattr(self, "selection", None) is None:
            return
        event = self._resolve(self.last_observed, self.last_ns, flush=True)
        if event is not None:
            self.places.cadence.feedback([], True)
            self._reindex()
        return event

    def _apply(self, a, q, e, row, votes, commit_stamp):
        old = list(self.graph.world)
        checks = votes + [(a, q)]

        def losses(X):
            return [
                bidirectional_loss(s, t, inverse(X[self.index[s.kid]]) @ X[self.index[t.kid]])
                for s, t in checks
            ]

        _tm("commit_before")
        fixed_tokens = [a.fixed.token for a, _ in checks]
        query_count = tree_port.endpoint.count
        start = perf_counter()
        before = losses(old)
        old_ms = 1000 * (perf_counter() - start)
        _tm("graph_begin")
        graph_start = perf_counter()
        audit = self.graph.optimize_with_loop(e)
        _tm("graph_end")
        audit["graph_ms"] = 1000 * (perf_counter() - graph_start)
        if not audit["accepted"]:
            row["reason"] = "graph_conflict"
            return
        start = perf_counter()
        after = losses(self.graph.world)
        audit["fixed_graph_eval_ms"] = old_ms + 1000 * (perf_counter() - start)
        if (
            fixed_tokens != [a.fixed.token for a, _ in checks]
            or query_count != tree_port.endpoint.count
        ):
            raise RuntimeError("graph check changed fixed support")
        audit["graph_nn_calls"] = tree_port.endpoint.count - query_count
        _tm("loss_after")
        if not all(y < x for x, y in zip(before, after)):
            self.graph.world = old
            self.graph.edges.pop()
            self.graph.loop_count -= 1
            row["reason"] = "post_graph_holdout"
            return
        details = [
            dict(
                i=s.kid,
                j=t.kid,
                history_ids=list(s.ids),
                query_ids=list(t.ids),
                planes_token=s.fixed.token,
                held_valid=len(s.fixed.coef),
                Z=(e.z if t is q else t.vote_Z).tolist(),
                before_m=float(x),
                after_m=float(y),
            )
            for (s, t), x, y in zip(checks, before, after)
        ]
        self.pending.clear()
        self.last_commit = commit_stamp
        row["reason"] = "loop_committed"
        return dict(
            i=a.kid,
            j=q.kid,
            stamp_i=a.stamp,
            stamp_j=q.stamp,
            Z=e.z,
            median_m=row["median_m"],
            whitener=e.whitener,
            vote_evidence=details,
            confirmation=[votes[-1][0].kid, votes[-1][1].kid],
            checked_pairs=[[s.kid, t.kid] for s, t in checks],
            path=row["path"],
            verification=row["verification"],
            holdout_before_m=before[0],
            holdout_after_m=after[0],
            **audit,
        )

    def _corridor_fallback(self, b, f, groups, rows, valid, plan):
        # Never boost a candidate, count a temporal vote as an independent
        # observation, or replace a nomination from the regular searches.
        note = plan.get("corridor", {})
        k = note.get("candidate")
        if k is None:
            return
        if valid or self.selection is not None:
            note["blocked"] = "already_verified"
            return
        if k in b.origins or any(k in g for g in groups) or any(r["i"] == k for r in rows):
            note["blocked"] = "duplicate"
            return
        h = self.history.get(k)
        if h is None or not eligible(b, h):
            note["blocked"] = "not_history"
            return
        if self.pending and not any(separate(h, b, a, q) for a, q, _ in self.pending):
            note["blocked"] = "not_independent"
            return
        tic = perf_counter()
        b.origins[k] = "corridor"
        audit = dict(same_group_skips=[], skipped_after_pnp=[])
        retries = [] if getattr(self.visual, "matcher", None) == "hybrid" else None
        self._scheduled_measurements([[k]], b, f, {}, rows, retries, valid, audit)
        self._retry_failed(retries, valid, f)
        note.update(
            attempted=k,
            verified=bool(valid),
            validation_ms=1000 * (perf_counter() - tic),
            audit=audit,
        )

    def observe(self, kid, ns, T, K, points, depth_samples=None, orb=None):
        _tm("start", kid)
        self.last_observed = kid
        self.selection_report = {}
        start = perf_counter()
        j = self.graph.add_pose(T)
        self.index[kid] = j
        if self.previous is not None:
            self.distance += np.linalg.norm(T[:3, 3] - self.previous[:3, 3])
            dt = (ns - self.last_ns) * 1e-9
            self.graph.edges[-1].sigma_t = 0.02 * np.sqrt(dt)
            self.graph.edges[-1].sigma_r = np.deg2rad(0.4) * np.sqrt(dt)
        self.previous = T.copy()
        self.last_ns = ns
        _tm("node")
        map_start = perf_counter()
        self.visual.start_frame(kid, ns)
        read_ms = (perf_counter() - map_start) * 1000
        _tm("mp_ready")
        plan = dict(
            tested_seeds=0, pnp_seeds=[], skipped_after_pnp=[], same_group_skips=[], pnps_cleared=[]
        )
        b = self.frame(kid, ns, T, points)
        event = None
        rows = []
        groups = []
        valid = []
        retrieved = perf_counter()
        _tm("frame")
        self.pending = [p for p in self.pending if ns - p[1].stamp <= 10e9]
        f = self.visual.prepare(kid, ns, K, points, depth_samples=depth_samples, orb=orb)
        _tm("point")
        line = self.lines.prepare(kid, ns, K)
        _tm("line")
        b.lines = self.line_windows.push(b, line.xyz, self.visual.Tbc)
        _tm("line_context")
        self.point_ids[kid] = set(self.lines.log.read("point_observations", kid, []))
        _tm("point_ids")
        if b.active_query:
            groups, rot = self.propose(b, f)
            if getattr(self, "corridor", None) is not None:
                plan["corridor"] = self.corridor.push(b, self.line_windows.db[-1], points)
            retrieved = perf_counter()
            _tm("groups", len(groups))
            if self.last_commit is None or ns - self.last_commit > 10e9:
                retries = [] if getattr(self.visual, "matcher", None) == "hybrid" else None
                self._scheduled_measurements(groups, b, f, rot, rows, retries, valid, plan)
                self._retry_failed(retries, valid, f)
                if not valid and self.pending and self.selection is None and retries is not None:
                    self._supplement(groups, b, f, rows, valid, plan)
                self._corridor_fallback(b, f, groups, rows, valid, plan)
                _tm("commit_begin", len(valid))
                if valid:
                    event = self.commit(valid)
            elif plan.get("corridor", {}).get("candidate") is not None:
                plan["corridor"]["blocked"] = "cooldown"
        if getattr(self, "selection", None) is not None:
            event = self._resolve(kid, ns)
        if b.active_query or event is not None:
            self.places.cadence.feedback(rows, event is not None)
        # Publish only after matching. A passive KF can close the selection
        # window, so include it in the new spatial index in the same epoch.
        _tm("index_begin")
        self.history[kid] = b
        self.visual.add(f)
        if event is not None:
            self._reindex()
        else:
            self.places.add(kid, self.graph.world, self.index)
        _tm("index")
        map_start = perf_counter()
        self.visual.mp.finish(f)
        if self.unidirectional_registration:
            # Only current queries are registered. Pending votes retain
            # their own held-out returns, including through the lookahead.
            b.scan.train = None
            b.scan.held = None
            for name in ("training", "lidar"):
                vars(b).pop(name, None)
        insert_ms = (perf_counter() - map_start) * 1000
        _tm("mp_inserted")
        stop = perf_counter()
        return (
            self.graph.map_from_odom(),
            event,
            rows,
            dict(
                kf_id=kid,
                stamp_ns=ns,
                mp_read_ms=read_ms,
                mp_insert_ms=insert_ms,
                submap=b.active_query,
                active_query=b.active_query,
                indexed=True,
                proposed=len(groups),
                verified=len(valid),
                line_context=b.lines is not None,
                worker_ms=(stop - start) * 1000,
                retrieve_ms=(retrieved - start) * 1000,
                verify_ms=(stop - retrieved) * 1000,
                **self.selection_report,
                **getattr(self, "motion_audit", {}),
                **b.search,
                **b.six,
                **plan,
            ),
        )
