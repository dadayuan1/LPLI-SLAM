"""Fixed-scale SE(3) keyframe graph. Each confirmed revisit contributes one metric edge."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation


def inverse(T):
    r = T[:3, :3].T
    a = np.eye(4)
    a[:3, :3] = r
    a[:3, 3] = -r @ T[:3, 3]
    return a


def skew(v):
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def dlog_left(v):
    ang = np.linalg.norm(v)
    k = skew(v)
    a = (
        (1 / 12 + ang * ang / 720)
        if ang < 1.0e-4
        else (1.0 - 0.5 * ang / np.tan(0.5 * ang)) / (ang * ang)
    )
    return np.eye(3) - 0.5 * k + a * (k @ k)


@dataclass
class Edge:
    i: int
    j: int
    z: np.ndarray
    sigma_t: float
    sigma_r: float
    loop: bool = False


def blocks(edge, Ti, Tj):
    Ri = Ti[:3, :3]
    dp = Ri.T @ (Tj[:3, 3] - Ti[:3, 3])
    Rz = edge.z[:3, :3]
    w = Rotation.from_matrix(Rz.T @ Ri.T @ Tj[:3, :3]).as_rotvec()
    Ji = np.zeros((6, 6))
    Jj = np.zeros((6, 6))
    Ji[:3, :3] = -Ri.T
    Jj[:3, :3] = Ri.T
    Ji[:3, 3:] = skew(dp)
    Ji[3:, 3:] = -dlog_left(w) @ Rz.T
    Jj[3:, 3:] = dlog_left(-w)
    scale = np.array([1 / edge.sigma_t] * 3 + [1 / edge.sigma_r] * 3)
    result = (np.r_[dp - edge.z[:3, 3], w] * scale, Ji * scale[:, None], Jj * scale[:, None])
    if hasattr(edge, "whitener"):
        return tuple(edge.whitener @ v for v in result)
    return result


class PoseGraph:
    def __init__(self):
        self.raw = []
        self.world = []
        self.edges = []
        self.loop_count = 0
        self.batch_enabled = False

    def add_pose(self, T):
        T = np.array(T, dtype=float, copy=True)
        j = len(self.raw)
        if j:
            z = inverse(self.raw[-1]) @ T
            # Relative odometry uncertainty grows with travelled/turned distance.
            dist = np.linalg.norm(z[:3, 3])
            turn = Rotation.from_matrix(z[:3, :3]).magnitude()
            self.edges.append(Edge(j - 1, j, z, 0.007 + 0.015 * dist, 0.002 + 0.012 * turn))
            self.world.append(self.world[-1] @ z)
        else:
            self.world.append(T.copy())
        self.raw.append(T)
        return j

    def _cost(self, poses):
        total = 0.0
        for e in self.edges:
            x = inverse(e.z) @ inverse(poses[e.i]) @ poses[e.j]
            r = np.hypot(
                np.linalg.norm(x[:3, 3]) / e.sigma_t,
                Rotation.from_matrix(x[:3, :3]).magnitude() / e.sigma_r,
            )
            if hasattr(e, "whitener"):
                r = np.linalg.norm(blocks(e, poses[e.i], poses[e.j])[0])
            total += 3 * (r - 1.5) if e.loop and r > 3 else 0.5 * r * r
        return total

    def add_loop(self, i, j, Z, median_m):
        if not 0 <= i < j == len(self.raw) - 1:
            raise ValueError("Loop must attach a new keyframe to an older one")
        # Conservative measurement floors also account for common scans in odometry.
        edge = Edge(i, j, Z.copy(), max(0.04, 3 * median_m), np.deg2rad(1.5), True)
        return self.optimize_with_loop(edge)

    def optimize_with_loop(self, edge):
        """Optimize the current history with a measured edge, including delayed loops."""
        i, j = edge.i, edge.j
        if not 0 <= i < j < len(self.raw):
            raise ValueError("Loop endpoints must be existing distinct keyframes")
        self.edges.append(edge)
        x = np.array(self.world, copy=True)
        if self.batch_enabled:
            from lvi_loop.graph_batch import solve

            x, start, cost, iteration = solve(self.edges, x)
        else:
            x, start, cost, iteration = self._solve_scalar(x)
        # A loop inconsistent with the whole history is reversible until this check.
        terminal = np.linalg.norm(blocks(edge, x[i], x[j])[0])
        accepted = bool(np.isfinite(cost) and cost <= start and terminal <= 4.0)
        if accepted:
            self.world = list(x)
            self.loop_count += 1
        else:
            self.edges.pop()
        return dict(
            accepted=accepted,
            cost_before=float(start),
            cost_after=float(cost),
            normalized_loop_error=float(terminal),
            iterations=iteration + 1,
        )

    def _solve_scalar(self, x):
        start = self._cost(x)
        cost = start
        row_blocks = np.arange(6)
        for iteration in range(6):
            rows = []
            columns = []
            values = []
            errors = []
            for n, e in enumerate(self.edges):
                err, Ji, Jj = blocks(e, x[e.i], x[e.j])
                weight = np.sqrt(min(1.0, 3.0 / max(np.linalg.norm(err), 1e-12))) if e.loop else 1.0
                errors.extend(weight * err)
                for idx, J in [(e.i, Ji), (e.j, Jj)]:
                    if idx == 0:
                        continue
                    rows.extend(np.repeat(n * 6 + row_blocks, 6))
                    columns.extend(np.tile((idx - 1) * 6 + row_blocks, 6))
                    values.extend((weight * J).ravel())
            J = coo_matrix((values, (rows, columns)), shape=(len(errors), 6 * (len(x) - 1))).tocsr()
            h = (J.T @ J).tocsc()
            h.setdiag(h.diagonal() + 1e-8)
            step = spsolve(h, -(J.T @ np.array(errors))).reshape(-1, 6)
            if not np.isfinite(step).all():
                break
            trial = x.copy()
            previous = cost
            for alpha in (1.0, 0.5, 0.25, 0.125):
                trial[1:, :3, 3] = x[1:, :3, 3] + alpha * step[:, :3]
                trial[1:, :3, :3] = (
                    x[1:, :3, :3] @ Rotation.from_rotvec(alpha * step[:, 3:]).as_matrix()
                )
                trial_cost = self._cost(trial)
                if trial_cost <= cost:
                    x = trial.copy()
                    cost = trial_cost
                    break
            if previous - cost < 1e-8:
                break
        return x, start, cost, iteration

    def map_from_odom(self):
        return self.world[-1] @ inverse(self.raw[-1]) if self.world else np.eye(4)


class SignificantLoopGraph(PoseGraph):
    """Keep metric odometry while a revisit cannot resolve a discrepancy beyond its own noise."""

    def add_confirmed(self, i, j, Z, median_m):
        measurement = Edge(i, j, Z, max(0.04, 3 * median_m), np.deg2rad(1.5), True)
        residual, _, _ = blocks(measurement, self.world[i], self.world[j])
        squared = float(residual @ residual)
        # Six-dimensional, 95% chi-square reference. The empirical noise floors
        # account for registration precision only. This is not a calibrated NIS.
        if squared <= 12.591587:
            return dict(accepted=False, reason="drift_below_registration_noise", score=squared)
        result = self.add_loop(i, j, Z, median_m)
        result.update(
            score=squared, reason="pose_graph_accepted" if result["accepted"] else "graph_conflict"
        )
        return result
