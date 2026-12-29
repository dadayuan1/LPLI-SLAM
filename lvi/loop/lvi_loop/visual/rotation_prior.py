"""Soft rotational prior for a *fixed* metric PnP inlier set.

Input pose maps the point frame to the target optical frame. prior_R must
have that same convention. No position prior, reference track, held-out
points or scan registration is used by this module.
"""

import cv2
import numpy as np

# Experimental design constants, not calibrated uncertainties.
PIXEL_SIGMA = 1.0
PRIOR_SIGMA_RAD = np.deg2rad(0.5)
MAX_GAP_DEG = 5.0
MAX_NIS = 11.345  # 3-DOF discrepancy guard, nominal noise only
MAX_RMS_INCREASE_PX = 0.25


def _linearize(p, uv, K):
    """2N × 6 projection Jacobian, translation then left rotation in camera."""
    x, y, z = p.T
    u, v = x / z, y / z
    fx, fy = K[0, 0], K[1, 1]
    e = np.empty_like(uv)
    e[:, 0] = fx * u + K[0, 2] - uv[:, 0]
    e[:, 1] = fy * v + K[1, 2] - uv[:, 1]
    J = np.zeros((2 * len(p), 6))
    J[::2, 0], J[1::2, 1] = fx / z, fy / z
    J[::2, 2], J[1::2, 2] = -fx * u / z, -fy * v / z
    J[::2, 3], J[1::2, 3] = -fx * u * v, -fy * (1 + v * v)
    J[::2, 4], J[1::2, 4] = fx * (1 + u * u), fy * u * v
    J[::2, 5], J[1::2, 5] = -fx * v, fy * u
    return J, e.ravel()


def _log(R):
    return cv2.Rodrigues(R)[0].ravel()


def _valid_R(R):
    return (
        R.shape == (3, 3)
        and np.isfinite(R).all()
        and np.linalg.norm(R @ R.T - np.eye(3)) < 1e-5
        and np.linalg.det(R) > 0
    )


def refine(points, pixels, K, T, prior_R, size, mode="adaptive"):
    """Return (pose, diagnostics). Run after RANSAC and free LM, before validation."""
    if mode not in ("free", "fixed", "adaptive"):
        raise ValueError("unknown rotation prior mode")
    info = dict(weight=0.0, mode=mode)

    def skip(reason):
        return T, dict(info, reason=reason)

    if mode == "free" or prior_R is None:
        return skip("free" if mode == "free" else "no_prior")
    R0 = np.asarray(prior_R, float)
    if not _valid_R(R0):
        return skip("invalid_prior")
    obj, uv, K = map(lambda a: np.asarray(a, float), (points, pixels, K))
    U = np.array(T, dtype=float, copy=True)
    n = len(obj)
    if n < 6 or uv.shape != (n, 2) or obj.shape != (n, 3) or min(size) <= 0:
        return skip("insufficient_data")
    p = obj @ U[:3, :3].T + U[:3, 3]
    if (
        not np.isfinite(p).all()
        or np.min(p[:, 2]) <= 0.2
        or not np.isfinite(uv).all()
        or not np.isfinite(K).all()
    ):
        return skip("invalid_input")
    gap = _log(U[:3, :3] @ R0.T)
    info["gap_deg"] = float(np.rad2deg(np.linalg.norm(gap)))
    if info["gap_deg"] > MAX_GAP_DEG and mode == "adaptive":
        return skip("angular_conflict")
    J, e = _linearize(p, uv, K)
    cost0 = float(e @ e)
    info["rms_before_px"] = float(np.sqrt(cost0 / n))
    if mode == "adaptive":
        # Invert the joint information matrix, not its translation block.
        # Thus rotation is marginalized and translation/rotation coupling counts.
        _, sv, vt = np.linalg.svd(J, full_matrices=False)
        if sv[-1] <= sv[0] * 1e-9:
            return skip("singular_geometry")
        cov = (vt.T * (PIXEL_SIGMA / sv) ** 2) @ vt
        weak = float(np.sqrt(np.linalg.eigvalsh(cov[:3, :3])[-1]))
        area = cv2.contourArea(cv2.convexHull(uv.astype("f4"))) / (size[0] * size[1])
        z10, z50, z90 = np.percentile(p[:, 2], [10, 50, 90])
        spread = float((z90 - z10) / z50)
        # Scale informativeness by both geometry and support. A well-constrained
        # translation (<5 cm nominal sigma) stays on exactly the unconstrained pose.
        severity = np.clip((weak - 0.05) / 0.10, 0.0, 1.0)
        deficit = 0.5 * (max(0.0, 1.0 - area / 0.20) + max(0.0, 1.0 - spread / 0.40))
        w = float(severity * (0.5 + 0.5 * deficit))
        info.update(
            weak_sigma_cm=100 * weak,
            coverage_pct=100 * area,
            rel_depth_span=spread,
            proposed_weight=w,
        )
        if w <= 0:
            return skip("well_constrained")
        nis = float(gap @ np.linalg.solve(cov[3:, 3:] + PRIOR_SIGMA_RAD**2 * np.eye(3), gap))
        info["rotation_nis"] = nis
        if nis > MAX_NIS:
            return skip("rotation_conflict")
        lam = w * (PIXEL_SIGMA / PRIOR_SIGMA_RAD) ** 2
    else:
        # Fixed rotation is an ablation, never a fallback when the soft prior fails.
        w, lam = 1.0, 0.0
        U[:3, :3] = R0
        rot = obj @ R0.T
        q = (uv - K[:2, 2]) / np.diag(K)[:2]
        G = np.eye(3)[None, :2] - q[:, :, None] * np.eye(3)[None, 2:]
        U[:3, 3] = np.linalg.lstsq(
            G.reshape(-1, 3), (q * rot[:, 2:] - rot[:, :2]).ravel(), rcond=None
        )[0]
        p = rot + U[:3, 3]
        if p[:, 2].min() <= 0.2:
            return skip("invalid_fixed_depth")
        J, e = _linearize(p, uv, K)
    # Close to an LM optimum, solve up to six small normal systems. The
    # isotropic SO(3) penalty has exact gradient lambda*Log(R Rprior^T).
    for it in range(6):
        if mode == "fixed":
            J = J[:, :3]
        H, g = J.T @ J, J.T @ e
        if lam:
            H[3:, 3:] += lam * np.eye(3)
            g[3:] += lam * _log(U[:3, :3] @ R0.T)
        try:
            step = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return skip("singular_step")
        if not np.isfinite(step).all():
            return skip("invalid_step")
        if np.linalg.norm(step) < 1e-8:
            break
        if lam:
            U[:3] = cv2.Rodrigues(step[3:])[0] @ U[:3]
        U[:3, 3] += step[:3]
        p = obj @ U[:3, :3].T + U[:3, 3]
        if np.min(p[:, 2]) <= 0.2 or not np.isfinite(p).all():
            return skip("invalid_depth")
        J, e = _linearize(p, uv, K)
    cost = float(e @ e)
    rms = float(np.sqrt(cost / n))
    info.update(iterations=it + 1, candidate_rms_px=rms)
    if not np.isfinite(rms):
        return skip("invalid_cost")
    if mode == "adaptive":
        gap2 = _log(U[:3, :3] @ R0.T)
        if cost + lam * (gap2 @ gap2) > cost0 + lam * (gap @ gap) + 1e-7:
            return skip("objective_increase")
        if rms > info["rms_before_px"] + MAX_RMS_INCREASE_PX:
            return skip("pixel_conflict")
    return U, dict(info, weight=w, reason=mode)
