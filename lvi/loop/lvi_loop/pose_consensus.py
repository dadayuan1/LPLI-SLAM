"""Filter independently estimated T_history_query before any scan-map queries.

All translations compared here are in the raw tree's odometry frame. A check
never creates an initial pose, an extra vote or a new graph constraint.
"""

import math

import numpy as np

MAX_METRES = 0.20
MAX_DEGREES = 3.0
VISIT_NS = 10_000_000_000
EXTRA_BATCH = 2


def gap(A, B):
    t = float(np.linalg.norm(A[:3, 3] - B[:3, 3]))
    c = (float(np.sum(A[:3, :3] * B[:3, :3])) - 1.0) * 0.5
    r = math.degrees(math.acos(max(-1.0, min(1.0, c))))
    return t, r


def consistent(t, r):
    return t < MAX_METRES and r < MAX_DEGREES


def check_poses(poses, stamps, previous):
    """Use direct support, not transitive connected components.

    A majority is required for competing hypotheses from the same historic
    visit. A lone hypothesis can still start a loop. If there is a separate
    earlier vote at this visit, a singleton must also agree with at least
    one motion-compensated check. Neither check supplies a registration seed.
    """
    out = {}
    for k, T in poses.items():
        peers = []
        for h, U in poses.items():
            if h == k or abs(stamps[k] - stamps[h]) > VISIT_NS:
                continue
            t, r = gap(T, U)
            peers.append(dict(i=h, m=t, deg=r, agree=consistent(t, r)))
        votes = 1 + sum(p["agree"] for p in peers)
        status = "majority" if peers else "single"
        if 2 * votes <= 1 + len(peers):
            status = "pose_split"
        checks = []
        for i, j, U in previous.get(k, ()):
            t, r = gap(T, U)
            checks.append(dict(i=i, j=j, m=t, deg=r, agree=consistent(t, r)))
        if not peers and checks:
            status = "short_consistent" if any(c["agree"] for c in checks) else "short_conflict"
        out[k] = dict(
            status=status,
            pass_gate=status not in ("pose_split", "short_conflict"),
            support=votes,
            peers=peers,
            motion=checks,
        )
    return out
