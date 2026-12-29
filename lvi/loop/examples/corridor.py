"""Repeated wall returns and a reverse traversal. No images, bags or poses on disk."""

import json
from types import SimpleNamespace

import numpy as np

from lvi_loop.route_probe import CorridorProbe


def scan(k):
    # The walls are deliberately ambiguous under the 20 x 60 height encoding.
    x = np.linspace(-26, 26, 254)
    return np.column_stack(
        (np.tile(x, 2), np.repeat([-1.6, 1.6], len(x)), np.full(2 * len(x), 1.8))
    )


def frame(k, count=36):
    position = min(k, 2 * count - 1 - k)
    rng = np.random.default_rng(position + 500)
    start = rng.uniform([-5, -1.4, -1], [5, 1.4, 1], (10, 3))
    end = start + rng.uniform(-0.9, 0.9, start.shape)
    # Revisit the segments with the same sensor heading, travelling backwards.
    return SimpleNamespace(
        kid=k,
        stamp=k * 1_000_000_000,
        length=k * 2.0,
        p=np.array([position * 2.0, 0.0, 0.0]),
        R=np.eye(3),
        xyz=np.stack([start, end], axis=1),
        scan=SimpleNamespace(level=np.eye(3)),
    )


def run(n=72):
    probe = CorridorProbe()
    for k in range(n):
        b = frame(k)
        row = probe.push(b, b, scan(k))
        yield {key: value for key, value in row.items() if not key.endswith("ms")}


if __name__ == "__main__":
    rows = list(run())
    offers = [(k, r["candidate"]) for k, r in enumerate(rows) if r["candidate"] is not None]
    print(
        json.dumps(
            dict(
                samples=len(rows),
                extra_candidates=len(offers),
                last_pairs=offers[-5:],
                last_search=rows[-1],
            ),
            indent=2,
        )
    )
