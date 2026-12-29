"""Native sparse line scores against the original rFFT reduction and tie policy."""

from types import SimpleNamespace

import numpy as np

from lvi_loop.line_retrieval import PolarLines, line_scores, line_top
from lvi_loop.single_loop import RINGS, SECTORS, line_context


def check(q, bank):
    c = PolarLines(q)
    b = [PolarLines(v) for v in bank]
    if not b:
        assert not line_top(c, b)
        return
    fft = np.stack([np.fft.rfft(v, axis=1) for v in bank])
    corr = np.einsum("irsc,rsc->is", fft, np.fft.rfft(q, axis=1).conj())
    old = np.fft.irfft(corr, n=SECTORS, axis=1).max(1)
    np.testing.assert_allclose(line_scores(c, b), old, atol=1e-12, rtol=0)
    expected = [int(j) for j in np.argsort(-old, kind="stable")[:4] if old[j] >= 0.35]
    assert line_top(c, b) == expected


def test_equivalence():
    r = np.random.default_rng(322)
    f = SimpleNamespace(xyz=4 * r.normal(size=(33, 2, 3)))
    act = line_context(f, np.eye(3), np.eye(4), compact=True)
    np.testing.assert_array_equal(act.spectrum(), line_context(f, np.eye(3), np.eye(4)))
    q = np.zeros((RINGS, SECTORS, 4))
    q[0, -1] = 0.5
    check(q, [])
    check(q, [np.roll(q, k, 1) for k in range(20)])
    check(
        q,
        [
            np.roll(q, k, 1) * v
            for k, v in enumerate([0.35, 0.351, 1.0, 0.35, 0.3499999999999999, 0.35, 0.35, 0.35])
        ],
    )
    for n in [3, 10, 50, 200]:
        fields = []
        for _ in range(45):
            f = np.zeros_like(q)
            f[r.integers(RINGS, size=n), r.integers(SECTORS, size=n)] = r.normal(size=(n, 4))
            fields.append(f / np.linalg.norm(f))
        for f in fields[:4]:
            check(f, fields + [f, np.roll(f, -5, 1)])


if __name__ == "__main__":
    test_equivalence()
    print("PASS sparse vs FFT, wraparound, ties, rank-4 cutoff, 0.35 threshold and empty history")
