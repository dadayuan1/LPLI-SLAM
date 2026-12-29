"""Sequence gates, native-vs-FFT equivalence and causality."""

from unittest.mock import patch

import numpy as np

from examples.corridor import frame, run, scan
from lvi_loop import seq_line_encoder as lines
from lvi_loop.route_probe import (
    CorridorProbe,
    classic_context,
    corridor_shape,
    sc_compare,
    sc_features,
)

rows = list(run())
assert list(run(44)) == rows[:44]
assert all(r["sampled"] and r["narrow"] for r in rows)
offers = []
for k, r in enumerate(rows):
    candidate = r["candidate"]
    if candidate is not None:
        assert r["active"] and r["in_corridor"] and r["n"] >= 15
        assert k - candidate > 12 and candidate not in r["sc4"]
        assert r["chosen"] == candidate
        offers.append(k)
assert offers and any(r.get("line_selected") for r in rows)
assert not corridor_shape(np.ones((20, 60)) * 3)
assert corridor_shape(classic_context(scan(0)))

q = frame(8).xyz
eyes = np.zeros((len(q), 3))
a = lines.encode(q, eyes)
np.testing.assert_allclose(a.dense(), lines.encode(q[:, ::-1], eyes).dense(), atol=1e-14)
bank = [lines.encode(frame(i).xyz, eyes) for i in range(16)]
angles = np.arange(16) * 5 - 4
assert lines._kernel() is not None
native = lines.compare(a, bank, angles)
with patch.object(lines, "_kernel", return_value=None):
    ref = lines.compare(a, bank, angles)
for key in native:
    np.testing.assert_allclose(native[key], ref[key], atol=1e-7, rtol=0)
rng = np.random.default_rng(82)
field = rng.random((20, 60))
scores, yaw = sc_compare(
    sc_features(field), [sc_features(np.roll(field, i, axis=1)) for i in range(60)]
)
np.testing.assert_array_equal(yaw, np.arange(60))
np.testing.assert_allclose(scores, 1, atol=1e-14)
probe = CorridorProbe()
for i, length in enumerate([0.0, 1.0, 3.5, 4.49, 4.5, 15.0]):
    b = frame(i)
    b.length = length
    row = probe.push(b, b, scan(i))
    assert row["sampled"] == (i in (0, 2, 4, 5))
assert row["restart"] and probe.retriever.rank.count == 0
print("PASS native sequence, yaw, direction invariance, ambiguity, carry and causal prefix")
