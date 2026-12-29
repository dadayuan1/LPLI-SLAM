"""Compare native and Python online retrieval without ROS, bags or a vocabulary."""

import os
import struct
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from lvi_loop.visual import keyframe_bow as wire
from lvi_loop.visual.place import VisualPlace


def snapshot(kid, ids, weights):
    words = np.zeros(len(ids), wire.WORD)
    words["id"] = ids
    words["weight"] = weights
    data = (
        wire.HEADER.pack(1, 0, kid, 42, len(ids), len(ids))
        + np.zeros(len(ids), wire.POINT).tobytes()
        + words.tobytes()
    )
    return wire.decode(data, 0, kid, 42)


def make(backend):
    images = SimpleNamespace(read=lambda _: np.zeros((480, 640), "u1"), close=lambda: None)
    with patch.dict(os.environ, LVI_BOW_BACKEND=backend):
        return VisualPlace(Path(__file__).parent, np.eye(4), image_provider=images)


def test_index():
    with patch(
        "lvi_loop.visual.place.DescriptorEngine", side_effect=AssertionError("unexpected extractor")
    ):
        native, ref, other = make("native"), make("python"), make("native")

    def compare(q, allowed, limit):
        actual = native.query(q, iter(allowed), limit)
        expected = ref.query(q, iter(allowed), limit)

        def bits(result):
            return [(kid, struct.pack("<d", score)) for kid, score in result]

        assert bits(actual) == bits(expected), (actual, expected)

    def add(f):
        native.add(f)
        ref.add(f)

    high = 2**40 + 3
    words = [1, 9, 2**32 - 1]
    ids = [high, 48, 7]
    for kid in ids:
        snap = snapshot(kid, words, [0, 0.3, 0.7])
        assert snap.words.strides == (16,) and snap.weights.strides == (16,)
        f = native.prepare(kid, 42, [200, 200, 100, 100], None, orb=snap)
        add(f)
    assert native.query(f, ids, 2) == [(7, 1.0), (48, 1.0)]
    assert not other.query(f, ids)
    other.add(f)
    assert other.query(f, ids) == [(7, 1.0)]
    other.close()
    assert native.query(snapshot(27, [1], [1.0]), ids) == [(7, 0.0), (48, 0.0), (high, 0.0)]
    assert native.query(snapshot(27, [2], [1.0]), ids) == []
    compare(f, [high, 48, 48, 8], None)
    try:
        native.add(f)
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate frame accepted")
    add(snapshot(19, [], []))
    ids.append(19)
    rng = np.random.default_rng(123)
    for step in range(128):
        n = int(rng.integers(0, 85))
        weights = rng.random(n)
        q = snapshot(
            step * 512 + 111, np.sort(rng.choice(340, n, replace=False)), weights / weights.sum()
        )
        allowed = rng.choice(ids + [33, 44], size=step + 2)
        for k in (0, 1, 4, 6, None, -1):
            compare(q, allowed, k)
        compare(q, [], 4)
        add(q)
        ids.append(q.kf_id)
    native.close()
    ref.close()


if __name__ == "__main__":
    test_index()
    print(
        "PASS bitwise scores and ordered IDs, ties, empty, sparse, strided snapshots, isolated instances"
    )
