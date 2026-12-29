"""Compare fused, two-way Hamming with two independent OpenCV KNN calls per node."""

from types import SimpleNamespace as Obj

import cv2
import numpy as np

from lvi_loop.visual.keyframe_bow import NO_NODE
from lvi_loop.visual.place import Features, VisualPlace, _match_nodes


def make(k, d, ids):
    return Features(k, k, np.eye(3), np.zeros((len(d), 2)), d, None, None, None, 720, 540, ids)


def reference(a, b):
    # Explicit node slicing, preserving the original OpenCV ratio and reciprocity.
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def keep(d, e):
        return {
            m.queryIdx: m.trainIdx
            for m, n in matcher.knnMatch(d, e, k=2)
            if m.distance <= 64 and m.distance < 0.8 * n.distance
        }

    out = []
    common = count = 0
    for node in np.intersect1d(a.nodes, b.nodes):
        if node == NO_NODE:
            continue
        common += 1
        i = np.flatnonzero(a.nodes == node)
        j = np.flatnonzero(b.nodes == node)
        if min(len(i), len(j)) < 2:
            continue
        count += len(i) * len(j)
        left = a.descriptors[i]
        right = b.descriptors[j]
        fw = keep(left, right)
        bw = keep(right, left)
        out.extend((i[u], j[v]) for u, v in fw.items() if bw.get(v) == u)
    return np.array(sorted(out), int).reshape(-1, 2), common, count


def test_match():
    cv2.setNumThreads(1)
    rng = np.random.default_rng(371)
    for groups in [1, 4, 100, 400]:
        for n in (0, 1, 2, 5, 27, 190, 1012):
            d = rng.integers(256, size=(n, 32), dtype="u1")
            ids = rng.integers(groups, size=n, dtype="u4")
            j = rng.permutation(n)
            e = d[j] ^ 1
            y = ids[j]
            if n > 5:
                e[3] = e[4]
                d[1] = d[0]
                ids[1] = ids[0]
                ids[2] = NO_NODE
                y[::7] = rng.integers(groups, size=len(y[::7]), dtype="u4")
            a = make(2, d, ids)
            b = make(19, e, y)
            for l, r in ((a, b), (b, a)):
                got, c, v = _match_nodes(l, r)
                expected, c0, v0 = reference(l, r)
                assert c == c0 and v == v0
                np.testing.assert_array_equal(got, expected)

    def bits(n):
        return np.packbits((np.arange(256) < n).astype("u1"))

    # Best==64 accepted only if second>80, same test in both directions.
    for best, second, valid in [
        (64, 81, True),
        (64, 80, False),
        (65, 100, False),
        (24, 24, False),
        (0, 0, False),
    ]:
        a = make(1, np.stack([bits(0), bits(256)]), np.zeros(2, dtype="u4"))
        b = make(2, np.stack([bits(best), bits(second)]), np.zeros(2, dtype="u4"))
        matches = _match_nodes(a, b)[0]
        assert ((0, 0) in map(tuple, matches)) == valid
    for one, two in [([1, 1], [2, 2]), ([1, 1], [1, 2]), ([NO_NODE] * 2, [NO_NODE] * 2)]:
        a.nodes = np.array(one, dtype="u4")
        b.nodes = np.array(two, dtype="u4")
        del a.node_order, b.node_order
        assert len(_match_nodes(a, b)[0]) == 0


def test_order():
    # A native frame reverses keypoints at width<=1000. The node vector must follow.
    for w in [720, 1000, 1440]:
        view = VisualPlace(
            ".",
            np.eye(4),
            image_provider=Obj(read=lambda _: np.zeros((100, w), "u1"), close=lambda: None),
        )
        d = np.arange(8 * 32, dtype="u1").reshape(8, 32)
        orb = Obj(
            kf_id=1,
            stamp_ns=42,
            xy=np.arange(16, dtype="f4").reshape(8, 2),
            desc=d,
            words=np.array([1], dtype="u4"),
            weights=np.ones(1),
            nodes=np.arange(8, dtype="u4") // 2,
        )
        f = view.prepare(1, 42, [100, 100, 10, 10], None, orb=orb)
        order = np.arange(8)[:: (-1 if w <= 1000 else 1)]
        np.testing.assert_array_equal(f.descriptors, d[order])
        np.testing.assert_array_equal(f.nodes, orb.nodes[order])
        np.testing.assert_array_equal(f.xy, orb.xy[order])
        f2 = make(42, f.descriptors, None)
        view.matches(f, f2)
        assert view.pair_cache[1, 42][2]["orb_backend"] == "bf"
        f3 = make(43, f.descriptors, f.nodes)
        view.matcher = "nodes"
        view.matches(f, f3)
        assert view.pair_cache[1, 43][2]["orb_backend"] == "nodes"
        view.close()


if __name__ == "__main__":
    test_match()
    test_order()
    print(
        "PASS independent group-by-group OpenCV, strict ratio, distance limit, ties, singleton, sentinel, order and v1 fallback."
    )
