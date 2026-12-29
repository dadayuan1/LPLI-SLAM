"""Small regression cases independent of any recorded trajectories."""
import unittest
import numpy as np
from semantic_mapping.association import (
    DEFAULT, Config, assign, score, associate_frame, SpatialObject, SemanticView, measure
)
from semantic_mapping.masks import select_masks

# A historical experimental setting, used only to distinguish coverage definitions.
PILOT = Config((0.10, 0.50, 0.40), match_min=0.60, geometry="directed")


def pair(f=1.0, b=1.0, a=1.0, d=1.0, c=0.0):
    return {"F": f, "B": b, "scores": [(a, d)], "center": c}


def obj(x):
    u = np.array([1.0, 0.0])
    return SpatialObject(np.array([[v, 0.0, 0.0] for v in x]).reshape(-1, 3), (SemanticView(u, u),))


class TestPolicy(unittest.TestCase):
    def test_dedup_boundary(self):
        bank = np.zeros((4, 10, 20), bool)
        bank[0, :, :11] = 1
        bank[1, :, 2:12] = 1
        bank[2, :, 3:13] = 1
        self.assertEqual(select_masks(bank)[0], [0, 2])
        self.assertEqual(select_masks(bank, 0.95)[0], [0, 1, 2])

    def test_single_view(self):
        p = pair()
        p["scores"] = [(1.0, 0.3), (0.4, 1.0)]
        r = score(p, DEFAULT)
        self.assertEqual(r["view"], 1)
        self.assertAlmostEqual(r["total"], 0.97)

    def test_hold(self):
        decisions = associate_frame(
            {1: obj([]), 2: obj([0.11]), 3: obj([0.06])}, {"id": obj([0.0])}
        )
        self.assertEqual([decisions[m].action for m in (1, 2, 3)], ["hold", "new", "merge"])
        self.assertEqual(
            assign({1: {"a": pair(a=0.5, d=0.65, f=0.5, b=0.5)}}, set(), DEFAULT)[1].action, "hold"
        )

    def test_competition(self):
        hits = {1: {"a": pair(c=0.4)}, 2: {"a": pair(d=0.8, c=0.1)}}
        r = assign(hits, set(), DEFAULT)
        self.assertEqual((r[1].action, r[2].action), ("merge", "new"))
        hits[2]["b"] = pair(a=0.5, d=0.85, f=0.5, b=0.5)
        self.assertEqual(assign(hits, set(), DEFAULT)[2].action, "hold")
        hits[2]["a"] = hits[1]["a"]
        self.assertTrue(all(r.action == "hold" for r in assign(hits, set(), DEFAULT).values()))

    def test_asymmetric_support(self):
        p = pair(0.1, 0.8, 0.4, 0.72)
        self.assertLess(score(p, PILOT, raw=True)["total"], 0.56)
        self.assertGreater(score(p, Config(PILOT.weights, 0.6, "max"))["total"], 0.60)
        self.assertEqual(assign({1: {"a": p}}, set(), PILOT)[1].action, "new")

    def test_separate_gate_from_support(self):
        p = measure(obj([0.07]), obj([0.0]), near_m=DEFAULT.near_m)
        self.assertIsNotNone(p)
        self.assertEqual(p["F"], 0)
        self.assertEqual(p["B"], 0)
        p = pair(0.15, 0.28, 0.6, 0.78)
        self.assertLess(score(p, DEFAULT, raw=True)["total"], 0.56)
        self.assertGreater(score(pair(0.14, 0.85, 0.55, 0.74), DEFAULT)["total"], 0.60)

    def test_sparse(self):
        self.assertEqual(score(pair(0.8, 0.1), DEFAULT)["G"], 0.8)
        self.assertAlmostEqual(score(pair(0.1, 0.9), PILOT)["G"], 0.3)
        self.assertIsNone(score(pair(0.0, 0.0), DEFAULT))
        self.assertEqual(score(pair(0.0, 0.0), DEFAULT, raw=True)["G"], 0.0)
        self.assertIsNone(score(pair(0.0, 0.0, -0.1, -0.3), DEFAULT))
        self.assertLess(score(pair(0.0, 0.0, -0.1, -0.3), DEFAULT, raw=True)["total"], 0.0)

    def test_validate(self):
        for w in [(0.3, 0.3, 0.3), (-0.1, 0.6, 0.5), (0.6, 0.4)]:
            with self.assertRaises(ValueError):
                Config(w)
        with self.assertRaises(ValueError):
            Config((0.3, 0.4, 0.3), 0.5)


if __name__ == "__main__":
    unittest.main()
