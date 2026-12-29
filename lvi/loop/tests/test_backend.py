"""Closed-loop synthetic regression with a real socket and production solvers."""

import numpy as np

from examples.room import run
from lvi_loop import graph_batch
from lvi_loop.pose_graph import PoseGraph

case = run()
assert case["indexed"] == 9 and all(j["indexed"] for j in case["jobs"])
(edge,) = case["events"]
assert edge["checked_pairs"] == [[0, 5], [1, 6]]
assert edge["confirmed_kf"] == 6 and edge["commit_kf"] == 8
assert edge["graph_nn_calls"] == 0 and edge["cost_after"] < edge["cost_before"]
assert all(v["after_m"] < v["before_m"] for v in edge["vote_evidence"])
assert case["pairs"][0]["reason"] == "await_disjoint_confirmation"
assert case["pairs"][1]["reason"] == "window_confirmed"
for pair in case["pairs"][:2]:
    assert pair["pnp_passed"] and pair["path"] == "oneway"
    assert pair["verification"] == "visual" and len(pair["refresh_steps"]) <= 2
    assert pair["line_status"] == "supports" and pair["line_inliers"] >= 5
    assert pair["held_valid"] > 0 and pair["planes_token"]
np.testing.assert_allclose(case["correction"][0, 3], -0.149426223, atol=1e-6)
retired = run(retire=True)
assert not retired["events"] and retired["tree_batches"] == 0
assert all(not r["registration_attempted"] for r in retired["pairs"])
np.testing.assert_allclose(retired["correction"], np.eye(4), atol=1e-12)
print(
    "PASS metric PnP, one-way fit, fixed support, independent confirmation, delayed graph and MP retirement"
)


def graph(batched):
    g = PoseGraph()
    g.batch_enabled = batched
    for i in range(12):
        p = np.eye(4)
        p[0, 3] = 0.005 * i
        g.add_pose(p)
    assert g.add_loop(0, 11, np.eye(4), 0.005)["accepted"]
    assert g.add_loop(2, 11, np.eye(4), 0.005)["accepted"]
    return g.world


np.testing.assert_allclose(graph(True), graph(False), atol=1.0e-10)
print(
    "PASS chain and sparse graph equivalence, CHOLMOD available:", graph_batch._cholmod is not None
)
