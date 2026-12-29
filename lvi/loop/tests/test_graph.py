import numpy as np
from scipy.spatial.transform import Rotation

from lvi_loop.pose_graph import Edge, PoseGraph, blocks


def pose(p, r):
    t = np.eye(4)
    t[:3, 3] = p
    t[:3, :3] = Rotation.from_rotvec(r).as_matrix()
    return t


a = pose([1, 2, 3], [0.1, 0.2, -0.3])
b = pose([-0.1, 0.4, 1], [0.4, -0.2, 0.2])
z = pose([0.4, 0.3, 0.2], [0.1, 0.2, 0.1])
e = Edge(0, 1, z, 0.1, 0.2)
v, I, J = blocks(e, a, b)


def increment(x, dx):
    y = x.copy()
    y[:3, 3] += dx[:3]
    y[:3, :3] = y[:3, :3] @ Rotation.from_rotvec(dx[3:]).as_matrix()
    return y


for k in range(6):
    d = np.eye(6)[k] * 1e-7
    np.testing.assert_allclose(
        (blocks(e, increment(a, d), b)[0] - v) / 1e-7, I[:, k], rtol=1e-5, atol=2e-6
    )
    np.testing.assert_allclose(
        (blocks(e, a, increment(b, d))[0] - v) / 1e-7, J[:, k], rtol=1e-5, atol=2e-6
    )
g = PoseGraph()
for n in range(32):
    u = 2 * np.pi * n / 31
    g.add_pose(
        pose([3 * (np.cos(u) - 1) + 0.2 * n / 31, 3 * np.sin(u), 0], [0, 0, 0.1 * np.sin(u)])
    )
np.testing.assert_allclose(g.map_from_odom(), np.eye(4), atol=1e-10)
assert g.add_loop(0, 31, np.eye(4), 0.005)["accepted"]
assert np.linalg.norm(g.world[-1][:3, 3]) < 0.09
before = g.map_from_odom().copy()
bad = pose([12, 15, 8], [0, 0, 1.3])
assert not g.add_loop(0, 31, bad, 0.001)["accepted"]
np.testing.assert_allclose(g.map_from_odom(), before)
print(
    "6 pose Jacobian directions for each node, gauge, closing drift, rejecting conflicting constraint passed"
)
from lvi_loop.pose_graph import SignificantLoopGraph

for drift, expected in ((0.03, False), (0.24, True)):
    cautious = SignificantLoopGraph()
    for n in range(32):
        u = 2 * np.pi * n / 31
        cautious.add_pose(pose([3 * (np.cos(u) - 1) + drift * n / 31, 3 * np.sin(u), 0], [0, 0, 0]))
    decision = cautious.add_confirmed(0, 31, np.eye(4), 0.005)
    assert decision["accepted"] == expected
    if not expected:
        np.testing.assert_allclose(cautious.map_from_odom(), np.eye(4), atol=1e-12)
