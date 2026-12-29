from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from lvi_loop.laser.registration import index


def check_neighbors():
    rng = np.random.default_rng(123)
    count = 0
    for n in [1, 2, 5, 8, 16, 17, 33, 64, 1025, 3768, 6253]:
        a = rng.normal(size=(n, 3))
        if n > 8:
            a[:4] = a[4:8]
        a[0] = [0, 0, 0]
        m = SimpleNamespace(planes=a, normals=a, tree=cKDTree(a))
        x = np.vstack([rng.normal(size=(685, 3)), a, [0.125, 0, 0]])
        for r in [0.125, 0.25, 0.65, 0.85]:
            d, i = m.tree.query(x, distance_upper_bound=r)
            j = index(m).query(x, r)
            np.testing.assert_array_equal(np.where(np.isfinite(d), i, -1), j)
            count += len(i)
    print("PASS exact 1NN (incl. duplicates and open boundary)", count)


check_neighbors()
