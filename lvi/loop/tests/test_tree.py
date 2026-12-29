"""Optional protocol test with an externally supplied scan_five implementation."""

import os
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from lvi_loop.direct import Endpoint

with TemporaryDirectory() as folder:
    path = folder + "/tree.sock"
    with subprocess.Popen(
        [os.environ["LVI_TREE_FIXTURE"]],
        cwd=folder,
        stdin=subprocess.PIPE,
        env=dict(os.environ, LVI_FRONT_TREE_SOCKET=path),
    ) as proc:
        try:
            ep = Endpoint(path)
            t, points = ep.scan(123456)
            np.testing.assert_array_equal(t, np.eye(4))
            assert len(points) == 2601
            x = points[500:2100].copy()
            x[:, 2] += 0.02
            coeff = ep.query(x)
            np.testing.assert_allclose(
                coeff[:, :4], np.tile([0.0, 0.0, -1.0, 2.0], (len(x), 1)), atol=1.0e-4
            )
            np.testing.assert_array_equal(coeff, ep.query(x, True))
            ep.sock.close()
        finally:
            proc.communicate(b"\n", timeout=8)
        assert proc.returncode == 0
print("PASS external scan_five with 1600 plane queries and reuse")
