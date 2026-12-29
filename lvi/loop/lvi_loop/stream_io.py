import json

import numpy as np
from scipy.spatial.transform import Rotation

FIELDS = "px py pz qx qy qz qw".split()


def pack(t):
    return [*t[:3, 3], *Rotation.from_matrix(t[:3, :3]).as_quat()]


def save_json(f, row):
    def finite(v):
        if isinstance(v, (float, np.floating)) and not np.isfinite(v):
            return None
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, np.ndarray):
            return v.tolist()
        return v

    f.write(json.dumps({k: finite(v) for k, v in row.items()}, allow_nan=False) + "\n")
