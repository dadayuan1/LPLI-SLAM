"""Registration must remove a common rigid transform but must never estimate scale."""
import csv
from pathlib import Path
import sys
import tempfile
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from compare_poses import compare, FIELDS
with tempfile.TemporaryDirectory() as folder:
    a, b, c = [Path(folder)/name for name in ("old", "new", "truth")]
    t = np.arange(71, dtype=np.int64)*100000000 + 1600000000000000000
    x = np.linspace(0, 2*np.pi, len(t))
    p = np.column_stack((np.cos(x), np.sin(x), x*.3))
    q = Rotation.from_rotvec(p*.2)
    r = Rotation.from_rotvec([.3, -.2, 1.4])
    def save(path, stamps, xyz, quat):
        with path.open("w") as stream:
            out = csv.writer(stream)
            out.writerow(["stamp_ns", *FIELDS])
            out.writerows((ns, *point, *v) for ns, point, v in zip(stamps, xyz, quat.as_quat()))
    save(a, t, p, q)
    save(c, t, p, q)
    save(b, t, r.apply(p)+[1.,2.,3.], r*q)
    result = compare(a, b, c)
    assert result["candidate"]["rpe_5s_pairs"] == 21
    assert max(map(abs, result["delta"].values())) < 1e-8
    save(b, t, p*1.1, q)
    assert compare(a, b, c)["delta"]["se3_cm"] > 9.
    for invalid in (t+1, t[:-1], np.zeros_like(t)):
        save(b, invalid, p, q)
        try:
            compare(a, b, c)
        except ValueError:
            continue
        raise AssertionError("invalid times accepted")
print("Passed pose comparison tests")
