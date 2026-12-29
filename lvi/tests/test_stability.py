"""Audit acceptance checks without invoking ROS or requiring a recorded trajectory."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from verify_run import check_policy, verify_ba, visual_gap


def rejects(reason, func, *args):
    try:
        func(*args)
    except ValueError as e:
        assert str(e) == reason
    else:
        raise AssertionError(reason)


native = [dict(raw=i, stamp_ns=10*i) for i in range(4, 12)]
residuals = [dict(stamp_ns=i*10, visual_points=int(i == 5), visual_lines=int(i == 8))
             for i in range(4, 12)]
# A bridge scan must not split an exposure-only gap.
residuals.insert(6, dict(stamp_ns=95, visual_points=1, visual_lines=0))
report = visual_gap(native, residuals)
assert report == dict(first_visual_raw=5, gap_start_raw=9, longest_visual_gap=3)
check_policy(report, 3)
rejects('Visual gap exceeds requested limit', check_policy, report, 2)
rejects('Expected a committed loop', check_policy, report, None, True)
check_policy(dict(report, epochs=1), 3, True)
with TemporaryDirectory() as tmp:
    root = Path(tmp)
    cfg = dict(profile='lab', joint_ba={'enabled': False}, feedback=False)
    effective = dict(feedback=False, joint_solver=False, metric_solver=False,
                     reference=False, output_correction=False)
    path = root/'effective_ba.json'
    path.write_text(json.dumps(effective))
    verify_ba(root, cfg)
    for key in effective:
        path.write_text(json.dumps(dict(effective, **{key: True})))
        rejects('BA mode mismatch', verify_ba, root, cfg)
    path.write_text(json.dumps(effective))
    (root/'realtime_states.csv').touch()
    rejects('Unexpected BA output', verify_ba, root, cfg)
print('PASS exposure gaps, revisit policy and BA isolation')
