"""Test the production output checker against an actual sidecar commit and corruptions."""
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory

repo = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(repo/"loop"), str(repo/"scripts")]
from tests.ros_smoke import smoke
from verify_run import verify_loop, rows
from prepare import loop_config

source = sys.argv[1]
site = {"native": "indoor02", "local_ba": "lab"}[source]
cfg = loop_config(site, source == "local_ba")
cfg.update(feedback=False, joint_ba={"enabled": source == "local_ba"})

with TemporaryDirectory() as tmp, socket.socket(socket.AF_UNIX) as listener:
    root = Path(tmp)
    smoke(root, listener, source)
    local = list(rows(root/"native_states.csv"))
    summary = dict(keyframes=len(local))
    verify_loop(root, cfg, local, summary)
    assert summary["epochs"] == summary["guard_epochs"] == 1
    assert summary["registrations"] >= 2 and summary["tree_queries"] > 0

    def reject(reason):
        try:
            verify_loop(root, cfg, local, summary)
        except ValueError as exc:
            assert str(exc) == reason, exc
        else:
            raise AssertionError(reason)

    cfg["feedback"] = True
    reject("Loop isolation")
    cfg["feedback"] = False
    for name, reason in [("loop/events.jsonl", "Loop event sequence"),
                         ("data/loop_retired_ids.csv", "MP stage mismatch"),
                         ("loop/bow_export.csv", "BoW export incomplete")]:
        path = root/name
        original = path.read_bytes()
        path.write_bytes(b"")
        reject(reason)
        path.write_bytes(original)
    bow = root/"loop/bow_export.csv"
    old = bow.read_bytes()
    bow.write_bytes(old + old.splitlines(keepends=True)[1])
    reject("BoW export incomplete")
    bow.write_bytes(old)
    jobs = root/"loop/jobs.jsonl"
    old = jobs.read_bytes()
    jobs.write_bytes(b"")
    reject("Incomplete loop jobs")
    jobs.write_bytes(old)
    print("PASS", source, "commit, feedback rejection, missing event, retirement and BoW rejection")
