import os
from pathlib import Path
from threading import get_native_id, local
from time import monotonic_ns as clock

thread = local()
folder = os.environ.get("LVI_PROBE_DIR")
if folder:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)


def mark(what, v="", at=None):
    if not folder:
        return
    n = clock() if at is None else at
    if not hasattr(thread, "f"):
        thread.f = (folder / f"trace-{os.getpid()}-{get_native_id()}.csv").open(
            "a", buffering=16384
        )
    thread.f.write(f"{n},{what},{v}\n")
    if what in (
        "job_end",
        "publish_map",
        "activate",
        "alias_done",
        "view_switch",
        "first_map",
        "cache_end",
        "flush_end",
    ) or (what == "view_done" and v == ""):
        thread.f.flush()
