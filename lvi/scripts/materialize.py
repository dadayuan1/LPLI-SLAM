"""Expand locked dependencies into a NEW local tree. Never change the checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import urllib.request

from notices import verify_sources, verify_workspace

ROOT = Path(__file__).resolve().parents[1]


def source(entry, name, mirror):
    if mirror:
        blob = (mirror/name).read_bytes()
    else:
        url = entry["url"]
        if not url.startswith("https://raw.githubusercontent.com/"):
            raise ValueError("Unexpected download host")
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=30) as reply:
                    blob = reply.read(1024*1024)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(1+attempt)
    if hashlib.sha256(blob).hexdigest() != entry["sha256"]:
        raise ValueError(f"Source digest mismatch: {name}")
    return blob


def verify_tree(tree):
    expected = json.loads((tree/"loop/adapters/ikd/sha256.json").read_text())
    for name, digest in expected.items():
        path = tree/"src/fast_lio/mapping_tree/include/ikd-Tree"/name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Mapping tree digest mismatch: {name}")


def edit_lines(original, changes):
    """Apply nonoverlapping edits. Both offsets and line references are zero-based."""
    lines = original.splitlines(keepends=True)
    cursor = 0
    output = []
    for change in changes:
        start, count, insert = (change[k] for k in ("start", "remove", "insert"))
        if (type(start) is not int or type(count) is not int or count < 0
                or not cursor <= start <= start + count <= len(lines) or not isinstance(insert, list)):
            raise ValueError("Invalid or overlapping mapping tree edit")
        output.extend(lines[cursor:start])
        for line in insert:
            if type(line) is int and 0 <= line < len(lines):
                output.append(lines[line])
            elif isinstance(line, str) and "\n" not in line and "\r" not in line:
                output.append(line.encode() + b"\n")
            else:
                raise ValueError("Invalid mapping tree line")
        cursor = start + count
    return b"".join(output + lines[cursor:])


def adapt_tree(tree):
    folder = tree/"src/fast_lio"
    target = folder/"mapping_tree/include/ikd-Tree"
    target.mkdir(parents=True)
    delta = tree/"loop/adapters/ikd"
    edits = json.loads((delta/"edits.json").read_text())
    if set(edits) != {"ikd_Tree.cpp", "ikd_Tree.h"}:
        raise ValueError("Unexpected mapping tree source list")
    for name, changes in edits.items():
        original = (folder/"include/ikd-Tree"/name).read_bytes()
        (target/name).write_bytes(edit_lines(original, changes))
    # Preserve the GPL text beside both the downloaded and the modified tree.
    shutil.copyfile(folder/"include/ikd-Tree/LICENSE", target/"LICENSE")
    shutil.copyfile(delta/"exact_five.inc", target/"exact_five.inc")
    verify_tree(tree)


def materialize(dest, mirror=None, profiles=None, november=False):
    dest = dest.resolve()
    if dest.exists() or dest.is_relative_to(ROOT):
        raise ValueError("Choose a new directory outside the checkout")
    _, lock = verify_sources(ROOT)
    with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
        tree = Path(staging)/"local"
        shutil.copytree(ROOT, tree, ignore=shutil.ignore_patterns(
            ".git", "build", "install", "runs", "log", "__pycache__", "*.pyc", ".env*"))
        for key, entry in lock.items():
            target = tree/key
            if not target.resolve().is_relative_to(tree/"src"):
                raise ValueError(key)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as output:
                output.write(source(entry, key, mirror))
        adapt_tree(tree)
        verify_workspace(tree)
        if november:
            from november import configure
            configure(tree)
        sites = []
        if profiles:
            from settings import PROFILES, calibration, render, sensor_input
            for site in PROFILES:
                sensor = sensor_input(profiles, site)
                if sensor is None:
                    continue
                path = tree/"config"/"sensors"/(site+".json")
                path.write_text(json.dumps(sensor, indent=2, allow_nan=False)+"\n")
                cfg = Path(staging)/site
                cfg.mkdir()
                render(tree, site, cfg)
                cal, _, _ = calibration(cfg)
                if cal.get("example_only") or cal.get("dataset") == "synthetic":
                    raise ValueError(f"Missing measured calibration: {site}")
                sites.append(site)
            if not sites:
                raise ValueError("No supported sensor files or legacy profiles")
        tree.chmod(0o700)
        tree.rename(dest)
    print(f"Verified {len(lock)} files. Private profiles: {sites}. Workspace: {dest}")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--mirror", type=Path, help="Offline root containing locked src/... paths")
    parser.add_argument("--profiles", type=Path, help="Private sensor JSON files or legacy site folders")
    parser.add_argument("--november", action="store_true",
                        help="Historical exposure benchmark, requires its own clean build")
    options = parser.parse_args()
    materialize(options.dest, options.mirror, options.profiles, options.november)
