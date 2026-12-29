"""Check notice integrity and the upstream basis of the local build, offline."""
import argparse
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
TREE = Path("src/fast_lio/include/ikd-Tree")
BOW = Path("src/orb/Thirdparty/DBoW2")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify_file(path, expected):
    if path.is_symlink() or not path.is_file() or digest(path.read_bytes()) != expected:
        raise ValueError(f"Missing or changed file: {path.name}")


def verify_sources(root):
    policy = json.loads((root / "docs/notices.json").read_text())
    for path, expected in policy["files"].items():
        verify_file(root / path, expected)
    for package, licenses in policy["ros"].items():
        xml = ElementTree.parse(root / "src" / package / "package.xml")
        if [tag.text for tag in xml.findall("license")] != licenses:
            raise ValueError(f"Package license changed: {package}")
    lock = json.loads((root / "sources.lock.json").read_text())
    if len(lock) != 19:
        raise ValueError("Unexpected dependency set")
    if lock[str(TREE / "LICENSE")]["sha256"] != policy["files"]["src/fast_lio/LICENSE"]:
        raise ValueError("The tree license differs from the reviewed GPL text")
    for name, item in lock.items():
        if name.startswith(str(TREE) + "/"):
            upstream = "ikd-Tree"
        elif name.startswith(str(BOW) + "/"):
            upstream = "ORB_SLAM3" if Path(name).name in policy["boost_headers"] else "ORB_SLAM2"
        else:
            raise ValueError("Unexpected local assembly path")
        if not item["url"].startswith(policy["origins"][upstream] + "/"):
            raise ValueError(f"Unreviewed dependency origin: {name}")
    return policy, lock


def verify_workspace(workspace, source=ROOT):
    policy, lock = verify_sources(source)
    # Compare against the distributed manifest before trusting a local copy.
    verify_file(workspace / "docs/notices.json", digest((source / "docs/notices.json").read_bytes()))
    verify_sources(workspace)
    for name, item in lock.items():
        verify_file(workspace / name, item["sha256"])
    destination = workspace / "src/fast_lio/mapping_tree/include/ikd-Tree"
    for name, expected in json.loads((source / "loop/adapters/ikd/sha256.json").read_text()).items():
        verify_file(destination / name, expected)
    verify_file(destination / "LICENSE", policy["files"]["src/fast_lio/LICENSE"])
    # ORB3 supplies exactly two Boost-serialization additions per header. Their
    # verified byte hashes are in sources.lock.json. Compare the untouched
    # portions with the header blobs shipped beside the ORB2 license.
    for name, info in policy["boost_headers"].items():
        lines = (workspace / BOW / "DBoW2" / name).read_bytes().splitlines(keepends=True)
        for begin, end in reversed(info["added_ranges"]):
            del lines[begin:end]
        if digest(b"".join(lines)) != info["orb2_sha256"]:
            raise ValueError(f"Unverified DBoW2 header changes: {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assembled", type=Path, help="Verify an assembled lvi-local directory")
    args = parser.parse_args()
    if args.assembled:
        verify_workspace(args.assembled)
        print("Checked both external notices, the modified tree and Boost additions")
    else:
        verify_sources(ROOT)
        print("Checked embedded notices, ROS package licenses and locked origins")
