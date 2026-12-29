"""Exercise license checks without a network, calibration or external sources."""
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from notices import verify_sources, verify_workspace


class TestSources(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.tree = Path(work.name)
        index = "docs/notices.json"
        policy = json.loads((ROOT / index).read_text())
        for name in [index, *policy["files"], *(f"src/{p}/package.xml" for p in policy["ros"])]:
            (self.tree / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, self.tree / name)
        verify_sources(self.tree)

    def test_missing_interface_grant(self):
        (self.tree / "src/interfaces/LICENSE").unlink()
        with self.assertRaisesRegex(ValueError, "Missing or changed"):
            verify_sources(self.tree)

    def test_replaced_assembly_dependency(self):
        lock = self.tree / "sources.lock.json"
        lock.write_text(lock.read_text().replace("ORB_SLAM2/", "another/"))
        with self.assertRaisesRegex(ValueError, "sources.lock.json"):
            verify_sources(self.tree)

    def test_local_copy_cannot_replace_its_own_license_policy(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        local = shutil.copytree(self.tree, Path(work.name) / "assembled")
        (local / "docs/notices.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "notices.json"):
            verify_workspace(local, self.tree)

    def test_missing_upstream_record(self):
        path = self.tree / "docs/upstream.json"
        records = json.loads(path.read_text())
        records["files"].popitem()
        path.write_text(json.dumps(records))
        with self.assertRaisesRegex(ValueError, "upstream.json"):
            verify_sources(self.tree)

    def test_wrong_package_scope(self):
        path = self.tree / "src/fast_lio/package.xml"
        path.write_text(path.read_text().replace("GPL-2.0-only", "BSD-3-Clause"))
        with self.assertRaisesRegex(ValueError, "Package license changed"):
            verify_sources(self.tree)


if __name__ == "__main__":
    unittest.main()
