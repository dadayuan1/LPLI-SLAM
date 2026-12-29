"""No network or private data. A byte change must invalidate the locked source."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/"scripts"))
from materialize import source, verify_tree

if (root/"src/fast_lio/include/ikd-Tree/ikd_Tree.cpp").exists():
    verify_tree(root)

lock = json.loads((root/"sources.lock.json").read_text())
assert len(lock) == 19
with TemporaryDirectory() as tmp:
    for name, item in lock.items():
        dest = Path(tmp)/name
        assert dest.resolve().is_relative_to(Path(tmp)/"src")
        assert item["url"].startswith("https://raw.githubusercontent.com/")
        if (root/name).exists():
            source(item, name, root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"tampered")
        try:
            source(item, name, Path(tmp))
        except ValueError as exc:
            assert "digest mismatch" in str(exc)
        else:
            raise AssertionError(name)
print("Locked dependencies verified")

from materialize import edit_lines

original = b"a\nb\nc\n"
assert edit_lines(original, [dict(start=1, remove=1, insert=[2, "new"]),
                             dict(start=3, remove=0, insert=[0])]) == b"a\nc\nnew\nc\na\n"
for bad in [dict(start=0, remove=0, insert=[]), dict(start=3, remove=1, insert=[]),
            dict(start=2, remove=0, insert=[-1]), dict(start=3, remove=0, insert=[True]),
            dict(start=1, remove=0, insert=["two\nlines"])]:
    try:
        edit_lines(original, [dict(start=0, remove=1, insert=[]), bad])
    except ValueError:
        continue
    raise AssertionError("Invalid edit accepted")
