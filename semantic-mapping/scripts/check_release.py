"""Check the tracked source set, run data-free tests, and inspect clean distributions."""
import ast
from email.parser import BytesParser
from hashlib import sha256
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("__init__ __main__ annotate association automatic cache demo encoders frontend geometry "
           "mapper masks products sam_worker viewer vlm")
TESTS = "annotate association automatic encoders geometry pipeline sam_worker viewer vlm"
PACKAGE = {f"semantic_mapping/{name}.py" for name in MODULES.split()}
NOTICES = {"LICENSE", "NOTICE", "THIRD_PARTY.md"}
SOURCE = PACKAGE | NOTICES | {f"tests/test_{name}.py" for name in TESTS.split()} | {
    ".gitignore", "CHANGELOG.md", "CONTRIBUTING.md",
    "MANIFEST.in", "README.md", "docs/automatic.md", "docs/encoders.md", "docs/geometry.md", "docs/pipeline.md",
    "examples/offline.sh", "pyproject.toml", "requirements-lab.txt", "requirements/build.txt",
    "requirements/linux-cp310.txt", "scripts/check_release.py",
}
SECRET = re.compile(
    r"(?i)(?:/(?:home|Users|root|mnt|media|tmp)/[^/\s]+/|[A-Z]:\\Users\\|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|(?:gh[pousr]_|github_pat_|sk-|hf_)[A-Za-z0-9_-]{20,}|"
    r"(?:api[_-]?key|password|access[_-]?token)\s*[:=]\s*[^\s]{8,})"
)
BLOCKED = {"ultralytics", "torchvision", "sam2"}
ENV = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PIP_NO_INDEX": "1",
       "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_NO_CACHE_DIR": "1"}
ENV.pop("PYTHONPATH", None)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def source_check():
    if (ROOT / ".git").exists() or (ROOT.parent / ".git").exists():
        raw = subprocess.check_output(["git", "ls-files", "-z", "--", "."], cwd=ROOT)
        files = {os.fsdecode(name) for name in raw.split(b"\0") if name}
    else:
        generated = {".venv", "build", "dist", ".pytest_cache", "runs",
                     "__pycache__", "lvi_semantic_mapping.egg-info"}
        files = set()
        for root, dirs, names in os.walk(ROOT):
            for d in list(dirs):
                path = Path(root, d)
                if path.is_symlink():
                    raise ValueError(f"symlink: {path.name}")
                if d in generated:
                    dirs.remove(d)
            files.update(Path(root, name).relative_to(ROOT).as_posix() for name in names)
    check(files == SOURCE, f"review files outside or missing from source inventory: {files ^ SOURCE}")
    for name in SOURCE:
        path = ROOT / name
        check(path.is_file() and not path.is_symlink() and path.resolve() == path, name)
        text = path.read_text(encoding="utf-8")
        check("\0" not in text and not SECRET.search(text), f"private or binary content: {name}")
        if name.endswith(".py"):
            for n in ast.walk(ast.parse(text)):
                if isinstance(n, ast.ImportFrom):
                    imports = [n.module or ""]
                elif isinstance(n, ast.Import):
                    imports = [item.name for item in n.names]
                else:
                    continue
                blocked = BLOCKED - {"sam2"} if name == "semantic_mapping/sam_worker.py" else BLOCKED
                check(not {m.split(".")[0] for m in imports} & blocked, name)
        if name.endswith(".md"):
            for target in re.findall(r"\]\(([^)]+)\)", text):
                if target.startswith(("https://", "#")):
                    continue
                link = (path.parent / target.split("#")[0]).resolve()
                check(link.is_relative_to(ROOT) and link.exists(), f"invalid link: {name} {target}")
    check("LPLI-SLAM Noncommercial Research License 1.0" in (ROOT / "LICENSE").read_text(), "missing project license")
    print(f"Verified {len(files)} source files", flush=True)


def inspect_wheel(wheel):
    with ZipFile(wheel) as archive:
        names = set(archive.namelist())
        check(len(names) == len(archive.namelist()), "duplicate wheel path")
        info, = [n for n in names if n.endswith(".dist-info/METADATA")]
        prefix = info.removesuffix("METADATA")
        allowed = PACKAGE | {prefix + "licenses/" + n for n in NOTICES}
        allowed |= {prefix + n for n in ("METADATA", "WHEEL", "entry_points.txt",
                                         "top_level.txt", "RECORD")}
        check(names == allowed, f"unexpected wheel contents: {names ^ allowed}")
        meta = BytesParser().parsebytes(archive.read(info))
        check(meta["License-Expression"] == "LicenseRef-LPLI-SLAM-Research", "license mismatch")
        check(set(meta.get_all("License-File", [])) == NOTICES, "missing license files")
        check(meta.get_all("Provides-Extra") == ["text"], "unexpected extras")
        dependencies = {re.split(r"[<=>;~ !]", req)[0].lower()
                        for req in meta.get_all("Requires-Dist", [])}
        check(dependencies == {"numpy", "scipy", "opencv-python", "torch", "transformers",
                               "tokenizers", "safetensors"}, "review dependency changes")
        for path in NOTICES | PACKAGE:
            key = prefix + "licenses/" + path if path in NOTICES else path
            check(archive.read(key) == (ROOT / path).read_bytes(), path)


def inspect_sdist(sdist):
    with tarfile.open(sdist) as archive:
        names = set()
        for member in archive:
            check(member.isdir() or member.isfile(), member.name)
            if member.isdir():
                continue
            top, name = member.name.split("/", 1)
            check(top == sdist.name.removesuffix(".tar.gz") and name not in names, member.name)
            names.add(name)
            if name in SOURCE:
                check(archive.extractfile(member).read() == (ROOT / name).read_bytes(), name)
                continue
            generated = {"PKG-INFO", "setup.cfg"} | {
                "lvi_semantic_mapping.egg-info/" + f for f in (
                    "PKG-INFO", "SOURCES.txt", "dependency_links.txt", "entry_points.txt",
                    "requires.txt", "top_level.txt")}
            check(name in generated, f"unexpected source archive member: {name}")
        check(SOURCE <= names, f"missing source archive files: {SOURCE - names}")


def run(cwd, *args):
    subprocess.run([sys.executable, *args], cwd=cwd, env=ENV, check=True)


def main():
    source_check()
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        tree, output = base / "src", base / "artifacts"
        output.mkdir()
        for name in SOURCE:
            dst = tree / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, dst)
        run(tree, "-Werror", "-m", "unittest", "discover", "-s", "tests")
        run(tree, "-c", "from setuptools import build_meta as b; "
                        "b.build_sdist('../artifacts'); b.build_wheel('../artifacts')")
        wheel, = output.glob("*.whl")
        sdist, = output.glob("*.tar.gz")
        inspect_wheel(wheel)
        inspect_sdist(sdist)
        local = base / "installed"
        run(base, "-m", "pip", "install", "--no-deps", "--no-index",
            "--target", str(local), str(wheel))
        run(local, "-m", "semantic_mapping", "demo", "--out", "../demo")
        run(local, "-m", "semantic_mapping", "build", "--cache", "../demo/cache",
            "--out", "../again")
        run(local, "-m", "semantic_mapping", "verify", "--map", "../again",
            "--reference", "../demo/map")
        for path in (wheel, sdist):
            print(sha256(path.read_bytes()).hexdigest(), path.name)
        print("PASS: source, tests, wheel, sdist, installed CLI and offline replay")


if __name__ == "__main__":
    main()
