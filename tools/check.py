"""Check the four LPLI-SLAM modules using isolated Python environments."""
import argparse
import ast
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
# Pin each reviewed diagram and dataset adaptation. Never allow a whole extension.
MEDIA = {
    "docs/figures/ros2-pipeline.svg": "094844bfc123a5c8a0ad04bd02a04f86c4cadfd2b381806b70c44b67711c9252",
    "docs/figures/lab-survey-2.png": "ec23032787dcc3158f02e8973a20a31b09d8f33a1f365bddf39c16cd9019bc0c",
    "docs/figures/lab-survey-2-detail.png": "8e40c313c0af381fc8f78c61407220433cb359be08ce4595769dfe6d6e0c30a1",
    "docs/figures/oxford-christ-church-05.png": "08b7b339829e52ce25914031701e1a02ed938e71ccd2cff4358e428ee2cc0879",
    "docs/figures/oxford-christ-church-05-detail.png": "0eacc4fe5392bb284e50525595cfb33a63c9a63da3037673415289b9f085037d",
    "docs/demo/lab-survey-2.jpg": "a56ada03c9afbba57db4ca75d671d2e0bed93de7a4c01d6079158af9bbd5bb6b",
    "docs/demo/lab-survey-2.mp4": "fcc34e7526df695f92a47e6031bcda2be1540bcebcc283f5296b9f72680b3f90",
}
SHARED = {
    *MEDIA, "docs/demo/index.html", "docs/demo/README.md", "docs/lab.md", "docs/quickstart.md",
    "tools/demo_room.py", "tools/quickstart.sh",
    ".github/workflows/checks.yml", ".gitignore", "README.md", "CONTRIBUTING.md",
    "LICENSE", "THIRD_PARTY.md", "docs/handoff.md", "docs/results.md", "docs/wire.md",
    "tools/check.py", "tools/export_semantic_inputs.py", "tests/test_handoff.py",
}
ONLINE = {
    "README.md", "run.sh", "viewer.html", "cloud.py", "stream.py", "scan_log.py", "blocks.py",
    "draw.cpp", "draw_api.py", "paint.cpp", "paint_api.py", "ring.cpp", "export.py",
    "tests/test_draw.py", "tests/test_paint.py", "tests/test_stream.py", "tests/test_export.py",
}
NERF = {
    "README.md", "THIRD_PARTY.md", "requirements.txt", "tests/__init__.py", "tests/test_nerf.py",
    "nerf_mapping/__init__.py", "nerf_mapping/__main__.py", "nerf_mapping/data.py",
    "nerf_mapping/engine.py", "nerf_mapping/field.py", "nerf_mapping/rendering.py",
    "nerf_mapping/surface.py", "nerf_mapping/plan.py", "nerf_mapping/sampling.py",
    "tests/test_sampling.py", "docs/full-pixel.md",
}
# The two existing module-specific checks additionally enforce their source locks.
INVENTORY = (SHARED | {"online-mapping/" + name for name in ONLINE}
             | {"nerf-mapping/" + name for name in NERF})
SECRET = re.compile(
    r"(?i)(?:/(?:home|Users|root|mnt|media|run/user)/|/(?:tmp)/[^/\s]+/|[a-z]:[\\/]Users[\\/]|"
    r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----|(?:gh[pousr]_|github_pat_|sk-|hf_)[\w-]{20,}|"
    r"AKIA[A-Z0-9]{16}|://[^/\s:]+:[^/\s]+@|"
    r"\b(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b|"
    r"""\b(?:api[_-]?key|passwd|password|access[_-]?token|client[_-]?secret)\b['"]?\s*[:=]\s*['"]?[^\s'"]{8,})"""
)
PRIVATE_EXT = {
    ".bag", ".db3", ".mcap", ".pcd", ".ply", ".tum", ".npy", ".npz", ".csv",
    ".ckpt", ".pt", ".pth", ".onnx", ".safetensors", ".bin", ".glb", ".obj",
    ".png", ".jpg", ".jpeg", ".mp4", ".log", ".zip", ".gz", ".whl", ".so",
    ".pem", ".key", ".token", ".pyc", ".o", ".a", ".raw", ".u8", ".f32", ".db",
    ".sqlite", ".sqlite3", ".webp", ".jsonl", ".part", ".partial",
}


def inventory():
    files = set()
    if (ROOT / ".git").exists():
        index = subprocess.check_output(["git", "ls-files", "--stage", "-z"], cwd=ROOT)
        for record in index.split(b"\0"):
            if not record:
                continue
            meta, name = record.split(b"\t", 1)
            mode, _, stage = meta.split()
            if mode not in (b"100644", b"100755") or stage != b"0":
                raise ValueError("links, submodules and unresolved conflicts are not supported")
            files.add(os.fsdecode(name))
    else:
        for path in ROOT.rglob("*"):
            if path.is_symlink():
                raise ValueError(f"unexpected link in archive: {path.relative_to(ROOT)}")
            if path.is_file() and "__pycache__" not in path.parts:
                files.add(path.relative_to(ROOT).as_posix())
    return files


def check_layout():
    files = inventory()
    controlled = {name for name in files if not name.startswith(("lvi/", "semantic-mapping/"))}
    if controlled != INVENTORY:
        raise ValueError(f"review the repository inventory: {sorted(controlled ^ INVENTORY)}")
    for name in sorted(files):
        path = ROOT / name
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"missing or linked source: {name}")
        if name in MEDIA:
            if (path.stat().st_size > 10 * 1024**2
                    or hashlib.sha256(path.read_bytes()).hexdigest() != MEDIA[name]):
                raise ValueError(f"unreviewed media: {name}")
            continue
        if (path.stat().st_size > 1024**2 or path.suffix.lower() in PRIVATE_EXT
                or path.name.lower().startswith(("orbvoc.", ".env"))):
            raise ValueError(f"asset, key or oversized file: {name}")
        # Check the entire tracked tree, including both offline modules. Avoid
        # printing any matched text, even when running on a public CI runner.
        data = path.read_text(encoding="utf-8")
        if "\0" in data or SECRET.search(data):
            raise ValueError(f"private or binary content: {name}")
        if name.endswith(".py"):
            ast.parse(data, filename=name)
        if name == "docs/demo/index.html":
            for target in re.findall(r'(?:href|poster|src)="([^"]+)"', data):
                if not target.startswith("https://") and "docs/demo/" + target not in files:
                    raise ValueError(f"invalid demo reference: {target}")
        if name.endswith(".md"):
            for target in re.findall(r"\]\(([^)]+)\)", data):
                if target.startswith(("https://", "http://", "#")):
                    continue
                link = (path.parent / target.split("#")[0]).resolve()
                if not link.is_relative_to(ROOT) or not link.exists():
                    raise ValueError(f"invalid link in {name}: {target}")
                if link.is_file() and link.relative_to(ROOT).as_posix() not in files:
                    raise ValueError(f"link to file outside source inventory in {name}: {target}")
    subprocess.run([sys.executable, "-B", str(ROOT / "lvi/scripts/notices.py")], check=True)
    print(f"Checked layout, Python syntax, local links and sensitive content ({len(files)} files)",
          flush=True)


def run(*cmd, env, cwd=ROOT):
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def interpreter(env, variable, fallback=sys.executable):
    python = shutil.which(env.get(variable) or fallback)
    if not python:
        raise ValueError(f"set {variable} to a Python executable")
    # Keep a virtual environment's bin/ path when the interpreter is a symlink.
    return str(Path(python).absolute())


def lvi(env):
    python = interpreter(env, "LVI_PYTHON", "python3")
    if not Path(python).samefile(Path(python).with_name("python3")):
        raise ValueError("set LVI_PYTHON to the localization environment's bin/python3")
    env = {**env, "PATH": str(Path(python).parent) + os.pathsep + env["PATH"]}
    run("bash", "lvi/scripts/check.sh", env=env)
    with TemporaryDirectory(prefix="lvi-ctest-") as build:
        run("cmake", "-S", "lvi/loop", "-B", build, "-DLVI_BACKEND=ON",
            f"-DPython3_EXECUTABLE={python}", env=env)
        run("cmake", "--build", build, "-j2", env=env)
        run("ctest", "--test-dir", build, "--output-on-failure", env=env)


def online(env):
    python = interpreter(env, "ONLINE_PYTHON", env.get("SEMANTIC_PYTHON") or sys.executable)
    run("bash", "-n", "online-mapping/run.sh", env=env)
    run(python, "-B", "-m", "unittest", "discover", "-s", "tests", "-v",
        cwd=ROOT / "online-mapping", env=env)


def semantic(env):
    python = interpreter(env, "SEMANTIC_PYTHON")
    run(python, "-B", "semantic-mapping/scripts/check_release.py", env=env)
    run(python, "-B", "-m", "unittest", "discover", "-s", "tests", "-v", env=env)


def nerf_plan(env):
    """Check full-pass accounting and ray generation without fitting a field."""
    python = interpreter(env, "NERF_PYTHON")
    run(python, "-B", "-m", "unittest", "tests.test_sampling", "-v",
        cwd=ROOT / "nerf-mapping", env=env)


def nerf(env):
    python = interpreter(env, "NERF_PYTHON")
    # The standalone data tests can run without PyTorch. The release check must
    # exercise training, checkpoint reload, novel-view rendering and extraction.
    run(python, "-B", "-c", "import torch, numpy, cv2", env=env)
    run(python, "-B", "-m", "unittest", "discover", "-s", "tests", "-v",
        cwd=ROOT / "nerf-mapping", env=env)


def main():
    checks = {"lvi": lvi, "online": online, "semantic": semantic, "nerf": nerf}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", nargs="?", choices=("all", "layout", "nerf-plan", *checks), default="all")
    part = parser.parse_args().part
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONOPTIMIZE="0")
    env.pop("PYTHONPATH", None)
    check_layout()
    if part == "nerf-plan":
        return nerf_plan(env)
    for name, check in checks.items():
        if part in (name, "all"):
            check(env)


if __name__ == "__main__":
    main()
