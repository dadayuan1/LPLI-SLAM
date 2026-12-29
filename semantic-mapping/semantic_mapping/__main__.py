"""Build and inspect offline instance maps."""
import argparse
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import zipfile


def parser():
    from .automatic import add_command

    root = argparse.ArgumentParser(prog="semantic-mapping", description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)

    def command(name, help_text, *paths):
        item = sub.add_parser(name, help=help_text)
        for path in paths:
            item.add_argument("--" + path, type=Path, required=True)
        return item

    add_command(command)
    sheet = command("annotate", "make a numbered image and annotation template",
                    "image", "masks", "out")
    sheet.add_argument("--kf", required=True, type=int)
    sheet.add_argument("--stamp-ns", required=True, type=int)
    sheet.add_argument("--map-id", default=0, type=int)
    p = command("prepare", "project LAB scans and seal the observation cache",
                "frames", "keyframes", "states", "calibration", "bag", "masks", "annotations", "out")
    p.add_argument("--map-id", type=int, default=0)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--vectors", type=Path, help="directory of per-frame NPZ files")
    source.add_argument("--model", type=Path, help="local text model directory")
    b = command("build", "associate a complete cache into a new map", "cache", "out")
    b.add_argument("--policy", choices=["three", "legacy"], default="three")
    b.add_argument("--legacy-cache", action="store_true", help="allow trusted pre-manifest data")
    command("verify-cache", "compare prepared observations", "cache", "reference")
    command("verify", "compare events, candidates, summary and voxel arrays", "map", "reference")
    command("export", "write a colored ASCII PLY", "map", "out")
    viewer = command("view", "write an offline interactive HTML file", "map", "out")
    viewer.add_argument("--notes", type=Path, help="optional review bound to this map")
    command("demo", "build a self-contained synthetic example", "out")
    return root


def run(args):
    opts = vars(args).copy()
    command = opts.pop("command")
    if command == "auto":
        from .automatic import run_auto
        return run_auto(args)
    if "out" in opts and (args.out.exists() or args.out.is_symlink()):
        raise FileExistsError(f"choose a new output path: {args.out}")
    if command == "annotate":
        from .annotate import write_sheet
        return dict(template=str(write_sheet(args.image, args.masks, args.kf, args.out,
                                             stamp_ns=args.stamp_ns, map_id=args.map_id)))
    if command in ("prepare", "demo"):
        import cv2
        # OpenCV worker count can affect floating-point boundary tie-breaking.
        cv2.setNumThreads(1)
        if command == "prepare":
            from .frontend import prepare
            return dict(frames=prepare(**opts))
        from .demo import demo
        return demo(args.out)
    if command == "view":
        from .viewer import write_viewer
        write_viewer(args.map, args.out, notes=args.notes)
        return dict(viewer=str(args.out))
    from .products import build, export_ply, verify
    if command == "build":
        from .association import DEFAULT, LEGACY
        return build(args.cache, args.out, DEFAULT if args.policy == "three" else LEGACY,
                     allow_unsealed=args.legacy_cache)
    if command == "verify-cache":
        from .products import verify_cache
        return verify_cache(args.cache, args.reference)
    if command == "verify":
        return verify(args.map, args.reference)
    if command == "export":
        return dict(vertices=export_ply(args.map, args.out))
    raise ValueError(command)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        print(json.dumps(run(args), ensure_ascii=False, indent=2))
    except (ValueError, KeyError, TypeError, OSError, sqlite3.Error, zipfile.BadZipFile,
            RuntimeError, ImportError, subprocess.TimeoutExpired) as exc:
        print(f"semantic-mapping: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
