"""Serial LAB segmentation, two-image annotation, then offline object mapping."""
import csv
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import select
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import cv2
import numpy as np

from . import vlm
from .annotate import write_sheet
from .cache import digest, dump, read
from .frontend import aligned_frames, prepare
from .masks import prepare_masks
from .sam_worker import SAM_SHA256, SAM_REVISION


def add_command(command):
    p = command("auto", "segment, describe and map a LAB keyframe export", "handoff", "out")
    p.allow_abbrev = False
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--sam-weights", type=Path, help="local sam2.1_hiera_large.pt")
    source.add_argument("--masks", type=Path, help="reuse existing upright masks instead of running SAM")
    p.add_argument("--sam-python", default=sys.executable, help="interpreter with the optional SAM stack")
    p.add_argument("--stage", choices=["segment", "annotate", "map"], default="map",
                   help="stop after the named stage (default: map)")
    p.add_argument("--start-kf", type=int, help="first keyframe ID (default: first in export)")
    p.add_argument("--limit", type=int, help="use N consecutive keyframes")
    p.add_argument("--resume", action="store_true", help="reuse verified frames in this output directory")
    p.add_argument("--threads", default=2, type=int, help="CPU threads for local inference")
    p.add_argument("--send-images", action="store_true",
                   help="allow sending each upright and numbered image to the configured Codex service")
    p.add_argument("--codex", default="codex", help="Codex CLI executable")
    p.add_argument("--vlm-model", default=vlm.DEFAULT_MODEL, help="vision model for Codex CLI")
    p.add_argument("--timeout", type=float, default=600, help="seconds per SAM image or VLM attempt")
    p.add_argument("--retries", type=int, default=0, help="additional VLM attempts per failed image (0-3)")
    p.add_argument("--run", type=Path, help="finished LVI run for the map stage")
    p.add_argument("--bag", type=Path, help="the same exposure full.db3 for the map stage")
    p.add_argument("--model", type=Path, help="local BGE text model directory for the map stage")


def _check_file(path, expected):
    if path.is_symlink() or not path.is_file() or digest(path) != expected:
        raise ValueError(f"source or checkpoint mismatch: {path.name}")


def _inputs(args):
    """Only read fixed export names, never paths from CSV or model output."""
    folder = args.handoff
    source = read(folder / "source.json")
    mid = source["map_id"]
    if type(mid) is not int or mid < 0 or source["pose"] != "native T_WC":
        raise ValueError("invalid LAB export or map ID")
    for name in ("frames.csv", "cameras.csv"):
        _check_file(folder / name, source["tables"][name])
    frames = aligned_frames(folder / "frames.csv", folder / "cameras.csv", mid)
    if (len(frames) != source["keyframes"] or
            {f"kf{k:03}.png" for k, _, _ in frames} != set(source["raw"])):
        raise ValueError("exported keyframe list changed")
    if args.start_kf is not None:
        if not frames[0][0] <= args.start_kf <= frames[-1][0]:
            raise ValueError("--start-kf is outside this export")
        frames = frames[args.start_kf - frames[0][0]:]
    if args.limit is not None and not 1 <= args.limit <= len(frames):
        raise ValueError("--limit must be within the exported keyframe count")
    sequence = [(f"kf{k:03}", k, stamp) for k, stamp, _ in frames[:args.limit]]
    for tag, _, _ in sequence:
        _check_file(folder / "raw" / (tag + ".png"), source["raw"][tag + ".png"])
    if args.stage == "map":
        if not (args.run and args.bag and args.model):
            raise ValueError("map needs --run, --bag and --model (local text encoder)")
        if (args.run / "exit-code.txt").read_text().strip() != "0":
            raise ValueError("incomplete LVI run")
        for name in ("keyframes.csv", "states.csv", "calibration.json"):
            _check_file(args.run / "data" / name, source["sha256"][name])
        if any(Path(str(args.bag) + s).exists() for s in ("-wal", "-journal")):
            raise ValueError("use a finalized SQLite file")
        _check_file(args.bag, source["bag_sha256"])
        if not (args.model / "model.safetensors").is_file():
            raise ValueError("missing local BGE model.safetensors")
        from importlib.util import find_spec
        if any(find_spec(m) is None for m in ("transformers", "torch", "safetensors")):
            raise ValueError("install the text extra in the mapping environment")
    return source, sequence


def _mask_file(folder, tag):
    return folder / (tag + "-masks.npz")


def _read_masks(path):
    with np.load(path, allow_pickle=False) as z:
        masks = z["masks"]
    if masks.dtype != np.bool_ or masks.ndim != 3 or masks.shape[1:] != (540, 720):
        raise ValueError(f"{path.name}: expected upright bool[N,540,720]")
    return masks


def _check_external(folder, sequence, export):
    """Reject known-incompatible old LAB indices or masks from a different export."""
    previous = folder.parent / "progress.json"
    if previous.is_file():
        record = read(previous)
        if record["identity"]["export"] != export:
            raise ValueError("external masks belong to another keyframe export")
        for tag, _, _ in sequence:
            path = _mask_file(folder, tag)
            _check_file(path, record["files"][path.name])
    table = folder / "frames.csv"
    if table.is_file():
        with table.open(encoding="utf-8-sig", newline="") as f:
            times = {int(row["kf_id"]): int(row["image_stamp_ns"]) for row in csv.DictReader(f)}
        if any(times.get(k) != stamp for _, k, stamp in sequence):
            raise ValueError("mask exposure timestamps do not match this export")


def _segment(args, pending, state):
    """Keep one SAM in its own interpreter, then free it before invoking the VLM."""
    if not pending:
        return
    worker = Path(__file__).with_name("sam_worker.py")
    cmd = [args.sam_python, "-IB", str(worker), "--weights", str(args.sam_weights),
           "--threads", str(args.threads)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            for tag in pending:
                image = args.handoff / "raw" / (tag + ".png")
                dest = _mask_file(args.out / "masks", tag)
                print(f"SAM {tag}", file=sys.stderr, flush=True)
                with TemporaryDirectory(dir=args.out) as tmp:
                    path = Path(tmp) / "masks.npz"
                    proc.stdin.write(json.dumps(dict(image=str(image.absolute()), out=str(path.absolute()))) + "\n")
                    proc.stdin.flush()
                    if not select.select([proc.stdout], [], [], args.timeout)[0]:
                        raise OSError(f"{tag}: SAM timed out")
                    line = proc.stdout.readline()
                    if not line:
                        raise OSError(f"{tag}: SAM worker stopped unexpectedly")
                    result = json.loads(line)
                    if result.get("ok") is not True:
                        raise ValueError(f"{tag}: SAM failed: {result.get('error', 'unknown error')}")
                    if len(_read_masks(path)) != result["count"]:
                        raise ValueError(f"{tag}: SAM mask count mismatch")
                    state.commit(path, dest)
            proc.stdin.close()
            if proc.wait(timeout=30):
                raise OSError("SAM worker failed on exit")
        except BaseException:
            if proc.poll() is None:
                proc.kill()
            raise


class Checkpoint:
    """Reuse only committed artifacts tied to the same source and generation settings."""

    def __init__(self, out, identity, resume):
        self.out = out
        self.path = out / "progress.json"
        if resume:
            self.record = read(self.path)
            if self.record["identity"] != identity:
                raise ValueError("changed export, frame limit, segmenter or VLM settings. Use a new --out")
        else:
            self.record = dict(identity=identity, files={})
            dump(self.path, self.record)

    def complete(self, path, *, external=False):
        sha = self.record["files"].get(path.name)
        if self.record.get("pending") == path.name and not path.exists():
            # A process can stop between publishing a digest and linking its data.
            self.record["files"].pop(path.name, None)
            self.record.pop("pending")
            sha = None
        if sha is None:
            if not external and (path.exists() or path.is_symlink()):
                raise ValueError(f"untracked output: {path.name}")
            return False
        _check_file(path, sha)
        return True

    def save(self):
        with TemporaryDirectory(dir=self.out) as tmp:
            journal = Path(tmp) / "progress.json"
            dump(journal, self.record)
            os.replace(journal, self.path)

    def commit(self, temporary, dest):
        if dest.name in self.record["files"]:
            raise FileExistsError(dest)
        self.record["files"][dest.name] = digest(temporary)
        self.record["pending"] = dest.name
        self.save()
        os.link(temporary, dest)
        self.record.pop("pending")
        self.save()


def _annotate(args, source, sequence, masks, state):
    calls = 0
    for tag, k, stamp in sequence:
        dest = args.out / "annotations" / (tag + ".json")
        image = args.handoff / "raw" / (tag + ".png")
        path = _mask_file(masks, tag)
        _check_file(image, source["raw"][image.name])
        _check_file(path, state.record["files"][path.name])
        if state.complete(dest):
            continue
        with TemporaryDirectory(dir=args.out) as tmp:
            sheet = Path(tmp) / "sheet"
            template = read(write_sheet(image, path, k, sheet, stamp_ns=stamp, map_id=source["map_id"]))
            ids = [r["mask_id"] for r in template.pop("items")]
            if ids and not args.send_images:
                raise ValueError(f"{tag}: use --send-images to allow the two images to be sent via Codex")
            if ids:
                print(f"Codex {tag}, {len(ids)} masks", file=sys.stderr, flush=True)
            for attempt in range(args.retries + 1):
                try:
                    calls += int(bool(ids))
                    reply = vlm.annotate(sheet / "upright.png", sheet / "numbered.png", tag, ids,
                                         model=args.vlm_model, executable=args.codex, timeout=args.timeout)
                    prepare_masks(k, _read_masks(path), reply)
                    break
                except (ValueError, OSError):
                    if attempt == args.retries:
                        raise
                    time.sleep(2 ** attempt)
            template.update(items=reply["items"], model=args.vlm_model if ids else None,
                            prompt_sha256=sha256(vlm.prompt(tag, ids).encode()).hexdigest(),
                            numbered_sha256=digest(sheet / "numbered.png"))
            staged = Path(tmp) / "label.json"
            dump(staged, template)
            if ids:
                state.record["model"] = args.vlm_model
            state.commit(staged, dest)
    return calls


def _map(args, source, sequence, masks):
    from .association import DEFAULT
    from .products import build, export_ply
    from .viewer import write_viewer

    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    import torch
    torch.set_num_threads(args.threads)
    with TemporaryDirectory(dir=args.out) as tmp:
        result = Path(tmp) / "result"
        result.mkdir()
        frames = args.handoff / "frames.csv"
        if args.limit is not None or args.start_kf is not None:
            selected = {k for _, k, _ in sequence}
            with frames.open(encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                rows = [row for row in reader if int(row["kf_id"]) in selected]
            frames = result / "frames.csv"
            with frames.open("x", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=reader.fieldnames)
                writer.writeheader()
                writer.writerows(rows)
        data = args.run / "data"
        cache, objects = result / "cache", result / "map"
        prepare(frames=frames, keyframes=args.handoff / "cameras.csv", states=data / "states.csv",
                calibration=data / "calibration.json", bag=args.bag, masks=masks,
                annotations=args.out / "annotations", out=cache, model=args.model, map_id=source["map_id"])
        summary = build(cache, objects, DEFAULT)
        export_ply(objects, result / "objects.ply")
        write_viewer(objects, result / "index.html")
        result.rename(args.out / "result")
    return summary


def run_auto(args):
    if (not 1 <= args.threads <= 256 or not math.isfinite(args.timeout) or args.timeout <= 0
            or not 0 <= args.retries <= 3):
        raise ValueError("invalid thread count, timeout or retry limit")
    cv2.setNumThreads(1)
    if not args.resume and args.stage != "segment" and not args.send_images:
        raise ValueError("choose --stage segment for local SAM, or --send-images for Codex annotation")
    source, sequence = _inputs(args)
    masks = args.masks or args.out / "masks"
    identity = dict(version=1, export=digest(args.handoff / "source.json"),
                    first=sequence[0][1], frames=len(sequence),
                    segmenter="external" if args.masks else [SAM_SHA256, SAM_REVISION])
    if args.masks:
        _check_external(masks, sequence, identity["export"])
    if args.out.is_symlink() or (args.out / "result").is_symlink() or (args.out / "result").exists():
        raise FileExistsError("output is a link or already contains a completed map")
    if args.resume and not (args.out / "progress.json").is_file():
        raise ValueError("resume needs an existing auto output with progress.json")
    if not args.resume:
        args.out.mkdir(parents=True, mode=0o700, exist_ok=False)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = Checkpoint(args.out, identity, args.resume)
        if state.record.get("model", args.vlm_model) != args.vlm_model:
            raise ValueError("changed VLM model after annotation. Use a new --out")
        for directory in (args.out / "annotations", args.out / "masks"):
            if directory.is_symlink():
                raise ValueError("linked output directory")
            directory.mkdir(mode=0o700, exist_ok=True)
        pending = []
        for tag, _, _ in sequence:
            path = _mask_file(masks, tag)
            if not state.complete(path, external=bool(args.masks)):
                if args.masks:
                    if path.is_symlink():
                        raise ValueError("linked input mask")
                    _read_masks(path)
                    state.record["files"][path.name] = digest(path)
                else:
                    pending.append(tag)
        if args.masks:
            state.save()
        _segment(args, pending, state)
        result = dict(frames=len(sequence), segmented=len(pending), stage=args.stage)
        if args.stage != "segment":
            result["vlm_calls"] = _annotate(args, source, sequence, masks, state)
        if args.stage == "map":
            result["map"] = _map(args, source, sequence, masks)
        return result
