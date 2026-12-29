"""Run the optional LAB SAM 2.1 Large segmenter in a separate Python process.

With --image and --out, segment one raw frame. Otherwise each input line is a
JSON object with absolute "image" and "out" paths. One reply per request, in
order. Only the predictor is shared across frames. EOF ends the worker.
"""

import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from importlib.metadata import version
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory


SAM_SHA256 = "2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318"
SAM_REVISION = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
SAM_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
# Several upstream revisions share the same distribution version.
SAM_FILES = {
    "build_sam.py": "856d64d71e44407401297b551884fb4cd1aba8082de0ff5fc60fac3dd42f094d",
    "automatic_mask_generator.py": "66df266dbe14412305ae3398f0ec1bb21b303a93216b102d767e6c4ee5d4c3d7",
    "sam2_image_predictor.py": "f13e5f9d94e5c8d9d2c3622dab20c8f334c089ef2ee5ea8e199da7d332b029ba",
    SAM_CONFIG: "1dbd6cb6dfebeaf588c7006ee222c6efbfa9049a7ad472a3cdfb2f5d919e8107",
}
SHAPE = (540, 720)


def check_weights(path):
    """Check the exact local checkpoint before any model code runs."""
    if path.name != "sam2.1_hiera_large.pt" or not path.is_file():
        raise ValueError("expected a local sam2.1_hiera_large.pt checkpoint")
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    if h.hexdigest() != SAM_SHA256:
        raise ValueError("SAM 2.1 Large checkpoint SHA-256 mismatch")


def check_runtime():
    spec = find_spec("sam2")
    if spec is None or not spec.origin or version("SAM-2") != "1.0":
        raise RuntimeError(f"Install Meta SAM 2 from commit {SAM_REVISION}")
    package = Path(spec.origin).parent
    for name, digest in SAM_FILES.items():
        path = package / name
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Expected Meta SAM 2 {SAM_REVISION}, check {name}")


def load_segmenter(weights, threads):
    check_weights(weights)
    check_runtime()

    import numpy as np
    import torch
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2

    torch.set_num_threads(threads)
    model = build_sam2(SAM_CONFIG, ckpt_path=str(weights), device="cpu", mode="eval")
    generator = SAM2AutomaticMaskGenerator(
        model, points_per_side=14, points_per_batch=24, pred_iou_thresh=0.72,
        stability_score_thresh=0.88, output_mode="binary_mask", min_mask_region_area=0,
    )

    def segment(upright):
        # OpenCV supplies BGR. Meta's generator takes uint8 HWC RGB.
        rgb = np.ascontiguousarray(upright[:, :, ::-1])
        with torch.inference_mode():
            masks = generator.generate(rgb)
        if not masks:
            return np.empty((0, *SHAPE), dtype=bool)
        return np.stack([m["segmentation"] for m in masks])

    return segment


def save_frame(segment, image, out):
    import cv2
    import numpy as np

    if out.suffix != ".npz" or out.is_symlink() or out.exists():
        raise ValueError("expected a new .npz output")
    if not image.is_file():
        raise ValueError("expected a local raw LAB frame")
    raw = cv2.imread(str(image), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if raw is None or raw.shape != (*SHAPE, 3):
        raise ValueError("expected a raw 720 by 540 LAB frame")
    masks = segment(cv2.rotate(raw, cv2.ROTATE_180))
    if masks.dtype != np.bool_ or masks.ndim != 3 or masks.shape[1:] != SHAPE:
        raise ValueError("expected bool SAM masks with shape (N, 540, 720)")

    # An interrupted compression must not leave a plausible completed frame.
    with NamedTemporaryFile(dir=out.parent) as tmp:
        np.savez_compressed(tmp, masks=masks)
        tmp.flush()
        os.link(tmp.name, out)
    return len(masks)


def requests(args):
    if args.image is not None:
        yield args.image, args.out
        return
    for line in sys.stdin:
        job = json.loads(line)
        if (not isinstance(job, dict) or set(job) != {"image", "out"}
                or any(not isinstance(s, str) or not Path(s).is_absolute() for s in job.values())):
            raise ValueError("expected absolute image and out paths")
        yield Path(job["image"]), Path(job["out"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if (args.image is None) != (args.out is None) or args.threads < 1:
        parser.error("use positive --threads and supply --image and --out together")

    replies = sys.stdout
    try:
        with TemporaryDirectory(prefix="lab-sam-") as scratch, redirect_stdout(sys.stderr):
            os.environ.update(MPLCONFIGDIR=scratch,
                              OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
                              OPENBLAS_NUM_THREADS=str(args.threads))
            segment = None
            for image, out in requests(args):
                if segment is None:
                    segment = load_segmenter(args.weights.expanduser().absolute(), args.threads)
                count = save_frame(segment, image, out)
                print(json.dumps(dict(ok=True, count=count)), file=replies, flush=True)
    except Exception as exc:
        print(json.dumps(dict(ok=False, error=str(exc))), file=replies, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
