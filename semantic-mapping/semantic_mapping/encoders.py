"""Import instance masks and optionally encode object text with a local model."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .cache import tag, text_digest


@lru_cache(maxsize=1)
def _load_text(directory):
    if not (directory / "model.safetensors").is_file():
        raise FileNotFoundError("Expected a local model directory with model.safetensors")
    from transformers import AutoModel, AutoTokenizer

    kwargs = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(str(directory), **kwargs)
    model = AutoModel.from_pretrained(str(directory), use_safetensors=True, **kwargs)
    return tokenizer, model.eval()


def _encode_batch(texts, tokenizer, model):
    import torch

    with torch.inference_mode():
        tokens = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
        cls = model(**tokens).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(cls).cpu().numpy()


def encode_texts(items, model_path):
    """Return {mask_id: float32[2,D]} for eligible roots of a single frame."""
    if not isinstance(items, list):
        raise ValueError("Expected a list of root annotations")
    ids = []
    for row in items:
        mid = row.get("mask_id") if isinstance(row, dict) else None
        if type(mid) is not int or mid < 1 or mid in ids:
            raise ValueError("Expected unique positive integer mask IDs")
        if any(not isinstance(row.get(k), str) or not row[k].strip()
               for k in ("name", "description")):
            raise ValueError("Each root needs a name and its own description")
        ids.append(mid)
    if not ids:
        return {}
    tokenizer, model = _load_text(Path(model_path).expanduser().resolve())
    # Preserve the two separate batches and the root order of the reference pipeline.
    batches = [_encode_batch([row[k] for row in items], tokenizer, model)
               for k in ("name", "description")]
    values = np.stack(batches, axis=1).astype(np.float32, copy=False)
    if (values.ndim != 3 or values.shape[:2] != (len(ids), 2)
            or not np.isfinite(values).all()
            or not np.allclose(np.linalg.norm(values, axis=2), 1.0, atol=1e-5)):
        raise ValueError("Invalid text embeddings")
    return dict(zip(ids, values, strict=True))


def import_masks(directory, orientation):
    """Read numeric, 1-based binary PNG masks without losing overlap or identity."""
    import cv2

    if orientation not in ("raw", "upright"):
        raise ValueError("orientation must be raw or upright")
    directory = Path(directory)
    numbered = {}
    for path in directory.iterdir():
        if path.suffix.lower() != ".png":
            continue
        if not path.stem.isascii() or not path.stem.isdecimal():
            raise ValueError("use numeric filenames such as 001.png")
        index = int(path.stem)
        if index in numbered:
            raise ValueError("duplicate mask ID")
        numbered[index] = path
    if not numbered or sorted(numbered) != list(range(1, len(numbered)+1)):
        raise ValueError("expected contiguous numeric PNG files starting at 1")
    result = []
    for i in range(1, len(numbered)+1):
        pixels = cv2.imread(str(numbered[i]), cv2.IMREAD_UNCHANGED)
        if pixels is None or pixels.ndim != 2 or pixels.dtype != np.uint8:
            raise ValueError(f"mask {i}: expected an 8-bit grayscale PNG")
        if result and pixels.shape != result[0].shape:
            raise ValueError(f"mask {i}: inconsistent image size")
        if not np.all((pixels == 0) | (pixels == 1) | (pixels == 255)):
            raise ValueError(f"mask {i}: pixels must be 0, 1 or 255")
        if orientation == "raw":
            pixels = pixels[::-1, ::-1]
        result.append(pixels != 0)
    return np.stack(result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    text = commands.add_parser("text", help="encode a list of root descriptions")
    text.add_argument("source", type=Path)
    text.add_argument("model", type=Path)
    text.add_argument("output", type=Path)
    text.add_argument("--kf", type=int, required=True)
    masks = commands.add_parser("masks", help="pack per-instance binary PNGs")
    masks.add_argument("directory", type=Path)
    masks.add_argument("output", type=Path)
    masks.add_argument("--orientation", choices=("raw", "upright"), required=True)
    args = parser.parse_args(argv)
    if args.output.suffix != ".npz" or args.output.exists():
        parser.error("Output must be a new .npz file")
    if args.command == "text":
        if not 0 <= args.kf < 2**31:
            parser.error("--kf must be an integer in [0, 2**31)")
        roots = json.loads(args.source.read_text(encoding="utf-8"))
        if not isinstance(roots, list) or any(
            not isinstance(row, dict) or type(row.get("mask_id")) is not int for row in roots
        ):
            parser.error("expected a list of root objects with integer mask IDs")
        roots.sort(key=lambda row: row["mask_id"])
        vectors = encode_texts(roots, args.model)
        data = {tag(args.kf, mid) + "_vectors": v for mid, v in vectors.items()}
        data["text_sha256"] = np.array(text_digest(roots))
    else:
        data = dict(masks=import_masks(args.directory, args.orientation))
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **data)


if __name__ == "__main__":
    main()
