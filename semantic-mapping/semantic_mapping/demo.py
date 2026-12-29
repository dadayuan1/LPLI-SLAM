"""Synthetic, non-photographic geometry exercising the entire offline pipeline."""
import numpy as np

from .association import DEFAULT
from .cache import dump, seal
from .frontend import prepare_frame
from .geometry import Scan, project_scans
from .products import build, export_ply
from .viewer import write_viewer


def sample(k):
    # Two planar targets. The second lacks depth in the middle frame.
    masks = np.zeros((4, 80, 160), dtype=bool)
    masks[0, 16:65, 12:54] = True
    masks[1, 16:65, 106:148] = True
    masks[2, 30:51, 54:59] = True
    masks[3, 25:35, 24:32] = True  # contained in mask 1
    items = [dict(mask_id=i, name=name, description=desc, semantic_layer="object",
                  extent="part" if i == 3 else "whole", relation="part_of" if i == 3 else "none",
                  parent_mask_id=1 if i == 3 else None)
             for i, name, desc in ((1, "面板", "带短把手的矩形板"),
                                   (2, "方框", "四角圆润的浅色方框"),
                                   (3, "短把手", "窄长的把手"))]
    features = {i: np.repeat(np.eye(2, dtype=np.float32)[i-1:i], 2, axis=0) for i in (1, 2)}
    xyz = []
    for start in ([21] if k == 1 else [21, 115]):
        for u in range(start + k, start + 25 + k, 2):
            for v in range(23, 59, 2):
                xyz.append([(u-80)/32, (v-40)/32, 2.])
    end = (k+1) * 100_000_000
    scan = Scan(end-100_000_000, end, np.full(len(xyz), end), np.array(xyz))
    pose = [0, 0, 0, 0, 0, 0, 1]
    projection = project_scans([scan], {end-100_000_000: pose, end: pose}, end,
                               np.eye(4), np.eye(4), [64, 64, 80, 40], (80, 160), rotate_180=False)
    return prepare_frame(k, masks, dict(frame=f"kf{k:03}", items=items), projection, vectors=features)


def demo(out):
    out.mkdir(parents=True, exist_ok=False)
    cache = out / "cache"
    cache.mkdir()
    for k in range(3):
        info, arrays = sample(k)
        dump(cache / f"kf{k:03}.json", info)
        np.savez_compressed(cache / f"kf{k:03}.npz", **arrays)
    seal(cache, dict(synthetic=True, rotate_180=False))
    result = build(cache, out / "map", DEFAULT)
    export_ply(out / "map", out / "objects.ply")
    write_viewer(out / "map", out / "index.html")
    return result
