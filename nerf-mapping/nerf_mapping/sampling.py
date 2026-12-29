"""Prepare supervised rays without importing the network or an optimizer."""
import hashlib

import numpy as np

from .data import directions
from .plan import pixel_count


def read_frame(folder, index, meta):
    with np.load(folder / f'{index:07d}.npz', allow_pickle=False) as data:
        image, depth = data['image'], data['z']
    if (list(image.shape) != meta['shape'] or depth.shape != image.shape or
            image.dtype != np.uint8 or not np.isfinite(depth).all() or np.any(depth < 0)):
        raise ValueError(f"Invalid arrays in frame {index}")
    pack = hashlib.sha256(image.tobytes())
    pack.update(depth.tobytes())
    if pack.hexdigest() != meta['sha256']:
        raise ValueError(f"Image or depth changed in frame {index}")
    return image, depth


def draw_rays(folder, frame, index, count, rng):
    image, z = read_frame(folder, index, frame)
    valid = np.flatnonzero(z)
    # Half of the rays follow real returns, the remainder cover all pixels.
    n = count // 2 if valid.size else 0
    ids = np.concatenate([rng.choice(valid, n), rng.integers(0, image.size, size=count - n)])
    return make_rays(frame, index, ids, image.flat[ids], z.flat[ids])


def make_rays(frame, index, ids, gray, depth):
    y, x = np.unravel_index(ids, frame['shape'])
    v = directions(np.column_stack([x, y]), np.asarray(frame['k']))
    length = np.linalg.norm(v, axis=-1)
    T = np.asarray(frame['pose'])
    direction = (v / length[:, None]) @ T[:3, :3].T
    origins = np.broadcast_to(T[:3, 3], direction.shape)
    return np.column_stack([origins, direction, depth * length, gray / 255.,
                            np.full(len(ids), index)]).astype(np.float32)


class PixelFrame:
    """One byte per intensity and a sorted list of direct depth hits on the host."""
    def __init__(self, folder, index, meta):
        self.meta, self.index = meta, index
        image, z = read_frame(folder, index, meta)
        self.gray = image.ravel()
        hits = np.flatnonzero(z)
        if len(hits) != meta['depth_pixels']:
            raise ValueError(f"Incorrect depth pixel count in frame {index}")
        # An end sentinel makes lookup safe even for a completely depth-free view.
        dtype = np.int32 if image.size <= np.iinfo(np.int32).max else np.int64
        self.ids = np.append(hits, image.size).astype(dtype)
        self.depth = np.append(z.ravel()[hits], np.float32(0))

    def rays(self, pixels):
        j = np.searchsorted(self.ids, pixels)
        z = np.where(self.ids[j] == pixels, self.depth[j], 0.)
        return make_rays(self.meta, self.index, pixels, self.gray[pixels], z)


def pixel_groups(sizes, views, rng, chunk=4096):
    """Visit all pixels once, revisiting shuffled views in small groups throughout a pass."""
    # A permutation and a cyclic translation are both bijections. Store one
    # permutation per distinct size, not one for each of thousands of frames.
    order = {n: rng.permutation(n) for n in sorted(set(sizes))}
    shifts = [rng.integers(n) for n in sizes]
    for start in range(0, max(sizes), chunk):
        active = rng.permutation([i for i, n in enumerate(sizes) if n > start])
        for offset in range(0, len(active), views):
            group = []
            for i in active[offset:offset+views]:
                n = sizes[i]
                ids = (order[n][start:start+chunk] + shifts[i]) % n
                group.append((i, ids))
            yield group


def full_batches(folder, frames, indices, views, batch, rng):
    """Generate all fitting rays, with a single potentially short final batch."""
    pool = [PixelFrame(folder, i, frames[i]) for i in indices]
    sizes = [pixel_count(frames[i]) for i in indices]
    carry = np.empty((0, 9), dtype=np.float32)
    for group in pixel_groups(sizes, views, rng):
        block = np.concatenate([pool[i].rays(ids) for i, ids in group])
        rng.shuffle(block)
        if len(carry):
            block = np.concatenate([carry, block])
        end = len(block) - len(block) % batch
        for start in range(0, end, batch):
            yield block[start:start+batch]
        carry = block[end:].copy()
    if len(carry):
        yield carry


def epoch_batches(args, frames, indices, rng):
    if args.all_pixels:
        yield from full_batches(args.scene, frames, indices, args.views, args.batch, rng)
        return
    order = rng.permutation(indices)
    for start in range(0, len(order), args.views):
        group = order[start:start + args.views]
        block = np.concatenate([draw_rays(args.scene, frames[i], i, args.rays, rng) for i in group])
        rng.shuffle(block)
        for offset in range(0, len(block), args.batch):
            yield block[offset:offset + args.batch]
