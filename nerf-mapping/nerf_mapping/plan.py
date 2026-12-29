"""Count actual fitting pixels and optimizer steps without loading PyTorch or images."""
import hashlib
import json
from collections import Counter


def read_scene(folder):
    raw = (folder / 'scene.json').read_bytes()
    scene = json.loads(raw)
    if scene['version'] != 1:
        raise ValueError("Unsupported scene version")
    return scene, hashlib.sha256(raw).hexdigest()


def split(frames, every, margin):
    """Separate by timestamp to keep simultaneous views in the same partition."""
    stamps = sorted({r['stamp_ns'] for r in frames})
    if every < 0 or margin < 0:
        raise ValueError("Invalid validation split")
    held = set(range(every - 1, len(stamps), every)) if every else set()
    masked = {j for h in held for j in range(max(0, h - margin), min(len(stamps), h + margin + 1))}
    order = {key: i for i, key in enumerate(stamps)}
    training, test = [], []
    for i, frame in enumerate(frames):
        j = order[frame['stamp_ns']]
        if j in held:
            test.append(i)
        elif j not in masked:
            training.append(i)
    if not training or (every and not test):
        raise ValueError("Empty training or holdout set. Adjust --holdout-every/--margin")
    return training, test


def pixel_count(frame):
    h, w = frame['shape']
    if any(type(d) is not int or d < 1 for d in (h, w)):
        raise ValueError("Invalid image shape")
    return h * w


def budget(args):
    """Expose the exact same split and tail-batch arithmetic as the full pass."""
    if args.scene is not None:
        if args.size:
            raise ValueError("--size is only for a hypothetical frame count")
        scene, digest = read_scene(args.scene)
        frames = scene['frames']
        fit, held = split(frames, args.holdout_every, args.margin)
        selected = [frames[i] for i in fit]
        if any(type(m.get('nearest_scan_dt_ns')) is not int for m in selected):
            raise ValueError("Missing integer nearest_scan_dt_ns. Use a scene from nerf_mapping prepare")
        n = len(selected)
        rays = sum(map(pixel_count, selected))
        depths = [m['depth_pixels'] for m in selected]
        if any(type(d) is not int or not 0 <= d <= pixel_count(m)
               for m, d in zip(selected, depths)):
            raise ValueError("Invalid depth count in scene metadata")
        if not sum(depths):
            raise ValueError("No training LiDAR supervision after splitting")
        shapes = Counter(f"{m['shape'][1]}x{m['shape'][0]}" for m in selected)
        info = dict(source=scene['source'], scene_sha256=digest, correction_epoch=scene['epoch'],
                    images=len(frames), holdout=len(held), excluded=len(frames)-n-len(held),
                    cameras=sorted({str(m['camera']) for m in selected}),
                    non_pinhole=sum(len(m['k']) != 4 for m in selected),
                    depth_with_time_offset=sum(m['nearest_scan_dt_ns'] != 0 and d > 0
                                               for m, d in zip(selected, depths)),
                    no_depth_frames=depths.count(0), depth_per_pass=sum(depths),
                    gray_only_per_pass=rays-sum(depths))
    else:
        if not args.size or args.holdout_every or args.margin:
            raise ValueError("Use --frames with --size WIDTH HEIGHT and no split")
        n = args.frames
        w, h = args.size
        rays = n * h * w
        shapes = {f"{w}x{h}": n}
        info = dict(source='hypothetical')
    steps = (rays + args.batch - 1) // args.batch
    info.update(fit_images=n, sizes=dict(shapes), pixels_per_pass=rays, batch=args.batch,
                steps_per_pass=steps, last_batch=rays-(steps-1)*args.batch,
                epochs=args.epochs, total_rays=rays*args.epochs, total_steps=steps*args.epochs)
    if args.ms_per_step is not None:
        if args.ms_per_step <= 0:
            raise ValueError("--ms-per-step must be positive")
        info.update(assumed_ms_per_step=args.ms_per_step,
                    compute_hours=round(steps*args.epochs*args.ms_per_step/3_600_000, 4))
    return info
