"""Train or inspect an offline metric radiance field from calibrated LVI data."""
import argparse
import json
import math
from pathlib import Path


def positive(value):
    v = int(value)
    if v <= 0:
        raise argparse.ArgumentTypeError("Must be positive")
    return v


def finite(value):
    x = float(value)
    if not math.isfinite(x):
        raise argparse.ArgumentTypeError("Must be finite")
    return x


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare', help='Project unmerged returns into calibrated exposures')
    prep.add_argument('--cloud', type=Path, required=True)
    source = prep.add_mutually_exclusive_group(required=True)
    source.add_argument('--bag', type=Path, help='Replay directory containing full.db3')
    source.add_argument('--images', type=Path, help='Calibrated source images with no display flip')
    source.add_argument('--preview', action='store_true', help='Undo the 180-degree online JPEG flip')
    prep.add_argument('--all-poses', type=Path, help='Native optical poses at every image exposure')
    prep.add_argument('--near', type=finite, default=.1, help='Smallest allowed LiDAR optical Z in metres')
    prep.add_argument('--far', type=finite, default=80., help='Largest allowed LiDAR optical Z in metres')
    prep.add_argument('--tolerance-ms', type=finite, default=2., help='Maximum image-scan depth pairing offset')
    prep.add_argument('--native', action='store_true', help='Ignore loop corrections for both modalities')
    fit = sub.add_parser('train', help='Fit full-resolution rays with photometric and depth constraints')
    fit.add_argument('--epochs', type=positive, help='Default 24 for sampling, 1 for --all-pixels')
    policy = fit.add_mutually_exclusive_group()
    policy.add_argument('--rays', type=positive, help='Random rays per image per epoch (default 2048)')
    policy.add_argument('--all-pixels', action='store_true',
                        help='Visit every fitting pixel once per epoch, including pixels without depth')
    fit.add_argument('--views', type=positive, default=4, help='Images to mix before batching')
    fit.add_argument('--noise', type=finite, default=.03, help='LiDAR surface uncertainty in metres')
    fit.add_argument('--cell', type=finite, default=.005, help='Finest level target spacing in metres')
    fit.add_argument('--grid', type=positive, default=128, help='Resolution of fixed occupancy support')
    fit.add_argument('--slots', type=positive, default=65536, help='Trainable feature slots per level')
    fit.add_argument('--width', type=positive, default=64)
    fit.add_argument('--levels', type=positive, default=12)
    plan = sub.add_parser('plan', help='Count full-pass rays and steps without training or writing files')
    inputs = plan.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--scene', type=Path, help='Read only scene.json from this directory')
    inputs.add_argument('--frames', type=positive, help='Hypothetical exposure count, requires --size')
    plan.add_argument('--size', type=positive, nargs=2, metavar=('WIDTH', 'HEIGHT'))
    plan.add_argument('--batch', type=positive, default=512)
    plan.add_argument('--epochs', type=positive, default=1)
    plan.add_argument('--ms-per-step', type=finite, help='Assumed or measured mean step time')
    for p in (fit, plan):
        p.add_argument('--holdout-every', type=int, default=0, help='Reserve every Nth timestamp')
        p.add_argument('--margin', type=int, default=0, help='Exclude adjacent timestamps from fitting')
    fit.add_argument('--seed', type=int, default=42)
    score = sub.add_parser('evaluate', help='Score complete held-out exposures with neutral exposure')
    draw = sub.add_parser('render', help='Render from the trained field alone')
    draw.add_argument('--opacity', type=finite, default=.5, help='Minimum opacity for view-cloud export')
    viewer = sub.add_parser('view', help='Inspect using the optional OpenCV desktop viewer')
    mesh = sub.add_parser('export', help='Extract a metric density isosurface and colored vertices')
    mesh.add_argument('--resolution', type=positive, default=128)
    mesh.add_argument('--iso', type=finite, required=True, help='Density threshold in inverse metres')
    for p in (prep, fit, draw, score, mesh):
        p.add_argument('--out', type=Path, required=True, help='New directory, never overwritten')
    for p in (fit, score):
        p.add_argument('--scene', type=Path, required=True)
    for p in (fit, score, draw, viewer, mesh):
        default_batch = 4096 if p is mesh else 256
        p.add_argument('--batch', type=positive, default=None if p is fit else default_batch)
        p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
        p.add_argument('--threads', type=positive, default=1)
        if p is not fit:
            p.add_argument('--model', type=Path, required=True, help='Trusted field.pt checkpoint')
        if p is not mesh:
            p.add_argument('--coarse', type=positive, default=None if p is fit else 96)
            p.add_argument('--fine', type=positive, default=None if p is fit else 48)
    for p in (draw, mesh, viewer):
        p.add_argument('--view', type=int, default=0, help='Zero-based calibration and pose index')
        p.add_argument('--pose', type=Path, help='JSON file with 3x4 or 4x4 T_world_camera')
        p.add_argument('--move', nargs=3, type=finite, default=(0., 0., 0.), metavar=('X','Y','Z'))
        p.add_argument('--pitch', type=finite, default=0.)
        p.add_argument('--yaw', type=finite, default=0.)
        p.add_argument('--scale', type=finite, default=.25 if p is viewer else 1.)
    return parser


def parse_args(argv=None):
    args = options().parse_args(argv)
    if args.command == 'train':
        # Leave the existing sampled training defaults intact.
        defaults = (1, 512, 24, 12) if args.all_pixels else (24, 256, 96, 48)
        for key, value in zip(('epochs', 'batch', 'coarse', 'fine'), defaults):
            if getattr(args, key) is None:
                setattr(args, key, value)
        if not args.all_pixels and args.rays is None:
            args.rays = 2048
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.command == 'plan':
        from .plan import budget
        try:
            result = budget(args)
        except (OSError, KeyError, ValueError) as exc:
            options().error(str(exc))
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    if args.command == 'prepare':
        from . import data
        return data.prepare(args)
    import torch
    from . import engine, rendering, surface
    torch.set_num_threads(args.threads)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if args.command == 'train':
        return engine.train(args)
    if args.command == 'evaluate':
        return engine.evaluate(args)
    if not 0 < args.scale <= 8:
        raise ValueError("Invalid view scale")
    model, pack = engine.load_model(args.model, args.device)
    frame = rendering.camera(pack, args)
    if args.command == 'render':
        if not 0 <= args.opacity <= 1:
            raise ValueError("Invalid opacity threshold")
        return rendering.save_view(model, frame, args)
    if args.command == 'export':
        if not 0 < args.iso or not 2 <= args.resolution <= 512:
            raise ValueError("Expected positive density and 2 to 512 cells per axis")
        return surface.export(model, frame, args)
    return rendering.interactive(model, frame, args)


if __name__ == '__main__':
    main()
