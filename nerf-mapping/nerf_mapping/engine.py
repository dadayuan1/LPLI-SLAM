"""Deterministic frame coverage, calibrated depth supervision and held-out validation."""
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .data import from_camera
from .sampling import epoch_batches, read_frame
from .field import Field
from .rendering import render
from .plan import read_scene, split, pixel_count


@torch.no_grad()
def seed_support(model, frames, folder, indices):
    """Use only the fitting cameras' LiDAR samples. Retain no reference intensities."""
    grid = model.support.size(-1)
    bounds = model.bounds.numpy()
    cells = model.support[0, 0].numpy()
    for i in indices:
        m = frames[i]
        _, depth = read_frame(folder, i, m)
        pts = from_camera(depth, np.asarray(m['k']), np.asarray(m['pose']))
        ijk = np.floor(grid * (pts - bounds[0]) / (bounds[1] - bounds[0]))
        x, y, z = ijk.clip(0, grid - 1).astype(int).T
        cells[z, y, x] = 1
    if not cells.any():
        raise ValueError("No training LiDAR supervision after splitting")
    # Field values stay learnable outside these cells. The prior is a proposal aid.
    model.support.copy_(torch.maximum(model.support, .4 * F.max_pool3d(model.support, 3, 1, 1)))


def loss(model, radiometry, rays, args):
    true_range, target, index = rays[:, 6], rays[:, 7], rays[:, 8].long()
    y, distance, opacity, weight, t = model(rays[:, :3], rays[:, 3:6], args.coarse,
                                           args.fine, true_range, args.noise)
    # Unknown per-exposure gain and bias are nuisance parameters, absent at novel views.
    exposure = torch.tanh(radiometry(index))
    gain, bias = exposure.unbind(-1)
    pred = y * torch.exp(.35 * gain) + .10 * bias
    photo = torch.sqrt((pred - target).square() + 1e-5).mean()
    valid = true_range > 0
    depth = F.smooth_l1_loss(distance, true_range, reduction='none', beta=args.noise)
    err = ((t - true_range[:, None]) / args.noise).abs()
    # Penalise early/late absorption, and transparency through measured surfaces.
    geometry = (weight * (1. - torch.exp(-.5 * err.square()))).sum(-1) + (1. - opacity).square()
    geometry_loss = (.08 * depth + .06 * geometry)[valid].sum() / valid.sum().clamp_min(1)
    return photo + geometry_loss + .002 * exposure.square().mean(), photo.detach()


def train(args):
    scene, signature = read_scene(args.scene)
    frames = scene['frames']
    train_ids, hold_ids = split(frames, args.holdout_every, args.margin)
    if not 0 < args.noise < 10 or not 0 < args.cell:
        raise ValueError("Invalid measurement uncertainty or grid resolution")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    extent = np.diff(np.asarray(scene['bounds']), axis=0).max()
    cfg = dict(bounds=scene['bounds'], grid=args.grid, levels=args.levels, slots=args.slots,
               resolution=max(16, int(np.ceil(extent / args.cell))), width=args.width)
    model = Field(**cfg)
    args.out.mkdir(parents=True, exist_ok=False)
    seed_support(model, frames, args.scene, train_ids)
    model.to(args.device)
    radiometry = nn.Embedding(len(frames), 2, device=args.device)
    nn.init.zeros_(radiometry.weight)
    groups = [{'params': model.encoding.parameters(), 'lr': .01},
              {'params': list(model.geometry.parameters()) + list(model.appearance.parameters()),
               'lr': .003}, {'params': radiometry.parameters(), 'lr': .005}]
    optimizer = torch.optim.Adam(groups)
    per_epoch = (sum(pixel_count(frames[i]) for i in train_ids) if args.all_pixels
                 else len(train_ids) * args.rays)
    total = args.epochs * per_epoch
    done = 0
    run = {k: v for k, v in vars(args).items() if isinstance(v, (bool, float, int, str))}
    spec = dict(version=1, config=cfg, scene_sha256=signature, holdout=hold_ids, fit=train_ids,
                cameras=frames, args=run, rays_per_epoch=per_epoch, correction_epoch=scene['epoch'])
    (args.out / 'training.json').write_text(json.dumps(spec, allow_nan=False, indent=2))
    print(f"Fitting {len(train_ids)} exposures, holding out {len(hold_ids)}, {total} rays", flush=True)

    with (args.out / 'loss.csv').open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'rays', 'loss', 'photo'])
        for epoch in range(1, args.epochs + 1):
            accum = np.zeros(2)
            for rays in epoch_batches(args, frames, train_ids, rng):
                batch = torch.from_numpy(rays).to(args.device)
                rate = .1 + .9 * (.5 + .5 * math.cos(math.pi * done / total))
                for pg, base in zip(optimizer.param_groups, (.01, .003, .005)):
                    pg['lr'] = base * rate
                optimizer.zero_grad(set_to_none=True)
                objective, photo = loss(model, radiometry, batch, args)
                objective.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
                optimizer.step()
                done += len(batch)
                accum += np.array([float(objective.detach()), float(photo)]) * len(batch)
            if done != epoch * per_epoch:
                raise RuntimeError("Incomplete ray pass")
            accum /= per_epoch
            writer.writerow([epoch, done, *accum])
            f.flush()
            print(f"Epoch {epoch}  loss {accum[0]:.6f}  photo {accum[1]:.6f}", flush=True)
            state = dict(spec, epoch=epoch, field=model.state_dict(),
                         radiometry=radiometry.weight.detach().cpu())
            tmp = args.out / 'field.tmp'
            torch.save(state, tmp)
            tmp.replace(args.out / 'field.pt')


def load_model(path, device):
    pack = torch.load(path, map_location='cpu', weights_only=True)
    if pack['version'] != 1:
        raise ValueError("Unsupported model format")
    model = Field(**pack['config'])
    model.load_state_dict(pack.pop('field'))
    return model.to(device).eval(), pack


def ssim(a, b):
    if min(a.shape) < 11:
        raise ValueError("Evaluation images must be 11x11 or larger")

    def smooth(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)[5:-5, 5:-5]
    x, y = smooth(a), smooth(b)
    vx, vy = smooth(a*a) - x*x, smooth(b*b) - y*y
    cov = smooth(a*b) - x*y
    local = ((2*x*y + .01**2) * (2*cov + .03**2)
             / ((x*x + y*y + .01**2) * (vx + vy + .03**2)))
    return local.sum(), local.size


def evaluate(args):
    model, state = load_model(args.model, args.device)
    scene, signature = read_scene(args.scene)
    if state['scene_sha256'] != signature or not state['holdout']:
        raise ValueError("Need the training scene and a model trained with a holdout split")
    args.out.mkdir(parents=True, exist_ok=False)
    scores, total = [], np.zeros(8)
    for i in state['holdout']:
        m = scene['frames'][i]
        a, z = read_frame(args.scene, i, m)
        y, depth, alpha = render(model, m, args)
        a, y = a.astype(np.float64) / 255., np.clip(y.astype(np.float64), 0, 1)
        residual = a - y
        sn, count = ssim(a, y)
        valid = (z > 0) & (alpha >= .5)
        row = np.array([residual.size, np.sum(residual**2), np.abs(residual).sum(),
                        sn, count, (z > 0).sum(), valid.sum(), np.sum((z[valid] - depth[valid])**2)])
        total += row
        scores.append(dict(index=i, stamp_ns=m['stamp_ns'], **summarize(row)))
        write_png(args.out / f'held-{i:07d}.png', y)
    result = dict(images=scores, pooled=summarize(total))
    (args.out / 'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result['pooled'])


def summarize(stats):
    n, sq, ae, sn, ns, nz, nv, se = stats.tolist()
    return dict(pixels=int(n), psnr_db=10 * math.log10(n / sq) if sq else 'inf',
                mae_gray=255 * ae / n, ssim=sn / ns, lidar_pixels=int(nz),
                depth_coverage=nv / nz if nz else None,
                depth_rmse_m=math.sqrt(se / nv) if nv else None)


def write_png(path, gray):
    if not cv2.imwrite(str(path), np.round(np.clip(gray, 0, 1)*255).astype(np.uint8)):
        raise OSError(f"Cannot save {path.name}")
