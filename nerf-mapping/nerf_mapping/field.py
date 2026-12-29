"""Metric multi-resolution neural field and differentiable emission/absorption integration."""
import math
from itertools import product

import torch
from torch import nn
import torch.nn.functional as F


def ray_intervals(origin, direction, bounds):
    """Intersect unit rays and an AABB. Misses have zero interval length."""
    parallel = direction.abs() < 1e-8
    safe = torch.where(parallel, torch.ones_like(direction), direction)
    a, b = (bounds[0] - origin) / safe, (bounds[1] - origin) / safe
    entry = torch.where(parallel, -torch.inf, torch.minimum(a, b)).amax(-1).clamp_min(.01)
    exit = torch.where(parallel, torch.inf, torch.maximum(a, b)).amin(-1)
    miss = (parallel & ((origin < bounds[0]) | (origin > bounds[1]))).any(-1)
    return entry, torch.where(miss, entry, torch.maximum(exit, entry))


def weights(sigma, distances, entry, exit):
    """Piecewise constant densities on cells bounded by adjacent sample midpoints."""
    mid = (distances[:, :-1] + distances[:, 1:]) * .5
    edges = torch.cat((entry[:, None], mid, exit[:, None]), dim=-1)
    tau = sigma * edges.diff(dim=-1).clamp_min(0)
    transmittance = torch.exp(-torch.cumsum(tau, -1))
    # Computing alpha via expm1 keeps very low-density samples differentiable.
    incoming = F.pad(transmittance[:, :-1], (1, 0), value=1.)
    return incoming * -torch.expm1(-tau)


def quantiles(count, batch, like, jitter):
    bins = torch.arange(count, dtype=like.dtype, device=like.device)
    offset = torch.rand(batch, count, device=like.device) if jitter else .5
    return ((bins + offset) / count).expand(batch, count)


class SpatialEncoding(nn.Module):
    """Trilinear interpolation across learned feature grids at physical scales."""
    def __init__(self, levels, slots, resolution):
        super().__init__()
        self.levels, self.slots = levels, slots
        tables = torch.empty(levels * slots, 2).uniform_(-1e-4, 1e-4)
        self.table = nn.Parameter(tables)
        self.register_buffer('corners', torch.tensor(list(product(range(2), repeat=3))))
        self.register_buffer('scales', torch.logspace(math.log10(8), math.log10(resolution),
                                                       levels).round())
        self.register_buffer('offsets', torch.arange(levels) * slots)

    def forward(self, xyz):
        p = xyz[..., None, :] * self.scales[:, None]
        base = torch.floor(p)
        delta = p - base
        x, y, z = (base.long()[..., None, :] + self.corners).unbind(-1)
        key = ((x * 73856093) ^ (y * 19349663) ^ (z * 83492791)) % self.slots
        coeff = torch.where(self.corners.bool(), delta[..., None, :], 1 - delta[..., None, :])
        index = key + self.offsets[:, None]
        return (self.table[index] * coeff.prod(-1, keepdim=True)).sum(-2).flatten(-2)


class Field(nn.Module):
    def __init__(self, bounds, grid, levels, slots, resolution, width):
        super().__init__()
        self.register_buffer('bounds', torch.as_tensor(bounds, dtype=torch.float32))
        # LiDAR occupancy seeds a soft density prior. No image features are stored here.
        self.register_buffer('support', torch.zeros(1, 1, grid, grid, grid))
        self.encoding = SpatialEncoding(levels, slots, resolution)
        self.geometry = nn.Sequential(nn.Linear(2 * levels + 4, width), nn.SiLU(),
                                      nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 16))
        self.appearance = nn.Sequential(nn.Linear(15 + 9, width), nn.SiLU(),
                                        nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

    def density(self, points):
        extent = self.bounds[1] - self.bounds[0]
        rel = points - self.bounds[0]
        query = ((rel / extent) * 2 - 1).reshape(1, 1, 1, -1, 3)
        prior = F.grid_sample(self.support, query, align_corners=False).reshape(points.shape[:-1])
        xyz = rel / extent.max()
        h = self.geometry(torch.cat((self.encoding(xyz), xyz, prior[..., None]), dim=-1))
        # Sigma carries inverse metres. Unobserved regions can acquire density too.
        sigma = F.softplus(h[..., 0] + prior * 5 - 5) * (self.support.size(-1) / extent.max())
        return sigma, h[..., 1:], prior

    def color(self, features, direction):
        basis = torch.cat([direction, direction.square(), direction * direction.roll(1, -1)], dim=-1)
        return torch.sigmoid(self.appearance(torch.cat([features, basis], dim=-1)).squeeze(-1))

    @torch.no_grad()
    def sample(self, origin, direction, entry, exit, coarse, fine, laser, noise):
        batch = len(origin)
        jitter = self.training
        u = quantiles(coarse, batch, origin, jitter)
        t = entry[:, None] + (exit - entry)[:, None] * u
        p = origin[:, None] + direction[:, None] * t[..., None]
        sigma, _, prior = self.density(p)
        # Coarse PDF for importance sampling. Keep nonzero mass in empty cells.
        pdf = weights(sigma, t, entry, exit) + .05 * prior + .01 / coarse
        cdf = F.pad(pdf.cumsum(-1) / pdf.sum(-1, keepdim=True), (1, 0))
        q = quantiles(fine, batch, origin, jitter).contiguous()
        k = (torch.searchsorted(cdf.contiguous(), q, right=True) - 1).clamp(0, coarse - 1)
        low = cdf.gather(1, k)
        f = (q - low) / (cdf.gather(1, k + 1) - low).clamp_min(1e-8)
        samples = [t, entry[:, None] + (exit - entry)[:, None] * (k + f.clamp(0, 1)) / coarse]
        if laser is not None:
            g = quantiles(12, batch, origin, jitter)
            measured = laser[:, None] + (g * 2 - 1) * (4 * noise)
            fallback = entry[:, None] + g * (exit - entry)[:, None]
            samples.append(torch.where(laser[:, None] > 0, measured, fallback)
                           .clamp(entry[:, None], exit[:, None]))
        return torch.cat(samples, 1).sort(dim=1).values

    def forward(self, origin, direction, coarse, fine, laser=None, noise=.03):
        entry, exit = ray_intervals(origin, direction, self.bounds)
        t = self.sample(origin, direction, entry, exit, coarse, fine, laser, noise)
        points = origin[:, None] + direction[:, None] * t[..., None]
        sigma, features, _ = self.density(points)
        gray = self.color(features, direction[:, None].expand_as(points))
        w = weights(sigma, t, entry, exit)
        alpha = w.sum(-1)
        distance = (w * t).sum(-1) / alpha.clamp_min(1e-7)
        return (w * gray).sum(-1), distance, alpha, w, t
