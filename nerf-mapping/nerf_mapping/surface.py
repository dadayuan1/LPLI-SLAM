"""Optional scene-scale isosurface export from learned density by marching tetrahedra."""
from itertools import permutations

import numpy as np
import torch

from .rendering import write_ply


def position(idx, dims):
    return np.stack(np.unravel_index(idx, dims), axis=-1)


def isosurface(values, bounds, level):
    """Global grid-edge identities join adjacent tetrahedra, including square diagonals."""
    dims = values.shape
    n = values.size
    strides = (dims[1] * dims[2], dims[2], 1)
    v = values.ravel()
    hi = v >= level
    faces = []
    count = 0
    # Process one x slice at a time. Six tetrahedra share the same body diagonal.
    yz = (np.arange(dims[1]-1)[:, None] * dims[2] + np.arange(dims[2]-1)).ravel()
    for slab in range(dims[0] - 1):
        start = slab * strides[0] + yz
        for i, j, _ in permutations(strides):
            tet = start[:, None] + np.array([0, i, i+j, sum(strides)])
            inside = hi[tet]
            m = inside.sum(1)
            for size in (1, 2, 3):
                mask = m == size
                if not mask.any():
                    continue
                group, flags = tet[mask], inside[mask]
                a = group[flags].reshape(-1, size)
                b = group[~flags].reshape(-1, 4-size)
                # A cut consists of three edges or a quad spanning four edges.
                x, y = a[:, :, None], b[:, None, :]
                keys = (np.minimum(x, y)*n + np.maximum(x, y)).reshape(len(group), -1)
                faces.append(keys[:, [0, 1, 2]])
                count += len(group)
                if size == 2:
                    faces.append(keys[:, [1, 3, 2]])
                    count += len(group)
                if count > 3_000_000:
                    raise ValueError("Too many faces. Reduce resolution or change density threshold")
    if not faces:
        raise ValueError("No crossings at this density. Change --iso or train further")
    ids, index = np.unique(np.concatenate(faces), return_inverse=True)
    triangles = index.reshape(-1, 3)
    a, b = ids // n, ids % n
    left, right = position(a, dims), position(b, dims)
    ratio = (level - v[a]) / (v[b] - v[a])
    grid = left + ratio[:, None] * (right - left)
    spacing = (bounds[1] - bounds[0]) / (np.array(dims) - 1)
    xyz = bounds[0] + spacing * grid
    # Orient incident faces from high to low density.
    direct = ((right - left) * spacing) * np.where(hi[a, None], 1, -1)
    steps = direct[triangles[:, 0]]
    p, q, r = xyz[triangles].transpose(1, 0, 2)
    normals = np.cross(q-p, r-p)
    reverse = (steps * normals).sum(1) < 0
    triangles[reverse] = triangles[reverse, ::-1]
    return xyz, triangles[np.linalg.norm(normals, axis=1) > 1e-12]


@torch.no_grad()
def export(model, camera, args):
    bounds = model.bounds.cpu().numpy().astype(float)
    extent = bounds[1] - bounds[0]
    dims = tuple(np.maximum(3, np.ceil(args.resolution * extent / extent.max()).astype(int)) + 1)
    values = np.empty(dims, np.float32)
    density = values.ravel()
    device = model.bounds.device
    for i in range(0, len(density), args.batch):
        idx = np.arange(i, min(len(density), i + args.batch))
        xyz = bounds[0] + extent * position(idx, dims) / (np.array(dims) - 1)
        sample = torch.as_tensor(xyz, dtype=torch.float32, device=device)
        density[idx] = model.density(sample)[0].cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError("Invalid density field")
    print(f"Density range {values.min():.5g} to {values.max():.5g} per metre")
    xyz, triangles = isosurface(values, bounds, args.iso)
    eye = np.asarray(camera['pose'])[:3, 3]
    gray = np.empty(len(xyz), np.uint8)
    for i in range(0, len(xyz), args.batch):
        pts = xyz[i:i+args.batch]
        view = pts - eye
        normalized = view / np.maximum(np.linalg.norm(view, axis=1, keepdims=True), 1e-8)
        hidden = model.density(torch.as_tensor(pts, device=device, dtype=torch.float32))[1]
        color = model.color(hidden, torch.as_tensor(normalized, device=device, dtype=torch.float32))
        gray[i:i+len(pts)] = np.rint(color.cpu().numpy() * 255).astype(np.uint8)
    args.out.mkdir(parents=True, exist_ok=False)
    write_ply(args.out / 'mesh.ply', xyz, gray, triangles)
    write_ply(args.out / 'vertices.ply', xyz, gray)
