"""Free camera emission/absorption rendering in the metric map coordinate system."""
import json
import math

import cv2
import numpy as np
import torch

from .data import directions, from_camera, rigid


def camera(pack, args):
    if not 0 <= args.view < len(pack['cameras']):
        raise ValueError("View index out of range")
    frame = pack['cameras'][args.view]
    pose = np.asarray(frame['pose'])
    if args.pose:
        value = json.loads(args.pose.read_text())
        matrix = np.asarray(value['pose'] if isinstance(value, dict) else value)
        if matrix.shape == (4, 4) and np.allclose(matrix[3], [0, 0, 0, 1]):
            matrix = matrix[:3]
        if matrix.shape != (3, 4):
            raise ValueError("Expected a 3x4 or homogeneous 4x4 camera pose")
        pose = rigid(matrix)
    pose[:3, 3] += pose[:3, :3] @ np.asarray(args.move)
    pitch, yaw = np.deg2rad([args.pitch, args.yaw])
    pose[:3, :3] = pose[:3, :3] @ rotation(pitch, yaw)
    shape = np.array(frame['shape'])
    out = np.maximum(1, np.rint(shape * args.scale).astype(int))
    fx, fy, cx, cy, *distortion = frame['k']
    sy, sx = out / shape
    k = [sx * fx, sy * fy, sx * (cx + .5) - .5, sy * (cy + .5) - .5, *distortion]
    return dict(pose=pose.tolist(), shape=out.tolist(), k=k)


def rotation(pitch, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    u, v = math.cos(pitch), math.sin(pitch)
    return np.array([[c, s*v, s*u], [0, u, -v], [-s, c*v, c*u]])


@torch.no_grad()
def render(model, frame, args):
    """Inference uses the network, learned features, occupancy and camera, no source views."""
    T, k = np.asarray(frame['pose']), np.asarray(frame['k'])
    h, w = frame['shape']
    out = np.empty((h*w, 3), dtype=np.float32)
    for i in range(0, h*w, args.batch):
        ids = np.arange(i, min(i + args.batch, h*w))
        v = directions(np.column_stack([ids % w, ids // w]), k)
        length = np.linalg.norm(v, axis=1)
        world = (v / length[:, None]) @ T[:3, :3].T
        rays = torch.as_tensor(world, device=model.bounds.device, dtype=torch.float32)
        pose = torch.tensor(T[:3, 3], device=rays.device, dtype=torch.float32)
        y, d, alpha, _, _ = model(pose.expand_as(rays), rays, args.coarse, args.fine)
        block = torch.stack([y, d, alpha], dim=-1).cpu().numpy()
        block[:, 1] /= length
        out[i:i+len(ids)] = block
    return tuple(out[:, i].reshape(h, w) for i in range(3))


def save_view(model, frame, args):
    args.out.mkdir(parents=True, exist_ok=False)
    img, depth, alpha = render(model, frame, args)
    gray = np.round(img.clip(0, 1) * 255).astype(np.uint8)
    if not cv2.imwrite(str(args.out / 'image.png'), gray):
        raise OSError("Cannot write render")
    for name, data in [('depth_z_m', depth), ('opacity', alpha)]:
        np.save(args.out / f'{name}.npy', data)
    (args.out / 'camera.json').write_text(json.dumps(frame, indent=2, allow_nan=False))
    valid = (alpha >= args.opacity) & (depth > 0)
    xyz = from_camera(np.where(valid, depth, 0), np.asarray(frame['k']), np.asarray(frame['pose']))
    write_ply(args.out / 'surface.ply', xyz, gray[valid])


def write_ply(path, xyz, gray, faces=None):
    vertices = np.empty(len(xyz), dtype=[('xyz', '<f4', 3), ('rgb', 'u1', 3)])
    vertices['xyz'] = xyz
    vertices['rgb'] = np.asarray(gray)[:, None]
    header = ['ply', 'format binary_little_endian 1.0', f'element vertex {len(vertices)}',
              'property float x', 'property float y', 'property float z',
              'property uchar red', 'property uchar green', 'property uchar blue']
    if faces is not None:
        header += [f'element face {len(faces)}', 'property list uchar int vertex_indices']
    with path.open('xb') as f:
        f.write(('\n'.join(header) + '\nend_header\n').encode('ascii'))
        vertices.tofile(f)
        if faces is not None:
            triangles = np.empty(len(faces), dtype=[('n', 'u1'), ('ids', '<i4', 3)])
            triangles['n'], triangles['ids'] = 3, faces
            triangles.tofile(f)


def interactive(model, frame, args):
    """Optional OpenCV desktop inspection. Each key changes the render pose in camera axes."""
    title = 'LPLI-SLAM | NeRF'
    base = np.asarray(frame['pose'])
    pose = base.copy()
    delta = dict(a=(-1, 0, 0), d=(1, 0, 0), w=(0, 0, 1), s=(0, 0, -1),
                 e=(0, -1, 0), c=(0, 1, 0))
    turn = dict(i=(1, 0), k=(-1, 0), l=(0, 1), j=(0, -1))
    try:
        while True:
            image, _, _ = render(model, dict(frame, pose=pose.tolist()), args)
            cv2.imshow(title, image.clip(0, 1))
            key = cv2.waitKey(0)
            if key in (-1, 27, ord('q')):
                return
            char = chr(key & 255)
            if char in delta:
                pose[:3, 3] += pose[:3, :3] @ np.asarray(delta[char]) * .10
            elif char in turn:
                pose[:3, :3] = pose[:3, :3] @ rotation(*np.deg2rad(np.array(turn[char]) * 5))
            elif char == 'r':
                pose = base.copy()
    finally:
        cv2.destroyAllWindows()
