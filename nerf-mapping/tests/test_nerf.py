"""Small optical, metric, no-reference inference and end-to-end checks."""
import csv
import importlib.util
import json
import sqlite3
import struct
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from nerf_mapping.__main__ import main
from nerf_mapping.data import correction, sparse_depth, directions, validate_lens

HAS_TORCH = importlib.util.find_spec('torch') is not None


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def cdr(ns, image):
    # Monochrome Image, padded CDR strings, nontrivial row stride.
    data = b'\x00\x01\x00\x00' + struct.pack('<iII', *divmod(ns, 10**9), 2) + b'c\0\0\0'
    h, w = image.shape
    data += struct.pack('<III', h, w, 6) + b'mono8\0\0\0' + struct.pack('<II', w + 2, (w + 2)*h)
    return data + np.pad(image, ((0, 0), (0, 2))).tobytes()


class Scene(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.img = self.root / 'img'
        self.cloud = self.root / 'cloud'
        self.img.mkdir()
        self.cloud.mkdir()
        frames, views = [], []
        y, x = np.mgrid[:16, :16]
        xyz = np.column_stack([(x.ravel()-7.5)/8, (y.ravel()-7.5)/8, np.full(x.size, 2.),
                               np.zeros(x.size)]).astype('<f4')
        header = ('ply\nformat binary_little_endian 1.0\nelement vertex 1024\n'
                  'property float x\nproperty float y\nproperty float z\n'
                  'property uchar red\nproperty uchar green\nproperty uchar blue\n'
                  'property uchar observed\nend_header\n')
        (self.cloud/'points.ply').write_bytes(header.encode('ascii') + xyz.tobytes() * 4)
        previews = bytearray()
        with sqlite3.connect(self.root / 'full.db3') as db:
            db.executescript("""
                CREATE TABLE topics(id,name,type,serialization_format);
                CREATE TABLE messages(topic_id,timestamp,data);
                INSERT INTO topics VALUES(3,'/hilti/image','sensor_msgs/msg/Image','cdr');
            """)
            for i in range(4):
                ns = 1000000001 + i*100000000
                pose = np.eye(4)[:3].ravel().tolist()
                views.append(dict(stamp_ns=ns, fx=16, fy=16, cx=7.5, cy=7.5,
                                  **{f't{j//4}{j%4}': v for j, v in enumerate(pose)}))
                if i != 1:
                    image = (x*3 + y*8 + i*3).astype('u1')
                    db.execute("INSERT INTO messages VALUES(3,?,?)", (ns, cdr(ns, image)))
                    cv2.imwrite(str(self.img/f'{ns}.png'), image)
                    previews.extend(cv2.imencode('.jpg', cv2.flip(image, -1))[1].tobytes())
                frames.append(dict(scan=i+1, stamp_ns=ns, points=256, end_point=256*(i+1),
                                   has_image=int(i != 1), end_photo=len(previews)))
        db.close()
        write_csv(self.cloud / 'frames.csv', frames)
        write_csv(self.cloud / 'optics.csv', views)
        (self.cloud/'camera.bin').write_bytes(previews)
        delta = np.eye(4)
        delta[0, 3] = .4
        self.event = dict(final=True, epoch=3,
                          rows=[[0, 0, 0, *np.eye(4)[:3].ravel()], [7, 512, 2, *delta[:3].ravel()]])
        self.corr = self.cloud/'corrections.jsonl'
        self.corr.write_text(json.dumps(self.event) + '\n')
        self.views = views

    def build(self, out, *source):
        path = self.root / out
        main(['prepare', '--out', str(path), '--cloud', str(self.cloud), *source])
        return json.loads((path/'scene.json').read_text())

    def test_pair_correction_cdr_image_and_preview(self):
        bag = self.build('bag', '--bag', str(self.root))
        images = self.build('images', '--images', str(self.img))
        preview = self.build('preview', '--preview')
        self.assertEqual(bag['frames'], images['frames'])
        self.assertEqual(bag['epoch'], 3)
        self.assertEqual(len(preview['frames']), 3)
        self.assertEqual([m['pose'][0][3] for m in bag['frames']], [0., .4, .4])
        for j in range(3):
            with np.load(self.root / 'bag' / f'{j:07d}.npz') as data:
                np.testing.assert_array_equal(data['z'], np.full((16, 16), 2.))
                img = data['image']
            with np.load(self.root / 'preview' / f'{j:07d}.npz') as data:
                self.assertLess(float(np.mean(abs(data['image'].astype(float) - img))), 2.)
        with self.assertRaises(FileExistsError):
            self.build('bag', '--bag', str(self.root))

    def test_extra_exposure_not_forced_to_wrong_lidar_time(self):
        file = self.root / 'all.csv'
        alternate = dict(self.views[0], stamp_ns=1050000001, camera='1', file='1000000001.png')
        write_csv(file, [dict(self.views[0], camera='0', file=''), alternate])
        extra = self.build('extra', '--all-poses', str(file), '--images', str(self.img))
        self.assertEqual([v['depth_pixels'] for v in extra['frames']], [256, 0])

    def test_simultaneous_camera_stack(self):
        file = self.root / 'all.csv'
        raw = self.root / 'raw.npy'
        write_csv(file, [dict(self.views[0], camera=str(i), image_id=i) for i in range(2)])
        np.save(raw, np.stack([np.full((16, 16), i, np.uint8) for i in (12, 205)]))
        extra = self.build('extra', '--all-poses', str(file), '--images', str(raw))
        self.assertEqual([m['camera'] for m in extra['frames']], ['0', '1'])
        with np.load(self.root / 'extra' / '0000001.npz') as data:
            self.assertTrue((data['image'] == 205).all())

    def test_bad_snapshots_rejected(self):
        starts = np.arange(4)*256
        self.corr.write_text(json.dumps(dict(self.event, final=False)))
        with self.assertRaises(ValueError):
            correction(self.corr, starts)
        self.event['rows'][1][1] += 1
        self.corr.write_text(json.dumps(self.event))
        with self.assertRaises(ValueError):
            correction(self.corr, starts)
        raw = self.build('native', '--native', '--preview')
        self.assertTrue(all(m['pose'][0][3] == 0. for m in raw['frames']))

    def test_kb4_lens_round_trip(self):
        k = np.array([40, 40, 19., 23., -.08, .02, -.002, .0005])
        validate_lens(k, (48, 48))
        pixels = np.array([[0., 0.], [19., 23.], [46., 47.]])
        ray = directions(pixels, k)
        xy = cv2.fisheye.distortPoints(ray[None, :, :2].copy(),
                                       np.array([[40., 0, 19.], [0., 40., 23.], [0., 0., 1.]]),
                                       k[4:])
        np.testing.assert_allclose(xy[0], pixels, atol=1e-6)
        z = sparse_depth(ray * 3, np.eye(4), k, (48, 48), .1, 80.)
        self.assertEqual(np.count_nonzero(z == 3.), 3)

    def test_already_corrected_geometry_rejected(self):
        ply = self.cloud / 'points.ply'
        ply.write_bytes(ply.read_bytes().replace(b'element vertex',
                         b'comment LPLI-SLAM corrected world coordinates in meters\nelement vertex'))
        with self.assertRaises(ValueError):
            self.build('repeated', '--preview')

    def test_nearest_positive_z(self):
        xyz = np.array([[0., 0, 4], [0., 0, 1.5], [0., 0, -1], [100., 10, 5]])
        z = sparse_depth(xyz, np.eye(4), np.array([2, 2, 4, 4]), (8, 8), .05, 10.)
        self.assertEqual(np.count_nonzero(z), 1)
        self.assertEqual(z[4, 4], 1.5)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_train_score_and_novel_pose_without_inputs(self):
        self.build('scene', '--bag', str(self.root))
        scene = str(self.root / 'scene')
        run = self.root / 'run'
        model = str(run / 'field.pt')
        opts = ['--batch', '64', '--coarse', '8', '--fine', '4']
        main(['train', '--scene', scene, '--out', str(run), '--holdout-every', '2',
              '--epochs', '2', '--rays', '64', '--width', '12', '--slots', '128',
              '--levels', '3', '--grid', '8', *opts])
        score = self.root / 'scores'
        main(['evaluate', '--scene', scene, '--model', model, '--out', str(score), *opts])
        result = json.loads((score / 'metrics.json').read_text())
        self.assertEqual(result['pooled']['pixels'], 256)
        self.assertEqual(result['images'][0]['index'], 1)
        with (run / 'loss.csv').open() as f:
            logs = list(csv.DictReader(f))
        self.assertLess(float(logs[-1]['loss']), float(logs[0]['loss']))
        self.assertTrue(np.isfinite(result['pooled']['ssim']))
        # Keep only the checkpoint visible to inference.
        with tempfile.TemporaryDirectory() as folder:
            isolated = Path(folder)
            net = isolated / 'lvi.pt'
            Path(model).rename(net)
            self.root.rename(self.root.with_suffix('.aside'))
            try:
                main(['render', '--model', str(net), '--move', '.01', '-.02', '0', '--yaw', '3',
                      '--out', str(isolated/'novel'), *opts])
                cam = json.loads((isolated/'novel/camera.json').read_text())
                self.assertAlmostEqual(cam['pose'][1][3], -.02)
                depth = np.load(isolated/'novel/depth_z_m.npy')
                self.assertEqual(depth.shape, (16, 16))
                self.assertTrue(np.isfinite(depth).all())
                main(['export', '--model', str(net), '--out', str(isolated/'mesh'),
                      '--resolution', '12', '--iso', '0.2'])
                self.assertIn(b'element face ', (isolated/'mesh/mesh.ply').read_bytes()[:300])
            finally:
                self.root.with_suffix('.aside').rename(self.root)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class Math(unittest.TestCase):
    def test_weights_and_intersection(self):
        import torch
        from nerf_mapping.field import weights, ray_intervals
        a, b = ray_intervals(torch.tensor([[0., 0., -2], [3., 0., -2]]),
                             torch.tensor([[0., 0., 1.], [0., 0., 1.]]), torch.tensor([[-1.]*3, [1.]*3]))
        self.assertEqual((a[0], b[0]), (1., 3.))
        self.assertEqual(a[1], b[1])
        density = torch.ones(2, 2, requires_grad=True)
        alpha = weights(density, torch.tensor([[1.5, 2.5], [1., 1.]]), a, b).sum(-1)
        self.assertAlmostEqual(alpha[0].item(), 1. - np.exp(-2.), places=6)
        self.assertEqual(alpha[1], 0.)
        alpha.sum().backward()
        self.assertAlmostEqual(density.grad[0].sum().item(), 2*np.exp(-2.), places=6)

    def test_mesh_watertight_and_outward(self):
        from nerf_mapping.surface import isosurface
        xyz = np.mgrid[-1:1:12j, -1:1:12j, -1:1:12j]
        p, f = isosurface(1 - np.sum(xyz**2, 0), np.array([[-1.]*3, [1.]*3]), .53)
        a, b, c = p[f].transpose(1, 0, 2)
        self.assertTrue(((np.cross(b-a, c-a) * a).sum(1) > 0).all())
        edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [0, 2]], f[:, [2, 1]]]), 1)
        self.assertTrue((np.unique(edges, axis=0, return_counts=True)[1] == 2).all())
