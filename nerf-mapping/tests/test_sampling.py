"""Offline budgets, pixel coverage and depth semantics. No optimizer or model."""
from contextlib import redirect_stderr
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from nerf_mapping.__main__ import parse_args
from nerf_mapping.plan import budget, split
from nerf_mapping.sampling import epoch_batches, pixel_groups


class Budget(unittest.TestCase):
    def test_cli_without_site_packages(self):
        # A budget must also work on a machine without torch, cv2 or numpy.
        for count, rays in [(1353, 526046400), (1357, 527601600)]:
            output = subprocess.check_output([
                sys.executable, '-BS', '-m', 'nerf_mapping', 'plan', '--frames', str(count),
                '--size', '720', '540', '--epochs', '2', '--ms-per-step', '15'],
                cwd=Path(__file__).resolve().parents[1])
            plan = json.loads(output)
            self.assertEqual(plan['source'], 'hypothetical')
            self.assertEqual(plan['total_rays'], 2*rays)
            self.assertEqual(plan['total_steps'], 2*((rays+511)//512))
            self.assertEqual(plan['last_batch'], (rays-1) % 512 + 1)
            self.assertAlmostEqual(plan['compute_hours'], plan['total_steps']*15/3600000, 4)

    def test_invalid_plan(self):
        for invalid in [[], ['--size', '2', '3', '--holdout-every', '3'],
                        ['--size', '1', '2', '--ms-per-step', '-1']]:
            with self.assertRaises(ValueError):
                budget(parse_args(['plan', '--frames', '10', *invalid]))

    def test_sampled_defaults_and_explicit_override(self):
        args = ['train', '--scene', 'inputs', '--out', 'outputs']
        sampled = parse_args(args)
        self.assertEqual((sampled.epochs, sampled.batch, sampled.coarse, sampled.fine,
                          sampled.rays, sampled.all_pixels), (24, 256, 96, 48, 2048, False))
        full = parse_args(args + ['--all-pixels'])
        self.assertEqual((full.epochs, full.batch, full.coarse, full.fine, full.rays),
                         (1, 512, 24, 12, None))
        other = parse_args(args + ['--batch', '256', '--all-pixels', '--epochs', '2'])
        self.assertEqual((other.batch, other.epochs), (256, 2))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(args + ['--all-pixels', '--rays', '1024'])


class PixelPass(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.frames = []
        self.images = []
        self.depths = []
        for i, (h, w, stamp) in enumerate([(2, 3, 10), (1, 4, 20), (3, 2, 30),
                                            (2, 3, 30), (1, 2, 40), (3, 4, 50)]):
            image = np.arange(h*w, dtype='u1').reshape(h, w)
            depth = np.zeros((h, w), dtype='f4')
            if i == 0:
                depth[:] = 2.
            if i == 5:
                depth[1, 1] = 3.
            np.savez(self.root/f'{i:07d}.npz', image=image, z=depth)
            digest = hashlib.sha256(image.tobytes()+depth.tobytes()).hexdigest()
            self.frames.append(dict(shape=[h, w], k=[3., 2., 1., .5], stamp_ns=stamp,
                                    pose=np.eye(4).tolist(), camera=str(int(i == 3)),
                                    nearest_scan_dt_ns=0, sha256=digest,
                                    depth_pixels=int(np.count_nonzero(depth))))
            self.images.append(image)
            self.depths.append(depth)
        self.meta = self.root/'scene.json'
        self.meta.write_text(json.dumps(dict(version=1, source='images', epoch=1, frames=self.frames)))
        self.base = ['--scene', str(self.root), '--batch', '7']
        self.args = parse_args(['train', *self.base, '--out', 'unused', '--all-pixels', '--views', '2'])

    def batches(self, indices):
        return list(epoch_batches(self.args, self.frames, indices, np.random.default_rng(40)))

    def test_pixel_identity_depth_and_tail(self):
        batches = self.batches(list(range(6)))
        plan = budget(parse_args(['plan', *self.base]))
        self.assertEqual(len(batches), plan['steps_per_pass'])
        self.assertTrue(all(len(b) == 7 for b in batches[:-1]))
        self.assertEqual(len(batches[-1]), plan['last_batch'])
        rays = np.concatenate(batches)
        self.assertEqual(np.count_nonzero(rays[:, 6]), plan['depth_per_pass'])
        self.assertEqual(np.count_nonzero(rays[:, 6] == 0), plan['gray_only_per_pass'])
        for i, image in enumerate(self.images):
            rows = rays[rays[:, 8] == i]
            xy = rows[:, 3:5] / rows[:, 5:6] * [3., 2.] + [1., .5]
            x, y = np.rint(xy).astype(int).T
            ids = np.ravel_multi_index((y, x), image.shape)
            np.testing.assert_array_equal(np.sort(ids), np.arange(image.size))
            np.testing.assert_array_equal(np.rint(rows[:, 7]*255), image[y, x])
            np.testing.assert_allclose(rows[:, 6]*rows[:, 5], self.depths[i][y, x], atol=1e-6)
        np.testing.assert_array_equal(rays, np.concatenate(self.batches(list(range(6)))))

    def test_excluded_images_never_loaded(self):
        fit, held = split(self.frames, 3, 1)
        self.assertEqual(held, [2, 3])
        self.assertEqual(fit, [0, 5])
        for i in (1, 2, 3, 4):
            (self.root/f'{i:07d}.npz').unlink()
        plan = budget(parse_args(['plan', *self.base, '--holdout-every', '3', '--margin', '1']))
        self.assertEqual((plan['fit_images'], plan['excluded'], plan['holdout']), (2, 2, 2))
        rays = np.concatenate(self.batches(fit))
        self.assertEqual(len(rays), 18)
        self.assertEqual(len(rays), plan['total_rays'])
        self.assertEqual(set(rays[:, 8]), {0, 5})

    def test_mixed_sizes_multiple_rounds(self):
        sizes = [720*540, 4097, 1, 8192, 720*540]
        seen = [np.zeros(n, dtype='i4') for n in sizes]
        for group in pixel_groups(sizes, 4, np.random.default_rng(42)):
            self.assertLessEqual(len(group), 4)
            for i, ids in group:
                np.add.at(seen[i], ids, 1)
        self.assertTrue(all(np.all(a == 1) for a in seen))

    def test_no_implicit_sync_for_legacy_metadata(self):
        scene = json.loads(self.meta.read_text())
        del scene['frames'][0]['nearest_scan_dt_ns']
        self.meta.write_text(json.dumps(scene))
        with self.assertRaisesRegex(ValueError, "nearest_scan_dt_ns"):
            budget(parse_args(['plan', *self.base]))

    def test_bad_depth_count(self):
        self.frames[0]['depth_pixels'] -= 1
        with self.assertRaisesRegex(ValueError, "depth pixel count"):
            self.batches([0])

    def test_legacy_sampling_still_with_replacement(self):
        self.args = parse_args(['train', *self.base, '--out', 'unused', '--rays', '19'])
        rays = np.concatenate(self.batches([0, 1]))
        self.assertEqual(np.count_nonzero(rays[:, 8] == 0), 19)
        self.assertEqual(np.count_nonzero(rays[:, 8] == 1), 19)
