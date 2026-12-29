"""Small, on-disk format-2 fixtures exercise streaming across tile and block boundaries."""
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cloud
import export


def anchor(key, point, scan, tx, rotate=False):
    matrix = np.eye(3, 4)
    if rotate:
        matrix[:2, :2] = [[0, -1], [1, 0]]
    matrix[0, 3] = tx
    return [key, point, scan, *matrix.ravel().tolist()]


def recording(root, corrected=True, shaded=True):
    root.mkdir()
    data = np.empty((7, 16), np.uint8)
    data[:, :12].view('<f4')[:] = [[i, 1, 0] for i in range(7)]
    data[:, 12:] = [120, 171, 195, 0]
    (root/cloud.CLOUD).write_bytes(cloud.header(len(data)) + data.tobytes())
    np.array([5, 8, .5, 105, 64, -1, 1024], '<f4').tofile(root/'intensity.f32')
    events = [(1, 255), (4, 125), (2, 200), (5, 8), (0, 0), (3, 90)] if shaded else []
    np.array(events, '<u4').tofile(root/cloud.EVENTS)
    photo = point = event = 0
    with (root/'frames.csv').open('w', newline='') as f, (root/'optics.csv').open('w', newline='') as o:
        frames = csv.DictWriter(f, fieldnames=cloud.FIELDS)
        frames.writeheader()
        optics = csv.writer(o)
        optics.writerow(cloud.CAMERA_FIELDS)
        for i, (n, direct, old) in enumerate([(2, 1, 0), (0, 0, 0), (3, 2, 0), (2, 1, 2)]):
            if not shaded:
                direct = old = 0
            camera = np.eye(3, 4)
            camera[0, 3] = i
            stamp = 1600000000000000001 + i * 100000000
            optics.writerow([stamp, 100, 100, 40, 40, *camera.ravel()])
            image = int(bool(n and shaded))
            photo += image
            point += n
            event += direct + old
            row = dict.fromkeys(cloud.FIELDS, 0)
            row.update(scan=i+1, stamp_ns=stamp, points=n, raw_points=n+1, direct=direct,
                       updated=old, end_point=point, end_event=event, end_photo=photo,
                       has_image=image, px=i, dz=-1)
            frames.writerow(row)
    (root/'camera.bin').write_bytes(bytes(photo))
    tables = [
        dict(epoch=1, scan=2, final=False, rows=[anchor(0, 0, 0, 1000)]),
        dict(epoch=1, scan=4, final=True,
             rows=[anchor(0, 0, 0, 10), anchor(1, 2, 1, 20), anchor(2, 2, 2, 30, True)])
    ] if corrected else []
    (root/'corrections.jsonl').write_text(''.join(json.dumps(t)+'\n' for t in tables))
    (root/'summary.json').write_text(json.dumps(dict(profile='lab', minimum_m=0.0, format=2,
                                                   points=7, gray=event, scans=4,
                                                   corrections=len(tables))))
    (root/'complete').write_text('4\n')


def read_ply(path):
    header, raw = path.read_bytes().split(b'end_header\n', 1)
    assert b'element vertex 7\n' in header
    assert b'property uchar gray\nproperty uchar observed\nproperty float intensity\n' in header
    assert len(raw) == 7 * 21
    return np.frombuffer(raw, dtype=[('xyz', '<f4', 3), ('rgb', 'u1', 3), ('gray', 'u1'),
                                     ('seen', 'u1'), ('intensity', '<f4')])


def trajectory(path):
    with path.open() as f:
        return list(csv.DictReader(f))


class ExportTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/'recording'
        self.dest = Path(tmp.name)/'output'
        for field, value in [('TILE', 3), ('CHUNK', 2)]:
            item = patch.object(export, field, value)
            item.start()
            self.addCleanup(item.stop)

    def test_absolute_blocks_late_observations_and_camera_body_agree(self):
        recording(self.root)
        cal = self.root.parent/'calibration.json'
        bc = np.eye(4)
        bc[0, 3] = 1
        cal.write_text(json.dumps({'T_BC': bc.tolist()}))
        summary = export.export(self.root, self.dest, calibration=cal)
        self.assertEqual(summary, dict(frame='corrected', points=7, gray=6, scans=4, blocks=3, epoch=1))
        ply = read_ply(self.dest/'map.ply')
        np.testing.assert_array_equal(ply['xyz'], [[10, 1, 0], [11, 1, 0]] +
                                      [[29, i, 0] for i in range(2, 7)])
        np.testing.assert_array_equal(ply['intensity'], [5, 8, .5, 105, 64, -1, 1024])
        np.testing.assert_array_equal(ply['seen'], [1]*6 + [0])
        np.testing.assert_array_equal(ply['gray'], [0, 255, 200, 90, 125, 8, 0])
        np.testing.assert_array_equal(ply['rgb'][:6], np.repeat(ply['gray'][:6, None], 3, axis=1))
        np.testing.assert_array_equal(ply['rgb'][6], [120, 171, 195])
        camera = trajectory(self.dest/'trajectory.csv')
        body = trajectory(self.dest/'body_trajectory.csv')
        self.assertEqual(camera[0]['stamp_ns'], '1600000000000000001')
        self.assertEqual([int(r['kf_id']) for r in camera], [0, 1, 2, 2])
        self.assertEqual([int(r['first_point']) for r in camera], [0, 2, 2, 5])
        self.assertEqual([int(r['end_point']) for r in camera], [2, 2, 5, 7])
        self.assertEqual([float(r['x']) for r in camera], [10, 21, 30, 30])
        self.assertEqual([float(r['y']) for r in camera], [0, 0, 2, 3])
        self.assertEqual([float(r['x']) for r in body], [9, 20, 30, 30])
        self.assertEqual([float(r['y']) for r in body], [0, 0, 1, 2])
        self.assertAlmostEqual(float(body[3]['qz']), np.sqrt(.5))
        self.assertAlmostEqual(float(body[3]['qw']), np.sqrt(.5))

    def test_before_preserves_observations_and_input(self):
        recording(self.root)
        original = (self.root/cloud.CLOUD).read_bytes()
        export.export(self.root, self.dest, before=True)
        ply = read_ply(self.dest/'map.ply')
        np.testing.assert_array_equal(ply['xyz'], [[i, 1, 0] for i in range(7)])
        np.testing.assert_array_equal(ply['seen'], [1]*6 + [0])
        np.testing.assert_array_equal(ply['gray'], [0, 255, 200, 90, 125, 8, 0])
        self.assertEqual([float(r['x']) for r in trajectory(self.dest/'trajectory.csv')], [0, 1, 2, 3])
        self.assertFalse((self.dest/'body_trajectory.csv').exists())
        with self.assertRaises(FileExistsError):
            export.export(self.root, self.dest)
        self.assertEqual((self.root/cloud.CLOUD).read_bytes(), original)

    def test_no_corrections_no_observations(self):
        recording(self.root, corrected=False, shaded=False)
        result = export.export(self.root, self.dest)
        self.assertEqual(result['frame'], 'native')
        self.assertEqual(result['gray'], 0)
        ply = read_ply(self.dest/'map.ply')
        np.testing.assert_array_equal(ply['seen'], [0]*7)
        np.testing.assert_array_equal(ply['rgb'], [[120, 171, 195]]*7)

    def test_corrupt_events_leave_no_partial_output(self):
        recording(self.root)
        path = self.root/cloud.EVENTS
        original = np.fromfile(path, '<u4').reshape(-1, 2)
        for index, replacement in [(5, [1, 8]), (1, [4, 256]), (0, [4, 7]), (5, [5, 3])]:
            with self.subTest(replacement=replacement):
                events = original.copy()
                events[index] = replacement
                events.tofile(path)
                with self.assertRaises(ValueError):
                    export.export(self.root, self.dest)
                self.assertFalse(self.dest.exists())

    def test_missing_final_epoch_rejected(self):
        recording(self.root)
        (self.root/'corrections.jsonl').write_text('')
        with self.assertRaisesRegex(ValueError, 'correction'):
            export.export(self.root, self.dest)
        self.assertFalse(self.dest.exists())


if __name__ == '__main__':
    unittest.main()
