"""Export one completed format-2 recording without running LVI or the renderer."""
import argparse
from contextlib import closing, ExitStack
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

import numpy as np
from scipy.spatial.transform import Rotation

from cloud import CLOUD, EVENTS, Recording, header


# One 24-bit local point ID and one 8-bit gray value fit in a spill record.
TILE = 1 << 23
CHUNK = 1 << 17
VERTEX = np.dtype([('xyz', '<f4', 3), ('rgb', 'u1', 3), ('gray', 'u1'),
                   ('observed', 'u1'), ('intensity', '<f4')])
POSE_FIELDS = ('scan stamp_ns x y z qx qy qz qw first_point end_point '
               'has_image kf_id').split()


def ply_header(count, frame):
    return (f'ply\nformat binary_little_endian 1.0\n'
            f'comment LPLI-SLAM {frame} world coordinates in meters\n'
            f'comment observed 0 = no image sample, 1 = valid gray including black\n'
            f'element vertex {count}\n'
            f'property float x\nproperty float y\nproperty float z\n'
            f'property uchar red\nproperty uchar green\nproperty uchar blue\n'
            f'property uchar gray\nproperty uchar observed\n'
            f'property float intensity\nend_header\n').encode('ascii')


def partition_events(rec, buckets):
    """Bucket by point ID, not observation time. Later scans can color old points."""
    pos = 0
    with (rec.root/EVENTS).open('rb') as src:
        for row in rec.rows:
            end = row['end_point']
            start = end - row['points']
            # Each scan appends direct observations first, historical updates second.
            for count, low, high in ((row['direct'], start, end), (row['updated'], 0, start)):
                for i in range(0, count, CHUNK):
                    n = min(count - i, CHUNK)
                    pairs = np.fromfile(src, '<u4', n * 2).reshape(n, 2)
                    ids, gray = pairs.T
                    if ids.min() < low or ids.max() >= high or gray.max() > 255:
                        raise ValueError(f"Invalid gray event at scan {row['scan']}")
                    keys = ids // TILE
                    packed = ((ids % TILE) << 8) | gray
                    if keys.min() == keys.max():
                        packed.tofile(buckets[keys[0]])
                    else:
                        order = np.argsort(keys, kind='stable')
                        keys = keys[order]
                        packed = packed[order]
                        first = 0
                        for last in np.r_[np.flatnonzero(keys[1:] != keys[:-1]) + 1, n]:
                            packed[first:last].tofile(buckets[keys[first]])
                            first = last
                    pos += n
    if pos != len(rec.events):
        raise ValueError('Incomplete gray event stream')


def gray_codes(bucket, length):
    """Zero denotes missing. Code 1 is a measured black pixel."""
    codes = np.zeros(length, np.uint16)
    count = bucket.tell() // 4
    bucket.seek(0)
    for start in range(0, count, CHUNK):
        n = min(CHUNK, count - start)
        values = np.fromfile(bucket, '<u4', n)
        if len(values) != n:
            raise ValueError('Incomplete gray bucket')
        codes[values >> 8] = (values & 255) + 1
    if np.count_nonzero(codes) != count:
        raise ValueError('Duplicate gray event for a laser return')
    return codes


def write_cloud(rec, dest, blocks, frame):
    total = len(rec.points)
    # Sequential reads avoid faulting all three potentially multi-GB mappings into RSS.
    with ExitStack() as stack:
        buckets = [stack.enter_context(TemporaryFile(dir=dest))
                   for _ in range(0, total, TILE)]
        partition_events(rec, buckets)
        points = stack.enter_context((rec.root/CLOUD).open('rb'))
        points.seek(len(header(total)))
        strength = stack.enter_context((rec.root/'intensity.f32').open('rb'))
        out = stack.enter_context((dest/'map.ply').open('xb'))
        out.write(ply_header(total, frame))
        active = 0
        for tile, bucket in enumerate(buckets):
            base = tile * TILE
            limit = min(base + TILE, total)
            codes = gray_codes(bucket, limit - base)
            bucket.close()
            pos = base
            while pos < limit:
                # Empty scans can give consecutive anchors the same point offset.
                while active + 1 < len(blocks) and blocks[active + 1][1] <= pos:
                    active += 1
                stop = min(limit, pos + CHUNK)
                if active + 1 < len(blocks):
                    stop = min(stop, blocks[active + 1][1])
                n = stop - pos
                raw = np.fromfile(points, 'u1', n * 16).reshape(n, 16)
                xyz = raw[:, :12].view('<f4')
                v = np.empty(n, VERTEX)
                if frame == 'corrected':
                    transform = blocks[active][3]
                    v['xyz'] = xyz @ transform[:3, :3].T + transform[:3, 3]
                else:
                    v['xyz'] = xyz
                if not np.isfinite(v['xyz']).all():
                    raise ValueError('Invalid laser coordinates')
                color = codes[pos-base:stop-base]
                seen = color != 0
                v['observed'] = seen
                v['gray'] = np.where(seen, color - 1, 0)
                v['rgb'] = np.where(seen[:, None], v['gray'][:, None], raw[:, 12:15])
                intensity = np.fromfile(strength, '<f4', n)
                if len(intensity) != n:
                    raise ValueError('Incomplete intensity stream')
                v['intensity'] = intensity
                v.tofile(out)
                pos = stop
            del codes


def write_trajectory(rec, path, blocks, offset):
    """Pose in the exported map frame. The point interval is zero-based, half open."""
    with path.open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(POSE_FIELDS)
        active = 0
        for i, row in enumerate(rec.rows):
            if active + 1 < len(blocks) and blocks[active + 1][2] <= i:
                active += 1
            keyframe, _, _, correction = blocks[active]
            pose = correction @ row['optics'][0] @ offset
            quat = Rotation.from_matrix(pose[:3, :3]).as_quat()
            end = row['end_point']
            writer.writerow([row['scan'], row['stamp_ns'], *pose[:3, 3], *quat,
                             end - row['points'], end, row['has_image'], keyframe])


def body_offset(calibration):
    bc = np.array(json.loads(Path(calibration).read_text())['T_BC'], dtype=float)
    if (bc.shape != (4, 4) or not np.isfinite(bc).all()
            or not np.allclose(bc[3], [0, 0, 0, 1])
            or not np.allclose(bc[:3, :3].T @ bc[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(bc[:3, :3]) <= 0):
        raise ValueError('Expected a rigid T_BC calibration')
    return np.linalg.inv(bc)


def export(recording, destination, *, before=False, calibration=None):
    dest = Path(destination)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f'Choose a new export directory: {dest}')
    rec = Recording(Path(recording), replay=True)
    with closing(rec.photo):
        meta = json.loads((rec.root/'summary.json').read_text())
        if meta['corrections'] != len(rec.corrections):
            raise ValueError('Incomplete correction log')
        table = rec.corrections[-1] if rec.corrections else None
        blocks = []
        if table:
            if not table['final'] or table['scan'] != len(rec.rows):
                raise ValueError('Missing final map solution')
            # Each table is absolute. Never compose the previous epochs.
            for keyframe, point, scan, *matrix in table['rows']:
                transform = np.eye(4)
                if not before:
                    transform[:3] = np.reshape(matrix, (3, 4))
                blocks.append((keyframe, point, scan, transform))
        else:
            blocks.append((None, 0, 0, np.eye(4)))
        frame = 'corrected' if table and not before else 'native'
        summary = dict(frame=frame, scans=len(rec.rows), points=len(rec.points),
                       gray=len(rec.events), blocks=len(blocks), epoch=table['epoch'] if table else None)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as temp:
            stage = Path(temp)/'export'
            stage.mkdir()
            write_trajectory(rec, stage/'trajectory.csv', blocks, np.eye(4))
            if calibration is not None:
                write_trajectory(rec, stage/'body_trajectory.csv', blocks, body_offset(calibration))
            write_cloud(rec, stage, blocks, frame)
            stage.rename(dest)
        return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path, help='completed cloud recording directory')
    parser.add_argument('destination', type=Path, help='new directory for map.ply and trajectory.csv')
    parser.add_argument('--before', action='store_true',
                        help='export native coordinates, retaining the same final gray observations')
    parser.add_argument('--calibration', type=Path,
                        help='matching data/calibration.json to also export body_trajectory.csv')
    print(json.dumps(export(**vars(parser.parse_args())), sort_keys=True))
