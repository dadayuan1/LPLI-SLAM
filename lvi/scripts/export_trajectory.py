"""Export committed keyframes using the authoritative exposure-time filter states."""
import argparse
from bisect import bisect_left, bisect_right
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def rows(file):
    with file.open(newline='') as f:
        yield from csv.DictReader(f)


def unique_index(times, stamp, tol=2000):
    i = bisect_left(times, stamp - tol)
    if bisect_right(times, stamp + tol) != i + 1:
        raise ValueError(f'Missing or ambiguous state for stamp {stamp}')
    return i


def pose(row):
    pos = np.array([row[k] for k in ('px','py','pz')], float)
    q = np.array([row[k] for k in ('qx','qy','qz','qw')], float)
    if not np.isfinite(pos).all() or not abs(np.linalg.norm(q)-1) < 1e-5:
        raise ValueError('Invalid state pose')
    T = np.eye(4)
    T[:3,:3] = Rotation.from_quat(q).as_matrix()
    T[:3,3] = pos
    return T


def camera_rows(run):
    data = run / 'data'
    cal = json.loads((data/'calibration.json').read_text())
    bc = np.asarray(cal['T_BC'],float)
    if (bc.shape != (4,4) or not np.isfinite(bc).all()
            or not np.allclose(bc[3],[0,0,0,1])
            or not np.allclose(bc[:3,:3].T @ bc[:3,:3],np.eye(3),atol=1e-6)
            or abs(np.linalg.det(bc[:3,:3])-1) > 1e-6):
        raise ValueError('Invalid T_BC')
    times, poses = [], []
    for row in rows(data/'states.csv'):
        t = int(row['stamp_ns'])
        if t <= 0 or (times and times[-1] >= t):
            raise ValueError('Non-increasing filter time')
        times.append(t)
        poses.append(pose(row))
    keys, result = set(), []
    for row in rows(data/'keyframes.csv'):
        key = (int(row['map_id']),int(row['kf_id']))
        stamp = int(row['stamp_ns'])
        i = unique_index(times,stamp)
        if key in keys or (result and times[i]<=result[-1][0]):
            raise ValueError('Duplicate or unordered keyframe')
        keys.add(key)
        camera = poses[i] @ bc
        K = np.array([row[k] for k in ('fx','fy','cx','cy')],float)
        if not np.allclose(K,cal['intrinsics'],atol=1e-3,rtol=0):
            raise ValueError('Keyframe intrinsics differ from calibration')
        result.append([times[i],stamp,*key,*camera[:3,3],
                       *Rotation.from_matrix(camera[:3,:3]).as_quat(),*K])
    if not result:
        raise ValueError('No committed keyframes')
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run',type=Path)
    ap.add_argument('csv',type=Path)
    args = ap.parse_args()
    if (args.run/'exit-code.txt').read_text().strip() != '0':
        ap.error('Incomplete run')
    output = camera_rows(args.run)
    with args.csv.open('x',newline='') as f:
        writer = csv.writer(f)
        writer.writerow('stamp_ns kf_stamp_ns map_id kf_id tx ty tz qx qy qz qw fx fy cx cy'.split())
        writer.writerows(output)
    print(len(output),'native T_WC poses exported')


if __name__ == '__main__':
    main()
