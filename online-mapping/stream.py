"""Non-blocking full-scan transfer. Use all commit stamps, even without a camera."""
import csv
import ctypes as ct
from functools import lru_cache
import mmap
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from scipy.spatial.transform import Rotation


@lru_cache(None)
def native():
    p = ct.c_void_p
    with tempfile.TemporaryDirectory() as d:
        so = Path(d)/'ring.so'
        subprocess.run(['c++','-std=c++17','-O3','-fPIC','-shared',
                        str(Path(__file__).with_name('ring.cpp')),'-o',str(so)],check=True)
        lib = ct.CDLL(str(so))
    lib.ring_bytes.restype = lib.ring_capacity.restype = ct.c_size_t
    lib.take_scan.argtypes = [p,ct.c_uint64,p,p]
    lib.publish_xyz.argtypes = [p,p,ct.c_int,p,ct.c_float,p,p]
    return lib

class Rows:
    """Tail newline-terminated CSV records without accepting a partial write."""
    def __init__(self, path):
        self.path = path
        self.pos = 0
        self.names = None

    def take(self):
        if not self.path.exists():
            return
        with self.path.open('rb') as f:
            f.seek(self.pos)
            for line in f:
                if not line.endswith(b'\n'):
                    return
                self.pos += len(line)
                row = next(csv.reader([line.decode()]))
                if self.names is None:
                    self.names = row
                else:
                    if len(row) != len(self.names):
                        raise ValueError(f'Invalid row in {self.path.name}')
                    yield dict(zip(self.names, row))


def camera_pose(pose, cal):
    body = np.eye(4)
    body[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    body[:3, 3] = pose[:3]
    return body @ cal['T_BC']


def world(xyz, strength, matrix, minimum, dst, intensity):
    n = len(xyz)
    t = np.ascontiguousarray(matrix[:3], dtype='f8')
    if not (xyz.dtype == np.float32 and xyz.shape == (n,3) and xyz.flags.c_contiguous
            and strength.dtype == np.float32 and strength.shape == (n,) and strength.flags.c_contiguous
            and dst.dtype == np.uint8 and dst.shape == (n,16) and dst.flags.c_contiguous and dst.flags.writeable
            and intensity.shape == (n,) and intensity.flags.c_contiguous and intensity.dtype == np.float32
            and intensity.flags.writeable and t.shape == (3,4) and np.isfinite(t).all()
            and 0 < n <= native().ring_capacity() and 0 <= minimum < 50):
        raise ValueError('Invalid cloud buffer, shape, or pose')
    return native().publish_xyz(xyz.ctypes.data,strength.ctypes.data,n,t.ctypes.data,minimum,
                                dst.ctypes.data,intensity.ctypes.data)


def scans(run, low_load=False):
    """Read poses before map commit, then wait for the matching committed points."""
    lib = native()
    path = run/'replay'/'deskew.ring'
    end = run/'exit-code.txt'
    deadline = time.monotonic()+160
    while not (path.is_file() and path.stat().st_size == lib.ring_bytes()):
        if end.exists() or time.monotonic()>deadline:
            raise RuntimeError('Missing scan ring. Rebuild LVI with online_ring.hpp and enable LVI_ONLINE_REQUEST.')
        time.sleep(.01)
    with path.open('r+b') as fd, mmap.mmap(fd.fileno(),lib.ring_bytes()) as ring:
        address = ct.addressof(ct.c_char.from_buffer(ring))
        reader = Rows(run/'data/states.csv')
        info = np.zeros(2,np.uint64)
        seq = last = 0
        while True:
            ended = end.exists()
            for row in reader.take():
                seq += 1
                pose = [float(row[k]) for k in ('px','py','pz','qx','qy','qz','qw')]
                stamp = int(row['stamp_ns'])
                packet = np.empty(lib.ring_capacity()*4, np.float32)
                timeout = time.monotonic()+6
                while True:
                    n = lib.take_scan(address,seq,info.ctypes.data,packet.ctypes.data)
                    if n:
                        break
                    if time.monotonic()>timeout:
                        raise RuntimeError(f'Lost scan {seq} at {stamp}')
                    time.sleep(.001)
                if n<0 or abs(int(info[0])-stamp)>2000 or stamp<=last:
                    raise ValueError(f'Unpaired pose and scan {seq}')
                last=stamp
                deadline = time.monotonic()+160
                yield stamp,pose,packet[:3*n].reshape(n,3),packet[3*n:4*n],int(info[1]),time.time_ns()
            if ended:
                if end.read_text().strip() != '0' or not seq:
                    raise RuntimeError('Localization did not complete')
                return
            if time.monotonic()>deadline:
                raise TimeoutError('No new laser scans')
            time.sleep(.008 if low_load else .001)
