"""Lossless I/O only for split LVI and map runs. No rendering or map integration."""
import argparse
import csv
from itertools import zip_longest
import math
import os
from pathlib import Path
import time

import numpy as np

from stream import native, scans


def record(root):
    native()
    (root/'io.ready').touch(exist_ok=False)
    deadline=time.monotonic()+240
    while not (root/'run/manifest.json').is_file():
        if time.monotonic()>deadline:
            raise TimeoutError('No LVI manifest')
        time.sleep(.05)
    with (root/'deskew.raw').open('xb') as f, (root/'index.csv').open('x',buffering=1) as index:
        writer=csv.writer(index)
        writer.writerow(['stamp_ns','count','bytes','copy_ns','received_ns'])
        for stamp,_,xyz,strength,copy,received in scans(root/'run',True):
            for arr in (xyz,strength):
                if f.write(memoryview(arr).cast('B'))!=arr.nbytes:
                    raise OSError('Incomplete point record')
            writer.writerow([stamp,len(xyz),f.tell(),copy,received])
        size=f.tell()
    (root/'io.done').write_text(str(size)+'\n')


def replay(run, output, rate):
    """Schedule at sensor time. Preserve every scan if loading is late."""
    root=run.parent
    raw=root/'deskew.raw'
    if (not math.isfinite(rate) or not .01<=rate<=100 or
            (run/'exit-code.txt').read_text().strip()!='0' or
            raw.stat().st_size!=int((root/'io.done').read_text())):
        raise ValueError('Invalid rate or unfinished input')
    with raw.open('rb') as f,(root/'index.csv').open() as index, \
            (run/'data/states.csv').open() as states,(output/'replay.csv').open('x',buffering=1) as timing:
        writer=csv.writer(timing)
        writer.writerow(['stamp_ns','due_ns','available_ns'])
        first=last=None
        for row,pose in zip_longest(csv.DictReader(index),csv.DictReader(states)):
            if row is None or pose is None:
                raise ValueError('Point and pose stream lengths differ')
            stamp,count=int(row['stamp_ns']),int(row['count'])
            if not (0<count<=native().ring_capacity() and stamp==int(pose['stamp_ns'])
                    and (last is None or stamp>last) and f.tell()+16*count==int(row['bytes'])):
                raise ValueError('Misaligned point log')
            if first is None:
                first=stamp
                start=time.monotonic_ns()+2_000_000_000
                wall=time.time_ns()+start-time.monotonic_ns()
            last=stamp
            data=np.fromfile(f,dtype='<f4',count=4*count)
            if data.size!=4*count:
                raise ValueError('Truncated scan')
            body=[float(pose[k]) for k in ('px','py','pz','qx','qy','qz','qw')]
            delta=round((stamp-first)/rate)
            time.sleep(max(0,start+delta-time.monotonic_ns())*1e-9)
            available=time.time_ns()
            writer.writerow([stamp,wall+delta,available])
            yield stamp,body,data[:3*count].reshape(count,3),data[3*count:],0,available
        if last is None or f.read(1):
            raise ValueError('Empty or trailing point data')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    os.umask(0o077)
    record(parser.parse_args().root)
