"""Convert immutable loop solutions into absolute per-keyframe display transforms."""
import json
from pathlib import Path
import time

import numpy as np


def check_table(entry, rows):
    blocks = entry['rows']
    if not (0 < entry['scan'] <= len(rows) and blocks):
        raise ValueError('Invalid correction range')
    last = -1
    for i, row in enumerate(blocks):
        if len(row)!=15 or any(type(k)!=int for k in row[:3]):
            raise ValueError('Invalid block record')
        _, point, scan = row[:3]
        if (i==0 and scan!=0) or not last < scan < entry['scan']:
            raise ValueError('Out-of-order keyframe range')
        if point != (rows[scan-1]['end_point'] if scan else 0):
            raise ValueError('Point and pose ranges do not match')
        last=scan
    m=np.array([r[3:] for r in blocks],dtype=float).reshape(-1,3,4)
    R=m[:,:,:3]
    if (not np.isfinite(m).all() or not np.allclose(R.transpose(0,2,1)@R,np.eye(3),atol=1e-5)
            or not np.allclose(np.linalg.det(R),1,atol=1e-5)):
        raise ValueError('Invalid rigid transform')


def solution(path, rows, calibration, epoch, final):
    with np.load(path,allow_pickle=False) as snap:
        ids,ns,opt=[snap[k] for k in ('kf_ids','kf_stamp_ns','kf_world')]
        if (int(snap['epoch'])!=epoch or bool(snap['final'])!=final or not len(ns)
                or opt.shape!=(len(ns),4,4) or len(ids)!=len(ns)
                or np.any(np.diff(ns)<=4000) or not np.allclose(opt[:,3],[0,0,0,1])):
            raise ValueError('Invalid loop snapshot')
    if not rows or rows[-1]['stamp_ns'] + 2000 < int(ns[-1]):
        return None
    stamps=np.array([r['stamp_ns'] for r in rows],dtype=np.int64)
    match=np.searchsorted(stamps,ns.astype(np.int64)-2000)
    if np.any(np.abs(stamps[match]-ns)>2000) or np.any(np.diff(match)<=0):
        raise ValueError('No matching native state for loop anchor')
    # Recover T_WB from the exact camera pose belonging to this scan.
    native=np.stack([rows[j]['optics'][0] for j in match]) @ np.linalg.inv(calibration['T_BC'])
    transforms=(opt @ np.linalg.inv(native))[:,:3].reshape(-1,12)
    # The first block includes any prefix before the first keyframe.
    match[0]=0
    blocks=[[int(k),rows[j-1]['end_point'] if j else 0,int(j),*m.tolist()]
            for j,k,m in zip(match,ids,transforms)]
    entry=dict(epoch=epoch,final=final,scan=len(rows),rows=blocks,
               snapshot_ns=path.stat().st_mtime_ns,ready_ns=time.time_ns())
    check_table(entry,rows)
    return entry


class Graph:
    def __init__(self,run,rec,cal):
        self.folder=Path(run)/'loop'/'history'
        self.rec=rec
        self.cal=cal
        self.epoch=0
        self.release={}

    def update(self,finishing=False):
        while True:
            epoch=self.epoch+1
            path=self.folder/f'map-epoch-{epoch}.npz'
            final=not path.exists()
            if final:
                if not finishing:
                    return
                epoch=self.epoch
                path=self.folder/f'map-epoch-{epoch}-final.npz'
                if not path.is_file():
                    if epoch:
                        raise ValueError('Missing final loop snapshot')
                    return
            # A saved run already contains future loop solutions. Release them
            # only once their last included pose has been replayed.
            if getattr(self.rec,'log_rate',None) is not None:
                if path not in self.release:
                    with np.load(path,allow_pickle=False) as snap:
                        self.release[path]=int(snap['last_frame_stamp_ns'])
                if (not self.rec.rows or
                        self.rec.rows[-1]['stamp_ns']+2000 < self.release[path]):
                    if finishing:
                        raise ValueError('Graph extends beyond the recorded trajectory')
                    return
            entry=solution(path,self.rec.rows,self.cal,epoch,final)
            if entry is not None and getattr(self.rec,'log_rate',None) is not None:
                entry['replayed']=True
            if entry is None:
                if finishing:
                    raise ValueError('Missing last map block')
                return
            with (self.rec.root/'corrections.jsonl').open('a') as f:
                f.write(json.dumps(entry,allow_nan=False,separators=(',',':'))+'\n')
            with self.rec.changed:
                self.rec.corrections.append(entry)
                self.rec.changed.notify_all()
            self.epoch=epoch
            if final:
                return


def restore(rec):
    with (rec.root/'corrections.jsonl').open() as f:
        for line in f:
            entry=json.loads(line)
            check_table(entry,rec.rows)
            expected=len(rec.corrections)+int(not entry['final'])
            if (entry['epoch']!=expected or (rec.corrections and
                    (rec.corrections[-1]['final'] or rec.corrections[-1]['scan']>entry['scan']))):
                raise ValueError('Invalid graph sequence')
            rec.corrections.append(entry)
