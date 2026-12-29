"""Online cam0 metric-translation BA. The asynchronous worker receives only committed data."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation


class LeverBA:
    def __init__(self, data, fourfold=False):
        self.path = Path(data).parent
        self.commit = self.path / 'lever_commit.json'
        if self.commit.exists():
            raise FileExistsError('Expected a fresh BA output directory')
        self.worker = subprocess.Popen([sys.executable, __file__, str(data)] + (['--fourfold'] if fourfold else []))
        from live_imu import LiveInertialCheck
        self.admission=LiveInertialCheck(self.path)
        self.previous = None
        self.position = None
        self.raw = 0
        self.rejected_through = -1
        self.native_metric_position=None
        self.native_previous=None
        self.trace = (self.path/'lever_first_outputs.csv').open('w', buffering=1)
        self.trace.write('raw,gain,source_raw,tracks,train,test,compute_ms,input_x,input_y,input_z,output_x,output_y,output_z\n')

    def pose(self, raw, position, native, rebase, limit):
        from correction_lifetime import within_step
        if self.worker.poll() is not None:
            raise RuntimeError('Monocular BA worker stopped early')
        position = np.asarray(position,dtype=float)
        if self.previous is not None and raw != self.raw + 1:
            raise ValueError('Missing pose increment')
        gain, source, tracks, train, test, cost = 1., 0, 0, 0, 0, 0.
        if self.commit.exists():
            history=json.loads(self.commit.read_text())
            # Each candidate must have completed in this wall-clock run; settle four more exposures.
            for entry in reversed(history):
                if self.rejected_through < entry[1] <= raw-5:
                    gain, source, tracks, train, test, cost = entry
                    break
        gain=self.admission.select(raw,gain)
        self.latest_gain = gain
        self.latest_source = source
        native=np.asarray(native,dtype=float)
        if self.native_previous is None:
            self.native_metric_position=native.copy()
        else:
            self.native_metric_position+=gain*(native-self.native_previous)
        self.native_previous=native.copy()
        if rebase:
            # The independent gain history stays valid. Remove the integral of
            # the expired rigid transform and carry only the native-motion branch.
            self.position=self.native_metric_position+(position-native)
        elif self.previous is None:
            self.position = position.copy()
        else:
            self.position += gain*(position-self.previous)
        self.proposed_step=float(np.linalg.norm(self.position-native))
        self.output_rejected=not within_step(self.position,native,limit)
        if self.output_rejected:
            self.rejected_through=max(self.rejected_through,source)
            self.latest_gain,self.latest_source=1.,0
            self.position=native.copy()
            self.native_metric_position=native.copy()
            self.previous=native.copy()
        else:
            self.previous=position.copy()
        self.raw = raw
        self.trace.write(','.join(map(str,(raw,gain,source,tracks,train,test,cost,*position,*self.position)))+'\n')
        return self.position.copy()

    def close(self):
        self.admission.close()
        self.trace.close()
        if self.worker.poll() is None:
            self.worker.terminate()
            self.worker.wait(timeout=5)


def factor(track):
    cams, arms, rots, rays, dirs = [np.array(x) for x in zip(*track)]
    centers = cams-cams[0]
    arms = arms-arms[0]
    N = np.eye(3)-dirs[:,:,None]*dirs[:,None,:]
    X = np.linalg.solve(N.sum(0),np.einsum('nij,nj->i',N,centers))
    Rt = rots.transpose(0,2,1)
    for _ in range(2):
        p = np.einsum('nij,nj->ni',Rt,X-centers)
        if p[:,2].min()<.4 or p[:,2].max()>30:return
        uv = p[:,:2]/p[:,2,None]
        # The camera's two focal lengths are taken from the committed keyframes.
        e = ((uv-rays)*FOCAL).ravel()
        A = (Rt[:,:2,:]-uv[:,:,None]*Rt[:,2:3,:])*(FOCAL[None,:,None]/p[:,2,None,None])
        d = -np.einsum('nij,nj->ni',A,arms).ravel()
        A = A.reshape(-1,3)
        P = np.linalg.solve(A.T@A,A.T)
        X -= P@e
    e -= A@(P@e)
    d -= A@(P@d)
    rms,info = np.sqrt(np.mean(e*e)),d@d
    if rms<1.5 and info>.00005:return info,float(d@e),rms


class Tail:
    def __init__(self, path):
        self.f=path.open('rb')
        self.names=self.f.readline().decode().strip().split(',')
    def rows(self, end):
        if end is None:
            start=self.f.tell()
            blob=self.f.read()
            last=blob.rfind(b'\n')+1
            self.f.seek(start+last)
            blob=blob[:last]
        else:
            blob=self.f.read(end-self.f.tell())
        return csv.DictReader(blob.decode().splitlines(),fieldnames=self.names)


def worker(data, fourfold=False):
    global FOCAL
    data=Path(data); output=data.parent
    files=['keyframe_ready','keyframes','point_observations']
    while not all((data/f'{n}.csv').is_file() and (data/f'{n}.csv').stat().st_size for n in files) or not (output/'exposures.csv').exists() or not (data/'calibration.json').is_file():
        time.sleep(.01)
    cal=json.loads((data/'calibration.json').read_text())
    tb=np.array(cal['T_BC'])
    local_arm=tb[:3,:3].T@tb[:3,3]
    ready,kfs,measurements=[Tail(data/f'{n}.csv') for n in files]
    stamps=np.empty(0,dtype=np.int64)
    poses={};tracks={};used=set();previous_kf=-1
    history=[];ledger=[]
    gate=None
    if fourfold:
        from fold_gate import FoldGate
        gate=FoldGate()
    factors=(output/'lever_factors.csv').open('w',buffering=1)
    factors.write('raw,kf,point_id,chi_rms,J2,Jr\n')
    jobs=(output/'lever_jobs.csv').open('w',buffering=1)
    jobs.write('raw,kf,stamp_ns,upstream_ready_ns,ba_done_monotonic_ns,accepted,tracks,train,test,gain,work_ms\n')
    while True:
        for row in ready.rows(None):
            if row['stage']!='point':continue
            started=time.perf_counter()
            current_kf=int(row['kf_id'])
            if current_kf!=previous_kf+1:raise RuntimeError(f'Unexpected KF {current_kf} after {previous_kf}')
            previous_kf=current_kf
            for r in kfs.rows(int(row['keyframes_end'])):
                k=int(r['kf_id']);q=[float(r[n]) for n in ('qx','qy','qz','qw')]
                rot=Rotation.from_quat(q).as_matrix()
                cam=np.array([float(r[n]) for n in ('tx','ty','tz')])
                focal=np.array([float(r[n]) for n in ('fx','fy')])
                center=np.array([float(r[n]) for n in ('cx','cy')])
                poses[k]=(cam,rot@local_arm,rot,focal,center)
            batch=[]
            stamp=int(row['stamp_ns'])
            # CSV may be present while the publisher is still filling an arbitrary-length schedule.
            while not len(stamps) or stamps[-1] < stamp-1_000_000:
                with (output/'exposures.csv').open() as f:
                    schedule=[int(r['stamp_ns']) for r in csv.DictReader(f) if r['scheduled_mono_ns']]
                stamps=np.array(schedule,dtype=np.int64)
                if not len(stamps) or stamps[-1] < stamp-1_000_000:time.sleep(.005)
            index=int(np.argmin(abs(stamps-stamp)))
            if abs(stamps[index]-stamp)>1_000_000:raise ValueError('KF does not match an exposure')
            raw=index+1
            for r in measurements.rows(int(row['point_observations_end'])):
                pid=int(r['point_id']);k=int(r['kf_id'])
                if pid in used or k not in poses:continue
                cam,arm,rot,FOCAL,center=poses[k]
                tr=tracks.setdefault(pid,{})
                if k in tr:continue
                pix=np.array([float(r['u']),float(r['v'])])
                ray=(pix-center)/FOCAL
                dr=rot@np.r_[ray,1];dr/=np.linalg.norm(dr)
                tr[k]=(cam,arm,rot,ray,dr)
                if len(tr)<4:continue
                c0,a0,_,_,d0=next(iter(tr.values()))
                if np.linalg.norm(cam-c0)<=.25 or np.linalg.norm(arm-a0)<=.003 or np.linalg.norm(np.cross(d0,dr))<=.052335956:continue
                used.add(pid);del tracks[pid]
                result=factor(list(tr.values()))
                if result is None:continue
                info,grad,rms=result
                batch.append((pid,info,grad,rms))
                factors.write(f'{raw},{k},{pid},{rms},{info},{grad}\n')
            ntrain=sum(pid%4!=0 for pid,*_ in batch)
            for pid,info,grad,rms in batch:
                w=1./(max(.7,rms)**2*max(1,ntrain)**.5) if pid%4 else 1.
                ledger.append((raw,pid%4!=0,w*info,w*grad))
            ledger=[e for e in ledger if e[0]>=raw-900]
            train=[e for e in ledger if e[1]]
            test=[e for e in ledger if not e[1]]
            h=sum(e[2] for e in train);g=sum(e[3] for e in train)
            lam=-g/(h+1./.03**2)
            valid=len(test)>=10 and abs(lam)<.09 and (2*lam*sum(e[3] for e in test)+lam**2*sum(e[2] for e in test)<0)
            gain=1./(1+lam) if valid else 1.
            if gate is not None:
                gain,valid,_,_=gate.add(raw,batch)
            cost=(time.perf_counter()-started)*1000
            history=(history+[(gain,raw,len(ledger),len(train),len(test),cost)])[-12:]
            tmp=output/'lever_commit.tmp';tmp.write_text(json.dumps(history))
            os.replace(tmp,output/'lever_commit.json')
            jobs.write(','.join(map(str,(raw,current_kf,row['stamp_ns'],row['ready_steady_ns'],time.monotonic_ns(),int(valid),len(ledger),len(train),len(test),gain,cost)))+'\n')
        time.sleep(.007)


if __name__=='__main__':worker(sys.argv[1], '--fourfold' in sys.argv[2:])
