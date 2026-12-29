"""Validate a translation increment on landmark tracks whose birth depth is frozen."""
import csv
import json
import numpy as np
from scipy.spatial.transform import Rotation


class TrackVote:
    def __init__(self):
        self.offset={}
        self.birth={}
        self.calibration=None

    def rows(self,directory,name):
        with (directory/(name+'.csv')).open() as f:
            reader=csv.DictReader(f)
            names=reader.fieldnames
            if name in self.offset:
                f.seek(self.offset[name])
            records=list(csv.DictReader(f,fieldnames=names))
            self.offset[name]=f.tell()
            return records

    def update(self,directory,scans,kid):
        if self.calibration is None:
            self.calibration=np.array(json.loads((directory/'calibration.json').read_text())['T_BC'])
        observations={}
        for r in self.rows(directory,'point_observations'):
            observations.setdefault(int(r['kf_id']),{})[int(r['point_id'])]=(float(r['u']),float(r['v']))
        depths={}
        for r in self.rows(directory,'point_depths'):
            depths.setdefault(int(r['kf_id']),{})[int(r['point_id'])]=float(r['z'])
        answer=np.zeros(3)
        checked=0
        for k in self.rows(directory,'keyframes'):
            frame=int(k['kf_id'])
            cam=Rotation.from_quat([float(k[q]) for q in ('qx','qy','qz','qw')])
            file=scans/(k['stamp_ns']+'.ref')
            if not file.exists():continue
            # The radar reference locates the body. Move it to the optical centre.
            center=np.fromstring(file.read_text(),sep=' ')+cam.apply(self.calibration[:3,:3].T@self.calibration[:3,3])
            f=np.array([float(k['fx']),float(k['fy'])]);c=np.array([float(k['cx']),float(k['cy'])])
            pixels=observations.get(frame,{})
            if frame==kid:
                ids=sorted(i for i in pixels if i in self.birth and frame-self.birth[i][1]>=2)
                if len(ids)>=35:
                    pts=cam.inv().apply(np.array([self.birth[i][0] for i in ids])-center)
                    step,checked=self.fit(pts,np.array([pixels[i] for i in ids]),f,c)
                    answer=cam.apply(step)
            for i,z in depths.get(frame,{}).items():
                if i in self.birth or i not in pixels:continue
                ray=np.r_[(np.array(pixels[i])-c)/f,1.]
                self.birth[i]=(cam.apply(z*ray)+center,frame)
        return answer,checked

    @staticmethod
    def fit(cam,pixels,f,c):
        positive=cam[:,2]>.4
        cam=cam[positive];pixels=pixels[positive]
        rays=cam[:,:2]/cam[:,2,None]
        error=rays*f+c-pixels
        valid=np.linalg.norm(error,axis=1)<4.
        cam=cam[valid];rays=rays[valid];error=error[valid]
        if len(cam)<30:return np.zeros(3),0
        J=np.zeros((len(cam),2,3));J[:,0,0]=f[0];J[:,1,1]=f[1];J[:,:,2]=-rays*f
        J/=cam[:,2,None,None]
        train=np.arange(len(cam))%3!=0
        A=J[train].reshape(-1,3);b=error[train].ravel()
        step=np.linalg.solve(A.T@A+np.eye(3)/.01**2,A.T@b)
        held=error[~train]
        after=held-np.einsum('nij,j->ni',J[~train],step)
        gain=np.mean(np.linalg.norm(held,axis=1)-np.linalg.norm(after,axis=1))
        if np.linalg.norm(step)>.035 or gain<.025:return np.zeros(3),0
        return step,len(held)
