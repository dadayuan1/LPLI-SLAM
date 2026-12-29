"""Fit and verify relative poses between overlapping historical LiDAR scans."""

from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def voxel_centroids(points,resolution):
    cells=np.floor(points/resolution).astype(np.int32)
    _, index, size=np.unique(cells,axis=0,return_inverse=True,return_counts=True)
    return np.stack([np.bincount(index,weights=points[:,axis])/size for axis in range(3)],axis=1)


@dataclass
class Scan:
    points: np.ndarray
    planes: np.ndarray
    normals: np.ndarray
    tree: cKDTree


def prepare_scan(points):
    length=np.linalg.norm(points,axis=1)
    points=voxel_centroids(points[(length>.6)&(length<13)],.125)
    ids=cKDTree(points).query(points,k=14)[1]
    neighborhood=points[ids]
    centered=neighborhood-neighborhood.mean(1,keepdims=True)
    value,vec=np.linalg.eigh(centered.transpose(0,2,1)@centered / 14)
    valid=(value[:,0]<.0009)&(value[:,1]>.004)&(value[:,0]<.08*value[:,1])
    planes=points[valid]
    normals=vec[valid,:,0]
    return Scan(points,planes,normals,cKDTree(planes))


def fit(anchor, query, initial, options=None):
    """Return source-to-anchor pose, holdout residuals and fit conditioning."""
    options=options or {}
    rotation=Rotation.from_matrix(initial[:3,:3])
    translation=initial[:3,3].copy()
    data=query.planes
    if min(len(anchor.planes),len(data))<120:
        return None
    held=data[1::5]
    use=np.arange(len(data))%5!=1
    xyz=data[use]
    # Uniform voxel sampling avoids disproportionate weighting of nearby surfaces.
    step=max(1,int(np.ceil(len(xyz)/3000)))
    xyz=xyz[::step]
    source_normals=query.normals[use][::step]
    for radius in (.25,.20,.17,.15,.15):
        y=rotation.apply(xyz)+translation
        distance,ids=anchor.tree.query(y,distance_upper_bound=radius)
        valid=np.flatnonzero(np.isfinite(distance))
        if len(valid)<140 or len(valid)<.22*len(y):
            return None
        normals=anchor.normals[ids[valid]]
        compatible=np.abs(np.einsum('ni,ni->n',rotation.apply(source_normals[valid]),normals))>.9
        valid=valid[compatible]
        if len(valid)<120:
            return None
        n=anchor.normals[ids[valid]]
        y=y[valid]
        error=np.sum((y-anchor.planes[ids[valid]])*n,axis=1)
        J=np.c_[n,np.cross(y,n)]
        w=np.minimum(1.,.022/np.maximum(np.abs(error),1e-8))
        A=J.T@(w[:,None]*J)
        diag=np.maximum(A.diagonal(),1e-8)**-.5
        values,axes=np.linalg.eigh(diag[:,None]*A*diag)
        if values[0]<.021 or values[0]/values[-1]<.008:
            return None
        d=diag*(axes@((axes.T@(-diag*(J.T@(w*error))))/values))
        adjustment=Rotation.from_rotvec(d[3:])
        rotation=adjustment*rotation
        translation=adjustment.apply(translation)+d[:3]
        if np.linalg.norm(d)<2e-4:
            break
    displacement=np.linalg.norm(translation-initial[:3,3])
    angle=(rotation*Rotation.from_matrix(initial[:3,:3]).inv()).magnitude()
    if displacement>options.get('max_correction_m',.12) or angle>.065:
        return None

    def cost(rot,move):
        y=rot.apply(held)+move
        distance,idx=anchor.tree.query(y,distance_upper_bound=.16)
        ok=np.isfinite(distance)
        n=anchor.normals[idx[ok]]
        e=np.abs(np.einsum('ni,ni->n',y[ok]-anchor.planes[idx[ok]],n))
        score=np.full(len(held),.035)
        score[ok]=np.minimum(e,.035)
        return score.mean(),len(e),np.median(e) if len(e) else np.inf

    before,_,_=cost(Rotation.from_matrix(initial[:3,:3]),initial[:3,3])
    after,n,med=cost(rotation,translation)
    if n<40 or n<.30*len(held) or med>.016 or after>before+.00025:
        return None
    return translation,rotation.as_quat(),med,n,before,after,displacement,angle,float(values[0]/values[-1])


class LoopAligner:
    def __init__(self, config):
        self.config=config
        self.history=[]

    def observe(self, raw, stamp, pose, points):
        scan=prepare_scan(points)
        visible=[]
        for prior_raw,prior_ns,prior_pose,old in self.history:
            gap=(stamp-prior_ns)*1e-9
            distance=np.linalg.norm(pose[:3,3]-prior_pose[:3,3])
            if distance<self.config.get('loop_radius',3.0):
                visible.append((distance,gap,prior_raw,prior_ns,prior_pose,old))
        visible.sort(key=lambda e:e[0])
        output=[]
        for lo,hi in ((.45,2.5),(2.5,8),(8,24),(24,120)):
            entries=[v for v in visible if lo<v[1]<=hi]
            for _,gap,prior_raw,prior_ns,prior_pose,old in entries[:self.config.get('anchors_per_band',2)]:
                if gap<self.config.get('min_gap',.45):
                    continue
                relative=np.linalg.inv(prior_pose)@pose
                result=fit(old,scan,relative,self.config)
                if result is None:
                    continue
                trans,q,med,n,before,after,dr,da,conditioning=result
                output.append(dict(i_raw=prior_raw,j_raw=raw,stamp0=prior_ns,stamp1=stamp,gap_s=gap,med=med,n=n,
                                   before=before,after=after,step_m=dr,step_rad=da,conditioning=conditioning,
                                   **dict(zip(('x','y','z'),trans)),**dict(zip(('qx','qy','qz','qw'),q))))
        if not self.history or stamp-self.history[-1][1]>=self.config.get('anchor_spacing_s',1.)*1e9:
            self.history.append((raw,stamp,pose.copy(),scan))
        return output
