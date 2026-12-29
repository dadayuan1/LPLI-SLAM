"""Keep the initial observed horizontal floor as an absolute vertical constraint."""

import numpy as np


class Floor:
    def __init__(self, up, config):
        self.up=np.asarray(up)/np.linalg.norm(up)
        basis=np.eye(3)[np.argmin(np.abs(self.up))]
        basis-=self.up*np.dot(self.up,basis)
        basis/=np.linalg.norm(basis)
        self.xy=np.stack((basis,np.cross(self.up,basis)),axis=1)
        self.config=config
        self.reference=None
        self.seed=[]
        self.correction=0.

    def observe(self, pose, local):
        world=local@pose[:3,:3].T+pose[:3,3]
        height=world@self.up
        sensor=pose[:3,3]@self.up
        radius=np.linalg.norm(local,axis=1)
        candidates=(height<sensor-.26)&(height>sensor-2.5)&(radius<7.)
        if self.reference is not None:
            predicted=(world@self.xy)@self.reference[:2]+self.reference[2]
            candidates&=np.abs(height-predicted)<.105
        ids=np.flatnonzero(candidates)
        if len(ids)<100:
            return None
        h=height[ids]
        lo=h.min()
        counts=np.bincount(np.floor((h-lo)/.012).astype(int))
        hist=np.convolve(counts,np.ones(3),mode='same')
        peak=lo+.012*(hist.argmax()+.5)
        inside=ids[np.abs(h-peak)<.023]
        if len(inside)<100:
            return None
        xy=(world[inside]-pose[:3,3])@self.xy
        z=height[inside]
        cov=np.cov(xy.T)
        if np.linalg.eigvalsh(cov)[0]<.22:
            return None
        model=np.c_[xy,np.ones(len(xy))]
        beta=np.linalg.lstsq(model,z,rcond=None)[0]
        error=z-model@beta
        if np.linalg.norm(beta[:2])>.025 or np.median(np.abs(error))>.012:
            return None
        center=pose[:3,3]@self.xy
        if self.reference is None:
            slope=beta[:2] if self.config.get('floor_plane_reference',False) else np.zeros(2)
            self.seed.append(np.r_[slope,beta[2]-slope@center])
            if len(self.seed)<self.config.get('floor_seed_scans',1):
                return None
            self.reference=np.median(self.seed,axis=0)
            self.seed.clear()
        gain=self.config.get('floor_filter',.65)
        expected=self.reference[:2]@center+self.reference[2]
        self.correction=(1-gain)*self.correction+gain*(expected-beta[2])
        return self.correction, len(inside), float(np.median(np.abs(error))), float(beta[2])
