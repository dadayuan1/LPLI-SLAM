"""Causal horizontal correction from independently verified radar revisits."""

from pathlib import Path
from types import SimpleNamespace
import sys
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation

from loop_align import LoopAligner

from incremental_graph import IncrementalGraph


class ScanGraph:
    def __init__(self, up, config):
        self.up=np.asarray(up)/np.linalg.norm(up)
        self.config=config
        self.matcher=LoopAligner(config)
        self.graph=IncrementalGraph(config)
        self.poses=[]
        self.stamps=[]
        self.indices={}

    def update(self,raw,stamp,native,local):
        start=monotonic()
        self.indices[raw]=len(self.poses)
        self.poses.append(np.r_[native[:3,3],Rotation.from_matrix(native[:3,:3]).as_quat()])
        self.stamps.append(stamp)
        candidates=self.matcher.observe(raw,stamp,native,local)
        supported=[]
        cfg=self.config
        for link in candidates:
            start_index=self.indices[link['i_raw']]
            distance=np.linalg.norm(native[:3,3]-self.poses[start_index][:3])
            if (link['gap_s']<cfg['min_gap'] or link['med']>cfg.get('med_limit',.018) or
                    distance>cfg['radius'] or link['conditioning']<cfg['conditioning'] or
                    link['before']-link['after']<cfg['holdout_gain']):
                continue
            support=np.clip(np.sqrt(110/link['n']),.50,1.9)
            scatter=np.clip(link['med']/.007,.6,2.4)
            conditioning=np.clip(np.sqrt(.025/link['conditioning']),.6,2.)
            scale=support*scatter*conditioning
            rank=scale/(1+cfg['age_gain']*min(link['gap_s'],50.))
            row=SimpleNamespace(**link,i=start_index,j=len(self.poses)-1,
                                pos_sigma=cfg['visual_pos_m']*scale,rot_sigma=cfg['visual_angle']*scale)
            supported.append((rank,row))
        selected=[row for _,row in sorted(supported,key=lambda a:a[0])[:cfg['max_edges']]]
        matched=monotonic()
        delta=self.graph.advance(self.poses,self.stamps,selected)[:3]
        correction=cfg['graph_gain']*(delta-np.dot(delta,self.up)*self.up)
        end=monotonic()
        return correction,len(selected),(matched-start)*1000,(end-matched)*1000
