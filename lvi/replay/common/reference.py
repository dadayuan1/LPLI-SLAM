"""Causal scanner-map reference for the shared window, in the native world frame."""
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
from floor_guard import Floor
from scan_graph import ScanGraph


class Reference:
    def __init__(self,up):
        cfg=json.loads((ROOT/'reference.json').read_text())
        self.floor=Floor(up,cfg)
        self.graph=ScanGraph(up,cfg['scan_graph'])
        self.delta=np.zeros(3)
        self.links=0

    def observe(self,raw,stamp,pose,local):
        if (raw-4)%5==0:
            self.floor.observe(pose,local)
            self.delta,self.links,_,_=self.graph.update(raw,stamp,pose,local)
        return self.delta + .75*self.floor.active_correction*self.floor.up
