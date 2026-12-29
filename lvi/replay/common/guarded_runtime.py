"""Project a candidate displacement onto independently predicted inertial motion."""
from time import monotonic
import numpy as np
from inertial_publication import InertialPublication


class GuardedOutput:
    def __init__(self,rp,log,pose_vector,fields):
        self.parent=rp
        self.guard=InertialPublication(rp.output/'data')
        self.previous=None
        self.accumulated=np.zeros(3)
        self.vector=pose_vector
        self.original=rp.writer(log,'relative_incumbent_states.csv',['raw','stamp_ns','ready_ms',*fields])
        self.trace=rp.writer(log,'guarded_publications.csv',['raw','stamp_ns','rigid_source_raw','metric_source_raw',
            'gain','rigid_weight','limit_fraction','raw_rigid_dx','raw_rigid_dy','raw_rigid_dz',
            'accum_metric_dx','accum_metric_dy','accum_metric_dz','final_dx','final_dy','final_dz','guard_compute_ms','decision','prior_accum_m'])

    def apply(self,raw,stamp,native,rigid,prior,gain,gain_source,rigid_source,*,state,limit):
        now=monotonic()
        self.original.writerow([raw,stamp,(now-self.parent.due(raw))*1000,*self.vector(prior)])
        prior_accum=float(np.linalg.norm(self.accumulated))
        if state in ('metric_step_rejected','disabled'):
            self.accumulated.fill(0.)
            rigid=native[:3,3]
            gain,gain_source,rigid_source=1.,0,0
        proposal=native.copy()
        proposal[:3,3]=rigid
        conditional,w,_=self.guard.step(stamp,native,proposal)
        if self.previous is not None:
            self.accumulated+=(gain-1.)*(native[:3,3]-self.previous)
        self.previous=native[:3,3].copy()
        delta=conditional[:3,3]-native[:3,3]+self.accumulated
        bound=min(1.,limit/max(1e-12,np.linalg.norm(delta)))
        combined=native.copy();combined[:3,3]+=bound*delta
        self.trace.writerow([raw,stamp,rigid_source,gain_source,gain,w,bound,*(rigid-native[:3,3]),
                             *self.accumulated,*(bound*delta),(monotonic()-now)*1000,state,prior_accum])
        return combined
