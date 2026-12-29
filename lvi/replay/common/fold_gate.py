"""Fourfold out-of-fold validation of a scalar metric-motion BA subproblem."""
import numpy as np

class FoldGate:
    def __init__(self):
        self.data=[]
    def add(self,raw,batch):
        by_fold=np.zeros((4,3))
        for pid,h,g,r in batch:
            group=int(pid)%4
            w=1./(max(.7,r)**2*np.sqrt(max(1,len(batch))))
            by_fold[group]+=np.array([w*h,w*g,1])
        self.data.append((raw,by_fold));self.data=[v for v in self.data if v[0]>=raw-900]
        h,g,n=np.sum([v[1] for v in self.data],axis=0).T
        ridge=.03**-2
        # Validation cost is evaluated exclusively on tracks left out of the associated fit.
        lam=-(g.sum()-g)/(h.sum()-h+.75*ridge)
        held_gain=-(2*lam*g+lam**2*h)
        full=-g.sum()/(h.sum()+ridge)
        ok=(n.min()>=10) and (held_gain.sum()>0) and (np.sum(held_gain>0)>=3) and abs(full)<.09
        return (1/(1+full) if ok else 1),ok,held_gain,full

