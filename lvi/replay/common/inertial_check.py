"""Estimate a scale constraint from earlier raw IMU and fused poses; no reference poses.
The scale variable here acts on only the current fused translation increment.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation, Slerp

POS=['px','py','pz']
ROT=['qx','qy','qz','qw']

def make_rows(poses,imu,scale,half_seconds=1.5):
    t0=int(poses.stamp_ns.iloc[0])
    t=(poses.stamp_ns.to_numpy()-t0)*1e-9
    ti=(imu.stamp_ns.to_numpy()-t0)*1e-9
    grid=np.arange(0,t[-1],.01)
    # Previous IMU sample, never consume a sample later than the quadrature time.
    ai=np.searchsorted(ti,grid,side='right')-1
    assert ai.min()>=0
    orient=Slerp(t,Rotation.from_quat(poses[ROT]))(grid)
    acc=orient.apply(imu[['ax','ay','az']].to_numpy()[ai]*scale)
    def integ2(x):
        A=cumulative_trapezoid(x,grid,axis=0,initial=0)
        return cumulative_trapezoid(A,grid,axis=0,initial=0)
    accel=integ2(acc); bias=integ2(orient.as_matrix())
    pos=np.vstack([np.interp(grid,t,x) for x in poses[POS].to_numpy().T]).T
    width=round(half_seconds/.01)
    j=np.arange(2*width,len(grid),50)
    def centered(a): return (a[j]-2*a[j-width]+a[j-2*width])/half_seconds**2
    # If either pose interpolation boundary is after gap, require the later pose first.
    last=np.searchsorted(t,grid[j],side='left')
    x=centered(pos); y=centered(accel); B=centered(bias)
    X=np.concatenate((x[:,:,None],np.repeat(np.eye(3)[None],len(j),axis=0),B),axis=2)
    # Drop stencils with missing IMU samples rather than fill the gap by integration.
    bad=(grid-ti[ai])>4*np.median(np.diff(ti[:min(1000,len(ti))]))
    count=np.r_[0,np.cumsum(bad)]
    valid=(count[j+1]-count[j-2*width])==0
    return poses.raw.to_numpy()[last[valid]],X[valid],y[valid]

def stats(rows,X,y):
    if len(rows)<14:return (np.nan,)*3
    H=X.reshape(-1,7);z=y.ravel()
    estimate,res,rank,_=np.linalg.lstsq(H,z,rcond=None)
    if rank<7:return (np.nan,)*3
    # Compute sandwich standard error with fixed non-overlapping six-second clusters.
    # They exceed each overlapping three-second stencil's duration.
    cov=np.linalg.pinv(H.T@H,hermitian=True)
    into_scale=cov[0]@H.T
    influence=(into_scale*(z-H@estimate)).reshape(-1,3).sum(axis=1)
    blocks=rows//60
    unique=np.unique(blocks)
    if len(unique)<4: return (np.nan,)*3
    cls=np.array([np.sum(influence[blocks==k]) for k in unique])
    se=np.linalg.norm(cls)*np.sqrt(len(cls)/(len(cls)-1))
    return estimate[0],se,np.sqrt(np.mean((z-H@estimate)**2))

def estimate(run):
    native=pd.read_csv(run/'native_states.csv')
    imu=pd.read_csv(run/'data/imu.csv')
    # Golden hardware conversion exactly as in the frozen fusion implementation.
    scal=float(pd.read_csv(run/'data/states.csv',usecols=['accel_scale'],nrows=1).iloc[0,0])
    raw,X,y=make_rows(native,imu,scal)
    result=[]; last=None
    for r in native.raw:
        # Re-estimate at 1 Hz; use stencils for which the last sample arrived at least one frame ago.
        if last is None or r%10==0:
            prior=(raw<=r-1)
            last=stats(raw[prior],X[prior],y[prior])
        result.append(last)
    result=pd.DataFrame(result,columns=['imu_gain','imu_sigma','imu_rms_accel'])
    result.insert(0,'raw',native.raw)
    q=pd.read_csv(run/'lever_first_outputs.csv')
    assert np.array_equal(q.raw,result.raw)
    result['visual_gain']=q.gain
    # Treat correlated accelerometry as a consistency check on the proposed direction.
    shift=result.imu_gain-1; visual=q.gain-1
    supported=(shift*visual>0)&(shift.abs()>1.96*result.imu_sigma)
    result['interval_supported']=supported
    result['supported_gain']=np.where(supported,1+np.sign(visual)*np.minimum(shift.abs(),visual.abs()),1.)
    # Limit accepted displacement to the portion supported at the lower 95% bound.
    result['conservative_gain']=np.where(supported,1+np.sign(visual)*np.minimum(shift.abs()-1.96*result.imu_sigma,visual.abs()),1.)
    return result

if __name__=='__main__':
    for name in sys.argv[1:]:
        path=Path(name);d=estimate(path)
        out=Path(__file__).parent/(path.name+'.csv')
        d.to_csv(out,index=False)
        print(path.name,d.iloc[::100].round(4).to_string(index=False),d.interval_supported.sum())
