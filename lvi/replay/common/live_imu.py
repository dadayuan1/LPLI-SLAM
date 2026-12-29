"""Check committed visual candidates against live received accelerometry."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Thread
from time import monotonic,sleep
import numpy as np

class LiveInertialCheck:
    def __init__(self,path):
        self.path=path
        self.commit=path/'inertial_check.json'
        self.child=subprocess.Popen([sys.executable,__file__,str(path)])
        self.trace=(path/'inertial_gate.csv').open('w',buffering=1)
        self.writer=csv.writer(self.trace)
        self.writer.writerow(['raw','proposed','published','source_raw','scale_mean','scale_sigma'])
        ready=path/'inertial_receiver_ready'
        deadline=monotonic()+15
        while not ready.exists():
            if self.child.poll() is not None or monotonic()>deadline:
                self.close()
                raise RuntimeError('Could not start inertial consistency subscriber')
            sleep(.01)
    def select(self,raw,proposed):
        if self.child.poll() is not None:
            raise RuntimeError('Inertial consistency worker stopped unexpectedly')
        mean,sigma,src=None,None,0
        if self.commit.exists():
            latest=json.loads(self.commit.read_text())
            if latest['source']<raw:
                src,mean,sigma=latest['source'],latest['mean'],latest['sigma']
        valid=(mean is not None and sigma is not None and 0<sigma<=.03
               and abs(proposed-mean)<=1.96*sigma and abs(proposed-mean)<abs(1.-mean))
        gain=proposed if valid else 1.
        self.writer.writerow([raw,proposed,gain,src,mean,sigma])
        return gain
    def close(self):
        self.trace.close()
        if self.child.poll() is None:
            (self.path/'inertial_receiver_stop').touch()
            try:
                self.child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.child.kill()
                self.child.wait(timeout=5)

def run(out):
    import pandas as pd
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Imu
    from inertial_check import make_rows,stats
    rclpy.init()
    node=rclpy.create_node('live_inertial_consistency_check')
    samples=[]
    def receive(msg):
        stamp=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
        if not samples or stamp>samples[-1][0]:
            a=msg.linear_acceleration
            samples.append((stamp,a.x,a.y,a.z))
    subscription=node.create_subscription(Imu,'/alphasense/imu',receive,QoSProfile(depth=2048,reliability=ReliabilityPolicy.BEST_EFFORT))
    from rclpy.executors import ExternalShutdownException
    def spin():
        try:rclpy.spin(node)
        except ExternalShutdownException:pass
    thread=Thread(target=spin,daemon=True)
    thread.start()
    (out/'inertial_receiver_ready').touch()
    trace=(out/'inertial_validation_jobs.csv').open('w',buffering=1)
    log=csv.writer(trace);log.writerow(['source_raw','stamp_ns','last_imu_ns','arrived_samples','valid_stencils','mean','sigma','rms','worker_ms'])
    pose_file=out/'native_states.csv'
    stream=None;scale=None;cols=None;poses=[];end=0
    try:
        while rclpy.ok() and not (out/'inertial_receiver_stop').exists():
            sleep(.012)
            if stream is None:
                if not pose_file.is_file() or pose_file.stat().st_size<20:continue
                stream=pose_file.open();reader=csv.reader(stream);cols=next(reader)
            for row in reader:
                if len(row)!=len(cols):raise RuntimeError('Corrupt native pose row')
                poses.append([int(row[0]),int(row[1]),*map(float,row[2:])])
            if len(poses)<170 or poses[-1][0]//10<=end or len(samples)<1000:continue
            # Decide only on the newest completed one-second tick. Publish while input keeps advancing.
            tick=(poses[-1][0]//10)*10
            index=tick-poses[0][0]-1
            if index<0:continue
            upper=poses[index][1]
            if samples[-1][0]<upper:continue
            start=monotonic()
            if scale is None:
                with (out/'data/states.csv').open() as f:
                    item=next(csv.DictReader(f),None)
                if item is None:continue
                scale=float(item['accel_scale'])
            state=pd.DataFrame(poses[:index+1],columns=cols)
            imu=pd.DataFrame(samples.copy(),columns=['stamp_ns','ax','ay','az'])
            imu=imu.loc[imu.stamp_ns<=upper]
            state=state.loc[state.stamp_ns>=imu.stamp_ns.iloc[0]]
            src,X,y=make_rows(state,imu,scale)
            mean,sigma,rms=stats(src,X,y)
            doc={'source':tick-1,'mean':float(mean) if np.isfinite(mean) else None,'sigma':float(sigma) if np.isfinite(sigma) else None}
            scratch=out/'inertial_check.tmp';scratch.write_text(json.dumps(doc))
            os.replace(scratch,out/'inertial_check.json')
            log.writerow([tick-1,upper,imu.stamp_ns.iloc[-1],len(imu),len(src),mean,sigma,rms,(monotonic()-start)*1000])
            end=tick//10
    finally:
        trace.close()
        if stream is not None:stream.close()
        rclpy.try_shutdown();thread.join(timeout=2);node.destroy_node()
if __name__=='__main__':run(Path(sys.argv[1]))
