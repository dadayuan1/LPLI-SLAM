"""Fixed-rate LAB replay with a causal, asynchronous LiDAR sliding window."""

from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import csv
import json
import os
from pathlib import Path
import sqlite3
import sys
from threading import Event, Thread
from time import monotonic

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from livox_ros_driver2.msg import CustomMsg
from lvi_interfaces.msg import ExposureEvent
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, Imu, PointCloud2
from scipy.spatial.transform import Rotation


sys.path.insert(0,str(Path(__file__).resolve().parent))
from live_lever import LeverBA
from correction_lifetime import CorrectionLifetime, within_step
from worker import JointWorker
from consensus import correction as consensus_position


TOPICS={'/hilti/image':Image,'/livox/exposure_lidar':CustomMsg,'/alphasense/imu':Imu}
FIELDS='px py pz qx qy qz qw'.split()


def stamp_ns(msg):
    stamp=msg.header.stamp
    return stamp.sec*10**9+stamp.nanosec


def xyz(cloud, stride):
    if cloud.is_bigendian or cloud.height!=1 or [field.offset for field in cloud.fields[:3]]!=[0,4,8]:
        raise ValueError('Unexpected registered cloud format')
    points=np.ndarray((cloud.width,3),'<f4',buffer=cloud.data,strides=(cloud.point_step,4))[::stride]
    return points[np.isfinite(points).all(axis=1)]


def pose_vector(matrix):
    return [*matrix[:3,3],*Rotation.from_matrix(matrix[:3,:3]).as_quat()]


class Replay:
    def __init__(self, bag, log, output, config, end):
        self.bag=bag
        self.output=output
        config=dict(config)
        if not config['enabled']:
            config.update(reference=False,validated_tracks=False)
        self.config=config
        self.node=rclpy.create_node('lab_joint_local_ba')
        self.publishers={name:self.node.create_publisher(kind,name,100) for name,kind in TOPICS.items()
                         if not config.get('radar_only_nodes') or name!='/hilti/image'}
        self.exposure = (self.node.create_publisher(ExposureEvent, '/hik_camera/exposure', 20)
                         if '/hilti/image' in self.publishers else None)
        with self.db() as connection:
            self.topics=dict(connection.execute('select name,id from topics'))
            self.stamps=[row[0] for row in connection.execute(
                'select timestamp from messages where topic_id=? and timestamp<=? order by timestamp',
                (self.topics['/hilti/image'],end))]
        self.clouds={}
        self.jobs={}
        self.pending={}
        self.stop=Event()
        self.failures=[]
        self.joint = None
        self.joint_job = None
        self.general = None
        self.frames=0
        self.raw_written=0
        self.resolved_through=3
        self.odom=self.node.create_subscription(Odometry,'/Odometry',self.on_pose,100)
        self.raw=self.writer(log,'native_states.csv',['raw','stamp_ns',*FIELDS])
        self.latency=self.writer(log,'realtime_latency.csv',['raw','exposure_to_esikf_ms','exposure_to_live_ms','dispatch_wait_ms'])
        self.arrivals=self.writer(log,'source_arrivals.csv',['raw','stamp_ns','arrival_monotonic','dispatch_monotonic'])
        if not config['enabled']:
            # No scan worker, correction state, local pose publisher or BA products.
            effective = dict(joint_solver=False, metric_solver=False, reference=False,
                             output_correction=False, feedback=bool(os.environ.get('LVI_BA_FEEDBACK_DIR')))
            (output/'effective_ba.json').write_text(json.dumps(effective, indent=2))
            print('Effective BA:', json.dumps(effective), flush=True)
            return
        self.product=self.node.create_publisher(PoseStamped,'/lvi/local_ba_pose',20)
        self.pool=log.enter_context(ThreadPoolExecutor(max_workers=1))
        self.reference = None
        self.floor_log = self.writer(log,'floor_observations.csv',
            ['raw','stamp_ns','status','innovation_m','active_vertical_reference_m'])
        self.joint_seen = set()
        self.joint_markers = {}
        self.joint_ready = {}
        self.next_poll = 0.
        self.reference_timing=self.writer(log,'reference_timing.csv',['raw','stamp_ns','worker_ms','verified_edges']) if config.get('reference') else None
        self.source_applied = 0
        self.anchor = {}
        self.map_file = None
        if config['enabled']:
            self.joint_pool = log.enter_context(ThreadPoolExecutor(max_workers=1))
            with (output/'data/imu.csv').open() as stream:
                imu = [int(row['stamp_ns']) for row in csv.DictReader(stream)]
            self.joint = JointWorker(output,config,imu,log.enter_context((output/'solver.log').open('w')))
            self.joint_log = self.writer(log,'joint_timing.csv',
                ['raw','stamp_ns','kf_id','accepted','exposure_to_commit_ms','worker_ms','pending',
                 'delta_x_m','delta_y_m','delta_z_m'])
        self.track_stats = None
        if config.get('validated_tracks'):
            self.track_stats = self.writer(log,'track_vote.csv',['raw','kf','holdout_count','dx','dy','dz'])
        self.metric=None
        if config['enabled'] and config.get('causal_monocular_lever_ba',False):
            self.metric=LeverBA(self.output/'data', fourfold=config.get('lever_fourfold_gate',False))
            log.callback(self.metric.close)
        effective=dict(joint_solver=self.joint is not None, metric_solver=self.metric is not None,
                       reference=bool(config.get('reference')), output_correction=bool(config['enabled']),
                       feedback=bool(os.environ.get('LVI_BA_FEEDBACK_DIR')))
        print('Effective BA:',json.dumps(effective),flush=True)
        (self.output/'effective_ba.json').write_text(json.dumps(effective,indent=2))
        self.incumbent_log=self.writer(log,'incumbent_states.csv',['raw','stamp_ns','ready_ms',*FIELDS])
        self.ba_stride=int(config['joint_keyframe_stride'])
        self.ba_lifetime=CorrectionLifetime(self.ba_stride)
        self.rigid_retired=False
        self.ba_check=self.writer(log,'ba_commit_guard.csv',
            ['source_raw','source_ns','kf','latest_raw','old_source_raw','solver_accepted','raw_step_m',
             'combined_step_m','reason','ttl_ms','active_source_raw'])
        self.pose_check=self.writer(log,'ba_pose_guard.csv',
            ['raw','stamp_ns','source_before','active_source','age_ms','ttl_ms','state','rigid_step_m',
             'metric_trial_m','old_ba_final_m','published_m','general_over_limit','rebased_metric'])

        self.ba_decisions=self.writer(log,'ba_schedule.csv',['kf_id','raw','action'])
        self.prior_product=self.writer(log,'previous_ba_product.csv',['raw','stamp_ns','refined_source_raw',*FIELDS])
        self.log=log
        from guarded_runtime import GuardedOutput
        self.guarded_output=GuardedOutput(self,log,pose_vector,FIELDS)
        self.correction=np.eye(4)
        self.source_raw=0
        self.next_raw=4
        self.scan=self.node.create_subscription(PointCloud2,'/cloud_registered',self.on_cloud,20)
        self.backend=output/'scans'
        self.live=self.writer(log,'realtime_states.csv',['raw','stamp_ns','refined_source_raw',*FIELDS])
        self.timing=self.writer(log,'swba_timing.csv',['raw','stamp_ns','iterations','planes','cost_before','cost_after',
                                                        'start_after_acq_ms','worker_ms','commit_after_acq_ms','source_pending',
                                                        'floor_points','floor_offset_m'])

    def db(self):
        return sqlite3.connect(self.bag.as_uri()+'?mode=ro',uri=True)

    def writer(self, log, filename, fields):
        out=csv.writer(log.enter_context((self.output/filename).open('w',buffering=1)))
        out.writerow(fields)
        return out

    def due(self, raw):
        return self.epoch + (self.stamps[raw-1]-self.stamps[0])*1e-9

    def raw_for(self, stamp):
        i=bisect_left(self.stamps,stamp)
        adjacent=range(max(0,i-1),min(len(self.stamps),i+1))
        candidate=min(adjacent,key=lambda k:abs(self.stamps[k]-stamp))
        if abs(self.stamps[candidate]-stamp)>2000:
            return 0  # LiDAR-only packet between two physical camera exposures
        return candidate+1

    def retire_rigid(self):
        if self.source_raw:
            self.rigid_retired=True
        self.correction=np.eye(4)
        self.source_raw=0

    def on_pose(self, msg):
        now=monotonic()
        raw=self.raw_for(stamp_ns(msg))
        if raw<=self.raw_written or raw<4:
            return
        if raw != max(self.raw_written+1,4):
            raise RuntimeError(f'Missing posterior before frame {raw}')
        p=msg.pose.pose
        native=np.eye(4)
        native[:3,3]=[p.position.x,p.position.y,p.position.z]
        native[:3,:3]=Rotation.from_quat([p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w]).as_matrix()
        stamp=self.stamps[raw-1]
        self.raw.writerow([raw,stamp,*pose_vector(native)])
        if not self.config['enabled']:
            ms = (now - self.due(raw)) * 1000
            self.latency.writerow([raw, ms, ms, (self.dispatched[raw] - self.due(raw)) * 1000])
            self.raw_written = self.resolved_through = raw
            return
        self.anchor[raw] = native.copy()
        source_before=self.source_raw
        age_ns=stamp-self.stamps[self.source_raw-1] if self.source_raw else 0
        ttl_ns=self.ba_lifetime.valid_ns
        max_step=self.config['max_position_step_m']
        current=self.correction@native
        rigid_step=float(np.linalg.norm(current[:3,3]-native[:3,3]))
        state='carrying' if self.source_raw else 'no_active_source'
        if self.source_raw and age_ns>=ttl_ns:
            state='source_expired'
            self.retire_rigid()
            current=native.copy()
        elif not within_step(current[:3,3],native[:3,3],max_step):
            state='propagated_step_rejected'
            self.retire_rigid()
            current=native.copy()
        self.prior_product.writerow([raw,stamp,self.source_raw,*pose_vector(current)])
        rebased=self.rigid_retired
        self.rigid_retired=False
        exact_rigid_input = current[:3,3].copy()
        if self.metric is not None:
            current[:3,3]=self.metric.pose(raw,current[:3,3],native[:3,3],rebased,max_step)
        if self.metric is not None and self.metric.output_rejected:
            state='metric_step_rejected'
            self.retire_rigid()
            self.rigid_retired=False
            current=native.copy()
        incumbent=current.copy()
        old_final_step=float(np.linalg.norm(incumbent[:3,3]-native[:3,3]))
        self.incumbent_log.writerow([raw,stamp,1000*(monotonic()-self.due(raw)),*pose_vector(current)])
        if self.general:
            current = self.general.pose(raw, current, stamp)
        general_rejected=not within_step(current[:3,3],native[:3,3],max_step)
        if general_rejected:
            current=incumbent
        current=self.guarded_output.apply(raw,stamp,native,exact_rigid_input,current,
                self.metric.latest_gain if self.metric else 1.,self.metric.latest_source if self.metric else 0,
                self.source_raw, state=state, limit=max_step)
        self.pose_check.writerow([raw,stamp,source_before,self.source_raw,age_ns/1e6,ttl_ns/1e6,state,
            rigid_step,self.metric.proposed_step if self.metric else 0.,old_final_step,np.linalg.norm(current[:3,3]-native[:3,3]),
            int(general_rejected),int(rebased)])
        values=pose_vector(current)
        estimate=PoseStamped()
        estimate.header=msg.header
        q,t=estimate.pose.orientation,estimate.pose.position
        t.x,t.y,t.z,q.x,q.y,q.z,q.w=values
        self.product.publish(estimate)
        self.live.writerow([raw,stamp,self.source_raw,*values])
        self.latency.writerow([raw,(now-self.due(raw))*1000,(monotonic()-self.due(raw))*1000,
                               (self.dispatched[raw]-self.due(raw))*1000])
        self.pending[raw]=(native,msg.header.frame_id)
        self.submit_ready()
        self.raw_written=raw

    def on_cloud(self, msg):
        raw=self.raw_for(stamp_ns(msg))
        if raw>=4 and (raw-4)%self.config['stride']==0:
            self.clouds[raw]=msg
            self.submit_ready()

    def submit_ready(self):
        while self.next_raw in self.pending:
            raw=self.next_raw
            is_keyframe=(raw-4)%self.config['stride']==0
            cloud=self.clouds.get(raw)
            if is_keyframe and cloud is None:
                return
            pose,frame=self.pending.pop(raw)
            if cloud is not None:
                if frame!=cloud.header.frame_id:
                    raise ValueError('LiDAR posterior and registered scan are in different frames')
                del self.clouds[raw]
            self.jobs[raw]=self.pool.submit(self.refine,raw,pose,cloud)
            self.next_raw+=1

    def up(self):
        with (self.output/'data/states.csv').open() as states:
            initial=next(csv.DictReader(states))
        return -np.array([float(initial[key]) for key in ('gx','gy','gz')])

    def refine(self, raw, native, cloud):
        start=monotonic()
        local=(xyz(cloud,self.config['point_stride'])-native[:3,3])@native[:3,:3]
        stamp=self.stamps[raw-1]
        target = self.backend / f'{stamp}.bin'
        temp = target.with_suffix('.tmp')
        with temp.open('wb') as stream:
            np.asarray(local,dtype='<f4').tofile(stream)
        if self.config.get('reference'):
            if self.reference is None:
                from reference import Reference
                self.reference=Reference(self.up())
            delta=self.reference.observe(raw,stamp,native,local)
            self.reference_timing.writerow([raw,stamp,(monotonic()-start)*1000,self.reference.links if (raw-4)%5==0 else 0])
            floor=self.reference.floor
            if (raw-4)%5==0:
                self.floor_log.writerow([raw,stamp,floor.status,floor.innovation_m,.75*floor.active_correction])
            up=floor.up
            horizontal=delta-(delta@up)*up
            reference=native[:3,3]+delta-(1.-self.config.get('horizontal_reference_gain',1.))*horizontal
            target.with_suffix('.ref').write_text(' '.join(map(str,reference)))
        temp.replace(target)
        return True,0,(len(local),0.,0.),start,(monotonic()-start)*1000,np.eye(4),0,0.

    def collect(self):
        while self.jobs:
            raw=next(iter(self.jobs))
            if not self.jobs[raw].done():
                break
            keyframe,iterations,stats,start,elapsed,correction,floor_points,floor_offset=self.jobs.pop(raw).result()
            if keyframe:
                self.timing.writerow([raw,self.stamps[raw-1],iterations,*stats,(start-self.due(raw))*1000,
                                      elapsed,(monotonic()-self.due(raw))*1000,len(self.jobs),floor_points,floor_offset])
                if iterations>0 or floor_points>0:
                    self.correction=correction
                    self.source_raw=raw
            self.resolved_through=raw
        self.collect_joint()
        if self.general:
            self.general.poll()

    def collect_joint(self):
        if self.joint is None or monotonic() < self.next_poll:
            return
        self.next_poll = monotonic() + .008
        if self.joint_job and self.joint_job[0].done():
            future, raw, stamp, kid = self.joint_job
            accepted, candidate, quaternion, elapsed = future.result()
            anchor = self.anchor[raw]
            delta = candidate - anchor[:3,3]
            solver_ok=bool(accepted)
            old_source=self.source_raw
            cap=self.config['max_position_step_m']
            # Use only exposure intervals already observed at the controller.
            fallback=self.stamps[raw-1]-self.stamps[max(0,raw-2)]
            ttl=self.ba_lifetime.candidate(stamp,fallback)
            combined=float('nan')
            reason='accepted'
            if not solver_ok:
                reason='solver_rejected'
            elif not within_step(candidate,anchor[:3,3],cap):
                reason='raw_step_rejected'
            elif not np.isfinite(quaternion).all() or np.linalg.norm(quaternion)<1e-12:
                reason='invalid_rotation'
            elif self.stamps[self.raw_written-1]-stamp>=ttl:
                reason='source_already_expired'
            if reason=='accepted':
                proposed=np.eye(4)
                if self.config.get('bounded'):
                    reference = np.fromstring((self.backend/f'{stamp}.ref').read_text(),sep=' ')
                    offset = candidate-reference
                    # Limit the additional visual–inertial displacement relative to the scan reference.
                    trust = 1.
                    if self.track_stats is None:
                        position = reference + offset*min(1.,.002/max(np.linalg.norm(offset),1e-12))
                    else:
                        position,trust = consensus_position(anchor[:3,3],reference,candidate)
                        position += self.config['track_gain']*self.joint.track_step
                        self.track_stats.writerow([raw,kid,self.joint.track_support,*self.joint.track_step])
                    rotation = (Rotation.from_quat(quaternion)*Rotation.from_matrix(anchor[:3,:3]).inv()).as_rotvec()
                    rotation *= trust * min(1.,np.deg2rad(.12)/max(np.linalg.norm(rotation),1e-12))
                    proposed[:3,:3] = Rotation.from_rotvec(rotation).as_matrix()
                    proposed[:3,3] = position - proposed[:3,:3]@anchor[:3,3]
                else:
                    proposed[:3,3] = self.config['position_gain'] * delta
                combined_position=(proposed@anchor)[:3,3]
                combined=float(np.linalg.norm(combined_position-anchor[:3,3]))
                if not within_step(combined_position,anchor[:3,3],cap):
                    reason='combined_step_rejected'
            accepted=reason=='accepted'
            if accepted:
                self.correction=proposed
                self.source_raw=raw
            else:
                self.retire_rigid()
            self.ba_check.writerow([raw,stamp,kid,self.raw_written,old_source,int(solver_ok),
                float(np.linalg.norm(delta)),combined,reason,ttl/1e6,self.source_raw])
            self.joint_log.writerow([raw,stamp,kid,int(accepted),(monotonic()-self.due(raw))*1000,
                                      elapsed,len(self.joint_ready),*delta])
            self.joint_job = None
        path = self.output/'data/keyframe_ready.csv'
        if self.map_file is None:
            if not path.is_file() or path.stat().st_size == 0:
                return
            self.map_file = csv.DictReader(self.log.enter_context(path.open()))
        for row in self.map_file:
            if row['stage'] not in ('point','line'):
                continue
            kid = int(row['kf_id'])
            self.joint_markers.setdefault(kid,set()).add(row['stage'])
            if len(self.joint_markers[kid]) < 2 or kid in self.joint_seen:
                continue
            self.joint_seen.add(kid)
            raw=self.raw_for(int(row['stamp_ns']))
            if kid % self.ba_stride:
                self.ba_decisions.writerow([kid,raw,'stride_skip'])
                continue
            self.ba_decisions.writerow([kid,raw,'eligible'])
            self.joint_ready[kid] = (row,raw)
        if self.joint_job:
            return
        ready = [(kid,row,raw) for kid,(row,raw) in self.joint_ready.items()
                 if raw <= self.resolved_through and raw <= self.raw_written]
        if not ready:
            return
        for _, ready_marker, source_raw in ready:
            canonical = self.backend/f"{ready_marker['stamp_ns']}.bin"
            if not canonical.exists():
                os.link(self.backend/f"{self.stamps[source_raw-1]}.bin",canonical)
            ref=(self.backend/f"{self.stamps[source_raw-1]}.ref")
            if ref.exists() and not canonical.with_suffix('.ref').exists():
                os.link(ref,canonical.with_suffix('.ref'))
        kid, marker, raw = max(ready)
        self.joint_ready = {k:v for k,v in self.joint_ready.items() if k > kid}
        if int(marker['stamp_ns']) <= int(os.environ['LVI_BOOTSTRAP_END_NS']):
            return
        self.ba_decisions.writerow([kid,raw,'submitted'])
        self.joint_job = (self.joint_pool.submit(self.joint.solve,marker),raw,int(marker['stamp_ns']),kid)

    def send_imu(self):
        try:
            with self.db() as db:
                topic=self.topics['/alphasense/imu']
                end=db.execute('select min(timestamp) from messages where topic_id=? and timestamp>?',(topic,self.stamps[-1])).fetchone()[0]
                if end is None:
                    raise RuntimeError('Missing final IMU boundary')
                rows=db.execute('select timestamp,data from messages where topic_id=? and timestamp<=? order by timestamp',(topic,end))
                for stamp, data in rows:
                    due=self.epoch+(stamp-self.stamps[0])*1e-9
                    if self.stop.wait(max(0,due-monotonic())):
                        return
                    self.publishers['/alphasense/imu'].publish(data)
        except BaseException as error:
            self.failures.append(error)

    def send(self):
        previous=0
        try:
            with self.db() as db:
                for raw,stamp in enumerate(self.stamps,1):
                    image=None
                    if '/hilti/image' in self.publishers:
                        image=db.execute('select data from messages where topic_id=? and timestamp=?',
                                         (self.topics['/hilti/image'],stamp)).fetchone()[0]
                    samples=[]
                    if not self.config.get('paced_imu'):
                        topic=self.topics['/alphasense/imu']
                        upper=db.execute('select min(timestamp) from messages where topic_id=? and timestamp>?',(topic,stamp)).fetchone()[0]
                        if upper is None:
                            raise RuntimeError(f'Missing IMU boundary for frame {raw}')
                        samples=db.execute('select timestamp,data from messages where topic_id=? and timestamp>? and timestamp<=? order by timestamp',(topic,previous,upper)).fetchall()
                    cloud=db.execute('select data from messages where topic_id=? and timestamp=?',(self.topics['/livox/exposure_lidar'],stamp)).fetchone()[0]
                    if raw>1:
                        prev=self.stamps[raw-2]
                        bridge=db.execute('select timestamp,data from messages where topic_id=? and timestamp>? and timestamp<? order by timestamp',
                            (self.topics['/livox/exposure_lidar'],prev,stamp))
                        for bridge_ns,packet in bridge:
                            if self.stop.wait(max(0,self.epoch+(bridge_ns-self.stamps[0])*1e-9-monotonic())):
                                return
                            self.publishers['/livox/exposure_lidar'].publish(packet)
                    if self.stop.wait(max(0,self.due(raw)-monotonic())):
                        return
                    flight_limit=2 if raw>25 and (self.config.get('pipeline') or self.config.get('paced_imu')) else 1
                    while (self.config.get('serial_input',False) and (raw<=25 or not self.config.get('fixed_dispatch'))
                           and raw>4 and self.raw_written<raw-flight_limit):
                        if self.stop.wait(.001):
                            return
                    while 1<raw<=4 and self.owner_stamp()<self.stamps[raw-2]-2000:
                        if self.stop.wait(.001):
                            return
                    self.dispatched[raw]=monotonic()
                    self.arrivals.writerow([raw,stamp,self.due(raw),self.dispatched[raw]])
                    if image is not None:
                        exposure = ExposureEvent()
                        exposure.frame_number = raw
                        exposure.header.stamp.sec, exposure.header.stamp.nanosec = divmod(stamp, 10**9)
                        self.exposure.publish(exposure)
                    self.publishers['/livox/exposure_lidar'].publish(cloud)
                    if image is not None:
                        self.publishers['/hilti/image'].publish(image)
                    for sample,data in samples:
                        due=self.due(raw)+max(0,(sample-stamp)*1e-9)
                        if self.stop.wait(max(0,due-monotonic())):
                            return
                        self.publishers['/alphasense/imu'].publish(data)
                        previous=sample
        except BaseException as error:
            self.failures.append(error)

    def owner_stamp(self):
        try:
            fields=dict(pair.split('=',1) for pair in self.owner_status.read_text().split() if '=' in pair)
            return int(fields.get('posterior','0'))
        except FileNotFoundError:
            return 0

    def run(self, barrier):
        deadline=monotonic()+25
        endpoints = list(self.publishers.values())
        if self.exposure:
            endpoints.append(self.exposure)
        while not (all(pub.get_subscription_count() for pub in endpoints)
                   and self.node.count_publishers('/Odometry')>0):
            if monotonic()>deadline:
                raise RuntimeError('Timed out waiting for ROS input subscribers or odometry publisher')
            rclpy.spin_once(self.node,timeout_sec=.02)
        # Discovery of our inputs alone does not guarantee the odometry
        # return path is matched. Finish discovery before starting the clock.
        ready=monotonic()+1.0
        while monotonic()<ready:
            rclpy.spin_once(self.node,timeout_sec=.02)
        self.owner_status=barrier/'owner_status'
        self.dispatched={}
        self.epoch=monotonic()+.15
        schedule=self.output/'exposures.tmp'
        with schedule.open('w') as handle:
            writer=csv.writer(handle)
            writer.writerow(['raw','stamp_ns','scheduled_mono_ns'])
            writer.writerows((raw,stamp,round(self.due(raw)*1e9)) for raw,stamp in enumerate(self.stamps,1))
        schedule.replace(self.output/'exposures.csv')
        sender=Thread(target=self.send,daemon=True)
        imu_sender=Thread(target=self.send_imu,daemon=True) if self.config.get('paced_imu') else None
        if imu_sender:
            imu_sender.start()
        sender.start()
        try:
            deadline=self.due(len(self.stamps))+90
            while self.raw_written<len(self.stamps) or self.resolved_through<len(self.stamps) or self.joint_job or (self.general and self.general.pending()):
                if self.failures:
                    raise self.failures[0]
                if monotonic()>deadline:
                    raise RuntimeError(f'Incomplete replay: lidar={self.raw_written} backend={self.resolved_through} pending={list(self.pending)[:8]}')
                rclpy.spin_once(self.node,timeout_sec=.001)
                self.collect()
                if self.raw_written and self.raw_written%100==0 and self.frames!=self.raw_written:
                    self.frames=self.raw_written
                    print('input frame',self.frames,'backend through',self.resolved_through,flush=True)
            print('COMPLETE images',len(self.stamps),flush=True)
        finally:
            self.stop.set()
            sender.join(5)
            if imu_sender:
                imu_sender.join(5)
            if self.joint:
                self.joint.close()


if __name__=='__main__':
    trial=Path(__file__).resolve().parents[1]
    manifest=json.loads((trial/'manifest.json').read_text())
    rclpy.init()
    with ExitStack() as log:
        replay=Replay(Path(sys.argv[1])/'full.db3',log,Path(manifest['output']),manifest['joint_ba'],int(os.environ['LVI_TEST_END_NS']))
        try:
            replay.run(Path(os.environ['LVI_BA_BARRIER_DIR']))
        finally:
            replay.node.destroy_node()
            rclpy.shutdown()
