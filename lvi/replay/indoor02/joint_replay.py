"""Fixed-rate LAB replay with a causal, asynchronous LiDAR sliding window."""

from bisect import bisect_left, bisect_right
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
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, Imu, PointCloud2
from scipy.spatial.transform import Rotation


sys.path.insert(0,str(Path(__file__).resolve().parent))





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
        self.config=config
        self.node=rclpy.create_node('lab_joint_local_ba')
        self.publishers={name:self.node.create_publisher(kind,name,100) for name,kind in TOPICS.items()
                         if not config.get('radar_only_nodes') or name!='/hilti/image'}
        with self.db() as connection:
            self.topics=dict(connection.execute('select name,id from topics'))
            payload='NULL'  # bag is streamed separately by sensors.py
            self.images=connection.execute(f'select timestamp,{payload} from messages where topic_id=? and timestamp<=? order by timestamp',
                                           (self.topics['/hilti/image'],end)).fetchall()
        self.stamps=[stamp for stamp,_ in self.images]
        assert not config['enabled'] and not config['reference']
        self.joint=self.joint_job=self.general=None
        self.frames=0
        self.raw_written=0
        self.resolved_through=3
        self.odom=self.node.create_subscription(Odometry,'/Odometry',self.on_pose,100)
        self.raw=self.writer(log,'native_states.csv',['raw','stamp_ns',*FIELDS])
        self.latency=self.writer(log,'realtime_latency.csv',['raw','exposure_to_esikf_ms','exposure_to_live_ms','dispatch_wait_ms'])
        self.arrivals=self.writer(log,'source_arrivals.csv',['raw','stamp_ns','arrival_monotonic','dispatch_monotonic'])

    def db(self):
        return sqlite3.connect(self.bag.as_uri()+'?mode=ro',uri=True)

    def writer(self, log, filename, fields):
        out=csv.writer(log.enter_context((self.output/filename).open('w',buffering=1)))
        out.writerow(fields)
        return out

    def due(self, raw):
        return self.epoch+.1*(raw-1)

    def raw_for(self, stamp):
        i=bisect_left(self.stamps,stamp)
        adjacent=range(max(0,i-1),min(len(self.stamps),i+1))
        candidate=min(adjacent,key=lambda k:abs(self.stamps[k]-stamp))
        if abs(self.stamps[candidate]-stamp)>2000:
            raise ValueError(f'Output stamp outside replay {stamp}')
        return candidate+1

    def on_pose(self, msg):
        now=monotonic()
        raw=self.raw_for(stamp_ns(msg))
        if raw<=self.raw_written:
            return
        if self.raw_written and raw != self.raw_written+1:
            raise RuntimeError(f'Missing posterior before frame {raw}')
        p=msg.pose.pose
        native=np.eye(4)
        native[:3,3]=[p.position.x,p.position.y,p.position.z]
        native[:3,:3]=Rotation.from_quat([p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w]).as_matrix()
        stamp=self.stamps[raw-1]
        self.raw.writerow([raw,stamp,*pose_vector(native)])
        ms=(now-self.due(raw))*1000
        self.latency.writerow([raw,ms,ms,(self.dispatched[raw]-self.due(raw))*1000])
        self.raw_written=self.resolved_through=raw
