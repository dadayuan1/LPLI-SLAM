"""Publish the UZH streams and camera exposure events on the sensor clock."""
import csv
import os
import numpy as np
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import rclpy
from sensor_msgs.msg import Image, Imu
from nav_msgs.msg import Odometry
from livox_ros_driver2.msg import CustomMsg
from lvi_interfaces.msg import ExposureEvent

bag = Path(sys.argv[1])/'full.db3'
out = Path(os.environ['LVI_BA_EXPORT_DIR']).parent
uri = bag.as_uri()+'?mode=ro'
with sqlite3.connect(uri,uri=True) as db:
    topics=dict(db.execute('select name,id from topics'))
    final_exposure_ns = int(os.environ['LVI_TEST_END_NS'])
    frames = [row[0] for row in db.execute(
        'select timestamp from messages where topic_id=? and timestamp<=? order by timestamp',
        (topics['/hilti/image'], final_exposure_ns))]

    first=db.execute('select min(timestamp) from messages').fetchone()[0]
    last=db.execute('select min(timestamp) from messages where topic_id=? and timestamp>?',(topics['/alphasense/imu'],frames[-1])).fetchone()[0]
rclpy.init()
node=rclpy.create_node('uzh_timed_playback')
pubs={n:node.create_publisher(t,n,100) for n,t in [('/hilti/image',Image),('/livox/exposure_lidar',CustomMsg),('/alphasense/imu',Imu)]}
exposure_pub=node.create_publisher(ExposureEvent,'/hik_camera/exposure',20)
received={}
def observe(msg):
    mono=time.monotonic_ns()
    stamp=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
    received.setdefault(stamp,mono)
sub=node.create_subscription(Odometry,'/Odometry',observe,100)
deadline=time.monotonic()+20
while not all(p.get_subscription_count() for p in (*pubs.values(),exposure_pub)) or not node.count_publishers('/Odometry'):
    if time.monotonic()>deadline:raise RuntimeError('missing ROS endpoints')
    rclpy.spin_once(node,timeout_sec=.01)
epoch=time.monotonic_ns()+1_000_000_000
with (out/'exposures.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['raw','stamp_ns','scheduled_mono_ns']);w.writerows((i,t,epoch+t-first) for i,t in enumerate(frames,1))

def publish_stream(name):
    pub=pubs[name]
    with sqlite3.connect(uri,uri=True) as db,(out/(name.rsplit('/',1)[1]+'_published.csv')).open('w') as f:
        w=csv.writer(f);w.writerow(['stamp_ns','begin_mono_ns','end_mono_ns'])
        for stamp,blob in db.execute('select timestamp,data from messages where topic_id=? and timestamp<=? order by timestamp',(topics[name],last)):
            target=epoch+stamp-first
            remaining=target-time.monotonic_ns()
            if remaining>0:time.sleep(remaining*1e-9)
            start=time.monotonic_ns()
            pub.publish(blob)
            w.writerow((stamp,start,time.monotonic_ns()))
def publish_exposure_events():
    with (out/'exposure_event_published.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['stamp_ns','begin_mono_ns','end_mono_ns'])
        for index,stamp in enumerate(frames,1):
            event=ExposureEvent()
            event.frame_number=index
            event.header.stamp.sec,event.header.stamp.nanosec=divmod(stamp,10**9)
            remaining=epoch+stamp-first-time.monotonic_ns()
            if remaining>0:time.sleep(remaining*1e-9)
            start=time.monotonic_ns()
            exposure_pub.publish(event)
            writer.writerow((stamp,start,time.monotonic_ns()))

with ThreadPoolExecutor(4) as pool:
    jobs=[pool.submit(publish_stream,n) for n in pubs]
    jobs.append(pool.submit(publish_exposure_events))
    while not all(job.done() for job in jobs): rclpy.spin_once(node,timeout_sec=.005)
    for job in jobs:job.result()
deadline=time.monotonic()+30
while time.monotonic()<deadline and not any(abs(t-frames[-1])<=2000 for t in received):rclpy.spin_once(node,timeout_sec=.02)
with (out/'received_posterior.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['stamp_ns','receive_mono_ns']);w.writerows(sorted(received.items()))
print('input',len(frames),'distinct posterior',len(received),flush=True)
node.destroy_node();rclpy.shutdown()
