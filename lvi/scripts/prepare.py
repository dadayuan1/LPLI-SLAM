"""Materialize a private replay from a ROS 2 SQLite bag. Never import earlier runs."""
from pathlib import Path
import argparse
import csv
import json
import math
import shutil
import sqlite3
import tempfile
import yaml

from settings import PROFILES, calibration, render

ROOT = Path(__file__).resolve().parents[1]


def stage_loop(dest, native):
    required = ("chain", "equations", "fast_geometry", "node_match", "orb_full",
                "postings", "seq_sc", "seq_line_kernel", "sparse_lines", "_registration")
    for lib in [native/"lib"/(name+".so") for name in required]:
        if not lib.is_file():
            raise FileNotFoundError(lib)
    shutil.copytree(ROOT/'loop/lvi_loop', dest/'lvi_loop',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))


def configure_ba(profile, site, enabled=False):
    """Resolve BA once, before creating any output or starting a node."""
    if enabled and site == 'indoor02':
        raise ValueError('Indoor02 supports native odometry only')
    ba = profile['joint_ba']
    ba['enabled'] = enabled
    if not enabled:
        ba.update(reference=False, validated_tracks=False, causal_monocular_lever_ba=False)


def loop_config(site, local_ba=False):
    cfg = json.loads((ROOT/"loop/examples/manifest.json").read_text())
    cfg.pop("output")
    if local_ba and site == "indoor02":
        raise ValueError("Indoor02 supports native odometry only")
    cfg["loop"]["pose_source"] = "local_ba" if local_ba else "native"
    return cfg


def read_bag(bag, run, count, resolution):
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image, Imu
    from livox_ros_driver2.msg import CustomMsg
    with sqlite3.connect(bag.as_uri()+'?mode=ro&immutable=1', uri=True) as db:
        topics = {name:(tid,kind) for tid,name,kind in db.execute('select id,name,type from topics')}
        def topic(name, kind):
            if name not in topics or topics[name][1]!=kind:
                raise ValueError(f'Expected {name} ({kind})')
            return topics[name][0]
        im=topic('/hilti/image','sensor_msgs/msg/Image')
        li=topic('/livox/exposure_lidar','livox_ros_driver2/msg/CustomMsg')
        imu=topic('/alphasense/imu','sensor_msgs/msg/Imu')
        stamps=[t for t, in db.execute('select timestamp from messages where topic_id=? order by timestamp limit ?', (im,count))]
        if len(stamps)<23 or any(b<=a for a,b in zip(stamps,stamps[1:])):
            raise ValueError('Need at least 23 strictly increasing image stamps')
        if count>0 and count!=len(stamps):
            raise ValueError('Requested more frames than supplied by bag')
        tail=stamps[-1]
        scans=[t for t, in db.execute('select timestamp from messages where topic_id=? and timestamp<=? order by timestamp',(li,tail))]
        if len(scans)!=len(set(scans)) or not set(stamps).issubset(scans):
            raise ValueError('Require unique lidar packets and one at every exposure')
        def first(tid,kind):
            blob=db.execute('select data from messages where topic_id=? and timestamp=?',(tid,stamps[0])).fetchone()[0]
            msg=deserialize_message(blob,kind)
            if msg.header.stamp.sec*10**9+msg.header.stamp.nanosec!=stamps[0]:
                raise ValueError('Header and DB exposure clocks disagree')
            return msg
        image=first(im,Image)
        if [image.width,image.height]!=resolution or image.encoding not in ('mono8','8UC1'):
            raise ValueError('Image does not match profile')
        cloud=first(li,CustomMsg)
        if cloud.point_num!=len(cloud.points) or not cloud.points or not 0<stamps[0]-cloud.timebase<=200000000:
            raise ValueError('Invalid first exposure cloud')
        boundary=db.execute('select min(timestamp) from messages where topic_id=? and timestamp>?',(imu,tail)).fetchone()[0]
        if boundary is None:
            raise ValueError('Missing IMU past final exposure')
        previous=0
        with (run/'data/imu.csv').open('x',newline='') as stream:
            writer=csv.writer(stream)
            writer.writerow('stamp_ns wx wy wz ax ay az'.split())
            for t,blob in db.execute('select timestamp,data from messages where topic_id=? and timestamp<=? order by timestamp',(imu,boundary)):
                msg=deserialize_message(blob, Imu)
                if t<=previous or msg.header.stamp.sec*10**9+msg.header.stamp.nanosec!=t:
                    raise ValueError('Nonmonotonic or mismatched IMU clock')
                if previous==0 and t>=stamps[0]:
                    raise ValueError('Missing left IMU boundary')
                previous=t
                values=[v for p in (msg.angular_velocity,msg.linear_acceleration) for v in (p.x,p.y,p.z)]
                if not all(map(math.isfinite,values)):
                    raise ValueError('Non-finite IMU')
                writer.writerow([t,*values])
    # The first entry in stamps.txt is a scan start, not a camera exposure.
    return [cloud.timebase,*stamps], sorted(set(scans).difference(stamps))


def main():
    with tempfile.TemporaryDirectory() as staging:
        prepare(Path(staging))


def prepare(cfg):
    parser=argparse.ArgumentParser()
    parser.add_argument('profile',choices=PROFILES)
    parser.add_argument('bag',type=Path)
    parser.add_argument('vocabulary',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--build',type=Path,default=ROOT/'build')
    parser.add_argument('--frames',type=int,default=-1)
    parser.add_argument('--loop',choices=('off','on'),default='off')
    parser.add_argument('--local-ba',choices=('off','on'),default='off',
                        help='enable the local BA worker explicitly on lab, uzh or oxford')
    a=parser.parse_args()
    if (ROOT/"NOVEMBER_PRESET").exists() and (a.profile == "indoor02" or a.loop != "off"):
        parser.error("November comparison only supports LAB, UZH and Oxford without loops")
    profile=render(ROOT,a.profile,cfg)
    try:
        configure_ba(profile, a.profile, a.local_ba == 'on')
    except ValueError as error:
        parser.error(str(error))
    cal,info,guide=calibration(cfg)
    if cal.get("example_only") or cal.get("dataset") == "synthetic":
        raise ValueError("Synthetic calibration. Import a private profile before replay.")
    out=a.output.resolve()
    native=a.build.resolve()/'native'
    bag=a.bag.resolve()/'full.db3'
    if not bag.is_file() or not a.vocabulary.is_file():
        parser.error('Supply a folder containing full.db3 and an ORB vocabulary file')
    if a.frames!=-1 and a.frames<23:
        parser.error('--frames must be at least 23')
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    for name in ('data','tracking','replay/Log','scans','stages','guided','depth_sources','control','ros-log','timing'):
        (out/name).mkdir(parents=True)
    stamps, lidar_only=read_bag(bag,out,a.frames,info['resolution'])
    (out/'stamps.txt').write_text(''.join(f'{t}\n' for t in stamps))
    cal.update(bootstrap_stamp_ns=stamps[22],end_stamp_ns=stamps[-1],bootstrap_raw_frame=22,
               end_raw_frame=len(stamps)-1,depth_scan_count=3,solver_ground_truth_access=False)
    (out/'data/calibration.json').write_text(json.dumps(cal,indent=2))
    launch=out/'launch'
    for folder in (ROOT/'replay/common',ROOT/'replay'/a.profile,cfg):
        if folder.is_dir():
            shutil.copytree(folder,launch,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    if (ROOT/'NOVEMBER_PRESET').exists():
        lidar_only = []
    if lidar_only:
        fast = launch/'fast.yaml'
        doc = yaml.safe_load(fast.read_text())
        doc['/**']['ros__parameters']['lvi_joint.lidar_only_ns'] = lidar_only
        fast.write_text(yaml.safe_dump(doc, sort_keys=False))
    profile['lidar_only_scans'] = len(lidar_only)
    profile['fusion_wait_ms'] = yaml.safe_load(
        (launch/'base-dense.yaml').read_text())['/**']['ros__parameters']['lvi_joint.wait_ms']
    (launch/'librevisit_kernels.so').symlink_to(native/'librevisit_kernels.so')
    guide.update(orbslam3_settings=str(launch/'camera.yaml'),orbslam3_vocab=str(a.vocabulary.resolve()))
    (launch/'guide.yaml').write_text(yaml.safe_dump({'/**':{'ros__parameters':guide}}))
    overlay=out/'overlay'
    resource=overlay/'share/ament_index/resource_index/rclcpp_components/lidar_guided_orb'
    resource.parent.mkdir(parents=True)
    resource.write_text('LviGuideComponent;lib/liblidar_guided_orb_component.so\n')
    (overlay/'lib').symlink_to(native)
    profile.update(output=str(out),replay_bag=str(bag.parent),frames=len(stamps)-1,
                   feedback=False,depth_scan_count=3,prediction_request_source='/hik_camera/exposure')
    if a.loop=='on':
        stage_loop(out/'backend',native)
        profile.update(loop_config(a.profile, profile['joint_ba']['enabled']))
    (out/'manifest.json').write_text(json.dumps(profile,indent=2))
    print('Prepared',a.profile,len(stamps)-1,'images in',out)


if __name__=='__main__':
    main()
