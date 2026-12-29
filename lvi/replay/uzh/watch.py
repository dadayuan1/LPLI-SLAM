from collections import Counter
from os import environ
from pathlib import Path
from nav_msgs.msg import Odometry
import rclpy
import ros_lifecycle
from rclpy.qos import qos_profile_sensor_data
from rclpy.parameter import Parameter
from rcl_interfaces.srv import SetParametersAtomically
from lvi_interfaces.msg import VisualTrackArray
ros_lifecycle.initialize()
node=rclpy.create_node('hilti_fusion_watch')
client=node.create_client(SetParametersAtomically,'/laser_mapping/set_parameters_atomically')
seen=Counter()
future=None
projection_only = environ.get('LVI_ESIKF_ONLY_VISUAL_POSE') == '1'
def observe(m):
    global future
    eligible=sum(p.lidar_origin and
                 (p.association_source==4 if projection_only else p.orb_opt_inlier and p.association_source==1)
                 for p in m.tracks)
    print(m.header.stamp.sec,m.header.stamp.nanosec,m.map_id,m.map_change_index,eligible,len(m.lines),flush=True)
    if not m.has_local_tracking or eligible<10: return
    key=(m.map_id,m.map_change_index)
    seen[key]+=1
    ns=m.header.stamp.sec*10**9+m.header.stamp.nanosec
    if pending[0] is None and seen[key]>=2:
        pending[0]=(ns,key)
    try_open()
    (control/f'visual_seen_{ns}').write_text(str(seen[key]))
pending=[None]
posterior=[0]
control=Path(environ['LVI_BA_BARRIER_DIR'])
def try_open():
    global future
    if future is not None or pending[0] is None:return
    ns,key=pending[0]
    if posterior[0]<ns-2000 or not client.service_is_ready():return
    req=SetParametersAtomically.Request()
    req.parameters=[Parameter('lvi_m5.expected_map_id',value=int(key[0])).to_parameter_msg(),Parameter('lvi_m5.expected_map_change',value=int(key[1])).to_parameter_msg(),Parameter('lvi_m5.world_alignment_verified',value=True).to_parameter_msg()]
    future=client.call_async(req)
    def ack(f):
        if f.result().result.successful:(control/'visual_admission_ack').write_text(str(ns))
    future.add_done_callback(ack)
def odom(m):
    posterior[0]=m.header.stamp.sec*10**9+m.header.stamp.nanosec
    try_open()
node.create_subscription(Odometry,'/Odometry',odom,10)
node.create_timer(.005,try_open)
node.create_subscription(VisualTrackArray,'/lvi/visual_tracks',observe,qos_profile_sensor_data)
ros_lifecycle.spin(node)
