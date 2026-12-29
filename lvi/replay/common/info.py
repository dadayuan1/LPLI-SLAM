import ros_lifecycle
import rclpy,yaml
from pathlib import Path
from sensor_msgs.msg import CameraInfo
from rclpy.qos import QoSProfile,DurabilityPolicy
cam=yaml.safe_load(Path(__file__).with_name('calib_3_cam0-1-camchain-imucam.yaml').read_text())['cam0']
fx,fy,cx,cy=cam['intrinsics']
m=CameraInfo()
m.width,m.height=cam['resolution']
m.k=[fx,0.,cx,0.,fy,cy,0.,0.,1.]
m.d=[0.]*5
m.distortion_model='plumb_bob'
ros_lifecycle.initialize()
n=rclpy.create_node('hilti_camera_info')
p=n.create_publisher(CameraInfo,'/hilti/info',QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
timer=n.create_timer(.25,lambda:p.publish(m))
ros_lifecycle.spin(n)
