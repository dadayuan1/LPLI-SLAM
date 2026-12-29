std_msgs/Header header
uint64 tracking_frame_id
uint64 map_id
int32 map_change_index
bool has_local_tracking
VisualTrack[] tracks

# LVI_M1C2_TIME_POSE_V1
bool orb_camera_pose_valid
geometry_msgs/Pose orb_camera_pose_world

# Mature, historical 3D lines in the same Atlas map and image exposure.
VisualLine[] lines

uint64 commit_sequence
uint8 READY=1
uint8 EMPTY=2
uint8 FAILED=3
uint8 TIMEOUT=4
uint8 point_status
uint8 line_status
