uint64 line_id
geometry_msgs/Point world_start
geometry_msgs/Point world_end
float64 u_start
float64 v_start
float64 u_end
float64 v_end
uint32 observation_count
# Plücker geometry in the same world frame as the display endpoints.
geometry_msgs/Vector3 world_moment
geometry_msgs/Vector3 world_direction

# Row-major world-frame covariance of [start_xyz, end_xyz].
bool covariance_valid
float64[36] landmark_covariance
