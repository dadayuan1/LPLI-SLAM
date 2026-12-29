uint64 map_point_id
geometry_msgs/Point point_world
float32 u_undist
float32 v_undist
uint32 feature_index
uint8 octave
uint8 association_source
bool orb_opt_inlier
bool lidar_origin
uint32 observation_count
uint16 hamming
float32 sigma_px

# Row-major world XYZ landmark covariance.
bool covariance_valid
float64[9] landmark_covariance
