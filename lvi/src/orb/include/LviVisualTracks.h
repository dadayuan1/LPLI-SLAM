#pragma once
// LVI_M1B_OBS_BRIDGE_V1: pure C++, copied scalar observations, no ROS headers.
#include <cstdint>
#include <vector>

namespace ORB_SLAM3 {
constexpr uint8_t LviProjectionCandidate=4; // VisualTrack.association_source
struct LviVisualTrack {
    uint64_t map_point_id=0;
    double px=0,py=0,pz=0;   // Pw in ORB Atlas world; frame_id orb_atlas (not yet LIO).
    float u=0,v=0;           // Undistorted observed pixel.
    float sigma_px=1;
    uint32_t orb_feature_index=0;
    uint32_t obs_count=0;
    uint16_t hamming=65535;
    uint8_t octave=0,source=0;
    bool orb_opt_inlier=false;
    bool lidar_origin=false;
};
struct LviVisualTrackPacket {
    double image_timestamp=0;
    uint64_t tracking_frame_id=0;
    uint64_t map_id=0;
    int32_t map_change_index=0;
    bool has_local_tracking=false;
    // LVI_M1C2_TIME_POSE_V1: camera pose T_WC in ORB Atlas coordinates.
    bool orb_camera_pose_valid=false;
    double orb_cam_x=0, orb_cam_y=0, orb_cam_z=0;
    double orb_cam_qx=0, orb_cam_qy=0, orb_cam_qz=0, orb_cam_qw=1;

    std::vector<LviVisualTrack> tracks;
};
}
