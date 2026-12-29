#pragma once
#include <opencv2/core.hpp>
#include "LviDenseDepthBridge.hpp"
#include "LviMapLine.h"
#include <cstdint>
#include <functional>
#include <vector>
#include <cstddef>

// Independent observation contracts. A point and a 3D line are DIFFERENT
// measurement types; no conversion of a line into two independent ORB points.
namespace lvi_visual {
struct PointObservation {
  uint64_t map_point_id=0;
  double px=0,py=0,pz=0,u=0,v=0;
  int orb_feature_index=0,octave=0,source=0;
  bool orb_opt_inlier=false,lidar_origin=false;
  int obs_count=0,hamming=0;
  double sigma_px=1.0;
};
struct PointBatch {
  double image_timestamp=0;
  uint64_t tracking_frame_id=0,map_id=0;
  int map_change_index=0;
  bool has_local_tracking=false,orb_camera_pose_valid=false;
  double orb_cam_x=0,orb_cam_y=0,orb_cam_z=0;
  double orb_cam_qx=0,orb_cam_qy=0,orb_cam_qz=0,orb_cam_qw=1;
  std::vector<PointObservation> tracks;
};
// Reserved for a true line landmark residual backend. Not published until
// landmark creation, uncertainty, frame convention, and residual are defined.
struct LineObservation {
  uint64_t line_id=0;
  cv::Point2f image_start,image_end;
  cv::Point3f world_start,world_end;
  double sigma_px=1.0;
};
struct LineBatch {
  double image_timestamp=0;
  uint64_t tracking_frame_id=0,map_id=0;
  int map_change_index=0;
  std::vector<LineObservation> tracks;
};
class FrontendBackend {
public:
  virtual ~FrontendBackend()=default;
  virtual void configureMap(bool,double,double,size_t,int,double)=0;
  virtual void configureCamera(const cv::Mat&,const cv::Mat&,
      const cv::Mat&,const cv::Mat&,int,double,double)=0;
  virtual void setAllowedMaskProvider(std::function<cv::Mat(double)>)=0;
  virtual void setKeyFrameCallback(std::function<void(double,uint64_t,uint64_t)>)=0;
  virtual void setPointCallback(std::function<void(const PointBatch&)>)=0;
  // LVI_C2C5A_PRED_REL_MATCH: image-time preview is search-only.
  virtual void submitPreviewCameraPose(const cv::Mat&,const cv::Mat&,double)=0;
  // LVI_C2C5B_LIO_READY: first formally committed LiDAR-IMU map epoch.
  virtual void submitLioReady(double stamp)=0;
  virtual ORB_SLAM3::LviLineMapSnapshot readLineMap()=0;
  virtual void submitLineFrame(const ORB_SLAM3::LviLineMapSnapshot&,ORB_SLAM3::LviLineFrame)=0;
  virtual void setRemoteDenseQuery(lvi_depth::LviDenseQueryFn)=0;
  virtual void submitPose(const cv::Mat&,const cv::Mat&,double)=0;
  virtual void submitCloud(std::vector<cv::Point3f>&&,double)=0;
  virtual void submitFrame(const cv::Mat&,const cv::Mat&,
      std::vector<cv::Point3f>&,double)=0;
};
} // namespace lvi_visual
