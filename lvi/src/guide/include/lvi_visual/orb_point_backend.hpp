#pragma once
#include "lvi_visual/frontend_backend.hpp"
#include "System.h"
#include "LviDeferredMask.h"
#include <memory>
#include <string>
#include <utility>

namespace lvi_visual {
// This adapter is the ONLY dependency on ORB-SLAM3's System API in the visual
// backend. Its Tracking/MP/D2A9 logic is deliberately unchanged for V1.
class OrbPointBackend final : public FrontendBackend {
public:
  OrbPointBackend(const std::string& vocab,const std::string& settings)
    : slam_(new ORB_SLAM3::System(
          vocab,settings,ORB_SLAM3::System::MONOCULAR,false)) {}
  ~OrbPointBackend() override { if(slam_) slam_->Shutdown(); }
  void configureMap(bool local,double voxel,double radius,size_t max_points,
      int margin,double max_extrap_ms) override {
    slam_->ConfigureLidarMapFusion(local,voxel,radius,max_points,margin,max_extrap_ms);
  }
  void configureCamera(const cv::Mat& K,const cv::Mat& D,
      const cv::Mat& R,const cv::Mat& t,int stride,double min_z,double max_z) override {
    slam_->ConfigureLidarVisualPreprocessor(K,D,R,t,stride,min_z,max_z);
  }
  void setAllowedMaskProvider(std::function<cv::Mat(double)> provider) override {
    slam_->SetLviAllowedMaskProvider(std::move(provider));
  }
  void setKeyFrameCallback(std::function<void(double,uint64_t,uint64_t)> cb) override {
    slam_->SetLviKeyFrameCallback(std::move(cb));
  }
  void setPointCallback(std::function<void(const PointBatch&)> cb) override {
    slam_->SetLviVisualTrackCallback([fn=std::move(cb)](
      const ORB_SLAM3::LviVisualTrackPacket& pkt){
      PointBatch b;
      b.image_timestamp=pkt.image_timestamp;
      b.tracking_frame_id=pkt.tracking_frame_id;
      b.map_id=pkt.map_id;
      b.map_change_index=pkt.map_change_index;
      b.has_local_tracking=pkt.has_local_tracking;
      b.orb_camera_pose_valid=pkt.orb_camera_pose_valid;
      b.orb_cam_x=pkt.orb_cam_x; b.orb_cam_y=pkt.orb_cam_y; b.orb_cam_z=pkt.orb_cam_z;
      b.orb_cam_qx=pkt.orb_cam_qx; b.orb_cam_qy=pkt.orb_cam_qy;
      b.orb_cam_qz=pkt.orb_cam_qz; b.orb_cam_qw=pkt.orb_cam_qw;
      b.tracks.reserve(pkt.tracks.size());
      for(const auto& t:pkt.tracks){
        PointObservation o;
        o.map_point_id=t.map_point_id;
        o.px=t.px; o.py=t.py; o.pz=t.pz;
        o.u=t.u; o.v=t.v;
        o.orb_feature_index=t.orb_feature_index;
        o.octave=t.octave; o.source=t.source;
        o.orb_opt_inlier=t.orb_opt_inlier;
        o.lidar_origin=t.lidar_origin;
        o.obs_count=t.obs_count; o.hamming=t.hamming;
        o.sigma_px=t.sigma_px;
        b.tracks.push_back(o);
      }
      fn(b);
    });
  }
  // LVI_C2C5A_PRED_REL_MATCH: never uses SubmitLioCameraPoseAsync.
  void submitLioReady(double stamp) override { slam_->SubmitLioReadyAsync(stamp); }
  void submitPreviewCameraPose(const cv::Mat& Rwc,const cv::Mat& twc,double stamp) override {
    slam_->SubmitPreviewCameraPoseAsync(Rwc,twc,stamp);
  }
  ORB_SLAM3::LviLineMapSnapshot readLineMap() override { return slam_->ReadLviLineMap(); }
  void submitLineFrame(const ORB_SLAM3::LviLineMapSnapshot& map,ORB_SLAM3::LviLineFrame frame) override {
    slam_->SubmitLviLineFrame(map,std::move(frame));
  }
  void setRemoteDenseQuery(lvi_depth::LviDenseQueryFn fn) override {
    slam_->SetRemoteDenseDepthQuery(std::move(fn));
  }
  void submitPose(const cv::Mat& Rwc,const cv::Mat& twc,double stamp) override {
    slam_->SubmitLioCameraPoseAsync(Rwc,twc,stamp);
  }
  void submitCloud(std::vector<cv::Point3f>&& points,double stamp) override {
    slam_->SubmitLioRegisteredCloudAsync(std::move(points),stamp);
  }
  void submitFrame(const cv::Mat& gray,const cv::Mat& mask,
      std::vector<cv::Point3f>& pts,double stamp) override {
    slam_->SubmitMonocularLidarAsync(gray,mask,pts,stamp);
  }
private:
  std::unique_ptr<ORB_SLAM3::System> slam_;
};
} // namespace lvi_visual
