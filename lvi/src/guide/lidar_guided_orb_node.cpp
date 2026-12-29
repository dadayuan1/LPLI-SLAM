#include "VisualFrames.h"
#include "DepthReader.hpp"
#include "DepthImagePool.hpp"
#include "LviBaFeedback.h"
#include "lidar_guided_orb/core.hpp"
#include "lvi_visual/orb_point_backend.hpp"
#include "lvi_visual/latest_frame_worker.hpp"
#include "lvi_visual/line_frontend.hpp"
#include "lvi_visual/shared_dense_projection.hpp"
#include "lidar_guided_orb/guided_failure_diag.hpp"
#include "lidar_guided_orb/diagnostics.hpp"
#include "lidar_guided_orb/visual_compare.hpp"
#include "lidar_guided_orb/match_viz.hpp"
#include "lidar_guided_orb/lio_math.hpp"
#include <rclcpp/rclcpp.hpp>
#include <rclcpp/executors/multi_threaded_executor.hpp>
#include <lvi_interfaces/srv/query_dense_depth.hpp>
#include <future>
#include <lvi_interfaces/msg/visual_track_array.hpp> // LVI_M1B_OBS_BRIDGE_V1
#include <sensor_msgs/msg/image.hpp>
#include <opencv2/imgcodecs.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <cv_bridge/cv_bridge.h>
#include <livox_ros_driver2/msg/custom_msg.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <string>
#include <vector>
#include <utility>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <iomanip>
#include <cstdlib>
#include <cstdio>
#include <unordered_map>
#include <deque>
#include <map>
#include <mutex>
#include <cstdint>
#include <atomic>
#include <mutex>
#include <memory>
#include <chrono>
#include <condition_variable>

using std::placeholders::_1;

struct Frame {
  std_msgs::msg::Header header;
  std::vector<cv::KeyPoint> kp;
  cv::Mat desc;
  std::vector<float> depth;
  std::vector<cv::Point3f> p3;
  std::vector<uint8_t> has_depth;
};
struct PnP {
  bool ok=false,ransac_solved=false; cv::Mat r,t; int candidates=0,inliers=0;
  std::vector<int> inlier_match_indices;
  std::vector<double> reproj_error_px;
};
struct VoxelKey{
  int x=0,y=0,z=0;
  bool operator==(const VoxelKey&o)const{return x==o.x&&y==o.y&&z==o.z;}
};
struct VoxelHash{
  size_t operator()(const VoxelKey&k)const{
    size_t h=std::hash<int>{}(k.x);
    h^=std::hash<int>{}(k.y)+0x9e3779b9+(h<<6)+(h>>2);
    h^=std::hash<int>{}(k.z)+0x9e3779b9+(h<<6)+(h>>2);
    return h;
  }
};
struct OdomPose{
  rclcpp::Time stamp{0,0,RCL_ROS_TIME};
  cv::Mat R,p;
};

class Node : public rclcpp::Node {
public:
  ~Node(){
    if(visual_timer_)visual_timer_->cancel();
    if(frame_worker_) frame_worker_->stop();
    if(visual_backend_)visual_backend_->setKeyFrameCallback({});
    line_frontend_.reset();
    visual_backend_.reset();
  }
  explicit Node(const rclcpp::NodeOptions& options=rclcpp::NodeOptions())
      :rclcpp::Node("lidar_guided_orb_node",options){
    image_topic_=declare_parameter<std::string>("image_topic","/hik_camera/image_mono"); // A0UC_MONO_ONLY_V2
    mask_topic_=declare_parameter<std::string>("mask_topic","/semantic/person_mask");
    info_topic_=declare_parameter<std::string>("camera_info_topic","/hik_camera/camera_info");
    lidar_topic_=declare_parameter<std::string>("lidar_topic","/livox/lidar");
    nfeatures_=(int)declare_parameter<int64_t>("nfeatures",1200);
    depth_r_=(int)declare_parameter<int64_t>("depth_search_radius_px",5);
    depth_min_n_=(int)declare_parameter<int64_t>("depth_min_neighbors",3);
    depth_max_span_=declare_parameter<double>("depth_max_span_m",0.35);
    guided_r_=(float)declare_parameter<double>("guided_search_radius_px",35.0);
    ratio_=(float)declare_parameter<double>("ratio_test",0.78);
    max_hd_=(int)declare_parameter<int64_t>("max_hamming",70);
    min_pnp_=(int)declare_parameter<int64_t>("min_pnp_points",10);
    pnp_err_=declare_parameter<double>("pnp_reprojection_error_px",4.0);
    min_z_=declare_parameter<double>("min_depth_m",0.3);
    max_z_=declare_parameter<double>("max_depth_m",30.0);
    max_age_=declare_parameter<double>("max_cloud_age_s",0.6);
    max_hz_=declare_parameter<double>("max_process_hz",0.0);
    visual_algorithm_=declare_parameter<std::string>("visual.algorithm","point_orb");
    async_worker_enabled_=declare_parameter<bool>("visual.async_image_worker",true);
    const auto queue_depth=declare_parameter<int64_t>("visual.image_queue_depth",2);
    image_queue_depth_=static_cast<size_t>(std::max<int64_t>(1,std::min<int64_t>(8,queue_depth)));
    stride_=std::max(1,(int)declare_parameter<int64_t>("point_stride",2));
    use_local_map_=declare_parameter<bool>("use_local_map",true); // SWMAP_V1
    remote_dense_=declare_parameter<bool>("visual.remote_dense_query",false);
    const char* re=std::getenv("LVI_C2C5C_REMOTE_DEPTH");
    const bool env_remote=re&&re[0]=='1'&&re[1]=='\0';
    if(remote_dense_ != env_remote)
      throw std::runtime_error("remote depth requires BOTH visual.remote_dense_query=true and LVI_C2C5C_REMOTE_DEPTH=1");
    if(remote_dense_&&!use_local_map_)
      throw std::runtime_error("remote dense depth requires use_local_map=true");
    if(remote_dense_){
      const char* fast=std::getenv("LVI_C2C5B_FAST_TRACK");
      const char* async=std::getenv("LVI_C2C5B2_ASYNC_DEPTH");
      const char* commit=std::getenv("LVI_C2C5B2B_DELAYED_COMMIT");
      if(!fast||std::string(fast)!="1"||!async||std::string(async)!="1"||
         !commit||std::string(commit)!="1")
        throw std::runtime_error("remote depth requires FAST_TRACK=1, ASYNC_DEPTH=1, DELAYED_COMMIT=1");
    }
    odom_topic_=declare_parameter<std::string>("odom_topic","/Odometry");
    declare_parameter<bool>("v9b.shadow",false); // Retained launch compatibility; obsolete shadow audit removed.
    reg_cloud_topic_=declare_parameter<std::string>("registered_cloud_topic","/cloud_registered");
    map_voxel_=declare_parameter<double>("local_map_voxel_m",0.03); // SWMAP_V1
    map_radius_=declare_parameter<double>("local_map_radius_m",15.0);
    map_max_points_=(size_t)std::max<int64_t>(1000,declare_parameter<int64_t>("local_map_max_points",120000));
    frustum_margin_px_=(int)std::max<int64_t>(0,declare_parameter<int64_t>("frustum_margin_px",30));
    max_pose_extrap_ms_=declare_parameter<double>("max_pose_extrapolation_ms",80.0);
    save_visual_compare_=declare_parameter<bool>("save_visual_compare",false);
    visual_max_per_class_=(int)declare_parameter<int64_t>("visual_max_per_class",20);
    visual_min_gap_frames_=(int)declare_parameter<int64_t>("visual_min_gap_frames",10);
    const char* home=std::getenv("HOME");
    visual_dir_=declare_parameter<std::string>(
      "visual_compare_dir",
      std::string(home?home:"/tmp")+"/mid360_slam/results/visual_compare");
    if(save_visual_compare_){
      std::filesystem::create_directories(visual_dir_+"/both_fail");
      std::filesystem::create_directories(visual_dir_+"/both_ok");
      RCLCPP_INFO(get_logger(),"visual compare -> %s",visual_dir_.c_str());
    }
    save_match_viz_=declare_parameter<bool>("save_match_viz",false);
    match_viz_max_per_class_=(int)declare_parameter<int64_t>("match_viz_max_per_class",20);
    match_viz_min_gap_frames_=(int)declare_parameter<int64_t>("match_viz_min_gap_frames",8);
    match_viz_dir_=declare_parameter<std::string>("match_viz_dir",std::string(home?home:"/tmp")+"/mid360_slam/results/match_viz");
    if(save_match_viz_){
      std::filesystem::create_directories(match_viz_dir_+"/cand_lt10");
      std::filesystem::create_directories(match_viz_dir_+"/pnp_fail");
      std::filesystem::create_directories(match_viz_dir_+"/pnp_ok");
      RCLCPP_INFO(get_logger(),"Guided/PnP match viz -> %s",match_viz_dir_.c_str());
    }

    auto rv=declare_parameter<std::vector<double>>("R_camera_lidar",std::vector<double>{
      0.00015419981036240982, -0.9999936432309913, -0.0035622633294269956,
      0.36173546506488496, 0.003376808856788871, -0.9322746647186321,
      0.9322807675462957, -0.0011448404056483286, 0.36173368629937647});
    auto tv=declare_parameter<std::vector<double>>("t_camera_lidar",std::vector<double>{-0.009873057040239091, -0.10132035989417393, 0.01568196508406121});
    if(rv.size()!=9||tv.size()!=3) throw std::runtime_error("bad extrinsic parameter size");
    R_=cv::Mat(3,3,CV_64F); t_=cv::Mat(3,1,CV_64F);
    for(int i=0;i<9;++i) R_.at<double>(i/3,i%3)=rv[i];
    for(int i=0;i<3;++i) t_.at<double>(i)=tv[i];

    // mid360.yaml: LiDAR -> FAST-LIO body/IMU.
    auto rbl=declare_parameter<std::vector<double>>("R_body_lidar",std::vector<double>{
      1,0,0, 0,1,0, 0,0,1});
    auto tbl=declare_parameter<std::vector<double>>("t_body_lidar",std::vector<double>{
      -0.011,-0.02329,0.04412});
    if(rbl.size()!=9||tbl.size()!=3) throw std::runtime_error("bad body-lidar extrinsic parameter size");
    R_BL_=cv::Mat(3,3,CV_64F); t_BL_=cv::Mat(3,1,CV_64F);
    for(int i=0;i<9;++i) R_BL_.at<double>(i/3,i%3)=rbl[i];
    for(int i=0;i<3;++i) t_BL_.at<double>(i)=tbl[i];

    orb_=cv::ORB::create(nfeatures_);
    slam_enable_=declare_parameter<bool>("enable_orbslam3",true);
    enable_mask_=declare_parameter<bool>("enable_mask",false); // GUIDE_ENABLE_MASK_SWITCH_V1
    const auto mask_wait_ms=declare_parameter<int>("semantic.wait_ms",40);
    if(mask_wait_ms<0 || mask_wait_ms>500)
      throw std::invalid_argument("semantic.wait_ms must be 0..500");
    mask_wait_=std::chrono::milliseconds(mask_wait_ms);
    parallel_mask_=declare_parameter<bool>("semantic.parallel_orb",true);
    const bool line_features=declare_parameter<bool>("visual.line_features",false);
    if(line_features){
      const char* strict_world=std::getenv("LVI_UNIFIED_STRICT_WORLD");
      if(!slam_enable_ || !remote_dense_ || !strict_world || std::string(strict_world)!="1")
        throw std::invalid_argument("visual.line_features requires the LIO-aligned ORB Atlas and dense depth service");
    }
    if(enable_mask_){
      mask_csv_.open("/tmp/lvi_semantic_visual.csv",std::ios::trunc);
      mask_csv_<<"stamp_ns,width,height,masked_pixels,gate\n";
    }
    if(slam_enable_){
      if(visual_algorithm_!="point_orb")
        throw std::runtime_error("Visual backend '"+visual_algorithm_+
          "' not implemented; current supported: point_orb. No silent fallback to ORB.");
      auto vp=declare_parameter<std::string>("orbslam3_vocab","");
      auto sp=declare_parameter<std::string>("orbslam3_settings","");
      visual_backend_=std::make_unique<lvi_visual::OrbPointBackend>(vp,sp);
      if(remote_dense_){
        dense_depth_client_=create_client<lvi_interfaces::srv::QueryDenseDepth>(
          "/lvi/query_dense_depth");
        auto depth_images=std::make_shared<depth_transport::ImagePool>();
        auto query_dense=
          [this,depth_images](const lvi_depth::LviDenseQuery&q,lvi_depth::LviDenseReply&out,
                 std::chrono::milliseconds timeout,
                 const rclcpp::Client<lvi_interfaces::srv::QueryDenseDepth>::SharedPtr& alternate={}){
            const auto& client=alternate?alternate:dense_depth_client_;
            if(!client || !client->service_is_ready())return false;
            auto req=std::make_shared<lvi_interfaces::srv::QueryDenseDepth::Request>();
            req->request_id=q.id;req->image_stamp=q.stamp;
            req->lio_ready_stamp=q.readyStamp;
            req->width=static_cast<uint32_t>(q.width);req->height=static_cast<uint32_t>(q.height);
            req->margin_px=q.margin;req->min_z=static_cast<float>(q.minZ);
            req->max_z=static_cast<float>(q.maxZ);
            for(int i=0;i<9;++i){req->k[i]=q.K.at<double>(i/3,i%3);
                req->r_wc[i]=q.Rwc.at<double>(i/3,i%3);}
            for(int i=0;i<3;++i)req->t_wc[i]=q.twc.at<double>(i);
            if(!q.D.empty())for(int i=0;i<q.D.rows*q.D.cols;++i)
                req->distortion.push_back(q.D.ptr<double>()[i]);
            const auto depth_wall=[](){return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();};
            const auto depth_request_ns=depth_wall();
            const auto deadline=std::chrono::steady_clock::now()+timeout;
            auto pending=client->async_send_request(req);
            if(pending.future.wait_until(deadline)!=std::future_status::ready){client->remove_pending_request(pending);return false;}
            auto res=pending.future.get();
            const auto depth_response_ns=depth_wall();
            if(res && !res->success)
              RCLCPP_WARN_THROTTLE(get_logger(),*get_clock(),2000,
                 "[C2C5C-QUERY-SKIP] stamp=%.6f reason=%s",q.stamp,res->status.c_str());
            if(!res||!res->success||res->request_id!=q.id||std::abs(res->image_stamp-q.stamp)>1e-6)return false;
            const auto file_mark=res->status.find("|FILE:");
            const bool mapped=file_mark!=std::string::npos;
            if(!mapped && (res->pixel_index.size()!=res->depth_z.size() || res->source_world_xyz.size()!=res->depth_z.size()*3))return false;
            const float nan=std::numeric_limits<float>::quiet_NaN();
            depth_images->acquire(q.height,q.width,out.depth,out.sourceWorld);
            out.depth.setTo(cv::Scalar(nan));out.sourceWorld.setTo(cv::Scalar(nan,nan,nan));
            const auto images_ready_ns=depth_wall();
            const size_t maxIndex=static_cast<size_t>(q.width)*q.height;
            size_t count=0;
            const auto assign=[&](size_t idx,float z,float wx,float wy,float wz){
                if(idx>=maxIndex||!std::isfinite(z))return false;
                const size_t offset=idx;
                out.depth.ptr<float>()[offset]=z;
                out.sourceWorld.ptr<cv::Vec3f>()[offset]=cv::Vec3f(wx,wy,wz);return true;
            };
            if(mapped){
                if(!depth_transport::read(res->status.substr(file_mark+6),q.id,std::llround(q.stamp*1e9),q.width,q.height,
                    [&](const depth_transport::Pixel* pixels,size_t n){count=n;for(size_t i=0;i<n;++i){const auto& p=pixels[i];if(!assign(p.index,p.depth,p.wx,p.wy,p.wz))return false;}return true;}))return false;
            }else{
                count=res->pixel_index.size();
                for(size_t i=0;i<count;++i)if(!assign(res->pixel_index[i],res->depth_z[i],res->source_world_xyz[i*3],res->source_world_xyz[i*3+1],res->source_world_xyz[i*3+2]))return false;
            }
            out.epoch=res->world_epoch;out.version=res->map_version;
            out.scans=res->scan_count;out.points=res->input_points;
            out.pixels=count;out.status=mapped?res->status.substr(0,file_mark):res->status;
            if(const char* dir=std::getenv("LVI_DEPTH_STAGE_DIR")){
                static std::mutex mu;std::lock_guard<std::mutex> lock(mu);
                static std::ofstream trace(std::string(dir)+"/depth_client_detail.csv");static bool header=false;
                if(!header){trace<<"stamp_ns,request_id,request_begin_ns,response_received_ns,images_ready_ns,decode_end_ns,pixels,mmap\n";header=true;}
                trace<<std::llround(q.stamp*1e9)<<','<<q.id<<','<<depth_request_ns<<','<<depth_response_ns<<','<<images_ready_ns<<','<<depth_wall()<<','<<count<<','<<mapped<<'\n'<<std::flush;
            }
            return true;
          };
        auto projections=std::make_shared<lvi_visual::SharedDenseProjection>();
        auto shared_query=[this,projections,query_dense](const auto& q,auto& out,
                           std::chrono::milliseconds timeout,const char* consumer){
          bool reused=false;
          const bool ok=projections->read(q,out,timeout,query_dense,reused);
          if(std::getenv("LVI_RT_TRACE")){
            std::lock_guard<std::mutex> lock(dense_trace_mutex_);
            if(!dense_trace_.is_open()){
              dense_trace_.open("/tmp/lvi_dense_share.csv",std::ios::trunc);
              dense_trace_<<"stamp_ns,consumer,reused,success,pixels\n";
            }
            dense_trace_<<std::llround(q.stamp*1e9)<<','<<consumer<<','<<reused<<','<<ok
                        <<','<<out.pixels<<'\n'<<std::flush;
          }
          return ok;
        };
        visual_backend_->setRemoteDenseQuery([shared_query](const auto& q,auto& out){
          return shared_query(q,out,std::chrono::milliseconds(450),"point");
        });
        if(line_features){
          const auto three_scan_stamp=declare_parameter<int64_t>("visual.line_three_scan_stamp_ns",0);
          const auto aligned_scan_count=declare_parameter<int>("visual.line_aligned_scan_count",3);
          const auto aligned_depth_file=declare_parameter<std::string>("visual.line_aligned_depth_file","");
          if(three_scan_stamp>0 && aligned_scan_count!=2 && aligned_scan_count!=3)
            throw std::invalid_argument("visual.line_aligned_scan_count must be 2 or 3");
          const auto three_scan_client=three_scan_stamp>0 && aligned_depth_file.empty()
            ? create_client<lvi_interfaces::srv::QueryDenseDepth>("/lvi/line_three_scan_depth") : nullptr;
          line_frontend_=std::make_unique<lvi_visual::LineFrontend>(*this,enable_mask_,mask_wait_,
            [this,shared_query,query_dense,three_scan_stamp,three_scan_client,aligned_scan_count,aligned_depth_file](const auto& q,auto& out){
              auto aligned=q;
              aligned.margin=frustum_margin_px_;
              aligned.minZ=min_z_;
              aligned.maxZ=max_z_;
              if(three_scan_stamp>0 && std::llabs(std::llround(q.stamp*1e9)-three_scan_stamp)<=2000){
                if(!aligned_depth_file.empty()){
                  cv::FileStorage file(aligned_depth_file,cv::FileStorage::READ);
                  if(!file.isOpened())return false;
                  std::string stamp;
                  cv::Mat camera_rotation,camera_translation,k,d;
                  int scans=0,points=0;
                  file["stamp_ns"]>>stamp;
                  file["Rwc"]>>camera_rotation;file["twc"]>>camera_translation;
                  file["K"]>>k;file["D"]>>d;
                  file["scans"]>>scans;file["input_points"]>>points;
                  if(stamp!=std::to_string(three_scan_stamp) || scans!=aligned_scan_count || points<=0 ||
                     camera_rotation.size()!=q.Rwc.size() || camera_translation.size()!=q.twc.size() ||
                     k.size()!=q.K.size() || d.size()!=q.D.size() ||
                     cv::norm(camera_rotation,q.Rwc,cv::NORM_INF)>1e-8 ||
                     cv::norm(camera_translation,q.twc,cv::NORM_INF)>1e-8 ||
                     cv::norm(k,q.K,cv::NORM_INF)>1e-8 ||
                     (!d.empty() && cv::norm(d,q.D,cv::NORM_INF)>1e-8))return false;
                  file["depth"]>>out.depth;file["source_world"]>>out.sourceWorld;
                  const cv::Size size(q.width,q.height);
                  if(out.depth.size()!=size || out.depth.type()!=CV_32FC1 ||
                     out.sourceWorld.size()!=size || out.sourceWorld.type()!=CV_32FC3)return false;
                  out.epoch=three_scan_stamp;out.scans=scans;out.points=points;
                  out.pixels=cv::countNonZero(out.depth==out.depth);
                  out.status="OK_ALIGNED_EXPOSURE_FILE";
                  return out.pixels>0;
                }
                return query_dense(aligned,out,std::chrono::milliseconds(450),three_scan_client)
                  && out.scans==static_cast<size_t>(aligned_scan_count);
              }
              return shared_query(aligned,out,std::chrono::milliseconds(450),"line");
            },
            [this]{return visual_backend_->readLineMap();},
            [this](const auto& map,auto frame){visual_backend_->submitLineFrame(map,std::move(frame));},
            [this](int64_t stamp,uint64_t map,std::vector<lvi_visual::LineFrontend::Observation> observations){
              std::vector<lvi_interfaces::msg::VisualLine> lines;
              lines.reserve(observations.size());
              for(const auto& observation:observations){
                lvi_interfaces::msg::VisualLine line;
                const auto& landmark=observation.landmark;
                line.line_id=landmark.id;
                line.observation_count=landmark.observationCount;
                line.world_start.x=landmark.a[0]; line.world_start.y=landmark.a[1]; line.world_start.z=landmark.a[2];
                line.world_end.x=landmark.b[0]; line.world_end.y=landmark.b[1]; line.world_end.z=landmark.b[2];
                // Frozen Atlas stores finite endpoints (136-byte view).
                // ESIKF line residual uses these endpoints directly.
                line.covariance_valid=joint::lineCov(map,landmark.id,line.landmark_covariance);
                line.u_start=observation.image[0]; line.v_start=observation.image[1];
                line.u_end=observation.image[2]; line.v_end=observation.image[3];
                lines.emplace_back(std::move(line));
              }
              visual_frames_.lines(stamp,map,joint::identity(map,stamp),std::move(lines),map==UINT64_MAX);
              publishFrames();
            });
        }
        if(line_frontend_)visual_backend_->setKeyFrameCallback(
          [this](double stamp,uint64_t id,uint64_t map){line_frontend_->keyframe(stamp,id,map);});
        RCLCPP_INFO(get_logger(),"[C2C5C-GUIDE] remote dense client ON; no local registered scan cache");
      }
      visual_backend_->configureMap(use_local_map_,map_voxel_,map_radius_,
        map_max_points_,frustum_margin_px_,max_pose_extrap_ms_);

      // LVI_M1B_OBS_BRIDGE_V1: no ROS types enter the ORB core library.
      visual_backend_->setPointCallback([this](const lvi_visual::PointBatch& p){
        if(!pub_lvi_tracks_) return;
        lvi_interfaces::msg::VisualTrackArray msg;
        std::int64_t ns;
        {
          std::lock_guard<std::mutex> lock(image_stamp_mtx_);
          const auto stamp=image_stamps_.find(p.image_timestamp);
          if(stamp==image_stamps_.end())return;
          ns=stamp->second;
        }
        msg.header.stamp=rclcpp::Time(ns,RCL_ROS_TIME);
        msg.header.frame_id="orb_atlas"; // M1B: do NOT claim LIO camera_init alignment
        msg.tracking_frame_id=p.tracking_frame_id;
        msg.map_id=p.map_id;
        msg.map_change_index=p.map_change_index;
        msg.has_local_tracking=p.has_local_tracking;
        // LVI_M1C2_TIME_POSE_V1: ORB camera pose, same Atlas as historic MPs.
        msg.orb_camera_pose_valid=p.orb_camera_pose_valid;
        msg.orb_camera_pose_world.position.x=p.orb_cam_x;
        msg.orb_camera_pose_world.position.y=p.orb_cam_y;
        msg.orb_camera_pose_world.position.z=p.orb_cam_z;
        msg.orb_camera_pose_world.orientation.x=p.orb_cam_qx;
        msg.orb_camera_pose_world.orientation.y=p.orb_cam_qy;
        msg.orb_camera_pose_world.orientation.z=p.orb_cam_qz;
        msg.orb_camera_pose_world.orientation.w=p.orb_cam_qw;
        if(std::getenv("LVI_POINT_FUNNEL_AUDIT")) {
          size_t mature=0,raw_inliers=0,mature_inliers=0,source1=0;
          for(const auto& t:p.tracks) {
            if(t.lidar_origin && t.orb_opt_inlier) ++raw_inliers;
            if(t.obs_count<2) continue;
            ++mature;
            if(t.lidar_origin && t.orb_opt_inlier) {
              ++mature_inliers;
              if(t.source==1) ++source1;
            }
          }
          RCLCPP_INFO(get_logger(),"POINT-FUNNEL stamp=%ld frame=%lu raw=%zu raw_inliers=%zu mature=%zu mature_inliers=%zu source1=%zu",
            ns,p.tracking_frame_id,p.tracks.size(),raw_inliers,mature,mature_inliers,source1);
        }
        msg.tracks.reserve(p.tracks.size());
        for(const auto& t:p.tracks){
          lvi_interfaces::msg::VisualTrack m;
          m.map_point_id=t.map_point_id;
          m.point_world.x=t.px; m.point_world.y=t.py; m.point_world.z=t.pz;
          m.u_undist=t.u; m.v_undist=t.v;
          m.feature_index=t.orb_feature_index;
          m.octave=t.octave; m.association_source=t.source;
          m.orb_opt_inlier=t.orb_opt_inlier; m.lidar_origin=t.lidar_origin;
          m.observation_count=t.obs_count; m.hamming=t.hamming;
          m.sigma_px=t.sigma_px;
          m.covariance_valid=joint::pointCov(p.map_id,t.map_point_id,m.landmark_covariance);
          msg.tracks.emplace_back(std::move(m));
        }
        visual_frames_.points(ns,std::move(msg),rclcpp::Clock(RCL_SYSTEM_TIME).now().nanoseconds());
        publishFrames();
        // LVI_V8C_REAL_SOURCE_20261021: callback is setPointCallback, not SetLviVisualTrackCallback.
        static const bool __v8c_pub_on = [](){
          const char *v=std::getenv("LVI_V8_AUDIT");
          return v && v[0]=='1' && v[1]=='\0';
        }();
        if (__v8c_pub_on) {
          static std::ofstream __v8c_pub("/tmp/lvi_v8_visual_pub.csv",std::ios::out|std::ios::trunc);
          static unsigned long long __v8c_pub_n=0;
          if (__v8c_pub.is_open()) {
            if (__v8c_pub_n==0)
              __v8c_pub << "frame,stamp_ns,pub_steady_ns,pub_system_ns,tracks_n,local_tracking,orb_pose_valid,latest_odom_stamp_ns\n";
            const auto sn=std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now().time_since_epoch()).count();
            const auto wn=std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::system_clock::now().time_since_epoch()).count();
            __v8c_pub << p.tracking_frame_id << ',' << ns << ',' << sn << ',' << wn
              << ',' << p.tracks.size() << ',' << (p.has_local_tracking?1:0)
              << ',' << (p.orb_camera_pose_valid?1:0)
              << ',' << odom_stamp_ns_.load(std::memory_order_relaxed) << '\n';
            if ((++__v8c_pub_n % 25)==0) __v8c_pub.flush();
          }
        }

      });
      RCLCPP_INFO(get_logger(),"[VIS-MOD] backend=point_orb ORB-SLAM3 3D-2D observation front-end");
    }
    // LVI_M1B_OBS_BRIDGE_V1: ROS2 publisher is thread safe for the asynchronous tracking callback.
    if(enable_mask_ && parallel_mask_ && visual_backend_){
      visual_backend_->setAllowedMaskProvider([this](double stamp){
        return waitAllowedMask(stamp);
      });
    }
    pub_lvi_tracks_=create_publisher<lvi_interfaces::msg::VisualTrackArray>(
      "/lvi/visual_tracks", rclcpp::QoS(rclcpp::KeepLast(5)).best_effort());
    visual_timer_=create_wall_timer(std::chrono::milliseconds(5),[this]{publishFrames();});
    auto qos=rclcpp::SensorDataQoS();
    // LVI_VIS_FAST_V4_20261021: camera and optional mask share their own
    // mutually exclusive group, independent of odometry and the point cloud.
    dedicated_image_executor_=declare_parameter<bool>("transport_probe.dedicated_image_executor",false);
    image_cb_group_=create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive,
                                          !dedicated_image_executor_);
    if (std::getenv("LVI_IMAGE_TRANSPORT_TRACE")) {
      image_transport_trace_.open("/tmp/lvi_image_transport.csv",std::ios::trunc);
      image_transport_trace_ << "stamp_ns,callback_ns,enqueue_ns,dds_source_ns,dds_received_ns\n";
    }
    rclcpp::SubscriptionOptions image_sub_opts;
    image_sub_opts.callback_group=image_cb_group_;
    auto iqos=rclcpp::SensorDataQoS();
    auto __lvi_v5_img_qos=rclcpp::SensorDataQoS();
    const auto __lvi_v5_depth=declare_parameter<int64_t>("transport_probe.image_depth",5);
    __lvi_v5_img_qos.keep_last(static_cast<size_t>(std::max<int64_t>(1,std::min<int64_t>(100,__lvi_v5_depth))));
    // LVI_V6_GUIDE_QOS_BEGIN
    const bool __lvi_v6_reliable = declare_parameter<bool>("transport_probe.reliable", false);
    if (__lvi_v6_reliable) __lvi_v5_img_qos.reliable();
    // LVI_V6_GUIDE_QOS_END
    // Keep the original sensor QoS. No silent QoS incompatibility or
    // artificial increase in queue latency.
    sub_img_=create_subscription<sensor_msgs::msg::Image>(
      image_topic_,__lvi_v5_img_qos,
      [this](sensor_msgs::msg::Image::SharedPtr msg,const rclcpp::MessageInfo& info) {
        onRaw(std::move(msg),info);
      },image_sub_opts);
    if(enable_mask_){
      mask_cb_group_=create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
      rclcpp::SubscriptionOptions mask_opts;
      mask_opts.callback_group=mask_cb_group_;
      sub_mask_=create_subscription<sensor_msgs::msg::Image>(
        mask_topic_,rclcpp::QoS(8).reliable(),std::bind(&Node::onMask,this,_1),mask_opts);
      RCLCPP_INFO(get_logger(),
        "[GUIDE-MASK-CONFIG] enable_mask=1 topic=%s",
        mask_topic_.c_str());
    }else{
      RCLCPP_WARN(get_logger(),
        "[GUIDE-MASK-CONFIG] enable_mask=0 RAW-only mode; mask subscription disabled");
    }
    sub_info_=create_subscription<sensor_msgs::msg::CameraInfo>(info_topic_,iqos,std::bind(&Node::onInfo,this,_1));
    if(!use_local_map_)
      sub_lidar_=create_subscription<livox_ros_driver2::msg::CustomMsg>(lidar_topic_,qos,std::bind(&Node::onLidar,this,_1));
    if(use_local_map_){
      // LVI_VIS_MOD_V2_CLOUD_CALLBACK_GROUP: cloud conversion runs independently of camera callbacks.
      cloud_cb_group_=create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
      rclcpp::SubscriptionOptions cloud_sub_opts;
      cloud_sub_opts.callback_group=cloud_cb_group_;
      auto qlio=rclcpp::QoS(rclcpp::KeepLast(20)).best_effort();
      sub_odom_=create_subscription<nav_msgs::msg::Odometry>(odom_topic_,qlio,std::bind(&Node::onOdom,this,_1));
      if(!remote_dense_)
        sub_reg_=create_subscription<sensor_msgs::msg::PointCloud2>(
          reg_cloud_topic_,qlio,std::bind(&Node::onRegistered,this,_1),cloud_sub_opts);
    }
    // LVI_C2C5A_PRED_REL_MATCH: preview ONLY for relative-motion image matching.
    // LVI_C2C5B_LIO_READY: subscribed even before the image stream starts;
    // transient_local replays the formally committed initialization epoch.
    rclcpp::SubscriptionOptions ready_options;
    ready_options.use_intra_process_comm=rclcpp::IntraProcessSetting::Disable;
    sub_c2c5b_ready_=create_subscription<nav_msgs::msg::Odometry>(
      "/lvi/c2c5b/lio_ready",rclcpp::QoS(1).reliable().transient_local(),
      [this](nav_msgs::msg::Odometry::SharedPtr msg){
        if(!visual_backend_ || msg->header.frame_id!="camera_init" ||
           msg->child_frame_id!="lio_post_map_commit_ready") return;
        const double ts=rclcpp::Time(msg->header.stamp).seconds();
        if(!std::isfinite(ts) || ts<=0) return;
        std::lock_guard<std::mutex> lk(backend_submit_mtx_);
        visual_frames_.beginEpoch(rclcpp::Time(msg->header.stamp).nanoseconds());
        visual_backend_->submitLioReady(ts);
        if(line_frontend_) line_frontend_->lio_ready(rclcpp::Time(msg->header.stamp).nanoseconds());
        RCLCPP_INFO(get_logger(),"[C2C5B-GUIDE-READY] epoch=%.6f",ts);
      },ready_options);
    c2c5a_enabled_=declare_parameter<bool>("c2c5a.preview_match",false);
    if(c2c5a_enabled_ || line_frontend_){
      sub_c2c5a_preview_=create_subscription<nav_msgs::msg::Odometry>(
        "/lvi/prediction/odom_c2c3",rclcpp::SensorDataQoS().keep_last(200),
        std::bind(&Node::lvi_c2c5a_on_preview,this,_1));
      RCLCPP_INFO(get_logger(),"[C2C5A] IMU preview subscribed: ORB=%d line=%d",
                  c2c5a_enabled_,static_cast<bool>(line_frontend_));
    }
    pub_debug_=create_publisher<sensor_msgs::msg::Image>("/lidar_guided_orb/debug_image",rclcpp::QoS(2).best_effort());
    pub_depth_=create_publisher<sensor_msgs::msg::Image>("/lidar_guided_orb/depth_image",rclcpp::QoS(2).best_effort());

    if(async_worker_enabled_){
      frame_worker_=std::make_unique<lvi_visual::LatestFrameWorker<ImageTask>>(
        image_queue_depth_,[this](ImageTask&& task){
          const double queue_ms=std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-task.enqueued).count();
          const auto __v8c_image_stamp_ns = rclcpp::Time(task.image->header.stamp).nanoseconds();
          const auto __v8c_enqueue_t = task.enqueued;
          const auto t0=std::chrono::steady_clock::now();
          try{
            processPair(std::move(task.image),std::move(task.mask));
          }catch(const std::exception& e){
            RCLCPP_ERROR(get_logger(),"[VIS-MOD] image worker error: %s",e.what());
          }
          const double work_ms=std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-t0).count();

          // LVI_V8C_REAL_SOURCE_20261021: worker timing for EVERY received image.
          static const bool __v8c_worker_on=[](){
            const char *v=std::getenv("LVI_V8_AUDIT");
            return v && v[0]=='1' && v[1]=='\0';
          }();
          if (__v8c_worker_on) {
            static std::ofstream __v8c_worker("/tmp/lvi_v8_guide_frames.csv",std::ios::out|std::ios::trunc);
            static unsigned long long __v8c_worker_n=0;
            if (__v8c_worker.is_open()) {
              if (__v8c_worker_n==0)
                __v8c_worker << "stamp_ns,enqueued_steady_ns,worker_start_steady_ns,worker_end_steady_ns,queue_ms,work_ms\n";
              const auto sn=[](const std::chrono::steady_clock::time_point& x)->long long {
                return std::chrono::duration_cast<std::chrono::nanoseconds>(x.time_since_epoch()).count();
              };
              __v8c_worker << __v8c_image_stamp_ns << ',' << sn(__v8c_enqueue_t)
                << ',' << sn(t0) << ',' << sn(std::chrono::steady_clock::now())
                << ',' << queue_ms << ',' << work_ms << '\n';
              if ((++__v8c_worker_n % 25)==0) __v8c_worker.flush();
            }
          }

        });
    }
    RCLCPP_INFO(get_logger(),"[VIS-FAST-V4] image_cb=isolated cloud_cb=isolated executor_threads=3 fast_log=%s",std::getenv("LVI_VIS_FAST_LOG")?std::getenv("LVI_VIS_FAST_LOG"):"0");
    RCLCPP_INFO(get_logger(),"[VIS-MOD] mode=%s async=%d queue_depth=%zu local_map=%d",
      visual_algorithm_.c_str(),int(async_worker_enabled_),image_queue_depth_,int(use_local_map_));
  }

private:
  void onInfo(sensor_msgs::msg::CameraInfo::SharedPtr m){
    if(cam_ready_) return;
    K_=(cv::Mat_<double>(3,3)<<m->k[0],m->k[1],m->k[2],m->k[3],m->k[4],m->k[5],m->k[6],m->k[7],m->k[8]);
    D_=cv::Mat::zeros(1,std::max<size_t>(5,m->d.size()),CV_64F);
    for(size_t i=0;i<m->d.size();++i) D_.at<double>(0,(int)i)=m->d[i];
    w_=m->width; h_=m->height;
    if(visual_backend_){
      std::lock_guard<std::mutex> lk(backend_submit_mtx_);
      visual_backend_->configureCamera(K_,D_,R_,t_,stride_,min_z_,max_z_);
    }
    if(line_frontend_) line_frontend_->camera(K_,D_);
    cam_ready_.store(true,std::memory_order_release);
    RCLCPP_INFO(get_logger(),"CameraInfo %dx%d ready",w_,h_);
  }
  void onLidar(livox_ros_driver2::msg::CustomMsg::SharedPtr m){
    {
      std::lock_guard<std::mutex> lock(raw_cloud_mtx_);
      cloud_=m; cloud_rx_=now();
    }
    if(!lidar_logged_){lidar_logged_=true; RCLCPP_INFO(get_logger(),"LiDAR %s, %u points",m->header.frame_id.c_str(),(unsigned)m->point_num);}
  }


  // LVI_C2C5A_PRED_REL_MATCH: convert predicted body -> camera; never submitPose().
  void lvi_c2c5a_on_preview(nav_msgs::msg::Odometry::SharedPtr m){
    if((!c2c5a_enabled_ && !line_frontend_) || !visual_backend_) return;
    if(m->header.frame_id!="camera_init" ||
       m->child_frame_id!="body_prediction_NOT_fused") return;
    const auto &q=m->pose.pose.orientation;
    const double qn=q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w;
    if(!std::isfinite(qn) || qn<0.99 || qn>1.01) return;
    const auto &p=m->pose.pose.position;
    if(!std::isfinite(p.x)||!std::isfinite(p.y)||!std::isfinite(p.z))return;
    const double ts=rclcpp::Time(m->header.stamp).seconds();
    cv::Mat Rwb=lidar_guided_orb::quatToR(q.x,q.y,q.z,q.w);
    cv::Mat twb=(cv::Mat_<double>(3,1)<<p.x,p.y,p.z);
    cv::Mat Rwc,twc;
    lidar_guided_orb::cameraPoseWorld(Rwb,twb,R_BL_,t_BL_,R_,t_,Rwc,twc);
    std::lock_guard<std::mutex> lk(backend_submit_mtx_);
    if(c2c5a_enabled_)visual_backend_->submitPreviewCameraPose(Rwc,twc,ts);
    if(line_frontend_) line_frontend_->pose(rclcpp::Time(m->header.stamp).nanoseconds(),Rwc,twc,true);
  }

  void onOdom(nav_msgs::msg::Odometry::SharedPtr m){
    const auto&q=m->pose.pose.orientation;
    OdomPose o;
    o.stamp=rclcpp::Time(m->header.stamp);
    o.R=lidar_guided_orb::quatToR(q.x,q.y,q.z,q.w);
    o.p=(cv::Mat_<double>(3,1)<<m->pose.pose.position.x,m->pose.pose.position.y,m->pose.pose.position.z);
    R_WB_=o.R.clone();t_WB_=o.p.clone();last_odom_stamp_=o.stamp;have_odom_=true;
    odom_stamp_ns_.store(o.stamp.nanoseconds(),std::memory_order_relaxed);

    if(!lvi_ba_feedback::directory().empty() && m->child_frame_id=="body_ba_feedback")
      odom_buf_.erase(std::remove_if(odom_buf_.begin(),odom_buf_.end(),[&](const OdomPose& old){
          return old.stamp.nanoseconds()==o.stamp.nanoseconds();}),odom_buf_.end());
    if(odom_buf_.empty()||o.stamp.nanoseconds()>=odom_buf_.back().stamp.nanoseconds())
      odom_buf_.push_back(o);
    else{
      auto it=std::lower_bound(odom_buf_.begin(),odom_buf_.end(),o.stamp.nanoseconds(),
        [](const OdomPose&a,int64_t ns){return a.stamp.nanoseconds()<ns;});
      odom_buf_.insert(it,o);
    }
    while(odom_buf_.size()>300)odom_buf_.pop_front();

    if(visual_backend_&&use_local_map_){
      cv::Mat Rwc,twc;
      lidar_guided_orb::cameraPoseWorld(o.R,o.p,R_BL_,t_BL_,R_,t_,Rwc,twc);
      {
        std::lock_guard<std::mutex> lk(backend_submit_mtx_);
        visual_backend_->submitPose(Rwc,twc,o.stamp.seconds());
        if(line_frontend_) line_frontend_->pose(o.stamp.nanoseconds(),Rwc,twc,false);
        if(!lvi_ba_feedback::directory().empty() && m->child_frame_id=="body_ba_feedback"){
          lvi_ba_feedback::Packet packet;
          if(!lvi_ba_feedback::read(packet)||!lvi_ba_feedback::committed(packet)||
             std::llabs(packet.stamp-o.stamp.nanoseconds())>2000)
            throw std::runtime_error("Unexpected BA posterior publication");
          lvi_ba_feedback::ack("guide_pose",packet,"applied");
        }

      }
    }
  }

  bool odomAt(const rclcpp::Time&t,cv::Mat&R,cv::Mat&p,
              double&before_ms,double&after_ms,int&mode){
    before_ms=after_ms=-1;mode=0;
    if(odom_buf_.empty())return false;
    int64_t ns=t.nanoseconds();
    auto it=std::lower_bound(odom_buf_.begin(),odom_buf_.end(),ns,
      [](const OdomPose&a,int64_t v){return a.stamp.nanoseconds()<v;});

    if(it!=odom_buf_.end()&&std::llabs(it->stamp.nanoseconds()-ns)<=1000000){
      R=it->R.clone();p=it->p.clone();before_ms=after_ms=0;mode=1;return true;
    }

    if(it!=odom_buf_.begin()&&it!=odom_buf_.end()){
      const auto&b=*std::prev(it);const auto&a=*it;
      double dt=(a.stamp-b.stamp).seconds();
      if(dt<=0)return false;
      double alpha=(t-b.stamp).seconds()/dt;
      lidar_guided_orb::interpolatePose(b.R,b.p,a.R,a.p,alpha,R,p);
      before_ms=(t-b.stamp).seconds()*1000.0;
      after_ms=(a.stamp-t).seconds()*1000.0;
      mode=2;return true;
    }

    if(it==odom_buf_.end()&&odom_buf_.size()>=2){
      const auto&a=odom_buf_[odom_buf_.size()-2];
      const auto&b=odom_buf_.back();
      double gap=(t-b.stamp).seconds()*1000.0;
      double dt=(b.stamp-a.stamp).seconds();
      if(gap>=0&&gap<=max_pose_extrap_ms_&&dt>1e-6){
        double alpha=(t-a.stamp).seconds()/dt;
        lidar_guided_orb::interpolatePose(a.R,a.p,b.R,b.p,alpha,R,p);
        before_ms=gap;after_ms=-1;mode=3;return true;
      }
    }
    return false;
  }

  void pruneLocalMap(){
    if(have_odom_){
      double r2=map_radius_*map_radius_;
      double x=t_WB_.at<double>(0),y=t_WB_.at<double>(1),z=t_WB_.at<double>(2);
      for(auto it=local_map_.begin();it!=local_map_.end();){
        const auto&p=it->second;
        double dx=p.x-x,dy=p.y-y,dz=p.z-z;
        if(dx*dx+dy*dy+dz*dz>r2)it=local_map_.erase(it);else ++it;
      }
    }
    while(local_map_.size()>map_max_points_)local_map_.erase(local_map_.begin());
  }

  void onRegistered(sensor_msgs::msg::PointCloud2::SharedPtr m){
    if(!visual_backend_||!use_local_map_) return;
    if(m->header.frame_id!="camera_init")
      RCLCPP_WARN_THROTTLE(get_logger(),*get_clock(),3000,
        "registered cloud frame=%s, expected camera_init",m->header.frame_id.c_str());
    try{
      std::vector<cv::Point3f> pts;
      pts.reserve((size_t)m->width*(size_t)m->height);
      sensor_msgs::PointCloud2ConstIterator<float>x(*m,"x"),y(*m,"y"),z(*m,"z");
      for(;x!=x.end();++x,++y,++z){
        if(!std::isfinite(*x)||!std::isfinite(*y)||!std::isfinite(*z))continue;
        pts.emplace_back(*x,*y,*z);
      }
      // SWMAP_V1: use the registered scan's actual ROS timestamp.
      const double cloudStamp=rclcpp::Time(m->header.stamp).seconds();
      {
        std::lock_guard<std::mutex> lk(backend_submit_mtx_);
        visual_backend_->submitCloud(std::move(pts),cloudStamp);
      }
    }catch(const std::exception&e){
      RCLCPP_ERROR_THROTTLE(get_logger(),*get_clock(),3000,
        "PointCloud2 parse failed: %s",e.what());
    }
  }

  cv::Mat makeMapDepth(const cv::Mat&Rwc,const cv::Mat&twc,int W,int H,int&total,int&visible){
    cv::Mat dep(H,W,CV_32FC1,cv::Scalar(std::numeric_limits<float>::quiet_NaN()));
    total=(int)local_map_.size(); visible=0; cv::Mat Rcw=Rwc.t();
    for(const auto&kv:local_map_){
      const auto&p=kv.second;
      cv::Mat Pw=(cv::Mat_<double>(3,1)<<p.x,p.y,p.z);
      cv::Mat Pc=Rcw*(Pw-twc);
      double z=Pc.at<double>(2);
      if(!std::isfinite(z)||z<min_z_||z>max_z_)continue;
      cv::Point3f pc((float)Pc.at<double>(0),(float)Pc.at<double>(1),(float)z);
      cv::Point2f q;
      if(!lidar_guided_orb::projectCameraPoint(pc,K_,D_,q))continue;
      int u=(int)std::lround(q.x),v=(int)std::lround(q.y);
      if(u<0||u>=W||v<0||v>=H)continue;
      float&d=dep.at<float>(v,u);
      if(!std::isfinite(d)||z<d){if(!std::isfinite(d))++visible;d=(float)z;}
    }
    return dep;
  }

  cv::Mat makeDepth(const livox_ros_driver2::msg::CustomMsg& m,int W,int H){
    cv::Mat dep(H,W,CV_32FC1,cv::Scalar(std::numeric_limits<float>::quiet_NaN()));
    std::vector<cv::Point3f> P; std::vector<float> Z;
    P.reserve(m.points.size()/stride_+1); Z.reserve(P.capacity());
    for(size_t i=0;i<m.points.size();i+=(size_t)stride_){
      const auto& p=m.points[i];
      if(!std::isfinite(p.x)||!std::isfinite(p.y)||!std::isfinite(p.z)) continue;
      double x=R_.at<double>(0,0)*p.x+R_.at<double>(0,1)*p.y+R_.at<double>(0,2)*p.z+t_.at<double>(0);
      double y=R_.at<double>(1,0)*p.x+R_.at<double>(1,1)*p.y+R_.at<double>(1,2)*p.z+t_.at<double>(1);
      double z=R_.at<double>(2,0)*p.x+R_.at<double>(2,1)*p.y+R_.at<double>(2,2)*p.z+t_.at<double>(2);
      if(!std::isfinite(z)||z<min_z_||z>max_z_) continue;
      P.emplace_back((float)x,(float)y,(float)z); Z.push_back((float)z);
    }
    if(P.empty()) return dep;
    std::vector<cv::Point2f> uv; cv::Mat z=cv::Mat::zeros(3,1,CV_64F);
    cv::projectPoints(P,z,z,K_,D_,uv);
    for(size_t i=0;i<uv.size();++i){
      int u=(int)std::lround(uv[i].x), v=(int)std::lround(uv[i].y);
      if(u<0||u>=W||v<0||v>=H) continue;
      float& d=dep.at<float>(v,u); if(!std::isfinite(d)||Z[i]<d) d=Z[i];
    }
    return dep;
  }

  bool depthIDW(const cv::Mat& d,const cv::Point2f& p,float& z){
    int cx=std::lround(p.x),cy=std::lround(p.y),n=0;
    double sw=0,sz=0; float zmin=1e9f,zmax=-1e9f;
    for(int dy=-depth_r_;dy<=depth_r_;++dy)
      for(int dx=-depth_r_;dx<=depth_r_;++dx){
        int u=cx+dx,v=cy+dy;
        if(u<0||u>=d.cols||v<0||v>=d.rows)continue;
        float q=d.at<float>(v,u); if(!std::isfinite(q))continue;
        float d2=float(dx*dx+dy*dy);
        if(d2<1e-6f){z=q;return true;}
        double w=1.0/(d2+1e-3);
        sw+=w; sz+=w*q; zmin=std::min(zmin,q);zmax=std::max(zmax,q);++n;
      }
    if(n<depth_min_n_||zmax-zmin>depth_max_span_)return false;
    z=float(sz/sw); return std::isfinite(z);
  }

  Frame makeFrame(const sensor_msgs::msg::Image& msg,const cv::Mat& bgr,const cv::Mat& dep){
    Frame f; f.header=msg.header; cv::Mat g; // A0UC_MONO_ONLY_V2
    if (bgr.channels() == 1) g = bgr;
    else if (bgr.channels() == 3) cv::cvtColor(bgr,g,cv::COLOR_BGR2GRAY);
    else if (bgr.channels() == 4) cv::cvtColor(bgr,g,cv::COLOR_BGRA2GRAY);
    else throw std::runtime_error("makeFrame: unsupported channel count");
    orb_->detectAndCompute(g,cv::noArray(),f.kp,f.desc);
    size_t n=f.kp.size(); f.depth.assign(n,NAN); f.p3.assign(n,{}); f.has_depth.assign(n,0);
    for(size_t i=0;i<n;++i){float z; if(depthIDW(dep,f.kp[i].pt,z)){f.depth[i]=z;f.p3[i]=lidar_guided_orb::backProject(f.kp[i].pt,z,K_,D_);f.has_depth[i]=1;}}
    return f;
  }

  std::vector<cv::DMatch> baseline(const Frame& a,const Frame& b){
    std::vector<cv::DMatch> out; if(a.desc.empty()||b.desc.empty()) return out;
    cv::BFMatcher M(cv::NORM_HAMMING);
    base_desc_tests_ += (long long)a.desc.rows * (long long)b.desc.rows;
    std::vector<std::vector<cv::DMatch>> knn;
    M.knnMatch(a.desc,b.desc,knn,2);
    for(auto& q:knn) if(q.size()==2 && q[0].distance<ratio_*q[1].distance) out.push_back(q[0]);
    return out;
  }

  PnP solve(const Frame& a,const Frame& b,const std::vector<cv::DMatch>& ms){
    PnP o; std::vector<cv::Point3f>P; std::vector<cv::Point2f>uv; std::vector<int>mi_map;
    for(int mi=0;mi<(int)ms.size();++mi){const auto&m=ms[mi];
      if(m.queryIdx>=0&&m.queryIdx<(int)a.has_depth.size()&&m.trainIdx>=0&&m.trainIdx<(int)b.kp.size()&&a.has_depth[m.queryIdx]){
        P.push_back(a.p3[m.queryIdx]);uv.push_back(b.kp[m.trainIdx].pt);mi_map.push_back(mi);
      }}
    o.candidates=(int)P.size();
    o.reproj_error_px.assign(ms.size(),std::numeric_limits<double>::quiet_NaN());
    if(o.candidates<min_pnp_)return o;
    cv::Mat in;o.r=cv::Mat::zeros(3,1,CV_64F);o.t=cv::Mat::zeros(3,1,CV_64F);
    o.ransac_solved=cv::solvePnPRansac(P,uv,K_,D_,o.r,o.t,false,120,(float)pnp_err_,0.99,in,cv::SOLVEPNP_EPNP);
    o.inliers=in.rows;
    if(o.ransac_solved){
      for(int k=0;k<in.rows;++k){int ci=in.at<int>(k,0);if(ci>=0&&ci<(int)mi_map.size())o.inlier_match_indices.push_back(mi_map[ci]);}
      std::vector<cv::Point2f>pr;cv::projectPoints(P,o.r,o.t,K_,D_,pr);
      for(int ci=0;ci<(int)pr.size();++ci)o.reproj_error_px[mi_map[ci]]=cv::norm(pr[ci]-uv[ci]);
    }
    o.ok=o.ransac_solved&&o.inliers>=min_pnp_;
    return o;
  }

  std::vector<cv::DMatch> guided(const Frame& a,const Frame& b,const cv::Mat& r,const cv::Mat& t,
    std::vector<cv::Point2f>& pred,std::vector<int>& counts){
    std::vector<cv::DMatch> out; pred.assign(a.kp.size(),{-1,-1}); counts.assign(a.kp.size(),0);
    if(a.desc.empty()||b.desc.empty()) return out;
    failed_best_pixel_=failed_best_hamming_=failed_best_ratio_=-1.0;
    guided_desc_tests_=0;
    failed_diag_n_=0;

    fail_no_window_=0;
    fail_hamming_bad_=0;
    fail_ratio_bad_=0;
    fail_other_=0;
    std::vector<double> failed_px,failed_ham,failed_ratio;
    std::vector<uint8_t> used(b.kp.size(),0);
    for(int i=0;i<(int)a.kp.size();++i){
      if(!a.has_depth[i]) continue;
      auto p=lidar_guided_orb::transformPoint(a.p3[i],r,t); cv::Point2f q;
      if(!lidar_guided_orb::projectCameraPoint(p,K_,D_,q)||q.x<0||q.y<0||q.x>=w_||q.y>=h_) continue;
      pred[i]=q;
      auto m=lidar_guided_orb::findBestGuidedMatch(q,a.desc.row(i),b.kp,b.desc,guided_r_,max_hd_,ratio_,&used);
      
guided_desc_tests_ += m.candidate_count;
      guided_window_tests_ += m.candidate_count;

      counts[i]=m.candidate_count;
      if(m.index<0){
        auto fd=lidar_guided_orb::inspectFailedWindow(q,a.desc.row(i),b.kp,b.desc,guided_r_,&used);

        if(fd.best_index>=0){
          failed_px.push_back(fd.best_pixel);
          failed_ham.push_back(fd.best_hamming);

          if(fd.best_ratio>=0)
            failed_ratio.push_back(fd.best_ratio);

          ++failed_diag_n_;

          if(fd.best_hamming > max_hd_)
            ++fail_hamming_bad_;
          else if(fd.best_ratio >= ratio_)
            ++fail_ratio_bad_;
          else
            ++fail_other_;

        }else{
          ++fail_no_window_;
        }
      }
      if(m.index>=0){used[m.index]=1;out.emplace_back(i,m.index,(float)m.best_distance);}
    }
    failed_best_pixel_=lidar_guided_orb::medianDiag(failed_px);
    failed_best_hamming_=lidar_guided_orb::medianDiag(failed_ham);
    failed_best_ratio_=lidar_guided_orb::medianDiag(failed_ratio);
    return out;
  }

  void debug(const sensor_msgs::msg::Image& src,const cv::Mat& bgr,const Frame& f,const std::vector<cv::DMatch>& gm,
    const std::vector<cv::Point2f>& pred,const std::vector<int>& counts,int bm,const PnP& bp,const PnP& gp,const std::string& state){
    cv::Mat im=bgr.clone(); int dc=0;
    for(size_t i=0;i<f.kp.size();++i) if(f.has_depth[i]){++dc;cv::circle(im,f.kp[i].pt,2,{0,255,255},-1);}
    int boxes=0; for(auto&p:pred) if(p.x>=0&&boxes++<50){cv::circle(im,p,3,{255,0,0},-1);cv::rectangle(im,{(int)(p.x-guided_r_),(int)(p.y-guided_r_)},{(int)(p.x+guided_r_),(int)(p.y+guided_r_)},{255,180,0},1);}
    for(auto&m:gm) if(m.trainIdx>=0&&m.trainIdx<(int)f.kp.size()) cv::circle(im,f.kp[m.trainIdx].pt,5,{0,255,0},2);
    double avg=0;int n=0;for(int c:counts)if(c>0){avg+=c;++n;}if(n)avg/=n;
    double cov=f.kp.empty()?0:100.0*dc/f.kp.size();
    std::vector<std::string> L={
      (use_local_map_?"M2-4 ":"M2-2 ")+state,
      "ORB="+std::to_string(f.kp.size())+" depth="+std::to_string(dc)+" ("+cv::format("%.1f",cov)+"%)",
      "baseline="+std::to_string(bm)+" PnP="+std::to_string(bp.inliers)+"/"+std::to_string(bp.candidates)+
      " ("+cv::format("%.1f",100.0*bp.inliers/std::max(1,bp.candidates))+"%)",
      "guided="+std::to_string(gm.size())+" PnP="+std::to_string(gp.inliers)+"/"+std::to_string(gp.candidates)+
      " ("+cv::format("%.1f",100.0*gp.inliers/std::max(1,gp.candidates))+"%)",
      "radius="+cv::format("%.0f",guided_r_)+"px avg_candidates="+cv::format("%.1f",avg)};
    int y=30; for(auto&s:L){cv::putText(im,s,{20,y},cv::FONT_HERSHEY_SIMPLEX,.65,{0,0,0},4);cv::putText(im,s,{20,y},cv::FONT_HERSHEY_SIMPLEX,.65,{255,255,255},1);y+=28;}
    auto out=cv_bridge::CvImage(src.header,"bgr8",im).toImageMsg(); pub_debug_->publish(*out);
  }

  void saveMatchViz(const cv::Mat&cur_bgr,const Frame&cur,int fid,bool lio_prior,
                    const std::vector<cv::DMatch>&gm,const std::vector<cv::Point2f>&pred,
                    const std::vector<int>&counts,const PnP&gp){
    if(!save_match_viz_||!lio_prior||prev_bgr_.empty())return;
    std::string cls;int*saved=nullptr;int*last=nullptr;
    if(!gp.ok&&gp.candidates<min_pnp_){cls="cand_lt10";saved=&saved_cand_lt10_;last=&last_cand_lt10_;}
    else if(!gp.ok){cls="pnp_fail";saved=&saved_pnp_fail_;last=&last_pnp_fail_;}
    else {cls="pnp_ok";saved=&saved_pnp_ok_;last=&last_pnp_ok_;}
    int limit=cls=="pnp_ok"?10:match_viz_max_per_class_;
    if(*saved>=limit||fid-*last<match_viz_min_gap_frames_)return;

    int H=std::max(prev_bgr_.rows,cur_bgr.rows),W0=prev_bgr_.cols,W1=cur_bgr.cols;
    cv::Mat im(H,W0+W1,CV_8UC3,cv::Scalar(20,20,20));
    prev_bgr_.copyTo(im(cv::Rect(0,0,W0,prev_bgr_.rows)));
    cur_bgr.copyTo(im(cv::Rect(W0,0,W1,cur_bgr.rows)));
    auto mask=lidar_guided_orb::makeInlierMask(gm.size(),gp.inlier_match_indices);

    int boxes=0;
    for(int i=0;i<(int)pred.size();++i){
      if(pred[i].x<0||pred[i].y<0)continue;
      if(i<(int)prev_.kp.size()&&prev_.has_depth[i])cv::circle(im,prev_.kp[i].pt,3,{0,255,255},1,cv::LINE_AA);
      cv::Point2f q=pred[i]+cv::Point2f((float)W0,0);
      bool has=i<(int)counts.size()&&counts[i]>0;cv::Scalar c=has?cv::Scalar(255,180,0):cv::Scalar(0,0,255);
      cv::circle(im,q,3,c,-1,cv::LINE_AA);if(boxes++<80)cv::circle(im,q,(int)std::round(guided_r_),c,1,cv::LINE_AA);
    }
    for(int mi=0;mi<(int)gm.size();++mi){const auto&m=gm[mi];
      if(m.queryIdx<0||m.queryIdx>=(int)prev_.kp.size()||m.trainIdx<0||m.trainIdx>=(int)cur.kp.size())continue;
      cv::Point2f a=prev_.kp[m.queryIdx].pt,b=cur.kp[m.trainIdx].pt+cv::Point2f((float)W0,0);
      cv::Scalar c=(mi<(int)mask.size()&&mask[mi])?cv::Scalar(0,255,0):cv::Scalar(0,0,255);
      cv::line(im,a,b,c,1,cv::LINE_AA);cv::circle(im,a,4,c,2,cv::LINE_AA);cv::circle(im,b,5,c,2,cv::LINE_AA);
      if(m.queryIdx<(int)pred.size()&&pred[m.queryIdx].x>=0){cv::Point2f q=pred[m.queryIdx]+cv::Point2f((float)W0,0);cv::line(im,q,b,{255,0,255},1,cv::LINE_AA);}
    }
    double med=lidar_guided_orb::medianFinite(gp.reproj_error_px),p90=lidar_guided_orb::quantileFinite(gp.reproj_error_px,.9);
    cv::rectangle(im,{0,0},{im.cols,96},{0,0,0},cv::FILLED);
    std::ostringstream a,b,c;a<<cls<<" frame="<<fid<<" guided="<<gm.size()<<" PnP="<<gp.inliers<<"/"<<gp.candidates<<" solved="<<(gp.ransac_solved?1:0);
    b<<"yellow-left=3D source | blue-right=pred has ORB | red pred=no ORB in 35px";
    c<<"green=inlier red=outlier magenta=prediction->matched ORB | reproj med/p90="<<std::fixed<<std::setprecision(1)<<med<<"/"<<p90<<"px";
    cv::putText(im,a.str(),{12,28},cv::FONT_HERSHEY_SIMPLEX,.65,{255,255,255},2,cv::LINE_AA);
    cv::putText(im,b.str(),{12,57},cv::FONT_HERSHEY_SIMPLEX,.53,{255,255,255},1,cv::LINE_AA);
    cv::putText(im,c.str(),{12,84},cv::FONT_HERSHEY_SIMPLEX,.53,{255,255,255},1,cv::LINE_AA);
    std::ostringstream stem;stem<<cls<<"_f"<<std::setw(4)<<std::setfill('0')<<fid<<"_g"<<gm.size()<<"_in"<<gp.inliers;
    cv::imwrite(match_viz_dir_+"/"+cls+"/"+stem.str()+"_guided.jpg",im,{cv::IMWRITE_JPEG_QUALITY,92});

    cv::Mat pnp=cur_bgr.clone();
    for(int mi=0;mi<(int)gm.size();++mi){const auto&m=gm[mi];if(m.trainIdx<0||m.trainIdx>=(int)cur.kp.size())continue;
      cv::Scalar cc=(mi<(int)mask.size()&&mask[mi])?cv::Scalar(0,255,0):cv::Scalar(0,0,255);cv::circle(pnp,cur.kp[m.trainIdx].pt,6,cc,2,cv::LINE_AA);
      if(mi<(int)gp.reproj_error_px.size()&&std::isfinite(gp.reproj_error_px[mi])&&mi<25){char z[24];std::snprintf(z,sizeof(z),"%.1f",gp.reproj_error_px[mi]);cv::putText(pnp,z,cur.kp[m.trainIdx].pt+cv::Point2f(5,-5),cv::FONT_HERSHEY_SIMPLEX,.42,cc,1,cv::LINE_AA);}}
    cv::rectangle(pnp,{0,0},{pnp.cols,62},{0,0,0},cv::FILLED);cv::putText(pnp,a.str(),{12,25},cv::FONT_HERSHEY_SIMPLEX,.62,{255,255,255},2,cv::LINE_AA);cv::putText(pnp,c.str(),{12,52},cv::FONT_HERSHEY_SIMPLEX,.5,{255,255,255},1,cv::LINE_AA);
    cv::imwrite(match_viz_dir_+"/"+cls+"/"+stem.str()+"_pnp.jpg",pnp,{cv::IMWRITE_JPEG_QUALITY,92});
    ++(*saved);*last=fid;
  }

  void saveVisualCompare(const cv::Mat&bgr,const Frame&cur,int fid,
                         bool lio_prior,const PnP&bp,const PnP&gp,
                         int src_depth,int window_has_orb,int descriptor_pass,
                         const lidar_guided_orb::ImageQuality&iq,
                         double gyro_mean){
    const bool both_fail=lio_prior&&!bp.ok&&!gp.ok;
    const bool both_ok=lio_prior&&bp.ok&&gp.ok;
    std::string cls;
    int*count=nullptr;int*last=nullptr;
    if(lidar_guided_orb::shouldSaveVisualSample(
         save_visual_compare_,both_fail,fid,last_fail_frame_,
         saved_fail_,visual_max_per_class_,visual_min_gap_frames_)){
      cls="both_fail";count=&saved_fail_;last=&last_fail_frame_;
    }else if(lidar_guided_orb::shouldSaveVisualSample(
         save_visual_compare_,both_ok,fid,last_ok_frame_,
         saved_ok_,visual_max_per_class_,visual_min_gap_frames_)){
      cls="both_ok";count=&saved_ok_;last=&last_ok_frame_;
    }else return;

    std::ostringstream stem;
    stem<<cls<<"_f"<<std::setw(4)<<std::setfill('0')<<fid
        <<"_orb"<<cur.kp.size()
        <<"_sh"<<std::fixed<<std::setprecision(0)<<iq.sharpness
        <<"_g"<<std::setprecision(2)<<gyro_mean;

    const std::string dir=visual_dir_+"/"+cls;
    cv::imwrite(dir+"/"+stem.str()+"_raw.jpg",bgr,{cv::IMWRITE_JPEG_QUALITY,92});

    cv::Mat vis;
    cv::drawKeypoints(bgr,cur.kp,vis,cv::Scalar(0,255,0),
                      cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS);
    std::ostringstream line1,line2;
    line1<<cls<<" frame="<<fid<<" ORB="<<cur.kp.size()
         <<" sharp="<<std::fixed<<std::setprecision(1)<<iq.sharpness
         <<" gyro="<<std::setprecision(2)<<gyro_mean<<" rad/s";
    line2<<"src="<<src_depth<<" win="<<window_has_orb
         <<" desc="<<descriptor_pass
         <<" B="<<(bp.ok?"OK":"FAIL")<<" G="<<(gp.ok?"OK":"FAIL");
    cv::rectangle(vis,cv::Point(0,0),cv::Point(vis.cols,72),cv::Scalar(0,0,0),cv::FILLED);
    cv::putText(vis,line1.str(),cv::Point(12,27),cv::FONT_HERSHEY_SIMPLEX,0.65,
                cv::Scalar(255,255,255),2,cv::LINE_AA);
    cv::putText(vis,line2.str(),cv::Point(12,58),cv::FONT_HERSHEY_SIMPLEX,0.65,
                cv::Scalar(255,255,255),2,cv::LINE_AA);
    cv::imwrite(dir+"/"+stem.str()+"_orb.jpg",vis,{cv::IMWRITE_JPEG_QUALITY,92});

    (*count)++;*last=fid;
  }

  // D2A2_RAW_DRIVEN_MASK_AUX
  // RAW image is the primary SLAM clock. Semantic mask is auxiliary and must
  // never block a camera frame from reaching ORB-SLAM3.
  void publishFrames(){
    std::lock_guard<std::mutex> send(visual_send_mutex_);
    for(auto& result:visual_frames_.drain()){
        const auto& msg=result.packet;
        const auto wall=rclcpp::Clock(RCL_SYSTEM_TIME).now().nanoseconds();
        if(const char* t=std::getenv("LVI_RT_TRACE")){
            if(std::string(t)=="1"){
                static std::ofstream trace("/tmp/lvi_rt_visual_observations.csv");
                static bool head=false;
                if(!head){trace<<"stamp_ns,frame,point_count,point_ready_ns,publish_start_ns,attached_line_count,point_status,line_status,commit_sequence\n";head=true;}
                trace<<rclcpp::Time(msg.header.stamp).nanoseconds()<<','<<msg.tracking_frame_id<<','<<msg.tracks.size()<<','<<result.pointReady<<','<<wall<<','<<msg.lines.size()<<','<<int(msg.point_status)<<','<<int(msg.line_status)<<','<<msg.commit_sequence<<'\n'<<std::flush;
            }
        }
        pub_lvi_tracks_->publish(std::move(result.packet));
    }
  }
  void onRaw(sensor_msgs::msg::Image::SharedPtr m,const rclcpp::MessageInfo& message_info){
    const auto callback_ns=image_transport_trace_.is_open()
        ? rclcpp::Clock(RCL_SYSTEM_TIME).now().nanoseconds() : 0;

    const rclcpp::Time rawStamp(m->header.stamp);
    const int64_t rawNs=rawStamp.nanoseconds();
    visual_frames_.start(rawNs,bool(line_frontend_));
    if(line_frontend_) line_frontend_->image(m);

    sensor_msgs::msg::Image::SharedPtr useMask;

    if(frame_worker_){
      ImageTask task;
      task.image=std::move(m);
      task.mask=std::move(useMask);
      task.enqueued=std::chrono::steady_clock::now();
      const auto enqueue_ns=callback_ns ? rclcpp::Clock(RCL_SYSTEM_TIME).now().nanoseconds() : 0;
      frame_worker_->submit(std::move(task));
      if (callback_ns) {
        const auto& info=message_info.get_rmw_message_info();
        image_transport_trace_ << rawNs << ',' << callback_ns << ',' << enqueue_ns << ','
            << info.source_timestamp << ',' << info.received_timestamp << '\n';
        if (++image_trace_rows_%20==0) image_transport_trace_.flush();
      }
    }else{
      processPair(std::move(m),std::move(useMask));
    }
  }

  void onMask(sensor_msgs::msg::Image::SharedPtr m){
    if(!enable_mask_ || m->encoding!="mono8" || !m->width || !m->height ||
       m->step<m->width || m->data.size()<static_cast<size_t>(m->step)*m->height) return;
    const auto stamp=rclcpp::Time(m->header.stamp).nanoseconds();
    if(line_frontend_) line_frontend_->mask(m);
    {
      std::lock_guard<std::mutex> lock(mask_mtx_);
      masks_.try_emplace(stamp,MaskEntry{std::move(m),std::chrono::steady_clock::now()});
      while(masks_.size()>64) masks_.erase(masks_.begin());
    }
    mask_cv_.notify_all();
  }

  cv::Mat waitAllowedMask(double timestamp){
    sensor_msgs::msg::Image::SharedPtr mask;
    MaskRequest request;
    {
      std::unique_lock<std::mutex> lock(mask_mtx_);
      const auto found=mask_requests_.find(timestamp);
      if(found==mask_requests_.end())
        throw ORB_SLAM3::LviMaskUnavailable("No image metadata for semantic mask");
      request=found->second;
      mask_requests_.erase(found);
      const bool ready=mask_cv_.wait_until(lock,request.deadline,[&]{
        const auto entry=masks_.find(request.stamp);
        return entry!=masks_.end() && entry->second.arrived<=request.deadline;
      });
      if(!ready){
        mask_csv_<<request.stamp<<",0,0,0,TIMEOUT_SKIP\n";
        mask_csv_.flush();
        throw ORB_SLAM3::LviMaskUnavailable("Same-exposure mask timeout");
      }
      mask=masks_.at(request.stamp).message;
    }
    if(mask->header.frame_id!=request.frame ||
       static_cast<uint64_t>(mask->width)*request.height!=
       static_cast<uint64_t>(mask->height)*request.width){
      mask_csv_<<request.stamp<<",0,0,0,CAMERA_MISMATCH_SKIP\n";
      mask_csv_.flush();
      throw ORB_SLAM3::LviMaskUnavailable("Mask dimensions or camera frame mismatch");
    }
    const auto view=cv_bridge::toCvShare(mask,"mono8");
    cv::Mat person,allowed;
    cv::resize(view->image,person,cv::Size(request.width,request.height),0,0,cv::INTER_NEAREST);
    cv::bitwise_not(person,allowed);
    mask_csv_<<request.stamp<<','<<person.cols<<','<<person.rows<<','
      <<cv::countNonZero(person)<<",APPLIED\n";
    mask_csv_.flush();
    return allowed;
  }

  void processPair(sensor_msgs::msg::Image::SharedPtr msg,
                   sensor_msgs::msg::Image::SharedPtr mask_msg){
    if(!cam_ready_.load(std::memory_order_acquire)||!visual_backend_) return;

    const auto mask_deadline=std::chrono::steady_clock::now()+mask_wait_;
    if(enable_mask_ && !parallel_mask_){
      const auto stamp=rclcpp::Time(msg->header.stamp).nanoseconds();
      std::unique_lock<std::mutex> lock(mask_mtx_);
      const bool ready=mask_cv_.wait_for(lock,mask_wait_,[&]{return masks_.count(stamp)>0;});
      if(!ready){
        mask_csv_<<stamp<<",0,0,0,TIMEOUT_SKIP\n";
        mask_csv_.flush();
        return;
      }
      mask_msg=masks_.at(stamp).message;
      if(mask_msg->header.frame_id!=msg->header.frame_id){
        mask_csv_<<stamp<<",0,0,0,FRAME_MISMATCH_SKIP\n";
        mask_csv_.flush();
        return;
      }
    }
    auto nowt=now();
    if(max_hz_>0&&last_proc_.nanoseconds()>0&&
       (nowt-last_proc_).seconds()<1.0/max_hz_) return;
    last_proc_=nowt;

    cv::Mat gray,person;
    cv_bridge::CvImageConstPtr gray_view,mask_view;
    try{
      // Avoid BGR deep-copy followed by a second full-frame grayscale conversion.
      // Preserve ROS image memory through synchronous backend Submit();
      // the ORB preprocessor already clones the gray image for its queue.
      // toCvShare converts only if the incoming encoding requires conversion.
      gray_view=cv_bridge::toCvShare(msg,"mono8");
      gray=gray_view->image;
      if(mask_msg){
        mask_view=cv_bridge::toCvShare(mask_msg,"mono8");
        person=mask_view->image;
        // Any real mask is cloned synchronously by the preprocessor.
      }
      // Empty mask is equivalent to all pixels allowed in Tracking.cc,
      // and avoids allocating/cloning an image-sized zero mask.
    }catch(const std::exception&e){
      RCLCPP_ERROR(get_logger(),"visual image conversion: %s",e.what()); return;
    }

    if(!person.empty() && gray.size()!=person.size()){
      if(person.cols*gray.rows!=person.rows*gray.cols){
        mask_csv_<<rclcpp::Time(msg->header.stamp).nanoseconds()<<",0,0,0,ASPECT_MISMATCH_SKIP\n";
        mask_csv_.flush();
        return;
      }
      cv::resize(person,person,gray.size(),0,0,cv::INTER_NEAREST);
    }
    if(enable_mask_ && !parallel_mask_){
      mask_csv_<<rclcpp::Time(msg->header.stamp).nanoseconds()<<','
        <<person.cols<<','<<person.rows<<','<<cv::countNonZero(person)<<",APPLIED\n";
      mask_csv_.flush();
    }

    std::vector<cv::Point3f> pts;
    if(!use_local_map_){
      livox_ros_driver2::msg::CustomMsg::SharedPtr cloud;
      rclcpp::Time cloud_rx{0,0,RCL_ROS_TIME};
      {
        std::lock_guard<std::mutex> lock(raw_cloud_mtx_);
        cloud=cloud_; cloud_rx=cloud_rx_;
      }
      if(!cloud) return;
      const double age=(nowt-cloud_rx).seconds();
      if(age<0.0 || age>max_age_) return;
      pts.reserve(cloud->points.size());
      for(const auto &p:cloud->points)
        if(std::isfinite(p.x)&&std::isfinite(p.y)&&std::isfinite(p.z))
          pts.emplace_back(p.x,p.y,p.z);
    }
    const rclcpp::Time imageStamp(msg->header.stamp);
    const double camStamp=imageStamp.seconds();
    if(enable_mask_ && parallel_mask_){
      std::lock_guard<std::mutex> lock(mask_mtx_);
      mask_requests_[camStamp]={imageStamp.nanoseconds(),msg->header.frame_id,
                               msg->width,msg->height,mask_deadline};
      while(mask_requests_.size()>128)mask_requests_.erase(mask_requests_.begin());
    }
    {
      std::lock_guard<std::mutex> lk(backend_submit_mtx_);
      {
        std::lock_guard<std::mutex> lock(image_stamp_mtx_);
        image_stamps_[camStamp]=imageStamp.nanoseconds();
        // ORB queues frames asynchronously and can skip individual submissions.
        while(image_stamps_.size()>512)image_stamps_.erase(image_stamps_.begin());
      }
      visual_backend_->submitFrame(gray,person,pts,camStamp);
    }

  }

  double failed_best_pixel_=-1.0,failed_best_hamming_=-1.0,failed_best_ratio_=-1.0;
  int failed_diag_n_=0;

  long long base_desc_tests_=0;
  long long guided_desc_tests_=0,guided_window_tests_=0;

  int fail_no_window_=0;
  int fail_hamming_bad_=0;
  int fail_ratio_bad_=0;
  int fail_other_=0;
  std::string image_topic_,mask_topic_,info_topic_,lidar_topic_,odom_topic_,reg_cloud_topic_;
  int nfeatures_=1200,depth_r_=5,depth_min_n_=3,max_hd_=70,min_pnp_=10,stride_=2,w_=0,h_=0;
  float guided_r_=35,ratio_=0.78f; double depth_max_span_=0.35,pnp_err_=4,min_z_=0.3,max_z_=30,max_age_=0.6,max_hz_=0;
  bool use_local_map_=false,have_odom_=false,have_prev_lio_=false;
  double map_voxel_=0.10,map_radius_=15.0,max_pose_extrap_ms_=80.0;size_t map_max_points_=120000;int map_tick_=0,frustum_margin_px_=30;
  bool save_visual_compare_=false;
  int visual_max_per_class_=20,visual_min_gap_frames_=10;
  int saved_fail_=0,saved_ok_=0,last_fail_frame_=-100000,last_ok_frame_=-100000;
  std::string visual_dir_;
  bool save_match_viz_=false;
  int match_viz_max_per_class_=20,match_viz_min_gap_frames_=8;
  int saved_cand_lt10_=0,saved_pnp_fail_=0,saved_pnp_ok_=0;
  int last_cand_lt10_=-100000,last_pnp_fail_=-100000,last_pnp_ok_=-100000;
  std::string match_viz_dir_; cv::Mat prev_bgr_;
  struct ImageTask {
    sensor_msgs::msg::Image::SharedPtr image,mask;
    std::chrono::steady_clock::time_point enqueued;
  };
  std::mutex image_stamp_mtx_;
  std::map<double,std::int64_t> image_stamps_;
  std::unique_ptr<lvi_visual::FrontendBackend> visual_backend_;
  std::unique_ptr<lvi_visual::LatestFrameWorker<ImageTask>> frame_worker_;
  std::string visual_algorithm_="point_orb";
  bool slam_enable_=false,async_worker_enabled_=true;
  size_t image_queue_depth_=2;
public:
  rclcpp::CallbackGroup::SharedPtr dedicatedImageGroup() const {
    return dedicated_image_executor_ ? image_cb_group_ : nullptr;
  }
private:
  bool dedicated_image_executor_=false;
  std::ofstream image_transport_trace_;
  std::size_t image_trace_rows_=0;
  rclcpp::CallbackGroup::SharedPtr cloud_cb_group_,image_cb_group_;
  std::atomic<int64_t> odom_stamp_ns_{0};
  std::mutex raw_cloud_mtx_,backend_submit_mtx_;
  cv::Ptr<cv::ORB> orb_; cv::Mat K_,D_,R_,t_,R_BL_,t_BL_,R_WB_,t_WB_,prev_Rwc_,prev_twc_,last_r_,last_t_;
  std::unordered_map<VoxelKey,cv::Point3f,VoxelHash> local_map_;
  std::deque<OdomPose> odom_buf_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr sub_c2c5b_ready_;
  bool c2c5a_enabled_=false; // LVI_C2C5A_PRED_REL_MATCH
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr sub_c2c5a_preview_;
  rclcpp::Time last_odom_stamp_{0,0,RCL_ROS_TIME}; int frame_id_=0;
  std::atomic<bool> cam_ready_{false};
  bool lidar_logged_=false,have_prev_=false,have_motion_=false;
  bool enable_mask_=false;
  Frame prev_; livox_ros_driver2::msg::CustomMsg::SharedPtr cloud_;
  rclcpp::Time cloud_rx_{0,0,RCL_ROS_TIME},last_proc_{0,0,RCL_ROS_TIME};
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_img_,sub_mask_;
  struct MaskRequest{
    std::int64_t stamp=0;
    std::string frame;
    std::uint32_t width=0,height=0;
    std::chrono::steady_clock::time_point deadline;
  };
  bool parallel_mask_=true;
  std::map<double,MaskRequest> mask_requests_;
  struct MaskEntry{
    sensor_msgs::msg::Image::SharedPtr message;
    std::chrono::steady_clock::time_point arrived;
  };
  std::map<int64_t,MaskEntry> masks_;
  std::mutex mask_mtx_;
  std::condition_variable mask_cv_;
  std::chrono::milliseconds mask_wait_{40};
  rclcpp::CallbackGroup::SharedPtr mask_cb_group_;
  std::ofstream mask_csv_,dense_trace_;
  std::mutex dense_trace_mutex_;
  std::unique_ptr<lvi_visual::LineFrontend> line_frontend_;
  VisualFrames visual_frames_;
  std::mutex visual_send_mutex_;
  rclcpp::TimerBase::SharedPtr visual_timer_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr sub_info_;
  rclcpp::Subscription<livox_ros_driver2::msg::CustomMsg>::SharedPtr sub_lidar_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr sub_odom_;
  bool remote_dense_=false;
  rclcpp::Client<lvi_interfaces::srv::QueryDenseDepth>::SharedPtr dense_depth_client_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_reg_;
  rclcpp::Publisher<lvi_interfaces::msg::VisualTrackArray>::SharedPtr pub_lvi_tracks_; // LVI_M1B_OBS_BRIDGE_V1
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_debug_,pub_depth_;
};

#ifdef LVI_GUIDE_COMPONENT
#include <rclcpp_components/register_node_macro.hpp>
using LviGuideComponent = Node;
RCLCPP_COMPONENTS_REGISTER_NODE(LviGuideComponent)
#else
int main(int argc,char**argv){
  rclcpp::init(argc,argv);
  auto node=std::make_shared<Node>();
  rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(),3);
  executor.add_node(node);
  rclcpp::executors::SingleThreadedExecutor image_executor;
  std::thread image_thread;
  if (auto image_group=node->dedicatedImageGroup()) {
    image_executor.add_callback_group(image_group,node->get_node_base_interface());
    image_thread=std::thread([&image_executor]{image_executor.spin();});
  }
  executor.spin();
  if (image_thread.joinable()) {
    image_executor.cancel();
    image_thread.join();
  }
  executor.remove_node(node);
  rclcpp::shutdown();
}

#endif
