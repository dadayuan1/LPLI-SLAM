// Modified for LVI localization and point logging, 2026-12-29. See docs/changes.md.
#include "pose_covariance.hpp"
#include <numeric>
#include <optional>
#include "DepthWriter.hpp"
#include <condition_variable>
#include "LviBaFeedback.h"
#include "LviBaCovariance.h"
#include <sstream>
// This is an advanced implementation of the algorithm described in the
// following paper:
//   J. Zhang and S. Singh. LOAM: Lidar Odometry and Mapping in Real-time.
//     Robotics: Science and Systems Conference (RSS). Berkeley, CA, July 2014.

// Modifier: Livox               dev@livoxtech.com

// Copyright 2013, Ji Zhang, Carnegie Mellon University
// Further contributions copyright (c) 2016, Southwest Research Institute
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived from this
//    software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
#include <omp.h>
#include <lvi_interfaces/msg/exposure_event.hpp>
#include <lvi_interfaces/msg/exposure_point_cloud.hpp>
#include "lvi_joint_visual.hpp"
#include "lvi_replay_audit.hpp"
static lvi_replay::Audit lvi_replay_audit;
#include <mutex>
#include <condition_variable>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include "semantic_mask.hpp"
#include <math.h>
#include <thread>
#include <fstream>
#include <iomanip>
#include <locale>
#include <cstdio>
#include <csignal>
#include <chrono>
#include <cstdlib> // V9B getenv
#include <stdexcept> // C2C3 safe config
#include <unistd.h>
#include <so3_math.h>
#include <rclcpp/rclcpp.hpp>
#include <cmath>
#include <cstdint>
#include "lvi_v9c2c_authority.hpp" // LVI_V9C2C0_SINGLE_WRITER_TRANSACTION
#include <set>
#include <map>
#include "lvi_v9c2c1_input_ledger.hpp" // LVI_V9C2C1_MEASUREMENT_INPUT_STAGING
#include "lvi_v9c2c2_lidar_executor.hpp" // LVI_V9C2C2_LIDAR_PACKET_EXECUTOR
#include "lvi_v9c2c3_predictor.hpp" // LVI_V9C2C3_DELAYED_OWNER_AND_PREDICTION
#include "lvi_v9c2c4_visual_timeline.hpp" // LVI_V9C2C4_VISUAL_INTERVAL_OWNER
#include "lvi_unified/CloudDecode.hpp"
#include "lvi_unified/Core.hpp" // LVI_UNIFIED_DENSE_V1: read-only committed scan cache
#include "lvi_unified/DenseProject.hpp" // C2C5C unified depth query
#include <lvi_interfaces/srv/query_dense_depth.hpp>
#include <rclcpp/executors/multi_threaded_executor.hpp>
#include <atomic>
#include <chrono> // LVI_UNIFIED_DENSE_V1
#include <functional>
#include <array>
#include <type_traits>
#include <lvi_interfaces/msg/visual_track_array.hpp> // LVI_M1C_READ_ONLY_V1
#include "lvi_visual_eskf.hpp" // LVI_M2B0_S2_SOURCE_ADAPTED
#include <algorithm>
#include <deque>
#include <vector>
#include <Eigen/Geometry> // LVI_M1C2_TIME_POSE_V1
#include <limits> // LVI_M2A_SHADOW_JAC_V1
#include <Eigen/Core>
#include "IMU_Processing.hpp"
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <geometry_msgs/msg/vector3.hpp>
#include <livox_ros_driver2/msg/custom_msg.hpp>
#include "preprocess.h"
#include <ikd-Tree/ikd_Tree.h>
#ifdef LVI_ENABLE_LOOP
#include "tree_port.hpp"
#endif

#define INIT_TIME           (0.1)
static double lidar_variance=0.001, surface_min_score=0.9;
static float plane_tolerance_m=0.1f;
#define MAXN                (720000)
#define PUBFRAME_PERIOD     (20)

/*** Time Log Variables ***/
double kdtree_incremental_time = 0.0, kdtree_search_time = 0.0, kdtree_delete_time = 0.0;
double T1[MAXN], s_plot[MAXN], s_plot2[MAXN], s_plot3[MAXN], s_plot4[MAXN], s_plot5[MAXN], s_plot6[MAXN], s_plot7[MAXN], s_plot8[MAXN], s_plot9[MAXN], s_plot10[MAXN], s_plot11[MAXN];
double match_time = 0, solve_time = 0, solve_const_H_time = 0;
int    kdtree_size_st = 0, kdtree_size_end = 0, add_point_size = 0, kdtree_delete_counter = 0;
bool   runtime_pos_log = false, pcd_save_en = false, time_sync_en = false, extrinsic_est_en = true, path_en = true;
/**************************/

std::vector<float> res_last;
float DET_RANGE = 300.0f;
const float MOV_THRESHOLD = 1.5f;
double time_diff_lidar_to_imu = 0.0;

mutex mtx_buffer;
condition_variable sig_buffer;

string root_dir = ROOT_DIR;
string map_file_path, lid_topic, imu_topic;

double res_mean_last = 0.05, total_residual = 0.0;
double last_timestamp_lidar = 0, last_timestamp_imu = -1.0;
double gyr_cov = 0.1, acc_cov = 0.1, b_gyr_cov = 0.0001, b_acc_cov = 0.0001;
double filter_size_corner_min = 0, filter_size_surf_min = 0, filter_size_map_min = 0, fov_deg = 0;
double cube_len = 0, HALF_FOV_COS = 0, FOV_DEG = 0, total_distance = 0, lidar_end_time = 0, first_lidar_time = 0.0;
int    effct_feat_num = 0, time_log_counter = 0, scan_count = 0, publish_count = 0;
int    iterCount = 0, feats_down_size = 0, NUM_MAX_ITERATIONS = 0, laserCloudValidNum = 0, pcd_save_interval = -1, pcd_index = 0;
// Byte elements avoid vector<bool>'s shared-word writes in the OpenMP loop.
std::vector<uint8_t> point_selected_surf;
bool   lidar_pushed, flg_first_scan = true, flg_exit = false, flg_EKF_inited;
bool   scan_pub_en = false, dense_pub_en = false, scan_body_pub_en = false;
bool    is_first_lidar = true;

vector<vector<int>>  pointSearchInd_surf; 
vector<BoxPointType> cub_needrm;
vector<PointVector>  Nearest_Points; 
vector<double>       extrinT(3, 0.0);
vector<double>       extrinR(9, 0.0);
deque<double>                     time_buffer;
deque<PointCloudXYZI::Ptr>        lidar_buffer;
deque<sensor_msgs::msg::Imu::ConstSharedPtr> imu_buffer;

PointCloudXYZI::Ptr featsFromMap(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_undistort(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_down_body(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_down_world(new PointCloudXYZI());
PointCloudXYZI::Ptr normvec(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr laserCloudOri(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr corr_normvect(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr _featsArray;

pcl::VoxelGrid<PointType> downSizeFilterSurf;
pcl::VoxelGrid<PointType> downSizeFilterMap;

// Preserve static storage for the large tree and its rebuild log, but join
// its worker explicitly once all callbacks and snapshot consumers are done.
static std::optional<KD_TREE<PointType>> tree_owner(std::in_place);
static auto& ikdtree = *tree_owner;

V3F XAxisPoint_body(LIDAR_SP_LEN, 0.0, 0.0);
V3F XAxisPoint_world(LIDAR_SP_LEN, 0.0, 0.0);
V3D euler_cur;
V3D position_last(Zero3d);
V3D Lidar_T_wrt_IMU(Zero3d);
M3D Lidar_R_wrt_IMU(Eye3d);

/*** EKF inputs and output ***/
MeasureGroup Measures;
esekfom::esekf<state_ikfom, 12, input_ikfom> kf;
state_ikfom state_point;
static std::deque<std::pair<std::int64_t,std::shared_ptr<const void>>> exposure_input_meta;
static std::function<void(state_ikfom&,esekfom::dyn_share_datastruct<double>&)> joint_measurement_append;
// Used once, at the unchanged propagated prior. Later iterations run the normal model.
static esekfom::dyn_share_datastruct<double>* prepared_lidar_model=nullptr;

// LVI_V9C2C1_MEASUREMENT_INPUT_STAGING -- bounded original input ownership;
// production kf and ikd-Tree are NEVER written by this staging ledger.
static bool lvi_v9c2c1_enabled=false;
static lvi_v9c2c1::Ledger lvi_v9c2c1_ledger;
static std::ofstream lvi_lidar_latency_csv;
static std::atomic<std::int64_t> lvi_latest_imu_ns{0};
static int64_t lvi_v9c2c1_ns(double t){return static_cast<int64_t>(std::llround(t*1.e9));}
static void lvi_v9c2c1_lidar(int64_t begin,std::uint64_t raw_n,
    std::uint64_t pre_n,size_t bytes,std::shared_ptr<const void> raw,
    const PointCloudXYZI::Ptr& pcl){
    if(!lvi_v9c2c1_enabled)return;
    lvi_v9c2c1_ledger.onLidar(begin,raw_n,pre_n,bytes,std::move(raw),
        std::static_pointer_cast<const void>(pcl),pcl.get());
}
static void lvi_v9c2c1_imu(const sensor_msgs::msg::Imu::SharedPtr& msg){
    if(!lvi_v9c2c1_enabled || !msg)return;
    const int64_t t=static_cast<int64_t>(msg->header.stamp.sec)*1000000000LL+
                    static_cast<int64_t>(msg->header.stamp.nanosec);
    if(lvi_v9c2c1_ledger.onImu(t,std::static_pointer_cast<const void>(msg)))
        lvi_latest_imu_ns.store(t,std::memory_order_relaxed);
}
static void lvi_v9c2c1_sync(const MeasureGroup& m){
    if(!lvi_v9c2c1_enabled || !m.lidar)return;
    if(!lvi_v9c2c1_ledger.onSynced(lvi_v9c2c1_ns(m.lidar_beg_time),
        lvi_v9c2c1_ns(m.lidar_end_time),m.lidar.get()))
        std::cerr<<"[LVI-V9C2C1-WARN] no matching original scan at sync "
                 <<m.lidar_beg_time<<std::endl;
}
static void lvi_v9c2c1_commit(int64_t end,uint64_t scan_id){
    if(lvi_v9c2c1_enabled && !lvi_v9c2c1_ledger.onCommitted(end,scan_id))
        std::cerr<<"[LVI-V9C2C1-WARN] no matching staged scan at commit "
                 <<end<<std::endl;
}
static void lvi_v9c2c1_visual(const lvi_interfaces::msg::VisualTrackArray::ConstSharedPtr& msg){
    if(!lvi_v9c2c1_enabled || !msg)return;
    const int64_t t=static_cast<int64_t>(msg->header.stamp.sec)*1000000000LL+
                    static_cast<int64_t>(msg->header.stamp.nanosec);
    lvi_v9c2c1_ledger.onVisual(t,msg->tracking_frame_id,msg->header.frame_id,
                                std::static_pointer_cast<const void>(msg));
}
// LVI_V9C2C3_DELAYED_OWNER_AND_PREDICTION
static bool lvi_c2c3_enabled=false;
static bool lvi_c2c3_separate_imu=false;
static std::mutex pending_owner_imu_mutex;
static std::deque<sensor_msgs::msg::Imu::UniquePtr> pending_owner_imu;
static bool batch_owner_imu = false;

static bool lvi_esikf_only_visual_pose(){
    static const bool enabled=[]{
        const char* mode=std::getenv("LVI_ESIKF_ONLY_VISUAL_POSE");
        const char* world=std::getenv("LVI_UNIFIED_STRICT_WORLD");
        return mode && std::string(mode)=="1" && world && std::string(world)=="1";
    }();
    return enabled;
}

static bool lvi_point_candidate(const lvi_interfaces::msg::VisualTrack& track){
    constexpr unsigned projection_candidate=4; // VisualTrack.association_source
    return track.lidar_origin &&
        (lvi_esikf_only_visual_pose()
             ? track.association_source==projection_candidate
             : track.orb_opt_inlier && track.association_source==1);
}
static std::int64_t lvi_c2c3_lag_ns=0;
static std::mutex lvi_c2c3_mtx;
static lvi_v9c2c3::Predictor lvi_c2c3_preview;
static rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr lvi_c2c3_pub;
static std::uint64_t lvi_c2c3_pred_count=0,lvi_c2c3_imu_reject=0;
static std::int64_t lvi_c2c3_last_pub_ns=0;
static bool lvi_camera_exposure_prediction=false;
struct ExposurePredictionRequest {
    int64_t previous_exposure_ns;
    int64_t received_ns;
};
static std::map<int64_t,ExposurePredictionRequest> lvi_exposure_prediction_requests;
static std::map<int64_t,int64_t> lvi_cloud_callback_wall;
static int64_t lvi_pipeline_wall_ns(){return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();}
static void lvi_drain_exposure_predictions_locked(){
    for(auto it=lvi_exposure_prediction_requests.begin();it!=lvi_exposure_prediction_requests.end();){
        const auto target=it->first;
        const auto& request=it->second;
        const auto anchor=lvi_c2c3_preview.anchorNs();
        if(anchor<request.previous_exposure_ns-2000 || lvi_c2c3_preview.lastSampleNs()<=target){
            ++it;
            continue;
        }
        lvi_v9c2c3::Pose out;
        // With LiDAR-only scans between camera exposures, use the latest
        // posterior as long as it belongs to a time before this exposure.
        const bool valid=anchor<target-2000 && lvi_c2c3_preview.predict(out,target);
        if(valid && lvi_c2c3_pub){
            nav_msgs::msg::Odometry m;m.header.stamp=rclcpp::Time(target);m.header.frame_id="camera_init";m.child_frame_id="body_prediction_NOT_fused";
            m.pose.pose.position.x=out.p.x();m.pose.pose.position.y=out.p.y();m.pose.pose.position.z=out.p.z();
            m.pose.pose.orientation.w=out.q.w();m.pose.pose.orientation.x=out.q.x();m.pose.pose.orientation.y=out.q.y();m.pose.pose.orientation.z=out.q.z();
            m.twist.twist.linear.x=out.v.x();m.twist.twist.linear.y=out.v.y();m.twist.twist.linear.z=out.v.z();m.pose.covariance[0]=-1.;m.twist.covariance[0]=-1.;
            lvi_c2c3_pub->publish(m);
        }
        static std::ofstream audit=[](){std::ofstream f;const char* d=std::getenv("LVI_BA_EXPORT_DIR");if(d){f.open(std::string(d)+"/exposure_prediction_audit.csv");f<<"exposure_ns,anchor_ns,last_real_imu_ns,valid,expected_anchor_ns,request_received_sys_ns,prediction_ready_sys_ns,request_source,max_gap_ms,rejected_span_ms,prediction_status\n";}return f;}();
        if(audit.is_open()){
            audit<<target<<','<<anchor<<','<<lvi_c2c3_preview.lastSampleNs()<<','<<valid<<','
                 <<request.previous_exposure_ns<<','<<request.received_ns<<','<<lvi_pipeline_wall_ns()
                 <<",exposure_event,"<<out.max_gap_ms<<','<<out.rejected_span_ms<<','
                 <<(valid?"valid":out.rejected_span_ms>0?"imu_gap_rejected":"invalid_boundary_or_anchor")<<'\n';
            audit.flush();
        }
        it=lvi_exposure_prediction_requests.erase(it);
    }
}
// Only consecutive camera exposure events can register a prediction.
static void lvi_register_exposure_prediction(int64_t target,int64_t begin,int64_t received){
    if(begin<=0 || target<=begin)return;
    std::lock_guard<std::mutex> lock(lvi_c2c3_mtx);
    if(target<=lvi_c2c3_preview.anchorNs()+2000)return;
    lvi_exposure_prediction_requests.emplace(target,ExposurePredictionRequest{begin,received});
    lvi_drain_exposure_predictions_locked();
}

static void lvi_c2c3_on_imu(const sensor_msgs::msg::Imu& msg,
                          const builtin_interfaces::msg::Time& time){
    if(!lvi_c2c3_enabled)return;
    const auto stamp=static_cast<std::int64_t>(time.sec)*1000000000LL+
                     static_cast<std::int64_t>(time.nanosec);
    lvi_v9c2c3::Sample a;
    a.ns=stamp;
    a.gyro=Eigen::Vector3d(msg.angular_velocity.x,msg.angular_velocity.y,msg.angular_velocity.z);
    a.acc=Eigen::Vector3d(msg.linear_acceleration.x,msg.linear_acceleration.y,msg.linear_acceleration.z);
    std::lock_guard<std::mutex> lock(lvi_c2c3_mtx);
    if(!lvi_c2c3_preview.push(a)){++lvi_c2c3_imu_reject;return;}
    if(lvi_camera_exposure_prediction){lvi_drain_exposure_predictions_locked();return;}
    if(stamp-lvi_c2c3_last_pub_ns<9000000LL)return;
    lvi_v9c2c3::Pose out;
    if(!lvi_c2c3_preview.predict(out,stamp)||!lvi_c2c3_pub)return;
    nav_msgs::msg::Odometry m;
    m.header.stamp=time;m.header.frame_id="camera_init";
    m.child_frame_id="body_prediction_NOT_fused";
    m.pose.pose.position.x=out.p.x();m.pose.pose.position.y=out.p.y();m.pose.pose.position.z=out.p.z();
    m.pose.pose.orientation.w=out.q.w();m.pose.pose.orientation.x=out.q.x();
    m.pose.pose.orientation.y=out.q.y();m.pose.pose.orientation.z=out.q.z();
    m.twist.twist.linear.x=out.v.x();m.twist.twist.linear.y=out.v.y();m.twist.twist.linear.z=out.v.z();
    m.pose.covariance[0]=-1.;m.twist.covariance[0]=-1.;
    lvi_c2c3_pub->publish(m);
    lvi_c2c3_last_pub_ns=stamp;++lvi_c2c3_pred_count;

}
extern shared_ptr<ImuProcess> p_imu;
static void lvi_c2c3_on_commit(){
    if(!lvi_c2c3_enabled||!p_imu)return;
    lvi_v9c2c3::Pose x;
    x.p=Eigen::Vector3d(state_point.pos[0],state_point.pos[1],state_point.pos[2]);
    x.v=Eigen::Vector3d(state_point.vel[0],state_point.vel[1],state_point.vel[2]);
    x.q=Eigen::Quaterniond(state_point.rot.toRotationMatrix()).normalized();
    const auto t=lvi_v9c2c1_ns(lidar_end_time);
    const Eigen::Vector3d bg(state_point.bg[0],state_point.bg[1],state_point.bg[2]);
    const Eigen::Vector3d ba(state_point.ba[0],state_point.ba[1],state_point.ba[2]);
    const Eigen::Vector3d grav(state_point.grav[0],state_point.grav[1],state_point.grav[2]);
    std::lock_guard<std::mutex> lock(lvi_c2c3_mtx);
    lvi_c2c3_preview.anchor(t,x,bg,ba,grav,p_imu->LviV9bAccelScale());
    if(lvi_camera_exposure_prediction)lvi_drain_exposure_predictions_locked();
}
// End LVI_V9B1_PREDICTION_SHADOW

vect3 pos_lid;

nav_msgs::msg::Path path;
nav_msgs::msg::Odometry odomAftMapped;
geometry_msgs::msg::Quaternion geoQuat;
geometry_msgs::msg::PoseStamped msg_body_pose;

// The owner watermark needs only the newest corrected IMU timestamp.
// Retired diagnostic history/replay filters no longer copy states/covariances.
using LviV9c1Cov = typename std::decay<decltype(kf.get_P())>::type;

shared_ptr<Preprocess> p_pre(new Preprocess());
shared_ptr<ImuProcess> p_imu(new ImuProcess());

void SigHandle(int sig)
{
    flg_exit = true;
    std::cout << "catch sig %d" << sig << std::endl;
    sig_buffer.notify_all();
    rclcpp::shutdown();
}

inline void dump_lio_state_to_log(FILE *fp)  
{
    V3D rot_ang(Log(state_point.rot.toRotationMatrix()));
    fprintf(fp, "%lf ", Measures.lidar_beg_time - first_lidar_time);
    fprintf(fp, "%lf %lf %lf ", rot_ang(0), rot_ang(1), rot_ang(2));                   // Angle
    fprintf(fp, "%lf %lf %lf ", state_point.pos(0), state_point.pos(1), state_point.pos(2)); // Pos  
    fprintf(fp, "%lf %lf %lf ", 0.0, 0.0, 0.0);                                        // omega  
    fprintf(fp, "%lf %lf %lf ", state_point.vel(0), state_point.vel(1), state_point.vel(2)); // Vel  
    fprintf(fp, "%lf %lf %lf ", 0.0, 0.0, 0.0);                                        // Acc  
    fprintf(fp, "%lf %lf %lf ", state_point.bg(0), state_point.bg(1), state_point.bg(2));    // Bias_g  
    fprintf(fp, "%lf %lf %lf ", state_point.ba(0), state_point.ba(1), state_point.ba(2));    // Bias_a  
    fprintf(fp, "%lf %lf %lf ", state_point.grav[0], state_point.grav[1], state_point.grav[2]); // Bias_a  
    fprintf(fp, "\r\n");  
    fflush(fp);
}

void pointBodyToWorld_ikfom(PointType const * const pi, PointType * const po, state_ikfom &s)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(s.rot * (s.offset_R_L_I*p_body + s.offset_T_L_I) + s.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
}


void pointBodyToWorld(PointType const * const pi, PointType * const po)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
}

template<typename T>
void pointBodyToWorld(const Matrix<T, 3, 1> &pi, Matrix<T, 3, 1> &po)
{
    V3D p_body(pi[0], pi[1], pi[2]);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po[0] = p_global(0);
    po[1] = p_global(1);
    po[2] = p_global(2);
}

void RGBpointBodyToWorld(PointType const * const pi, PointType * const po)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
}

void RGBpointBodyLidarToIMU(PointType const * const pi, PointType * const po)
{
    V3D p_body_lidar(pi->x, pi->y, pi->z);
    V3D p_body_imu(state_point.offset_R_L_I*p_body_lidar + state_point.offset_T_L_I);

    po->x = p_body_imu(0);
    po->y = p_body_imu(1);
    po->z = p_body_imu(2);
    po->intensity = pi->intensity;
}

void points_cache_collect()
{
    PointVector points_history;
    ikdtree.acquire_removed_points(points_history);
    // for (int i = 0; i < points_history.size(); i++) _featsArray->push_back(points_history[i]);
}

BoxPointType LocalMap_Points;
bool Localmap_Initialized = false;
void lasermap_fov_segment()
{
    cub_needrm.clear();
    kdtree_delete_counter = 0;
    kdtree_delete_time = 0.0;    
    pointBodyToWorld(XAxisPoint_body, XAxisPoint_world);
    V3D pos_LiD = pos_lid;
    if (!Localmap_Initialized){
        for (int i = 0; i < 3; i++){
            LocalMap_Points.vertex_min[i] = pos_LiD(i) - cube_len / 2.0;
            LocalMap_Points.vertex_max[i] = pos_LiD(i) + cube_len / 2.0;
        }
        Localmap_Initialized = true;
        return;
    }
    float dist_to_map_edge[3][2];
    bool need_move = false;
    for (int i = 0; i < 3; i++){
        dist_to_map_edge[i][0] = fabs(pos_LiD(i) - LocalMap_Points.vertex_min[i]);
        dist_to_map_edge[i][1] = fabs(pos_LiD(i) - LocalMap_Points.vertex_max[i]);
        if (dist_to_map_edge[i][0] <= MOV_THRESHOLD * DET_RANGE || dist_to_map_edge[i][1] <= MOV_THRESHOLD * DET_RANGE) need_move = true;
    }
    if (!need_move) return;
    BoxPointType New_LocalMap_Points, tmp_boxpoints;
    New_LocalMap_Points = LocalMap_Points;
    float mov_dist = max((cube_len - 2.0 * MOV_THRESHOLD * DET_RANGE) * 0.5 * 0.9, double(DET_RANGE * (MOV_THRESHOLD -1)));
    for (int i = 0; i < 3; i++){
        tmp_boxpoints = LocalMap_Points;
        if (dist_to_map_edge[i][0] <= MOV_THRESHOLD * DET_RANGE){
            New_LocalMap_Points.vertex_max[i] -= mov_dist;
            New_LocalMap_Points.vertex_min[i] -= mov_dist;
            tmp_boxpoints.vertex_min[i] = LocalMap_Points.vertex_max[i] - mov_dist;
            cub_needrm.push_back(tmp_boxpoints);
        } else if (dist_to_map_edge[i][1] <= MOV_THRESHOLD * DET_RANGE){
            New_LocalMap_Points.vertex_max[i] += mov_dist;
            New_LocalMap_Points.vertex_min[i] += mov_dist;
            tmp_boxpoints.vertex_max[i] = LocalMap_Points.vertex_min[i] + mov_dist;
            cub_needrm.push_back(tmp_boxpoints);
        }
    }
    LocalMap_Points = New_LocalMap_Points;

    points_cache_collect();
    double delete_begin = omp_get_wtime();
    if (!cub_needrm.empty()) {
#ifdef LVI_ENABLE_LOOP
        auto writer = loop_port::writing(0);
#endif
        kdtree_delete_counter = ikdtree.Delete_Point_Boxes(cub_needrm);
    }
    kdtree_delete_time = omp_get_wtime() - delete_begin;
}

void standard_pcl_cbk(const sensor_msgs::msg::PointCloud2::UniquePtr msg) 
{
    std::shared_ptr<const sensor_msgs::msg::PointCloud2> c2c1_raw;
    if(lvi_v9c2c1_enabled)c2c1_raw=std::make_shared<sensor_msgs::msg::PointCloud2>(*msg);
    mtx_buffer.lock();
    if (scan_count < INT_MAX) ++scan_count;
    double cur_time = get_time_sec(msg->header.stamp);
    double preprocess_start_time = omp_get_wtime();
    if (!is_first_lidar && cur_time < last_timestamp_lidar)
    {
        std::cerr << "lidar loop back, clear buffer" << std::endl;
        lidar_buffer.clear();time_buffer.clear();exposure_input_meta.clear();lidar_pushed=false;
    }
    if (is_first_lidar)
    {
        is_first_lidar = false;
    }

    PointCloudXYZI::Ptr  ptr(new PointCloudXYZI());
    p_pre->process(msg, ptr);
    lidar_buffer.push_back(ptr);
    exposure_input_meta.push_back({0,nullptr});
    time_buffer.push_back(cur_time);
    if(c2c1_raw)lvi_v9c2c1_lidar(lvi_v9c2c1_ns(cur_time),
        static_cast<std::uint64_t>(msg->width)*msg->height,ptr->points.size(),
        msg->data.size()+ptr->points.size()*sizeof(PointType),
        std::static_pointer_cast<const void>(c2c1_raw),ptr);
    last_timestamp_lidar = cur_time;
    s_plot11[std::min(scan_count, MAXN-1)] = omp_get_wtime() - preprocess_start_time;
    mtx_buffer.unlock();
    sig_buffer.notify_all();
}

// ===== FAST-LIO scheduling diagnostics =====
static uint64_t diag_timer_calls = 0;
static uint64_t diag_sync_calls = 0;
static uint64_t diag_sync_ok = 0;
static uint64_t diag_sync_empty_lidar = 0;
static uint64_t diag_sync_empty_imu = 0;
static uint64_t diag_sync_wait_imu = 0;

static uint64_t diag_lidar_cb_calls = 0;
static uint64_t diag_imu_cb_calls = 0;
static double diag_lidar_cb_ms_sum = 0.0;
static double diag_lidar_cb_ms_max = 0.0;
static double diag_imu_cb_ms_sum = 0.0;
static double diag_imu_cb_ms_max = 0.0;

static double diag_sched_last_report = 0.0;
// ===========================================

double timediff_lidar_wrt_imu = 0.0;
bool   timediff_set_flg = false;
void livox_pcl_ingest(livox_ros_driver2::msg::CustomMsg::UniquePtr msg,
    std::int64_t exposure_end=0,std::shared_ptr<const void> exposure_packet=nullptr)
{

    if (msg->point_num != msg->points.size() || msg->points.size() > INT_MAX) {
        std::cerr << "Invalid Livox point count" << std::endl; return;
    }
    mtx_buffer.lock();
    double cur_time = get_time_sec(msg->header.stamp);
    const double diag_cb_now = rclcpp::Clock(RCL_SYSTEM_TIME).now().seconds();
    double preprocess_start_time = omp_get_wtime();
    if (scan_count < INT_MAX) ++scan_count;
    if (!is_first_lidar && cur_time < last_timestamp_lidar)
    {
        std::cerr << "lidar loop back, clear buffer" << std::endl;
        lidar_buffer.clear();time_buffer.clear();exposure_input_meta.clear();lidar_pushed=false;
    }
    if(is_first_lidar)
    {
        is_first_lidar = false;
    }
    last_timestamp_lidar = cur_time;
    
    if (!time_sync_en && abs(last_timestamp_imu - last_timestamp_lidar) > 10.0 && !imu_buffer.empty() && !lidar_buffer.empty() )
    {
        printf("IMU and LiDAR not Synced, IMU time: %lf, lidar header time: %lf \n",last_timestamp_imu, last_timestamp_lidar);
    }

    if (time_sync_en && !timediff_set_flg && abs(last_timestamp_lidar - last_timestamp_imu) > 1 && !imu_buffer.empty())
    {
        timediff_set_flg = true;
        timediff_lidar_wrt_imu = last_timestamp_lidar + 0.1 - last_timestamp_imu;
        printf("Self sync IMU and LiDAR, time diff is %.10lf \n", timediff_lidar_wrt_imu);
    }

    PointCloudXYZI::Ptr  ptr(new PointCloudXYZI());
    p_pre->process(msg, ptr);
    lidar_buffer.push_back(ptr);
    exposure_input_meta.push_back({exposure_end,std::move(exposure_packet)});
    time_buffer.push_back(last_timestamp_lidar);
    if(lvi_v9c2c1_enabled){
        const size_t count=msg->points.size();
        const size_t bytes=count*sizeof(msg->points[0])+ptr->points.size()*sizeof(PointType);
        std::shared_ptr<const livox_ros_driver2::msg::CustomMsg> raw=std::move(msg);
        lvi_v9c2c1_lidar(lvi_v9c2c1_ns(last_timestamp_lidar),count,ptr->points.size(),
                         bytes,std::move(raw),ptr);
    }
    
    s_plot11[std::min(scan_count, MAXN-1)] = omp_get_wtime() - preprocess_start_time;
    ++diag_lidar_cb_calls;
    {
        const double dms = s_plot11[std::min(scan_count, MAXN-1)] * 1000.0;
        diag_lidar_cb_ms_sum += dms;
        if (dms > diag_lidar_cb_ms_max) diag_lidar_cb_ms_max = dms;
    }

    if ((scan_count % 10) == 0)
    {
        std::cout << "[FASTLIO-CBK]"
                  << " msg_age_ms=" << (diag_cb_now - cur_time) * 1000.0
                  << " preprocess_ms=" << s_plot11[std::min(scan_count, MAXN-1)] * 1000.0
                  << " lidar_buffer=" << lidar_buffer.size()
                  << " imu_buffer=" << imu_buffer.size()
                  << std::endl;
    }
    mtx_buffer.unlock();
    sig_buffer.notify_all();
}

void livox_pcl_cbk(livox_ros_driver2::msg::CustomMsg::UniquePtr msg) {
    livox_pcl_ingest(std::move(msg));
}

static void lvi_ba_barrier_trace(const char* name,const std::string& text){
    if(const char* dir=std::getenv("LVI_BA_BARRIER_DIR")){
        const std::string p=std::string(dir)+"/"+name,tmp=p+".tmp";
        {std::ofstream f(tmp);f<<text<<'\n';}std::rename(tmp.c_str(),p.c_str());
    }
}

void imu_cbk(const sensor_msgs::msg::Imu::UniquePtr msg_in)
{
    const double diag_imu_t0 = omp_get_wtime();
    publish_count ++;
    // cout<<"IMU got at: "<<msg_in->header.stamp.toSec()<<endl;
    sensor_msgs::msg::Imu::SharedPtr msg(new sensor_msgs::msg::Imu(*msg_in));
    

    // Preserve the sensor's integer nanoseconds when no clock offset is set.
    // A seconds->double->nanoseconds round trip at epoch scale can move an IMU
    // boundary by hundreds of ns and falsely deny an exact image-time bracket.
    if(time_diff_lidar_to_imu!=0.0)
        msg->header.stamp = get_ros_time(get_time_sec(msg_in->header.stamp) - time_diff_lidar_to_imu);
    if (abs(timediff_lidar_wrt_imu) > 0.1 && time_sync_en)
    {
        msg->header.stamp = \
        rclcpp::Time(timediff_lidar_wrt_imu + get_time_sec(msg_in->header.stamp));
    }

    double timestamp = get_time_sec(msg->header.stamp);

    
mtx_buffer.lock();

    if (timestamp < last_timestamp_imu)
    {
        std::cerr << "lidar loop back, clear buffer" << std::endl;
        imu_buffer.clear();
    }

    last_timestamp_imu = timestamp;
    lvi_ba_barrier_trace("imu_received",std::to_string(rclcpp::Time(msg->header.stamp).nanoseconds()));

    imu_buffer.push_back(msg);
    mtx_buffer.unlock();
    if(!lvi_c2c3_separate_imu)lvi_c2c3_on_imu(*msg,msg->header.stamp);
    lvi_v9c2c1_imu(msg); // LVI_V9C2C1_MEASUREMENT_INPUT_STAGING
    sig_buffer.notify_all();

    ++diag_imu_cb_calls;
    {
        const double dms = (omp_get_wtime() - diag_imu_t0) * 1000.0;
        diag_imu_cb_ms_sum += dms;
        if (dms > diag_imu_cb_ms_max) diag_imu_cb_ms_max = dms;
    }
}

double lidar_mean_scantime = 0.0;
int    scan_num = 0;
bool sync_packages(MeasureGroup &meas, std::int64_t closed_ns=0)
{
    while(!exposure_input_meta.empty() && closed_ns>0 &&
          exposure_input_meta.front().first<=closed_ns){
        std::cerr<<"[LVI-RAW] dropping LiDAR at or before committed visual time "
                 <<exposure_input_meta.front().first<<std::endl;
        lidar_buffer.pop_front();
        time_buffer.pop_front();
        exposure_input_meta.pop_front();
        lidar_pushed=false;
    }
    ++diag_sync_calls;
    double lidar_end_time=0.0;
    if (lidar_buffer.empty() || imu_buffer.empty()) {
        if (lidar_buffer.empty()) ++diag_sync_empty_lidar;
        if (imu_buffer.empty()) ++diag_sync_empty_imu;
        return false;
    }

    /*** push a lidar scan ***/
    if(!lidar_pushed)
    {
        meas.lidar = lidar_buffer.front();
        meas.lidar_beg_time = time_buffer.front();
        if(exposure_input_meta.empty())throw std::runtime_error("cloud metadata queue mismatch");
        meas.exposure_end_ns=exposure_input_meta.front().first;
        meas.exposure_packet=exposure_input_meta.front().second;
        if (meas.lidar->points.size() <= 1) // time too little
        {
            lidar_end_time = meas.lidar_beg_time + lidar_mean_scantime;
            std::cerr << "Too few input point cloud!\n";
        }
        else if (meas.lidar->points.back().curvature / double(1000) < 0.5 * lidar_mean_scantime)
        {
            lidar_end_time = meas.lidar_beg_time + lidar_mean_scantime;
        }
        else
        {
            scan_num ++;
            lidar_end_time = meas.lidar_beg_time + meas.lidar->points.back().curvature / double(1000);
            lidar_mean_scantime += (meas.lidar->points.back().curvature / double(1000) - lidar_mean_scantime) / scan_num;
        }

        if(meas.exposure_end_ns)lidar_end_time=static_cast<double>(meas.exposure_end_ns)*1e-9;
        meas.lidar_end_time = lidar_end_time;

        lidar_pushed = true;
    }

    lidar_end_time=meas.lidar_end_time;
    if (last_timestamp_imu < lidar_end_time ||
        (meas.exposure_end_ns && (imu_buffer.empty() || rclcpp::Time(imu_buffer.back()->header.stamp).nanoseconds()<=meas.exposure_end_ns)))
    {
        ++diag_sync_wait_imu;
        return false;
    }

    /*** push imu data, and pop from imu buffer ***/
    double imu_time = get_time_sec(imu_buffer.front()->header.stamp);
    meas.imu.clear();
    static sensor_msgs::msg::Imu::ConstSharedPtr last_actual_left;
    meas.imu_before_exposure.reset();meas.imu_after_exposure.reset();
    if(meas.exposure_end_ns){
        while(!imu_buffer.empty() && rclcpp::Time(imu_buffer.front()->header.stamp).nanoseconds()<=meas.exposure_end_ns){
            last_actual_left=imu_buffer.front();meas.imu.push_back(imu_buffer.front());imu_buffer.pop_front();
        }
        // Keep this real sample queued: it belongs to the next interval too.
        if(imu_buffer.empty())throw std::runtime_error("missing first IMU after exposure");
        meas.imu_before_exposure=last_actual_left;meas.imu_after_exposure=imu_buffer.front();
        if(!last_actual_left || rclcpp::Time(last_actual_left->header.stamp).nanoseconds()>meas.exposure_end_ns)throw std::runtime_error("missing actual left exposure IMU");
    }else{
        while(!imu_buffer.empty() && imu_time<lidar_end_time){
            imu_time=get_time_sec(imu_buffer.front()->header.stamp);
            if(imu_time>lidar_end_time)break;
            meas.imu.push_back(imu_buffer.front());imu_buffer.pop_front();
        }
    }

    static uint64_t diag_sync_count = 0;
    ++diag_sync_count;
    if ((diag_sync_count % 10) == 0)
    {
        const double diag_sync_now = rclcpp::Clock(RCL_SYSTEM_TIME).now().seconds();
        const double front_time = time_buffer.empty() ? 0.0 : time_buffer.front();
        const double back_time  = time_buffer.empty() ? 0.0 : time_buffer.back();

        std::cout << "[FASTLIO-SYNC]"
                  << " front_age_ms=" << (diag_sync_now - front_time) * 1000.0
                  << " back_age_ms=" << (diag_sync_now - back_time) * 1000.0
                  << " queue_span_ms=" << (back_time - front_time) * 1000.0
                  << " lidar_buffer=" << lidar_buffer.size()
                  << " imu_buffer=" << imu_buffer.size()
                  << std::endl;
    }

    lidar_buffer.pop_front();
    exposure_input_meta.pop_front();
    time_buffer.pop_front();
    lidar_pushed = false;
    ++diag_sync_ok;
    return true;
}

int process_increments = 0;
static bool lvi_depth_only_posterior();
void map_incremental()
{
    const double map_total_start=omp_get_wtime();
    const double neighbor_start=map_total_start;
    // Map insertion still requires fresh neighbours. Depth-only filtering skips
    // LiDAR residuals, so refresh this cache once at the final posterior pose.
    if(lvi_depth_only_posterior() && flg_EKF_inited){
        #ifdef MP_EN
        #pragma omp parallel for num_threads(MP_PROC_NUM)
        #endif
        for(int i=0;i<feats_down_size;++i){
            pointBodyToWorld(&feats_down_body->points[i],&feats_down_world->points[i]);
            thread_local std::vector<float> squared;
            ikdtree.Nearest_Search(feats_down_world->points[i],NUM_MATCH_POINTS,Nearest_Points[i],squared);
        }
    }
    const double neighbor_ms=(omp_get_wtime()-neighbor_start)*1000;

    thread_local PointVector PointToAdd, PointNoNeedDownsample;
    PointToAdd.clear();
    PointNoNeedDownsample.clear();
    PointToAdd.reserve(feats_down_size);
    PointNoNeedDownsample.reserve(feats_down_size);
    for (int i = 0; i < feats_down_size; i++)
    {
        /* transform to world frame */
        pointBodyToWorld(&(feats_down_body->points[i]), &(feats_down_world->points[i]));
        /* decide if need add to map */
        if (!Nearest_Points[i].empty() && flg_EKF_inited)
        {
            const PointVector &points_near = Nearest_Points[i];
            bool need_add = true;
            BoxPointType Box_of_Point;
            PointType downsample_result, mid_point; 
            mid_point.x = floor(feats_down_world->points[i].x/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            mid_point.y = floor(feats_down_world->points[i].y/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            mid_point.z = floor(feats_down_world->points[i].z/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            float dist  = calc_dist(feats_down_world->points[i],mid_point);
            if (fabs(points_near[0].x - mid_point.x) > 0.5 * filter_size_map_min && fabs(points_near[0].y - mid_point.y) > 0.5 * filter_size_map_min && fabs(points_near[0].z - mid_point.z) > 0.5 * filter_size_map_min){
                PointNoNeedDownsample.push_back(feats_down_world->points[i]);
                continue;
            }
            for (int readd_i = 0; readd_i < NUM_MATCH_POINTS; readd_i ++)
            {
                if (points_near.size() < NUM_MATCH_POINTS) break;
                if (calc_dist(points_near[readd_i], mid_point) < dist)
                {
                    need_add = false;
                    break;
                }
            }
            if (need_add) PointToAdd.push_back(feats_down_world->points[i]);
        }
        else
        {
            PointToAdd.push_back(feats_down_world->points[i]);
        }
    }

    double st_time = omp_get_wtime();
#ifdef LVI_ENABLE_LOOP
    // Protect both insertion batches with one writer and one rebuild epoch.
    auto writer = loop_port::writing(Measures.exposure_end_ns);
#endif
    auto epoch = ikdtree.hold_insertion_batch();
    add_point_size = ikdtree.Add_Points(PointToAdd, true);
    ikdtree.Add_Points(PointNoNeedDownsample, false); 
    add_point_size = PointToAdd.size() + PointNoNeedDownsample.size();
    kdtree_incremental_time = omp_get_wtime() - st_time;
    static std::ofstream audit=[](){std::ofstream out;const char* dir=std::getenv("LVI_BA_EXPORT_DIR");
        if(dir){out.open(std::string(dir)+"/radar_map_profile.csv");out<<"stamp_ns,depth_only,neighbor_ms,insert_ms,total_ms,points,map_points\n";}return out;}();
    if(audit.is_open()){audit<<std::setprecision(17)<<Measures.exposure_end_ns<<','<<lvi_depth_only_posterior()<<','
        <<neighbor_ms<<','<<kdtree_incremental_time*1000<<','<<(omp_get_wtime()-map_total_start)*1000<<','<<feats_down_size<<','<<ikdtree.validnum()<<'\n';audit.flush();}
}


// LVI_V9C2C0_SINGLE_WRITER_TRANSACTION: REAL LiDAR ESIKF/map commit authority;
// V9-C2B visual filter remains an isolated test. No live visual updates.
static bool lvi_v9c2c_enabled=false;
static lvi_v9c2c::SingleWriter lvi_v9c2c_owner;
static std::ofstream lvi_v9c2c_scan_csv;
// LVI_UNIFIED_DENSE_V1: staged connection to the unified high-density scan cache.
// A single writer on the LiDAR transaction thread; no Visual/ESIKF writes.
// Only local exposure points are retained; registered world clouds are never a depth source.
static bool lvi_unified_dense_enabled(){
    static const bool enabled=[](){
        const char* s=std::getenv("LVI_UNIFIED_DENSE_V1");
        return s && s[0]=='1' && !s[1];
    }();
    return enabled;
}
// Single-exposure depth uses local deskewed points, never registered history.
static bool lvi_single_scan_depth(){
    static const bool enabled=[](){const char* s=std::getenv("LVI_SINGLE_SCAN_DEPTH");
        if(s && std::string(s)!="1")
            throw std::invalid_argument("LVI_SINGLE_SCAN_DEPTH must be 1; historical world-depth accumulation has been removed");
        return true;}();
    return enabled;
}
static size_t lvi_depth_scan_count(){
    static const size_t count=[](){
        const char* value=std::getenv("LVI_DEPTH_SCAN_COUNT");
        if(!value || std::string(value)=="1")return size_t{1};
        if(std::string(value)=="2")return size_t{2};
        if(std::string(value)=="3")return size_t{3};
        throw std::invalid_argument("LVI_DEPTH_SCAN_COUNT must be 1, 2 or 3");
    }();
    return count;
}
// Opt-in only: caller guarantees the rig and scene remain stationary during bootstrap.
static unsigned lvi_static_init_scans(){
    static const unsigned count=[](){const char* s=std::getenv("LVI_STATIC_INIT_SCANS");
        if(!s || std::string(s)=="1")return 1u;
        if(std::string(s)=="10")return 10u;
        throw std::invalid_argument("LVI_STATIC_INIT_SCANS must be 1 or 10");}();
    return count;
}
static int64_t lvi_static_init_stamp=0;
struct LocalDepthScan {
    lvi_unified::DenseScan cloud;
    Eigen::Matrix3d R_WL;
    Eigen::Vector3d t_WL;
};
using LocalDepthScanPtr=std::shared_ptr<const LocalDepthScan>;
static std::vector<LocalDepthScanPtr> lvi_static_init_window;
static std::mutex lvi_local_scan_mutex;
static std::condition_variable lvi_local_scan_cv;
static std::deque<LocalDepthScanPtr> lvi_local_scans;
static int64_t lvi_local_depth_ready_stamp=0;
static bool lvi_unified_dense_lio_ready=false;
static uint64_t lvi_unified_dense_epoch=0;
static uint64_t lvi_unified_dense_scans=0,lvi_unified_dense_rejects=0;
static std::int64_t lvi_unified_dense_last_commit_ns=0;
static void lvi_unified_dense_on_ready(double stamp){
    if(!lvi_unified_dense_enabled())return;
    const auto now=std::chrono::system_clock::now().time_since_epoch();
    std::lock_guard<std::mutex> lock(lvi_local_scan_mutex);
    lvi_unified_dense_epoch=static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
    if(lvi_unified_dense_epoch==0)lvi_unified_dense_epoch=1;
    lvi_local_depth_ready_stamp=lvi_unified::seconds(stamp);
    lvi_unified_dense_lio_ready=true;
    lvi_local_scans.clear();
    lvi_static_init_stamp=0;
    lvi_static_init_window.clear();
    std::cout<<"[LVI-UNIFIED-DENSE-READY] stamp="<<stamp
             <<" epoch="<<lvi_unified_dense_epoch
             <<" mode=COMMITTED_SCAN_ONLY consumer=QUERY_SERVICE"
             <<" writes=0"<<std::endl;
}
#include "online_ring.hpp"
static void lvi_unified_depth_on_local_scan(){
    if(!lvi_unified_dense_enabled() || !lvi_unified_dense_lio_ready ||
       !lvi_v9c2c_enabled)return;
    const auto begin=lvi_unified::seconds(Measures.lidar_beg_time);
    const auto end=lvi_unified::seconds(lidar_end_time);
    if(end!=lvi_unified_dense_last_commit_ns){
        ++lvi_unified_dense_rejects;
        std::cerr<<"[LVI-UNIFIED-DENSE-REJECT] no_matching_committed_scan end="
                 <<end<<" committed="<<lvi_unified_dense_last_commit_ns<<std::endl;
        return;
    }
    if(lvi_single_scan_depth()){
        // feats_undistort is in LiDAR coordinates at Measures.lidar_end_time,
        // which exposure-framed input fixes to the image timestamp.
        if(!Measures.exposure_end_ns ||
           std::llabs(end-Measures.exposure_end_ns)>2000)return;
        // Cache owns immutable buffers. Reuse only after every snapshot releases it.
        static std::vector<std::shared_ptr<std::vector<lvi_unified::PointXYZ>>> pool;
        std::shared_ptr<std::vector<lvi_unified::PointXYZ>> points;
        for(auto& buffer:pool)if(buffer.use_count()==1){points=buffer;break;}
        if(!points){points=std::make_shared<std::vector<lvi_unified::PointXYZ>>();if(pool.size()<32)pool.push_back(points);}
        points->clear();
        points->reserve(feats_undistort->size());
        for(const auto &p:*feats_undistort)
            if(std::isfinite(p.x)&&std::isfinite(p.y)&&std::isfinite(p.z))
                points->push_back({p.x,p.y,p.z});
        auto scan=std::make_shared<LocalDepthScan>();
        scan->cloud.begin=begin;scan->cloud.end=Measures.exposure_end_ns;
        scan->cloud.id=++lvi_unified_dense_scans;scan->cloud.worldEpoch=lvi_unified_dense_epoch;
        scan->cloud.mapVersion=lvi_v9c2c_owner.commits();scan->cloud.formallyCommitted=true;
        // Field name inherited from projection API; these are explicitly LOCAL points.
        static online_cloud::Publisher online;
        online.publish(Measures.exposure_end_ns, *points, *feats_undistort);
        scan->cloud.worldPoints=std::move(points);
        scan->R_WL=state_point.rot.toRotationMatrix()*state_point.offset_R_L_I.toRotationMatrix();
        scan->t_WL=state_point.rot*state_point.offset_T_L_I+state_point.pos;
        {std::lock_guard<std::mutex> lock(lvi_local_scan_mutex);
        lvi_local_scans.push_back(scan);
        const size_t capacity=lvi_depth_scan_count()>1
            ? (lvi_static_init_scans()==10 && !lvi_static_init_stamp ? 10 : lvi_depth_scan_count()) : 20;
        while(lvi_local_scans.size()>capacity)lvi_local_scans.pop_front();
        if(lvi_local_scans.front()->cloud.end>lvi_static_init_stamp)lvi_static_init_window.clear();}
        lvi_local_scan_cv.notify_all();
        return;
    }
}
// END LVI_UNIFIED_DENSE_V1

static bool lvi_v9c2c_apply_lidar(double stamp,double &solve_H_time){
    const std::int64_t t=static_cast<std::int64_t>(std::llround(stamp*1.e9));
    const auto x0=kf.get_x();
    if(lvi_v9c2c_enabled){
        const std::uint64_t raw=Measures.lidar?Measures.lidar->points.size():0;
        if(!lvi_v9c2c_owner.begin(t,raw,static_cast<std::uint64_t>(feats_down_size),
             static_cast<std::uint64_t>(ikdtree.validnum()),kf.get_P().trace())){
            std::cerr<<"[LVI-V9C2C-FATAL] duplicate or out-of-order LiDAR update t="
                     <<t<<" commits="<<lvi_v9c2c_owner.commits()<<std::endl;
            return false;
        }
    }
    kf.update_iterated_dyn_share_modified(lidar_variance,solve_H_time);
    if(lvi_v9c2c_enabled){
        const auto x1=kf.get_x();
        if(!x1.pos.allFinite() || !kf.get_P().allFinite() ||
           !lvi_v9c2c_owner.updated(t,kf.get_P().trace(),(x1.pos-x0.pos).norm())){
            std::cerr<<"[LVI-V9C2C-FATAL] invalid LiDAR posterior t="<<t<<std::endl;
            return false;
        }
    }
    return true;
}
// LVI_V9C2C0_SINGLE_WRITER_TRANSACTION: the only regular ikd-Tree increment callsite.
static bool lvi_v9c2c_commit_map(double stamp){
    const std::int64_t t=static_cast<std::int64_t>(std::llround(stamp*1.e9));
    if(lvi_v9c2c_enabled && !lvi_v9c2c_owner.canCommit(t)){
        std::cerr<<"[LVI-V9C2C-FATAL] rejected unpaired map commit t="<<t<<std::endl;
        return false;
    }
    map_incremental();
#ifdef LVI_ENABLE_LOOP
    {
        Eigen::Matrix<double, 4, 4, Eigen::RowMajor> body = Eigen::Matrix4d::Identity();
        body.block<3,3>(0,0) = state_point.rot.toRotationMatrix();
        body.block<3,1>(0,3) = state_point.pos;
        loop_port::publish(Measures.exposure_end_ns, feats_down_body->points, body.data());
    }
#endif
    if(lvi_v9c2c_enabled){
        lvi_v9c2c::Receipt r;
        if(!lvi_v9c2c_owner.commit(t,static_cast<std::uint64_t>(ikdtree.validnum()),r)){
            std::cerr<<"[LVI-V9C2C-FATAL] map commit state mismatch t="<<t<<std::endl;
            return false;
        }
        lvi_unified_dense_last_commit_ns=r.stamp_ns; // LVI_UNIFIED_DENSE_V1
        lvi_v9c2c1_commit(r.stamp_ns,r.scan_id); // LVI_V9C2C1_MEASUREMENT_INPUT_STAGING
        if(lvi_v9c2c_scan_csv.is_open()){
            lvi_v9c2c_scan_csv<<r.stamp_ns<<','<<r.scan_id<<','
              <<r.raw_points<<','<<r.down_points<<','<<r.map_before<<','<<r.map_after<<','
              <<r.prior_trace<<','<<r.posterior_trace<<','<<r.correction_m
              <<",1,0\n";
            if((r.scan_id%25)==0)lvi_v9c2c_scan_csv.flush();
        }
        if((r.scan_id%100)==0)
            std::cout<<"[LVI-V9C2C] committed="<<lvi_v9c2c_owner.commits()
                     <<" rejected="<<lvi_v9c2c_owner.rejected()
                     <<" last_stamp="<<t
                     <<" visual_live_writes=0"<<std::endl;
    }
    return true;
}

PointCloudXYZI::Ptr pcl_wait_pub(new PointCloudXYZI());
PointCloudXYZI::Ptr pcl_wait_save(new PointCloudXYZI());
void publish_frame_world(rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudFull)
{
    if(scan_pub_en)
    {
        PointCloudXYZI::Ptr laserCloudFullRes(dense_pub_en ? feats_undistort : feats_down_body);
        int size = laserCloudFullRes->points.size();
        PointCloudXYZI::Ptr laserCloudWorld( \
                        new PointCloudXYZI(size, 1));

        for (int i = 0; i < size; i++)
        {
            RGBpointBodyToWorld(&laserCloudFullRes->points[i], \
                                &laserCloudWorld->points[i]);
        }

        // C2C5C: in remote mode, no Guide dense-cloud subscriber is needed.
        // Avoid PointCloud2 serialization when there is nobody listening.
        if(!lvi_unified_dense_enabled() || pubLaserCloudFull->get_subscription_count()>0){
            sensor_msgs::msg::PointCloud2 laserCloudmsg;
            pcl::toROSMsg(*laserCloudWorld, laserCloudmsg);
            laserCloudmsg.header.stamp = get_ros_time(lidar_end_time);
            laserCloudmsg.header.frame_id = "camera_init";
            pubLaserCloudFull->publish(laserCloudmsg);
        }
        publish_count -= PUBFRAME_PERIOD;
    }

    /**************** save map ****************/
    /* 1. make sure you have enough memories
    /* 2. noted that pcd save will influence the real-time performences **/
    if (pcd_save_en)
    {
        int size = feats_undistort->points.size();
        PointCloudXYZI::Ptr laserCloudWorld( \
                        new PointCloudXYZI(size, 1));

        for (int i = 0; i < size; i++)
        {
            RGBpointBodyToWorld(&feats_undistort->points[i], \
                                &laserCloudWorld->points[i]);
        }

        *pcl_wait_save += *laserCloudWorld;

        static int scan_wait_num = 0;
        scan_wait_num ++;
        if (pcl_wait_save->size() > 0 && pcd_save_interval > 0  && scan_wait_num >= pcd_save_interval)
        {
            pcd_index ++;
            string all_points_dir(string("./scans_") + to_string(pcd_index) + string(".pcd"));
            pcl::PCDWriter pcd_writer;
            cout << "current scan saved to " << all_points_dir << endl;
            pcd_writer.writeBinary(all_points_dir, *pcl_wait_save);
            pcl_wait_save->clear();
            scan_wait_num = 0;
        }
    }
}

void publish_frame_body(rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudFull_body)
{
    int size = feats_undistort->points.size();
    PointCloudXYZI::Ptr laserCloudIMUBody(new PointCloudXYZI(size, 1));

    for (int i = 0; i < size; i++)
    {
        RGBpointBodyLidarToIMU(&feats_undistort->points[i], \
                            &laserCloudIMUBody->points[i]);
    }

    sensor_msgs::msg::PointCloud2 laserCloudmsg;
    pcl::toROSMsg(*laserCloudIMUBody, laserCloudmsg);
    laserCloudmsg.header.stamp = get_ros_time(lidar_end_time);
    laserCloudmsg.header.frame_id = "body";
    pubLaserCloudFull_body->publish(laserCloudmsg);
    publish_count -= PUBFRAME_PERIOD;
}

void publish_effect_world(rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudEffect)
{
    PointCloudXYZI::Ptr laserCloudWorld( \
                    new PointCloudXYZI(effct_feat_num, 1));
    for (int i = 0; i < effct_feat_num; i++)
    {
        RGBpointBodyToWorld(&laserCloudOri->points[i], \
                            &laserCloudWorld->points[i]);
    }
    sensor_msgs::msg::PointCloud2 laserCloudFullRes3;
    pcl::toROSMsg(*laserCloudWorld, laserCloudFullRes3);
    laserCloudFullRes3.header.stamp = get_ros_time(lidar_end_time);
    laserCloudFullRes3.header.frame_id = "camera_init";
    pubLaserCloudEffect->publish(laserCloudFullRes3);
}

void publish_map(rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudMap)
{
    PointCloudXYZI::Ptr laserCloudFullRes(dense_pub_en ? feats_undistort : feats_down_body);
    int size = laserCloudFullRes->points.size();
    PointCloudXYZI::Ptr laserCloudWorld( \
                    new PointCloudXYZI(size, 1));

    for (int i = 0; i < size; i++)
    {
        RGBpointBodyToWorld(&laserCloudFullRes->points[i], \
                            &laserCloudWorld->points[i]);
    }
    *pcl_wait_pub += *laserCloudWorld;

    sensor_msgs::msg::PointCloud2 laserCloudmsg;
    pcl::toROSMsg(*pcl_wait_pub, laserCloudmsg);
    // laserCloudmsg.header.stamp = ros::Time().fromSec(lidar_end_time);
    laserCloudmsg.header.stamp = get_ros_time(lidar_end_time);
    laserCloudmsg.header.frame_id = "camera_init";
    pubLaserCloudMap->publish(laserCloudmsg);

    // sensor_msgs::msg::PointCloud2 laserCloudMap;
    // pcl::toROSMsg(*featsFromMap, laserCloudMap);
    // laserCloudMap.header.stamp = get_ros_time(lidar_end_time);
    // laserCloudMap.header.frame_id = "camera_init";
    // pubLaserCloudMap->publish(laserCloudMap);
}

void save_to_pcd()
{
    pcl::PCDWriter pcd_writer;
    pcd_writer.writeBinary(map_file_path, *pcl_wait_pub);
}

template<typename T>
void set_posestamp(T & out)
{
    out.pose.position.x = state_point.pos(0);
    out.pose.position.y = state_point.pos(1);
    out.pose.position.z = state_point.pos(2);
    out.pose.orientation.x = geoQuat.x;
    out.pose.orientation.y = geoQuat.y;
    out.pose.orientation.z = geoQuat.z;
    out.pose.orientation.w = geoQuat.w;
    
}

// Optional read-only owner-state export for an independent local VI-BA experiment.
// This function is reached only through the existing odometry publisher on the
// unique update owner. It does not change kf, the map, IMU history, or any gate.
static void lvi_ba_export_posterior(std::int64_t stamp_ns)
{
    static const std::string export_dir=[](){
        const char* value=std::getenv("LVI_BA_EXPORT_DIR");
        return value ? std::string(value) : std::string();
    }();
    // Keep the disabled path free of state copies and filesystem operations.
    if(export_dir.empty()) return;

    struct Writer {
        std::ofstream states, metadata;
        std::int64_t last_stamp_ns=0;

        explicit Writer(const std::string& dir)
        {
            states.open(dir+"/states.csv",std::ios::out|std::ios::trunc);
            metadata.open(dir+"/state_metadata.csv",std::ios::out|std::ios::trunc);
            std::ofstream schema(dir+"/state_schema.json",std::ios::out|std::ios::trunc);
            if(!states || !metadata || !schema)
                throw std::runtime_error("LVI_BA_EXPORT_DIR must be an existing writable directory");
            states.imbue(std::locale::classic());
            metadata.imbue(std::locale::classic());
            states << std::setprecision(17);
            metadata << std::setprecision(17);
            states << "stamp_ns,px,py,pz,qx,qy,qz,qw,vx,vy,vz,bgx,bgy,bgz,bax,bay,baz,gx,gy,gz,accel_scale";
            for(int row=0;row<23;++row)
                for(int col=0;col<23;++col)states << ",P" << row << '_' << col;
            states << '\n';

            metadata << "stamp_ns,world_epoch,map_commits_before_publication,raw_accel_mean_norm,extrinsic_estimation_enabled,time_offset_lidar_to_imu,time_sync_enabled,self_sync_lidar_wrt_imu,configured_gyr_cov,configured_acc_cov,configured_bg_cov,configured_ba_cov";
            for(int row=0;row<3;++row)
                for(int col=0;col<3;++col)metadata << ",R_IL" << row << '_' << col;
            metadata << ",t_ILx,t_ILy,t_ILz";
            for(int row=0;row<12;++row)
                for(int col=0;col<12;++col)metadata << ",Q" << row << '_' << col;
            metadata << '\n';

            schema << R"BAJSON({
  "schema_version": 1,
  "source": "authoritative kf.get_x() and kf.get_P() on the sole publication owner",
  "export_stage": "actual posterior about to be published; main scan path before map commit",
  "state_frame": "camera_init world, body=IMU",
  "state_columns": 550,
  "quaternion_order": "x,y,z,w; R_WI maps IMU vectors into world",
  "position_velocity_gravity_frame": "world",
  "gyro_bias_frame": "IMU, rad/s",
  "accel_bias_frame": "IMU, scaled m/s^2",
  "acceleration_preprocessing": "acc_scaled=raw_acc*accel_scale, then subtract ba; accel_scale=G_m_s2/initialization_mean_acc_norm",
  "gravity": "use gx,gy,gz from the state; this world is not assumed to have gravity along -Z",
  "covariance_shape": [23,23],
  "covariance_storage": "P0_0 through P22_22, row-major, full matrix without reordering or symmetrization",
  "covariance_blocks": {
    "0:3": "world position additive error",
    "3:6": "IMU orientation right SO3 tangent, R_true=R_est*Exp(delta_theta)",
    "6:9": "lidar-to-IMU rotation right SO3 tangent",
    "9:12": "lidar-to-IMU translation additive error in IMU",
    "12:15": "world velocity additive error",
    "15:18": "gyro bias additive error",
    "18:21": "accel bias additive error after raw acceleration scaling",
    "21:23": "gravity S2 local tangent; not Cartesian gravity xyz covariance"
  },
  "T_IL": "state_metadata R_IL,t_IL map lidar-local points to IMU-local coordinates: p_I=R_IL*p_L+t_IL",
  "noise_matrix": "state_metadata Q0_0 through Q11_11 are the actual ImuProcess::Q at this publication, row-major",
  "noise_order": ["gyro[0:3]","accel[3:6]","gyro_bias[6:9]","accel_bias[9:12]"],
  "sampling_convention": "timestamp driven, use corrected IMU sample intervals and interpolate exact exposure boundaries; no hardcoded sample frequency",
  "filter_noise_discretization": "P_next=F*P*F^T+(dt*F_w)*Q*(dt*F_w)^T; Q values are not directly ORB noise densities or standard deviations",
  "state_metadata": "one row per exported state, including actual extrinsics and Q, so their changes are not hidden by a startup-only snapshot",
  "map_commits_before_publication": "owner receipt count before the current scan map commit; do not mistake it for a completed-current-scan geometry revision",
  "state_map_cross_covariance": "not present in the current filter; exported P contains filter state covariance only",
  "precision": "17 significant digits with classic locale",
  "consumer_warning": "ESIKF states are initialization evidence. Adding every ESIKF posterior as an independent prior while reusing its visual factors double counts information."
})BAJSON" << '\n';
            states.flush();metadata.flush();schema.flush();
            if(!states || !metadata || !schema)
                throw std::runtime_error("Failed to write local BA export headers");
        }

        void write(std::int64_t stamp,const state_ikfom& x,
                   const LviV9c1Cov& P,const ImuProcess& imu)
        {
            if(stamp<=0 || stamp<=last_stamp_ns)
                throw std::runtime_error("Local BA state export requires unique increasing exposure timestamps");
            const auto q=x.rot.coeffs();
            const auto R_IL=x.offset_R_L_I.toRotationMatrix();
            const double scale=imu.LviV9bAccelScale();
            if(!x.pos.allFinite() || !x.vel.allFinite() || !x.bg.allFinite() ||
               !x.ba.allFinite() || !q.allFinite() || !R_IL.allFinite() ||
               !x.offset_T_L_I.allFinite() || !P.allFinite() || !imu.Q.allFinite() ||
               !std::isfinite(scale) || scale<=0)
                throw std::runtime_error("Nonfinite authoritative state in local BA export");
            for(int i=0;i<3;++i)
                if(!std::isfinite(x.grav[i]))
                    throw std::runtime_error("Nonfinite gravity in local BA export");

            states << stamp;
            for(int i=0;i<3;++i)states << ',' << x.pos[i];
            for(int i=0;i<4;++i)states << ',' << q[i];
            for(int i=0;i<3;++i)states << ',' << x.vel[i];
            for(int i=0;i<3;++i)states << ',' << x.bg[i];
            for(int i=0;i<3;++i)states << ',' << x.ba[i];
            for(int i=0;i<3;++i)states << ',' << x.grav[i];
            states << ',' << scale;
            for(int row=0;row<23;++row)
                for(int col=0;col<23;++col)states << ',' << P(row,col);
            states << '\n';

            metadata << stamp << ',' << lvi_unified_dense_epoch << ','
                     << lvi_v9c2c_owner.commits() << ',' << imu.LviV9bRawAccelNorm()
                     << ',' << int(extrinsic_est_en) << ',' << time_diff_lidar_to_imu
                     << ',' << int(time_sync_en) << ',' << timediff_lidar_wrt_imu
                     << ',' << gyr_cov << ',' << acc_cov << ',' << b_gyr_cov << ',' << b_acc_cov;
            for(int row=0;row<3;++row)
                for(int col=0;col<3;++col)metadata << ',' << R_IL(row,col);
            for(int i=0;i<3;++i)metadata << ',' << x.offset_T_L_I[i];
            for(int row=0;row<12;++row)
                for(int col=0;col<12;++col)metadata << ',' << imu.Q(row,col);
            metadata << '\n';
            states.flush();metadata.flush();
            if(!states || !metadata)
                throw std::runtime_error("Failed to write local BA posterior state");
            last_stamp_ns=stamp;
        }
    };
    static Writer writer(export_dir);
    if(!p_imu)throw std::runtime_error("Local BA state export has no IMU processor");
    writer.write(stamp_ns,kf.get_x(),kf.get_P(),*p_imu);
}


void publish_odometry(const rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pubOdomAftMapped,
                      std::unique_ptr<tf2_ros::TransformBroadcaster> & tf_br,
                      std::int64_t exact_stamp_ns=0)
{
    odomAftMapped.header.frame_id = "camera_init";
    odomAftMapped.child_frame_id = "body";
    odomAftMapped.header.stamp = exact_stamp_ns
        ? rclcpp::Time(exact_stamp_ns)
        : get_ros_time(lidar_end_time);
    set_posestamp(odomAftMapped.pose);
    // Owner-only readout of the actual state about to be published; no filter writes.
    lvi_ba_export_posterior(rclcpp::Time(odomAftMapped.header.stamp).nanoseconds());
    static uint64_t diag_odom_pub_count = 0;
    ++diag_odom_pub_count;
    if ((diag_odom_pub_count % 10) == 0)
    {
        const double diag_now = rclcpp::Clock(RCL_SYSTEM_TIME).now().seconds();
        const double diag_stamp = get_time_sec(odomAftMapped.header.stamp);
        std::cout << std::fixed << std::setprecision(6)
                  << "[FASTLIO-ODOM-PUB]"
                  << " stamp=" << diag_stamp
                  << " now=" << diag_now
                  << std::setprecision(3)
                  << " age_ms=" << (diag_now - diag_stamp) * 1000.0
                  << std::endl;
    }

    odomAftMapped.pose.covariance = pose_covariance(
        kf.get_P().block<6,6>(0,0), state_point.rot.toRotationMatrix());
    pubOdomAftMapped->publish(odomAftMapped);

    geometry_msgs::msg::TransformStamped trans;
    trans.header.frame_id = "camera_init";
    trans.header.stamp = odomAftMapped.header.stamp;
    trans.child_frame_id = "body";
    trans.transform.translation.x = odomAftMapped.pose.pose.position.x;
    trans.transform.translation.y = odomAftMapped.pose.pose.position.y;
    trans.transform.translation.z = odomAftMapped.pose.pose.position.z;
    trans.transform.rotation.w = odomAftMapped.pose.pose.orientation.w;
    trans.transform.rotation.x = odomAftMapped.pose.pose.orientation.x;
    trans.transform.rotation.y = odomAftMapped.pose.pose.orientation.y;
    trans.transform.rotation.z = odomAftMapped.pose.pose.orientation.z;
    tf_br->sendTransform(trans);
}

void publish_path(rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr pubPath)
{
    set_posestamp(msg_body_pose);
    msg_body_pose.header.stamp = get_ros_time(lidar_end_time); // ros::Time().fromSec(lidar_end_time);
    msg_body_pose.header.frame_id = "camera_init";

    /*** if path is too large, the rvis will crash ***/
    static int jjj = 0;
    jjj++;
    if (jjj % 10 == 0) 
    {
        path.poses.push_back(msg_body_pose);
        pubPath->publish(path);
    }
}

#include "lvi_history.hpp"
static int64_t lvi_first_radar_residual_ready_ns=0;
void h_share_lidar_model(state_ikfom &s, esekfom::dyn_share_datastruct<double> &ekfom_data)
{
    if (prepared_lidar_model) {
        auto* first=std::exchange(prepared_lidar_model,nullptr);
        ekfom_data.valid=first->valid;
        if (first->valid) {
            ekfom_data.h_x=std::move(first->h_x);
            ekfom_data.h=std::move(first->h);
            const double append_start=omp_get_wtime();

            solve_time+=omp_get_wtime()-append_start;
        }
        return;
    }
    // Inverse relative variance of each point accepted by the original gates.
    std::vector<double> precision(feats_down_size);
    const M3D world_to_lidar = (s.rot.toRotationMatrix()*s.offset_R_L_I.toRotationMatrix()).transpose();
    const double angular_sigma = std::sin(0.02 * std::acos(-1.) / 180.);
    double match_start = omp_get_wtime();
    laserCloudOri->resize(feats_down_size);
    corr_normvect->resize(feats_down_size);
    total_residual = 0.0; 

    /** closest surface search and residual computation **/
    #ifdef MP_EN
        // Leave room for point and line tracking on the first pass. The
        // remaining iterations run after admission. Reduce in scan order.
        const int limit = lvi_first_radar_residual_ready_ns ? 5 : MP_PROC_NUM;
        const int search_workers = std::min(limit, std::max(1, omp_get_num_procs()/2));
        #pragma omp parallel for num_threads(search_workers) schedule(dynamic,32)
    #endif
    for (int i = 0; i < feats_down_size; i++)
    {
        PointType &point_body  = feats_down_body->points[i]; 
        PointType &point_world = feats_down_world->points[i]; 

        /* transform to world frame */
        V3D p_body(point_body.x, point_body.y, point_body.z);
        V3D p_global(s.rot * (s.offset_R_L_I*p_body + s.offset_T_L_I) + s.pos);
        point_world.x = p_global(0);
        point_world.y = p_global(1);
        point_world.z = p_global(2);
        point_world.intensity = point_body.intensity;

        thread_local vector<float> pointSearchSqDis;

        auto &points_near = Nearest_Points[i];

        if (ekfom_data.converge)
        {
            /** Find the closest surfaces in the map **/
            ikdtree.Nearest_Search(point_world, NUM_MATCH_POINTS, points_near, pointSearchSqDis);
            point_selected_surf[i] = points_near.size() < NUM_MATCH_POINTS ? false : pointSearchSqDis[NUM_MATCH_POINTS - 1] > 5 ? false : true;
        }

        if (!point_selected_surf[i]) continue;

        VF(4) pabcd;
        point_selected_surf[i] = false;
        if (esti_plane(pabcd, points_near, plane_tolerance_m))
        {
            float pd2 = pabcd(0) * point_world.x + pabcd(1) * point_world.y + pabcd(2) * point_world.z + pabcd(3);
            float s = 1 - 0.9 * fabs(pd2) / sqrt(p_body.norm());

            if (s > surface_min_score)
            {
                point_selected_surf[i] = true;
                normvec->points[i].x = pabcd(0);
                normvec->points[i].y = pabcd(1);
                normvec->points[i].z = pabcd(2);
                normvec->points[i].intensity = pd2;
                res_last[i] = abs(pd2);
                const V3D normal_world = pabcd.head<3>().cast<double>();
                const V3D normal_lidar = world_to_lidar * normal_world;
                const double range_sq = p_body.squaredNorm();
                const double incidence_sq = std::clamp(std::pow(normal_lidar.dot(p_body), 2) / range_sq, 0., 1.);
                const double point_var = 0.05*0.05*incidence_sq
                                       + angular_sigma*angular_sigma*range_sq*(1.-incidence_sq);
                double scatter = 0.;
                for (const auto &neighbor : points_near) {
                    const double distance = normal_world.dot(V3D(neighbor.x, neighbor.y, neighbor.z)) + pabcd[3];
                    scatter += distance*distance;
                }
                precision[i] = 1. / (0.001 + point_var + scatter/points_near.size());
            }
        }
    }
    
    effct_feat_num = 0;

    for (int i = 0; i < feats_down_size; i++)
    {
        if (point_selected_surf[i])
        {
            precision[effct_feat_num] = precision[i];
            laserCloudOri->points[effct_feat_num] = feats_down_body->points[i];
            corr_normvect->points[effct_feat_num] = normvec->points[i];
            total_residual += res_last[i];
            effct_feat_num ++;
        }
    }

    if (effct_feat_num < 1)
    {
        ekfom_data.valid = false;
        std::cerr << "No Effective Points!" << std::endl;
        // ROS_WARN("No Effective Points! \n");
        return;
    }

    res_mean_last = total_residual / effct_feat_num;
    match_time  += omp_get_wtime() - match_start;
    double solve_start_  = omp_get_wtime();
    
    /*** Computation of Measuremnt Jacobian matrix H and measurents vector ***/
    ekfom_data.h_x = MatrixXd::Zero(effct_feat_num, 12); //23
    ekfom_data.h.resize(effct_feat_num);

    for (int i = 0; i < effct_feat_num; i++)
    {
        const PointType &laser_p  = laserCloudOri->points[i];
        V3D point_this_be(laser_p.x, laser_p.y, laser_p.z);
        M3D point_be_crossmat;
        point_be_crossmat << SKEW_SYM_MATRX(point_this_be);
        V3D point_this = s.offset_R_L_I * point_this_be + s.offset_T_L_I;
        M3D point_crossmat;
        point_crossmat<<SKEW_SYM_MATRX(point_this);

        /*** get the normal vector of closest surface/corner ***/
        const PointType &norm_p = corr_normvect->points[i];
        V3D norm_vec(norm_p.x, norm_p.y, norm_p.z);

        /*** calculate the Measuremnt Jacobian matrix H ***/
        V3D C(s.rot.conjugate() *norm_vec);
        V3D A(point_crossmat * C);
        if (extrinsic_est_en)
        {
            V3D B(point_be_crossmat * s.offset_R_L_I.conjugate() * C); //s.rot.conjugate()*norm_vec);
            ekfom_data.h_x.block<1, 12>(i,0) << norm_p.x, norm_p.y, norm_p.z, VEC_FROM_ARRAY(A), VEC_FROM_ARRAY(B), VEC_FROM_ARRAY(C);
        }
        else
        {
            ekfom_data.h_x.block<1, 12>(i,0) << norm_p.x, norm_p.y, norm_p.z, VEC_FROM_ARRAY(A), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
        }

        /*** Measuremnt: distance to the closest surface/corner ***/
        ekfom_data.h(i) = -norm_p.intensity;
    }
    const double raw_sum = std::accumulate(precision.begin(), precision.begin()+effct_feat_num, 0.);
    const double normalization = effct_feat_num / raw_sum;
    double sum = 0., smallest = std::numeric_limits<double>::max(), largest = 0.;
    for (int i = 0; i < effct_feat_num; ++i) {
        const double weight = precision[i] * normalization;
        const double scale = std::sqrt(weight);
        ekfom_data.h_x.row(i) *= scale;
        ekfom_data.h(i) *= scale;
        sum += weight;
        smallest = std::min(smallest,weight);
        largest = std::max(largest,weight);
    }
    if (!std::isfinite(sum) || std::abs(sum-effct_feat_num)>1.e-8*effct_feat_num)
        throw std::runtime_error("Invalid normalized LiDAR information");
    static std::ofstream audit("normalized_weights.csv");
    audit << std::setprecision(17) << Measures.exposure_end_ns << ',' << effct_feat_num << ',' << raw_sum << ',' << sum << ',' << smallest << ',' << largest << '\n';

    if(!extrinsic_est_en)lvi_history::history.radar(Measures.exposure_end_ns,s,ekfom_data,feats_down_body->points,point_selected_surf,lidar_variance);
    solve_time += omp_get_wtime() - solve_start_;
}

// Ablation: keep LiDAR depth and scheduling, remove only LiDAR measurement rows.
// Zero disables the ablation; positive timestamps preserve startup through that scan.
static int64_t lvi_lidar_residual_end_ns=0;
static int lvi_lidar_filter_rows=0;
static int64_t lvi_deskew_begin_ns=0,lvi_deskew_end_ns=0,lvi_downsample_begin_ns=0,lvi_downsample_end_ns=0,lvi_radar_match_begin_ns=0;
static bool lvi_depth_only_posterior(){
    return lvi_lidar_residual_end_ns>0 &&
        lvi_unified::seconds(lidar_end_time)>lvi_lidar_residual_end_ns;
}
void h_share_model(state_ikfom &s, esekfom::dyn_share_datastruct<double> &d){
    if(lvi_depth_only_posterior()){
        // Depth-only mode has no LiDAR measurement rows. Preserve deskew,
        // map/cache commit and visual relinearization; avoid computing and
        // discarding nearest-plane residuals/Jacobians on every iteration.
        prepared_lidar_model=nullptr;
        d.h_x.resize(0,12);d.h.resize(0);d.valid=true;
    }else{
        if(!lvi_radar_match_begin_ns)lvi_radar_match_begin_ns=lvi_joint::Prepared::wallNs();
        h_share_lidar_model(s,d);
        if(!d.valid)return;
    }
    if(!lvi_first_radar_residual_ready_ns && d.h.rows()>0)
        lvi_first_radar_residual_ready_ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    lvi_lidar_filter_rows=std::max(lvi_lidar_filter_rows,static_cast<int>(d.h.rows()));
    const double start=omp_get_wtime();
    if(joint_measurement_append)joint_measurement_append(s,d);
    d.valid=d.valid && d.h.rows()>0;
    solve_time+=omp_get_wtime()-start;
}

class LaserMappingNode : public rclcpp::Node
{
public:
    LaserMappingNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions()) : Node("laser_mapping", options)
    {
        // LVI_M1C_READ_ONLY_V1: optional read-only visual observer. No ESIKF writes.
        this->declare_parameter<bool>("lvi_m1c.enable", true);
        // LVI_M1C2_TIME_POSE_V1: fixed camera <- LiDAR extrinsic, same as Guide.
        this->declare_parameter<bool>("lvi_m1c2.assume_aligned_candidate", false);
        // LVI_M2A_SHADOW_JAC_V1 All ROS controls are read-only diagnostics.
        // M5: separate experimental live path. Candidate alignment NEVER grants writes.
        joint_mode_=this->declare_parameter<bool>("lvi_joint.enable",false);
        exposure_framed_=this->declare_parameter<bool>("lvi_joint.exposure_framed",false);
        lvi_camera_exposure_prediction=exposure_framed_;
        lvi_lidar_residual_end_ns=this->declare_parameter<int64_t>("lvi_joint.lidar_residual_end_ns",0);
        if(lvi_lidar_residual_end_ns<0 || (lvi_lidar_residual_end_ns && !exposure_framed_))
            throw std::invalid_argument("lidar_residual_end_ns requires exposure-framed input and nonnegative time");
        if(exposure_framed_){
            residual_source_csv_.open("residual_sources.csv",std::ios::trunc);
            residual_source_csv_<<"stamp_ns,lidar_rows,visual_points,visual_lines,state_delta_m,cov_delta_norm,depth_only,radar_residual_ready_ns,point_residual_ready_ns,line_residual_ready_ns,visual_first_append_ns,deskew_begin_ns,deskew_end_ns,downsample_begin_ns,downsample_end_ns,radar_match_begin_ns,lidar_callback_ns\n";
        }
        prepare_early_=exposure_framed_ && this->declare_parameter<bool>("lvi_joint.prepare_early",true);
        raw_joint_mode_=this->declare_parameter<bool>("lvi_joint.raw_inputs",false) || exposure_framed_;
        limit_joint_visual_step_=this->declare_parameter<bool>("lvi_joint.limit_visual_pose_step",true);
        if(joint_mode_ || raw_joint_mode_)
            RCLCPP_INFO(get_logger(),"[LVI-JOINT] visual preflight pose-step limits %s",
                        limit_joint_visual_step_?"enabled":"disabled");
        const auto wait_ms=this->declare_parameter<int>("lvi_joint.wait_ms",40);
        if(wait_ms<0 || wait_ms>500)
            throw std::invalid_argument("lvi_joint.wait_ms must be in [0, 500]");
        raw_joint_wait_=std::chrono::milliseconds(wait_ms);
        // Only verified inter-exposure scans can skip the visual wait.
        lidar_only_ns_=this->declare_parameter<std::vector<std::int64_t>>(
            "lvi_joint.lidar_only_ns",std::vector<std::int64_t>{});
        if(!std::is_sorted(lidar_only_ns_.begin(),lidar_only_ns_.end()))
            throw std::invalid_argument("Unordered LiDAR-only timestamps");
        if(raw_joint_mode_)
            RCLCPP_INFO(get_logger(),"[LVI-JOINT] wait_ms=%d prepare_early=%d lidar_only=%zu",
                        static_cast<int>(wait_ms),int(prepare_early_),lidar_only_ns_.size());
        semantic_enabled_=this->declare_parameter<bool>("semantic.enabled",false);
        const auto semantic_wait=this->declare_parameter<int>("semantic.wait_ms",40);
        if(semantic_wait<0 || semantic_wait>500)
            throw std::invalid_argument("semantic.wait_ms must be 0..500");
        semantic_wait_=std::chrono::milliseconds(semantic_wait);
        const auto semantic_topic=this->declare_parameter<std::string>("semantic.mask_topic","/semantic/person_mask");
        if(semantic_enabled_){
            if(!exposure_framed_)
                throw std::invalid_argument("Semantic masking requires exposure-framed LiDAR");
            semantic_csv_.open("/tmp/lvi_semantic_lidar.csv",std::ios::trunc);
            semantic_csv_<<"stamp_ns,input_points,removed_points,kept_points,gate\n";
            semantic_group_=this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
            rclcpp::SubscriptionOptions options;
            options.callback_group=semantic_group_;
            semantic_sub_=this->create_subscription<sensor_msgs::msg::Image>(
                semantic_topic,rclcpp::QoS(8).reliable(),
                [this](sensor_msgs::msg::Image::ConstSharedPtr msg){
                    if(!lvi_semantic::validMask(*msg))return;
                    const auto stamp=rclcpp::Time(msg->header.stamp).nanoseconds();
                    {
                        std::lock_guard<std::mutex> lock(semantic_mtx_);
                        semantic_masks_[stamp]=std::move(msg);
                        while(semantic_masks_.size()>64)semantic_masks_.erase(semantic_masks_.begin());
                    }
                    semantic_cv_.notify_all();
                },options);
            semantic_camera_sub_=this->create_subscription<sensor_msgs::msg::CameraInfo>(
                "/hik_camera/camera_info",rclcpp::QoS(2).reliable(),
                [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr msg){
                    if(!lvi_semantic::validCamera(*msg))return;
                    {
                        std::lock_guard<std::mutex> lock(semantic_mtx_);
                        semantic_camera_=std::move(msg);
                    }
                    semantic_cv_.notify_all();
                },options);
        }
        p_imu->LviRetainDeskewHistory(raw_joint_mode_);
        if(raw_joint_mode_ && joint_mode_)
            throw std::runtime_error("Select only one joint input mode");
        if(joint_mode_ || raw_joint_mode_) {
          joint_csv_.open("/tmp/lvi_joint_updates.csv",std::ios::trunc);
          joint_csv_<<"end_ns,ticket,frame,visual_rows,iterations,state_written,min_eig,gate\n";
        }
        m5_enabled_=this->declare_parameter<bool>("lvi_m5.enable_state_write",false);
        this->declare_parameter<bool>("lvi_m5.world_alignment_verified",false);
        this->declare_parameter<int64_t>("lvi_m5.expected_map_id",-1);
        this->declare_parameter<int64_t>("lvi_m5.expected_map_change",-1);
        this->declare_parameter<double>("lvi_m5.extra_sigma_px",3.0);
        this->declare_parameter<double>("lvi_m5.line_sigma_px",3.0);
        // M4-C2C6: exact image-time IMU prior + visual reprojection audit (read-only).
        // The candidate flag is an explicit hypothesis, NOT proof of world alignment.
        const char* m4env=std::getenv("LVI_M4_IMAGE_TIME_VISUAL_AUDIT");
        m4_visual_audit_enabled_=(m4env && m4env[0]=='1' && !m4env[1]);
        if(m4_visual_audit_enabled_){
            m4_visual_csv_.open("/tmp/lvi_m4_image_time_visual_prior.csv",std::ios::trunc);
            if(m4_visual_csv_.is_open())m4_visual_csv_<<
                "ticket,image_ns,frame,tracks,eligible,projected,gate_pass,"
                "px_p50,px_p90,jac_fd_max,prior_cov_trace,gate,live_writes\n";
            m4_visual_csv_<<std::setprecision(17);
            RCLCPP_WARN(this->get_logger(),
                "[M4-C2C6-READY] image_time_imu_prior=1 visual_reprojection=READ_ONLY live_writes=0");
        }
        this->declare_parameter<bool>("lvi_m5.enable_line_residuals",true);
        this->declare_parameter<bool>("lvi_m2a.enable",true);
        this->declare_parameter<bool>("lvi_m2a.candidate_alignment",false);
        this->declare_parameter<int>("lvi_m2a.max_tracks",256);
        this->declare_parameter<double>("lvi_m2a.pixel_chi2_gate",5.991);
        this->declare_parameter<std::vector<double>>("lvi_m2a.q_lio_orb_xyzw",{0.,0.,0.,1.});
        this->declare_parameter<std::vector<double>>("lvi_m2a.t_lio_orb_xyz",{0.,0.,0.});
        this->declare_parameter<double>("lvi_m1c2.fx",m1c2_fx_);
        this->declare_parameter<double>("lvi_m1c2.fy",m1c2_fy_);
        this->declare_parameter<double>("lvi_m1c2.cx",m1c2_cx_);
        this->declare_parameter<double>("lvi_m1c2.cy",m1c2_cy_);
        this->get_parameter("lvi_m1c2.fx",m1c2_fx_);
        this->get_parameter("lvi_m1c2.fy",m1c2_fy_);
        this->get_parameter("lvi_m1c2.cx",m1c2_cx_);
        this->get_parameter("lvi_m1c2.cy",m1c2_cy_);
        const std::vector<double> rcl_default={
            0.00015419981036240982,-0.99999364323099127,-0.0035622633294269956,
            0.36173546506488496,0.003376808856788871,-0.93227466471863207,
            0.93228076754629574,-0.0011448404056483286,0.36173368629937647};
        const std::vector<double> tcl_default={-0.0098730570402390909,-0.10132035989417393,0.015681965084061208};
        const auto rcl=this->declare_parameter<std::vector<double>>("lvi_m1c2.R_camera_lidar",rcl_default);
        const auto tcl=this->declare_parameter<std::vector<double>>("lvi_m1c2.t_camera_lidar",tcl_default);
        if(rcl.size()!=9 || tcl.size()!=3) throw std::runtime_error("bad M1C2 camera extrinsic size");
        for(int i=0;i<9;++i) m1c2_R_CL_(i/3,i%3)=rcl[i];
        for(int i=0;i<3;++i) m1c2_t_CL_(i)=tcl[i];
        RCLCPP_WARN(this->get_logger(),
            "[LVI-M1C2-READY] cache=30s camera_fx=%.3f fy=%.3f world=UNVERIFIED "
            "candidate_assume_aligned=OFF by default; no ESIKF writes",
            m1c2_fx_,m1c2_fy_);

        this->declare_parameter<bool>("publish.path_en", true);
        this->declare_parameter<bool>("publish.effect_map_en", false);
        this->declare_parameter<bool>("publish.map_en", false);
        this->declare_parameter<bool>("publish.scan_publish_en", true);
        this->declare_parameter<bool>("publish.dense_publish_en", true);
        this->declare_parameter<bool>("publish.scan_bodyframe_pub_en", true);
        lidar_variance=this->declare_parameter<double>("mapping.lidar_variance",0.001);
        plane_tolerance_m=this->declare_parameter<double>("mapping.plane_tolerance_m",0.1);
        surface_min_score=this->declare_parameter<double>("mapping.surface_min_score",0.9);
        if(!(lidar_variance>0 && plane_tolerance_m>0 && surface_min_score>0 && surface_min_score<1)) throw std::invalid_argument("invalid lidar noise or surface gate");
        RCLCPP_INFO(this->get_logger(),"[LIDAR-TUNING] variance=%.9g plane_m=%.6g min_score=%.6g",lidar_variance,plane_tolerance_m,surface_min_score);
        this->declare_parameter<int>("max_iteration", 4);
        this->declare_parameter<string>("map_file_path", "");
        this->declare_parameter<string>("common.lid_topic", "/livox/lidar");
        this->declare_parameter<string>("common.imu_topic", "/livox/imu");
        this->declare_parameter<bool>("common.time_sync_en", false);
        this->declare_parameter<double>("common.time_offset_lidar_to_imu", 0.0);
        this->declare_parameter<double>("filter_size_corner", 0.5);
        this->declare_parameter<double>("filter_size_surf", 0.5);
        this->declare_parameter<double>("filter_size_map", 0.5);
        const int match_point_stride = this->declare_parameter<int>("mapping.match_point_stride", 1);
        if (match_point_stride < 1)
            throw std::invalid_argument("mapping.match_point_stride must be at least 1");
        match_point_stride_ = static_cast<std::size_t>(match_point_stride);
        this->declare_parameter<double>("cube_side_length", 1000.);
        this->declare_parameter<float>("mapping.det_range", 300.);
        this->declare_parameter<double>("mapping.fov_degree", 180.);
        this->declare_parameter<double>("mapping.gyr_cov", 0.1);
        this->declare_parameter<double>("mapping.acc_cov", 0.1);
        this->declare_parameter<double>("mapping.b_gyr_cov", 0.0001);
        this->declare_parameter<double>("mapping.b_acc_cov", 0.0001);
        this->declare_parameter<double>("preprocess.blind", 0.01);
        this->declare_parameter<int>("preprocess.lidar_type", AVIA);
        this->declare_parameter<int>("preprocess.scan_line", 16);
        this->declare_parameter<int>("preprocess.timestamp_unit", US);
        this->declare_parameter<int>("preprocess.scan_rate", 10);
        this->declare_parameter<int>("point_filter_num", 2);
        this->declare_parameter<bool>("feature_extract_enable", false);
        this->declare_parameter<bool>("runtime_pos_log_enable", false);
        this->declare_parameter<bool>("mapping.extrinsic_est_en", true);
        this->declare_parameter<bool>("pcd_save.pcd_save_en", false);
        this->declare_parameter<int>("pcd_save.interval", -1);
        this->declare_parameter<vector<double>>("mapping.extrinsic_T", vector<double>());
        this->declare_parameter<vector<double>>("mapping.extrinsic_R", vector<double>());

        this->get_parameter_or<bool>("publish.path_en", path_en, true);
        this->get_parameter_or<bool>("publish.effect_map_en", effect_pub_en, false);
        this->get_parameter_or<bool>("publish.map_en", map_pub_en, false);
        this->get_parameter_or<bool>("publish.scan_publish_en", scan_pub_en, true);
        this->get_parameter_or<bool>("publish.dense_publish_en", dense_pub_en, true);
        this->get_parameter_or<bool>("publish.scan_bodyframe_pub_en", scan_body_pub_en, true);
        this->get_parameter_or<int>("max_iteration", NUM_MAX_ITERATIONS, 4);
        this->get_parameter_or<string>("map_file_path", map_file_path, "");
        this->get_parameter_or<string>("common.lid_topic", lid_topic, "/livox/lidar");
        this->get_parameter_or<string>("common.imu_topic", imu_topic,"/livox/imu");
        this->get_parameter_or<bool>("common.time_sync_en", time_sync_en, false);
        this->get_parameter_or<double>("common.time_offset_lidar_to_imu", time_diff_lidar_to_imu, 0.0);
        this->get_parameter_or<double>("filter_size_corner",filter_size_corner_min,0.5);
        this->get_parameter_or<double>("filter_size_surf",filter_size_surf_min,0.5);
        this->get_parameter_or<double>("filter_size_map",filter_size_map_min,0.5);
        this->get_parameter_or<double>("cube_side_length",cube_len,1000.);
        this->get_parameter_or<float>("mapping.det_range",DET_RANGE,300.f);
        this->get_parameter_or<double>("mapping.fov_degree",fov_deg,180.f);
        this->get_parameter_or<double>("mapping.gyr_cov",gyr_cov,0.1);
        this->get_parameter_or<double>("mapping.acc_cov",acc_cov,0.1);
        this->get_parameter_or<double>("mapping.b_gyr_cov",b_gyr_cov,0.0001);
        this->get_parameter_or<double>("mapping.b_acc_cov",b_acc_cov,0.0001);
        this->get_parameter_or<double>("preprocess.blind", p_pre->blind, 0.01);
        this->get_parameter_or<int>("preprocess.lidar_type", p_pre->lidar_type, AVIA);
        this->get_parameter_or<int>("preprocess.scan_line", p_pre->N_SCANS, 16);
        this->get_parameter_or<int>("preprocess.timestamp_unit", p_pre->time_unit, US);
        this->get_parameter_or<int>("preprocess.scan_rate", p_pre->SCAN_RATE, 10);
        this->get_parameter_or<int>("point_filter_num", p_pre->point_filter_num, 2);
        if (p_pre->N_SCANS < 1 || p_pre->N_SCANS > 128 || p_pre->point_filter_num < 1)
            throw std::invalid_argument("scan_line must be 1..128 and point_filter_num must be positive");
        this->get_parameter_or<bool>("feature_extract_enable", p_pre->feature_enabled, false);
        this->get_parameter_or<bool>("runtime_pos_log_enable", runtime_pos_log, 0);
        this->get_parameter_or<bool>("mapping.extrinsic_est_en", extrinsic_est_en, true);
        this->get_parameter_or<bool>("pcd_save.pcd_save_en", pcd_save_en, false);
        this->get_parameter_or<int>("pcd_save.interval", pcd_save_interval, -1);
        this->get_parameter_or<vector<double>>("mapping.extrinsic_T", extrinT, vector<double>());
        this->get_parameter_or<vector<double>>("mapping.extrinsic_R", extrinR, vector<double>());

        RCLCPP_INFO(this->get_logger(), "p_pre->lidar_type %d", p_pre->lidar_type);
        RCLCPP_INFO(this->get_logger(),
            "[FASTLIO-SAMPLING] pre_deskew_stride=%d post_deskew_match_stride=%zu scan_voxel_m=%.3f map_voxel_m=%.3f",
            p_pre->point_filter_num, match_point_stride_, filter_size_surf_min, filter_size_map_min);

        path.header.stamp = this->get_clock()->now();
        path.header.frame_id ="camera_init";

        // /*** variables definition ***/
        // int effect_feat_num = 0, frame_num = 0;
        // double deltaT, deltaR, aver_time_consu = 0, aver_time_icp = 0, aver_time_match = 0, aver_time_incre = 0, aver_time_solve = 0, aver_time_const_H_time = 0;
        // bool flg_EKF_converged, EKF_stop_flg = 0;

        FOV_DEG = (fov_deg + 10.0) > 179.9 ? 179.9 : (fov_deg + 10.0);
        HALF_FOV_COS = cos((FOV_DEG) * 0.5 * PI_M / 180.0);

        _featsArray.reset(new PointCloudXYZI());

        downSizeFilterSurf.setLeafSize(filter_size_surf_min, filter_size_surf_min, filter_size_surf_min);
        downSizeFilterMap.setLeafSize(filter_size_map_min, filter_size_map_min, filter_size_map_min);

        Lidar_T_wrt_IMU<<VEC_FROM_ARRAY(extrinT);
        Lidar_R_wrt_IMU<<MAT_FROM_ARRAY(extrinR);
        p_imu->set_extrinsic(Lidar_T_wrt_IMU, Lidar_R_wrt_IMU);
        p_imu->set_gyr_cov(V3D(gyr_cov, gyr_cov, gyr_cov));
        p_imu->set_acc_cov(V3D(acc_cov, acc_cov, acc_cov));
        p_imu->set_gyr_bias_cov(V3D(b_gyr_cov, b_gyr_cov, b_gyr_cov));
        p_imu->set_acc_bias_cov(V3D(b_acc_cov, b_acc_cov, b_acc_cov));

        fill(epsi, epsi+23, 0.001);
        kf.init_dyn_share(get_f, df_dx, df_dw, h_share_model, NUM_MAX_ITERATIONS, epsi);
        if(lvi_replay_audit.enabled)kf.observe_predictions([](double dt,const lvi_replay::Noise& noise,const input_ikfom& input){lvi_replay_audit.journal.prediction(dt,noise,input);});

        // LVI_V9C2C0_SINGLE_WRITER_TRANSACTION: deterministic LiDAR update -> map commit boundary.
        const char *c2c=std::getenv("LVI_V9C2C0_OWNER");
        lvi_v9c2c_enabled=c2c && c2c[0]=='1' && c2c[1]=='\0';
        if(lvi_v9c2c_enabled){
            lvi_v9c2c_scan_csv.open("/tmp/lvi_v9c2c_lidar_transactions.csv",std::ios::trunc);
            if(lvi_v9c2c_scan_csv.is_open())lvi_v9c2c_scan_csv
                <<"stamp_ns,scan_id,raw_points,down_points,map_before,map_after,prior_cov_trace,post_cov_trace,correction_m,map_committed,visual_live_writes\n";
            RCLCPP_WARN(this->get_logger(),
                "[LVI-V9C2C-READY] real_lidar_owner=1 map_commit_once=1 frame_admission=DENIED visual_live_writes=0 no_delayed_replay=1");
        }


        /*** debug record ***/
        // FILE *fp;
        string pos_log_dir = root_dir + "/Log/pos_log.txt";
        fp = fopen(pos_log_dir.c_str(),"w");

        // ofstream fout_pre, fout_out, fout_dbg;
        fout_pre.open(DEBUG_FILE_DIR("mat_pre.txt"),ios::out);
        fout_out.open(DEBUG_FILE_DIR("mat_out.txt"),ios::out);
        fout_dbg.open(DEBUG_FILE_DIR("dbg.txt"),ios::out);
        if (fout_pre && fout_out)
            cout << "~~~~"<<ROOT_DIR<<" file opened" << endl;
        else
            cout << "~~~~"<<ROOT_DIR<<" doesn't exist" << endl;

        /*** ROS subscribe initialization ***/
        if (p_pre->lidar_type == AVIA)
        {
            if(joint_mode_)sub_joint_=this->create_subscription<lvi_interfaces::msg::ExposurePointCloud>(
              "/lvi/exposure_cloud",20,[this](lvi_interfaces::msg::ExposurePointCloud::ConstSharedPtr packet){
                const auto begin=rclcpp::Time(packet->cloud.header.stamp).nanoseconds();
                if(begin!=packet->begin_ns || packet->cloud.timebase!=static_cast<std::uint64_t>(begin) ||
                   packet->end_ns-begin<40000000 || packet->end_ns-begin>200000000)
                  throw std::runtime_error("invalid exposure packet boundaries");
                for(const auto&p:packet->cloud.points)if(begin+p.offset_time>=packet->end_ns)
                  throw std::runtime_error("point outside half-open exposure window");
                if(packet->has_visual && std::llabs(rclcpp::Time(packet->visual.header.stamp).nanoseconds()-packet->end_ns)>512)
                  throw std::runtime_error("joint visual/exposure time mismatch");
                livox_pcl_ingest(std::make_unique<livox_ros_driver2::msg::CustomMsg>(packet->cloud),
                  packet->end_ns,std::static_pointer_cast<const void>(packet));
              });
            else if(exposure_framed_)sub_pcl_livox_ =
                this->create_subscription<livox_ros_driver2::msg::CustomMsg>("/livox/exposure_lidar",20,
                    [this](const rclcpp::SerializedMessage& packet){
                        bool fast=false;
                        livox_ros_driver2::msg::CustomMsg::UniquePtr msg;
                        try {
                            msg=lvi_ingress::unpack(packet,fast);
                        } catch(const std::exception& e) {
                            RCLCPP_ERROR(get_logger(),"Invalid Livox CDR packet: %s",e.what());
                            return;
                        }
                        const auto end=rclcpp::Time(msg->header.stamp).nanoseconds();
                        const auto received=lvi_pipeline_wall_ns();lvi_cloud_callback_wall[end]=received;
                        while(lvi_cloud_callback_wall.size()>64)lvi_cloud_callback_wall.erase(lvi_cloud_callback_wall.begin());
                        lvi_ba_barrier_trace("cloud_received",std::to_string(end));
                        const auto begin=static_cast<std::int64_t>(msg->timebase);
                        if(begin<=0 || end<=begin || end-begin>200000000 || msg->points.empty())return;
                        for(const auto& p:msg->points)if(p.offset_time>=end-begin)return;
                        msg->header.stamp=rclcpp::Time(begin);
                        livox_pcl_ingest(std::move(msg),end);
                        // Same mutually exclusive group as the timer. Keep its
                        // watermark tests and let it retry incomplete scans.
                        if(batch_owner_imu && !parked_lidar_ &&
                           lidar_buffer.size()==1 && !lvi_v9c2c2_queue_.pending())
                            process_owner();
                    });
            else if(raw_joint_mode_)sub_pcl_livox_ =
                this->create_subscription<livox_ros_driver2::msg::CustomMsg>(lid_topic,20,
                    [](livox_ros_driver2::msg::CustomMsg::UniquePtr msg){
                        if(msg->points.empty())return;
                        std::uint32_t tail=0;
                        for(const auto& point:msg->points)tail=std::max(tail,point.offset_time);
                        const auto end=static_cast<std::int64_t>(msg->timebase+tail);
                        livox_pcl_ingest(std::move(msg),end);
                    });
            else sub_pcl_livox_ = this->create_subscription<livox_ros_driver2::msg::CustomMsg>(lid_topic, 20, livox_pcl_cbk);
        }
        else
        {
            sub_pcl_pc_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(lid_topic, rclcpp::SensorDataQoS(), standard_pcl_cbk);
        }
        auto imu_qos=raw_joint_mode_
            ? rclcpp::QoS(rclcpp::KeepLast(100)).best_effort()
            : rclcpp::QoS(10);
        if(std::getenv("LVI_BA_BARRIER_DIR"))imu_qos.reliable();
        sub_imu_ = this->create_subscription<sensor_msgs::msg::Imu>(imu_topic,imu_qos,imu_cbk);
        // LVI_M1C_READ_ONLY_V1: read-only subscription (same best-effort QoS as Guide).
        bool enable_lvi_m1c = true;
        this->get_parameter_or<bool>("lvi_m1c.enable", enable_lvi_m1c, true);
        if (enable_lvi_m1c)
        {
            rclcpp::SubscriptionOptions receive;
            if (exposure_framed_ && lvi_unified_dense_enabled()) {
                // This callback only stages immutable observations. Only the
                // owner can admit them, advance time, or modify the filter.
                visual_receive_group_=create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
                receive.callback_group=visual_receive_group_;
            }
            sub_lvi_tracks_ = this->create_subscription<lvi_interfaces::msg::VisualTrackArray>(
                "/lvi/visual_tracks", rclcpp::QoS(rclcpp::KeepLast(5)).best_effort(),
                std::bind(&LaserMappingNode::lvi_tracks_callback, this, std::placeholders::_1),receive);
            RCLCPP_INFO(this->get_logger(), "[LVI-VISUAL-READY] subscribed=/lvi/visual_tracks receive=QUEUE_ONLY owner=C2C2");
        }
        if (exposure_framed_ && declare_parameter<bool>("line_diagnostics.publish_cloud", false)) {
            line_cloud_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(
                "/lvi/line_fit/cloud", rclcpp::SensorDataQoS().keep_last(2));
        }
        pubLaserCloudFull_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/cloud_registered", 20);
        pubLaserCloudFull_body_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/cloud_registered_body", 20);
        pubLaserCloudEffect_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/cloud_effected", 20);
        pubLaserCloudMap_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/Laser_map", 20);
        pubOdomAftMapped_ = this->create_publisher<nav_msgs::msg::Odometry>("/Odometry", 20);
        // LVI_C2C5B_LIO_READY: latched initialization epoch, emitted ONLY after
        // a successful ESIKF+map transaction. Inherits nav_msgs dependency.
        lvi_c2c5b_ready_pub_=this->create_publisher<nav_msgs::msg::Odometry>(
            "/lvi/c2c5b/lio_ready",rclcpp::QoS(1).reliable().transient_local());
        // C2C5C: read-only projection service, separate ROS callback group.
        // Service never touches kf/ikd-Tree; only snapshots immutable committed scans.
        if(lvi_unified_dense_enabled()) {
            lvi_single_scan_depth(); // Reject obsolete configuration at startup.
            lvi_static_init_scans();
            if(!exposure_framed_)
                throw std::invalid_argument("local depth requires exposure-framed input");
            RCLCPP_INFO(get_logger(),"[LVI-DEPTH-POLICY] source=LOCAL_EXPOSURE scans=%zu cache=%zu static_init_scans=%u",
                lvi_depth_scan_count(),lvi_depth_scan_count()>1 ? lvi_depth_scan_count() : size_t{20},lvi_static_init_scans());
            dense_query_group_=this->create_callback_group(
                rclcpp::CallbackGroupType::MutuallyExclusive);
            dense_query_srv_=this->create_service<lvi_interfaces::srv::QueryDenseDepth>(
                "/lvi/query_dense_depth",
                [this](const std::shared_ptr<lvi_interfaces::srv::QueryDenseDepth::Request> req,
                       std::shared_ptr<lvi_interfaces::srv::QueryDenseDepth::Response> res) {
                    const auto depth_request_ns=lvi_pipeline_wall_ns();
                    int64_t depth_cache_ready_ns=0,depth_project_begin_ns=0,depth_project_end_ns=0,depth_pack_end_ns=0;
                    res->request_id=req->request_id;
                    res->image_stamp=req->image_stamp;
                    res->success=false;
                    if(!std::isfinite(req->image_stamp) || !std::isfinite(req->lio_ready_stamp)){
                        res->status="LIO_READY_MISMATCH"; return;
                    }
                    lvi_unified::DenseProjectionRequest q;
                    q.width=static_cast<int>(req->width);q.height=static_cast<int>(req->height);
                    q.margin=req->margin_px;q.minZ=req->min_z;q.maxZ=req->max_z;
                    q.K=req->k;q.D=req->distortion;q.Rwc=req->r_wc;q.twc=req->t_wc;
                    if(!lvi_unified::validProjection(q)){
                        res->status="INVALID_CALIBRATION_OR_DIMENSIONS";return;
                    }
                    lvi_unified::DenseSnapshot snapshot;
                    const auto t0=std::chrono::steady_clock::now();
                    std::vector<lvi_unified::DensePixel> pixels;
                    if(lvi_single_scan_depth()){
                        std::vector<LocalDepthScanPtr> selected;
                        bool static_bootstrap=false;
                        const auto imageStamp=lvi_unified::seconds(req->image_stamp);
                        {std::unique_lock<std::mutex> lock(lvi_local_scan_mutex);
                         if(!lvi_unified_dense_lio_ready ||
                            std::abs(req->lio_ready_stamp-lvi_local_depth_ready_stamp*1.e-9)>0.002){
                            res->status="LIO_READY_MISMATCH";return;
                         }
                         const auto wait_epoch=lvi_unified_dense_epoch;
                         const auto available=[&]{return lvi_unified_dense_epoch!=wait_epoch ||
                           std::any_of(lvi_local_scans.begin(),lvi_local_scans.end(),[&](const auto& scan){return std::llabs(scan->cloud.end-imageStamp)<=2000;});};
                         if(!available() && !lvi_local_scan_cv.wait_for(lock,std::chrono::milliseconds(100),available)){
                             res->status="SINGLE_EXPOSURE_NOT_AVAILABLE";return;
                         }
                         if(lvi_unified_dense_epoch!=wait_epoch){res->status="LIO_READY_MISMATCH";return;}
                         depth_cache_ready_ns=lvi_pipeline_wall_ns();
                         if(!lvi_static_init_window.empty() && std::llabs(imageStamp-lvi_static_init_stamp)<=2000){
                            selected=lvi_static_init_window;
                            static_bootstrap=true;
                         }else{
                            const auto target=std::find_if(lvi_local_scans.begin(),lvi_local_scans.end(),
                                [imageStamp](const auto& scan){return std::llabs(scan->cloud.end-imageStamp)<=2000;});
                            if(target==lvi_local_scans.end()){
                                res->status="SINGLE_EXPOSURE_NOT_AVAILABLE";return;
                            }
                            static_bootstrap=lvi_static_init_scans()==10 && !lvi_static_init_stamp;
                            const size_t requested_count=static_bootstrap ? 10 : lvi_depth_scan_count();
                            const size_t history=static_cast<size_t>(std::distance(lvi_local_scans.begin(),target))+1;
                            const size_t count=(!static_bootstrap && std::getenv("LVI_AB_PARTIAL_INITIAL_DEPTH"))
                                ? std::min(requested_count,history) : requested_count;
                            if(static_cast<size_t>(std::distance(lvi_local_scans.begin(),target))+1<count){
                                res->status="INSUFFICIENT_EXPOSURE_HISTORY";return;
                            }
                            selected.assign(std::prev(target,count-1),std::next(target));
                            if(static_bootstrap){
                                lvi_static_init_stamp=selected.back()->cloud.end;
                                lvi_static_init_window=selected;
                                RCLCPP_INFO(get_logger(),"[LVI-STATIC-INIT] scans=10 stamp=%.6f",req->image_stamp);
                            }
                         }}
                        const auto& target=*selected.back();
                        snapshot.imageStamp=target.cloud.end;
                        snapshot.worldEpoch=target.cloud.worldEpoch;
                        snapshot.latestMapVersion=target.cloud.mapVersion;
                        std::vector<std::pair<Eigen::Matrix3d,Eigen::Vector3d>> camera_transforms;
                        for(auto it=selected.rbegin();it!=selected.rend();++it){
                            const auto& scan=**it;
                            Eigen::Matrix3d R_C_L=m1c2_R_CL_;
                            Eigen::Vector3d t_C_L=m1c2_t_CL_;
                            if(&scan!=&target && !static_bootstrap){
                                const Eigen::Matrix3d R_L_W=target.R_WL.transpose();
                                R_C_L=m1c2_R_CL_*R_L_W*scan.R_WL;
                                t_C_L+=m1c2_R_CL_*R_L_W*(scan.t_WL-target.t_WL);
                            }
                                snapshot.scans.push_back(std::make_shared<lvi_unified::DenseScan>(scan.cloud));
                                snapshot.pointCount+=scan.cloud.worldPoints->size();camera_transforms.emplace_back(R_C_L,t_C_L);
                        }
                        auto localQ=q;localQ.Rwc={1,0,0,0,1,0,0,0,1};localQ.twc={0,0,0};
                        depth_project_begin_ns=lvi_pipeline_wall_ns();
                        pixels=lvi_unified::projectDenseMapped(snapshot,localQ,[&](size_t i,const lvi_unified::PointXYZ& p){
                            const auto& transform=camera_transforms[i];
                            const Eigen::Vector3d pc=transform.first*Eigen::Vector3d(p.x,p.y,p.z)+transform.second;
                            // Match original float camera-coordinate rounding exactly.
                            return lvi_unified::PointXYZ{float(pc.x()),float(pc.y()),float(pc.z())};
                        });
                        depth_project_end_ns=lvi_pipeline_wall_ns();
                        // World metadata is formed only AFTER depth projection. It does
                        // not affect pixel coordinates, z-buffer selection, or depth.
                        for(auto &p:pixels){
                            const double x=p.wx,y=p.wy,z=p.wz;
                            p.wx=q.Rwc[0]*x+q.Rwc[1]*y+q.Rwc[2]*z+q.twc[0];
                            p.wy=q.Rwc[3]*x+q.Rwc[4]*y+q.Rwc[5]*z+q.twc[1];
                            p.wz=q.Rwc[6]*x+q.Rwc[7]*y+q.Rwc[8]*z+q.twc[2];
                        }
                    }
                    if(pixels.empty()){
                        res->status="NO_VISIBLE_POINTS";return;
                    }
                    std::string shared_path;
                    if(depth_transport::enabled())shared_path=depth_transport::write(req->request_id,
                        lvi_unified::seconds(req->image_stamp),req->width,req->height,pixels);
                    if(shared_path.empty()){
                        res->pixel_index.reserve(pixels.size());res->depth_z.reserve(pixels.size());res->source_world_xyz.reserve(pixels.size()*3);
                        for(const auto& p:pixels){res->pixel_index.push_back(p.index);res->depth_z.push_back(p.depth);res->source_world_xyz.push_back(p.wx);res->source_world_xyz.push_back(p.wy);res->source_world_xyz.push_back(p.wz);}
                    }
                    depth_pack_end_ns=lvi_pipeline_wall_ns();
                    res->world_epoch=snapshot.worldEpoch;
                    res->map_version=snapshot.latestMapVersion;
                    res->scan_count=static_cast<uint32_t>(snapshot.scans.size());
                    res->input_points=static_cast<uint32_t>(snapshot.pointCount);
                    res->status=snapshot.scans.size()==3 ? "OK_THREE_EXPOSURES_ALIGNED" :
                        (snapshot.scans.size()==2 ? "OK_TWO_EXPOSURES_ALIGNED" :
                         (snapshot.scans.size()==10 ? "OK_STATIC_INIT_10_LOCAL" : "OK_SINGLE_EXPOSURE_LOCAL"));
                    res->success=true;
                    if(!shared_path.empty())res->status+="|FILE:"+shared_path;
                    if(lvi_single_scan_depth()){
                        const char* dir=std::getenv("LVI_SINGLE_DEPTH_DUMP_DIR");
                        if(dir){
                            std::ofstream dump(std::string(dir)+"/"+std::to_string(snapshot.imageStamp)+".csv");
                            dump<<"pixel,depth_z\n";
                            for(const auto &p:pixels)dump<<p.index<<','<<p.depth<<'\n';
                        }
                    }
                    if(const char* dir=std::getenv("LVI_DEPTH_STAGE_DIR")){
                        static std::ofstream trace(std::string(dir)+"/depth_service_detail.csv");static bool header=false;
                        if(!header){trace<<"stamp_ns,request_id,request_begin_ns,cache_ready_ns,project_begin_ns,project_end_ns,pack_end_ns,service_end_ns,points,pixels,mmap\n";header=true;}
                        trace<<lvi_unified::seconds(req->image_stamp)<<','<<req->request_id<<','<<depth_request_ns<<','<<depth_cache_ready_ns<<','<<depth_project_begin_ns<<','<<depth_project_end_ns<<','<<depth_pack_end_ns<<','<<lvi_pipeline_wall_ns()<<','<<snapshot.pointCount<<','<<pixels.size()<<','<<!shared_path.empty()<<'\n'<<std::flush;
                    }
                    static std::atomic<uint64_t> n{0};
                    const uint64_t id=++n;
                    if(id<=3||id%20==0)
                        RCLCPP_INFO(get_logger(),
                           "[LVI-DENSE-QUERY] count=%lu stamp=%.6f scans=%u points=%u pixels=%zu ms=%.2f consumer=ON",
                           static_cast<unsigned long>(id),req->image_stamp,res->scan_count,
                           res->input_points,pixels.size(),
                           std::chrono::duration<double,std::milli>(
                               std::chrono::steady_clock::now()-t0).count());
                },rmw_qos_profile_services_default,dense_query_group_);
            RCLCPP_INFO(get_logger(),"[LVI-DENSE-QUERY-READY] service=/lvi/query_dense_depth visual_writes=0");
        }
        // LVI_V9C2C1_MEASUREMENT_INPUT_STAGING: retain original payloads only;
        // no rerun of LiDAR filter update, no delayed production state writes.
        const char *c2c1=std::getenv("LVI_V9C2C1_INPUTS");
        lvi_v9c2c1_enabled=lvi_v9c2c_enabled &&
              c2c1 && c2c1[0]=='1' && c2c1[1]=='\0';
        if(lvi_v9c2c1_enabled){
            lvi_lidar_latency_csv.open("/tmp/lvi_v9c2c1_inputs.csv",std::ios::trunc);
            if(lvi_lidar_latency_csv.is_open())lvi_lidar_latency_csv<<"kind,stamp_ns,event_id,receive_ns\n";
            RCLCPP_WARN(this->get_logger(),"[LVI-V9C2C1-READY] original_livox_copy=1 predeskew_shared=1 corrected_imu=1 full_visual_payload=1 watermark_only_shadow=1 real_eskf_write=0 map_retiming=0");
        } else if(c2c1 && c2c1[0]=='1') {
            RCLCPP_ERROR(this->get_logger(),"[LVI-V9C2C1] requires C2C0 owner enabled");
        }


    // LVI_V9C2C2_LIDAR_PACKET_EXECUTOR: same authoritative kf, no delayed
        // replay, no visual writes. Queue popped on this mapping timer thread.
        const char *c2c2=std::getenv("LVI_V9C2C2_EXEC");
        lvi_v9c2c2_enabled_=c2c2 && c2c2[0]=='1' && !c2c2[1] &&
             lvi_v9c2c1_enabled && lvi_v9c2c_enabled;
        if(lvi_v9c2c2_enabled_){
            lvi_v9c2c2_csv_.open("/tmp/lvi_v9c2c2_executor.csv",std::ios::trunc);
            if(lvi_v9c2c2_csv_.is_open())lvi_v9c2c2_csv_
                <<"ticket,begin_ns,end_ns,raw_points,predeskew_points,imu_count,lease_ok,stage,map_committed,map_points,cov_trace,wall_ms,queue_remaining,visual_live_writes\n";
            RCLCPP_WARN(this->get_logger(),"[LVI-V9C2C2-READY] single_live_kf=1 lidar_packet_owner=1 original_IMU_deskew=1 original_lidar_update=1 original_map_commit=1 added_wait_ms=0 visual_live_writes=0");
        }else if(c2c2 && c2c2[0]=='1'){
            RCLCPP_ERROR(this->get_logger(),"[LVI-V9C2C2] requires LVI_V9C2C0_OWNER=1 and LVI_V9C2C1_INPUTS=1");
        }
        // V9-C2C3: opt-in real LiDAR-only watermark and IMU-only realtime output.
        // Visual writes stay forbidden: frame provenance is still not certified.
        const char *c2c3=std::getenv("LVI_V9C2C3_EXEC");
        const char *lag=std::getenv("LVI_V9C2C3_LAG_MS");
        long lag_ms=0;
        if(lag){char *endp=nullptr;lag_ms=std::strtol(lag,&endp,10);
            if(!endp || *endp!='\0' || lag_ms<0 || lag_ms>200){
                RCLCPP_FATAL(this->get_logger(),"[LVI-V9C2C3] LAG_MS must be integer 0..200");
                throw std::runtime_error("Invalid LVI_V9C2C3_LAG_MS");
            }}
        lvi_c2c3_enabled=c2c3&&c2c3[0]=='1'&&!c2c3[1]&&lvi_v9c2c2_enabled_&&lvi_v9c2c1_enabled;
        if(c2c3 && c2c3[0]=='1' && !lvi_c2c3_enabled)
            throw std::runtime_error("V9-C2C3 requires active C2C2 and IMU input staging");
        if(lvi_c2c3_enabled){
            lvi_c2c3_lag_ns=static_cast<std::int64_t>(lag_ms)*1000000LL;
            lvi_c2c3_pub=this->create_publisher<nav_msgs::msg::Odometry>(
                "/lvi/prediction/odom_c2c3",rclcpp::SensorDataQoS());
            if(lvi_camera_exposure_prediction){
                // Exposure reception must be able to run while the cloud owner processes a scan.
                exposure_event_group_=this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
                rclcpp::SubscriptionOptions exposure_options;
                exposure_options.callback_group=exposure_event_group_;
                sub_exposure_event_=this->create_subscription<lvi_interfaces::msg::ExposureEvent>(
                    "/hik_camera/exposure",rclcpp::QoS(20),
                    [this](lvi_interfaces::msg::ExposureEvent::ConstSharedPtr event){
                        const auto received=lvi_pipeline_wall_ns();
                        const auto stamp=rclcpp::Time(event->header.stamp).nanoseconds();
                        if(stamp<=previous_exposure_event_ns_)return;
                        if(previous_exposure_event_ns_ && event->frame_number==previous_exposure_event_frame_+1)
                            lvi_register_exposure_prediction(stamp,previous_exposure_event_ns_,received);
                        previous_exposure_event_ns_=stamp;
                        previous_exposure_event_frame_=event->frame_number;
                    },exposure_options);
            }
            lvi_c2c3_separate_imu=lvi_unified_dense_enabled() && !time_sync_en;
            if(lvi_c2c3_separate_imu){
                // Keep the read-only prediction responsive while the LiDAR owner solves.
                preview_imu_group_=this->create_callback_group(
                    rclcpp::CallbackGroupType::MutuallyExclusive);
                rclcpp::SubscriptionOptions options;
                options.callback_group=preview_imu_group_;
                const double offset=time_diff_lidar_to_imu;
                batch_owner_imu=std::getenv("LVI_BATCH_OWNER_IMU")!=nullptr;
                if(batch_owner_imu){
                    sub_imu_.reset();
                    imu_qos.keep_last(2048);
                    RCLCPP_INFO(get_logger(),"Owner consumes ordered IMU batches from the preview subscription");
                }
                sub_preview_imu_=this->create_subscription<sensor_msgs::msg::Imu>(
                    imu_topic,imu_qos,
                    [offset](sensor_msgs::msg::Imu::UniquePtr msg){
                        builtin_interfaces::msg::Time stamp=msg->header.stamp;
                        if(offset!=0.)stamp=get_ros_time(get_time_sec(stamp)-offset);
                        lvi_c2c3_on_imu(*msg,stamp);
                        if(batch_owner_imu){
                            std::lock_guard<std::mutex> lock(pending_owner_imu_mutex);
                            pending_owner_imu.push_back(std::move(msg));
                        }
                    },options);
            }
            lvi_c2c3_csv_.open("/tmp/lvi_v9c2c3_lag.csv",std::ios::trunc);
            if(lvi_c2c3_csv_.is_open())lvi_c2c3_csv_
                <<"ticket,end_ns,newest_imu_ns,lag_target_ms,age_imu_ms,queue_after,live_visual_writes\n";
            RCLCPP_WARN(this->get_logger(),"[LVI-V9C2C3-READY] real_lidar_delay_ms=%ld raw_IMU_wm=1 preview_only=1 visual_live_writes=0",lag_ms);
        }
        if((joint_mode_ || raw_joint_mode_) && (!lvi_v9c2c2_enabled_ || !lvi_c2c3_enabled || !lvi_v9c2c1_enabled))
            throw std::runtime_error("Joint mode requires C2C2/C2C3/input ledger");
        // V9-C2C4: visual measurements enter the LiDAR OWNER's time slots.
        // This admission step is read-only: the IKFoM IMU propagation must still
        // be split at each image timestamp before enabling any visual ESIKF writes.
        const char* c2c6e=std::getenv("LVI_C2C6_IMAGE_TIME_AUDIT");
        lvi_c2c6_enabled_=c2c6e && c2c6e[0]=='1' && !c2c6e[1];
        if(lvi_c2c6_enabled_){
            if(!lvi_v9c2c2_enabled_ || !lvi_c2c3_enabled || !lvi_v9c2c1_enabled)
                throw std::runtime_error("C2C6 audit requires C2C2, C2C3 and C2C1 ledger");
            lvi_c2c6_csv_.open("/tmp/lvi_c2c6_image_time_prior.csv",std::ios::trunc);
            if(lvi_c2c6_csv_.is_open())lvi_c2c6_csv_<<
                "ticket,stamp_ns,frame,scan_end,kind,trace_P,pos_x,pos_y,pos_z,"
                "scan_end_pos_error_m,scan_end_cov_error,source,live_visual_writes\n";
            RCLCPP_WARN(this->get_logger(),
                "[LVI-C2C6-READY] image_time=IMU_EXACT_SEGMENT prior_state_and_cov=1 "
                "official_state_untouched=1 live_visual_writes=0");
        }
        const char* c2c4e=std::getenv("LVI_V9C2C4_INTERVALS");
        lvi_v9c2c4_enabled_=c2c4e && c2c4e[0]=='1' && !c2c4e[1];
        if(lvi_c2c6_enabled_ && !lvi_v9c2c4_enabled_)
            throw std::runtime_error("C2C6 requires C2C4 ordered visual intervals");
        if(m4_visual_audit_enabled_ && (!lvi_c2c6_enabled_ || !lvi_v9c2c4_enabled_))
            throw std::runtime_error("M4 requires C2C6 and C2C4 enabled");
        if(raw_joint_mode_ && !m5_enabled_)
            throw std::runtime_error("Raw joint mode requires the M5 image-time owner");
        if(m5_enabled_){
            if(!lvi_c2c6_enabled_ || !lvi_v9c2c4_enabled_)
                throw std::runtime_error("M5 requires C2C6/C2C4/C2C2 owner scheduling");
            m5_csv_.open("/tmp/lvi_m5_live_visual.csv",std::ios::trunc);
            if(!m5_csv_.is_open())throw std::runtime_error("M5 audit CSV unavailable");
            m5_csv_<<"ticket,image_ns,frame,map_id,map_change,accepted,nis,pixel_rmse,dx_m,dtheta_rad,prior_trace,posterior_trace,min_eig,gate,frame_written,total_writes,accepted_points,accepted_lines\n";
            m5_csv_<<std::setprecision(17);
            p_imu->LviM5SetUpdate([this](const lvi_c2c6::Target& t,ImuProcess::LviC2C6Filter& filter){
                return !joint_mode_ &&
                    !(raw_joint_mode_ && !raw_visual_only_ && t.ns==Measures.exposure_end_ns) &&
                    m5_update_at_image(t,filter);
            });
            RCLCPP_WARN(this->get_logger(),"[M5-LIVE-READY] image-time split enabled; late=REJECT no replay; world/map verification still required; startup-only enable");
        }
        if(lvi_v9c2c4_enabled_){
            if(!lvi_c2c3_enabled || !lvi_v9c2c1_enabled)
                throw std::runtime_error("C2C4 requires C2C3 and C2C1 input staging");
            lvi_v9c2c4_csv_.open("/tmp/lvi_v9c2c4_interleave.csv",std::ios::trunc);
            if(lvi_v9c2c4_csv_.is_open())
                lvi_v9c2c4_csv_<<"ticket,scan_end_ns,visual_stamp_ns,frame_id,received_ns,arrival_age_ms,relative_to_scan_ms,tracks,lidar_inliers,imu_bracket,imu_gap_ok,max_imu_gap_ms,source_frame,gate,live_visual_writes\n";
            RCLCPP_WARN(this->get_logger(),"[LVI-V9C2C4-READY] visual_slots=in_LiDAR_owner before_IMU_Process=1 input_events_sorted=1 admission=QUEUE_ONLY final_gate=AT_IMAGE_TIME");
        }
        pubPath_ = this->create_publisher<nav_msgs::msg::Path>("/path", 20);
        tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);

        //------------------------------------------------------------------------------------------------------
        const auto poll_ms = this->declare_parameter<int>("lvi_joint.poll_ms", exposure_framed_ ? 2 : 10);
        if (poll_ms < 1 || poll_ms > 100)
            throw std::invalid_argument("lvi_joint.poll_ms must be in [1, 100]");
        if (this->declare_parameter<bool>("lvi_joint.profile", false)) {
            joint_profile_.open("/tmp/lvi_joint_profile.csv", std::ios::trunc);
            preparation_profile_.open("/tmp/lvi_lidar_preparation.csv",std::ios::trunc);
            preparation_profile_ << "end_ns,prep_start_ns,prep_ready_ns,prep_ms,initial_match_ms\n";
            joint_profile_ << "end_ns,owner_start_ns,imu_deskew_ms,map_downsample_ms,prepare_ms,match_ms,jacobian_ms,filter_other_ms,postcheck_ms,owner_to_prepub_ms,points,iterations,joint_written,line_constraints,point_constraints,"
                           << "visual_gate,visual_preflight,visual_input,visual_passed,visual_rejected,visual_duplicate_ids,visual_invalid_projection,visual_invalid_innovation,"
                           << "visual_nis_only,visual_pixel_only,visual_nis_and_pixel,visual_pixel_rmse,visual_dx_m,visual_dtheta_rad\n";
        }
        auto period_ms = std::chrono::milliseconds(poll_ms);
        timer_ = rclcpp::create_timer(this, this->get_clock(), period_ms, std::bind(&LaserMappingNode::timer_callback, this));

        auto map_period_ms = std::chrono::milliseconds(static_cast<int64_t>(1000.0));
        map_pub_timer_ = rclcpp::create_timer(this, this->get_clock(), map_period_ms, std::bind(&LaserMappingNode::map_publish_callback, this));

        map_save_srv_ = this->create_service<std_srvs::srv::Trigger>("map_save", std::bind(&LaserMappingNode::map_save_callback, this, std::placeholders::_1, std::placeholders::_2));

        RCLCPP_INFO(this->get_logger(), "Node init finished.");
    }

    ~LaserMappingNode()
    {
        fout_out.close();
        fout_pre.close();
        if (fp) fclose(fp);
    }

private:
    lvi_ba_feedback::Packet ba_packet_;
    std::map<uint64_t,Eigen::Matrix3d> ba_point_covariances_;std::set<uint64_t> ba_bad_points_;
    size_t ba_cov_used_=0,ba_point_blocked_=0,ba_cov_fallback_=0;
    bool baPointQuality(lvi_m2b0::Observation& o){
        if(ba_bad_points_.count(o.mp_id)){++ba_point_blocked_;return false;}
        const char* enabled=std::getenv("LVI_BA_POINT_COVARIANCE");auto c=ba_point_covariances_.find(o.mp_id);
        if(enabled&&std::string(enabled)=="1"&&c!=ba_point_covariances_.end()){
            // Full BA landmark marginal in map/world coordinates, plus the
            // existing 5cm/axis model floor. Cross-correlations with the live
            // filter/map and between observations are NOT claimed independent.
            o.cov_pw_odom=c->second+Eigen::Matrix3d::Identity()*.0025;++ba_cov_used_;
        }else ++ba_cov_fallback_;
        return true;
    }
    uint64_t ba_applied_=0,ba_run_=0,ba_revision_applied_=0;
    bool ba_prepared_=false;
    lvi_ba_covariance::Result ba_covariance_;
    static lvi_ba_feedback::State baState(const state_ikfom& x){
        const Eigen::Quaterniond q(x.rot.toRotationMatrix());
        return {{x.pos[0],x.pos[1],x.pos[2],q.x(),q.y(),q.z(),q.w(),
                 x.vel[0],x.vel[1],x.vel[2],x.bg[0],x.bg[1],x.bg[2],x.ba[0],x.ba[1],x.ba[2]}};
    }
    static state_ikfom baCorrectedState(state_ikfom state,const lvi_ba_feedback::Packet& packet){
        const auto& a=packet.after;
        state.pos=lvi_ba_feedback::position(a);
        state.rot=decltype(state.rot)(lvi_ba_feedback::rotation(a).toRotationMatrix());
        state.vel=Eigen::Vector3d(a[7],a[8],a[9]);
        state.bg=Eigen::Vector3d(a[10],a[11],a[12]);state.ba=Eigen::Vector3d(a[13],a[14],a[15]);
        state.grav=S2(Eigen::Vector3d(packet.gravity[0],packet.gravity[1],packet.gravity[2]));
        if(packet.hasCovariance){const auto& e=packet.extrinsic;
            state.offset_T_L_I=Eigen::Vector3d(e[0],e[1],e[2]);
            state.offset_R_L_I=SO3(Eigen::Quaterniond(e[6],e[3],e[4],e[5]).normalized().toRotationMatrix());
        }
        return state;
    }
    bool poll_ba_feedback(){
        if(lvi_ba_feedback::directory().empty())return false;
        try{
            // A BA transaction changes map geometry deliberately. Only admit
            // its exact acknowledged revision, before any next exposure enters.
            // Unrelated map changes still trip the existing fail-closed gate.
            if(ba_applied_>ba_revision_applied_){
                std::ifstream f(lvi_ba_feedback::directory()+"/visual.ack");
                uint64_t run=0,seq=0,map=0;int64_t stamp=0,oldRevision=-1,newRevision=-1;
                std::string phase,tag;
                if(!(f>>run>>seq>>stamp>>phase>>tag>>map>>oldRevision>>newRevision))return true;
                if(run!=ba_run_||seq!=ba_applied_)return true;
                if(stamp!=ba_packet_.stamp||phase!="applied"||tag!="map_revision"||
                   map!=ba_packet_.map||newRevision!=oldRevision+1||m5_map_fault_||
                   get_parameter("lvi_m5.expected_map_id").as_int()!=static_cast<int64_t>(map)||
                   get_parameter("lvi_m5.expected_map_change").as_int()!=oldRevision||
                   (m5_map_bound_ && (m5_map_id_!=static_cast<int64_t>(map)||m5_map_change_!=oldRevision)))
                    throw std::runtime_error("unauthorized_BA_map_revision_transition");
                auto updated=set_parameters_atomically({rclcpp::Parameter("lvi_m5.expected_map_change",newRevision)});
                if(!updated.successful)throw std::runtime_error("BA_map_revision_parameter_rejected");
                m5_map_bound_=true;m5_map_id_=static_cast<int64_t>(map);m5_map_change_=newRevision;
                if(ba_packet_.hasPointMeta){
                    lvi_ba_feedback::readPointState(ba_packet_,ba_point_covariances_,ba_bad_points_);
                    std::ofstream audit(lvi_ba_feedback::directory()+"/filter_point_sync.csv",std::ios::app);audit<<ba_packet_.seq<<','<<ba_packet_.stamp<<','<<ba_point_covariances_.size()<<','<<ba_bad_points_.size()<<'\n';
                }
                ba_revision_applied_=ba_applied_;
                lvi_ba_feedback::ack("filter_map",ba_packet_,"applied","revision "+std::to_string(newRevision));
                return true;
            }
            if(!ba_prepared_){
                if(ba_packet_.seq<=ba_applied_){
                    lvi_ba_feedback::Packet next;
                    if(!lvi_ba_feedback::read(next,ba_applied_)||next.seq<=ba_applied_)return false;
                    ba_packet_=std::move(next);
                }
                if((ba_run_ && ba_run_!=ba_packet_.run)||ba_packet_.seq!=ba_applied_+1 ||
                   !lvi_depth_only_posterior() || !raw_joint_mode_ || !exposure_framed_)
                    throw std::runtime_error("feedback_requires_depth_only_exposure_owner");
                if(std::llabs(lvi_unified_dense_last_commit_ns-ba_packet_.stamp)>2000 ||
                   std::llabs(lvi_local_depth_ready_stamp-ba_packet_.readyStamp)>2000 ||
                   !lvi_ba_feedback::same(baState(kf.get_x()),ba_packet_.before))
                    throw std::runtime_error("stale_filter_state_or_epoch");
                if(ba_packet_.delayed){
                    std::ifstream geometry(lvi_ba_feedback::directory()+"/proposed_geometry");
                    uint64_t run=0,seq=0,map=0;int64_t tip=0,revision=0;size_t count=0;
                    if(!(geometry>>run>>seq>>tip>>map>>revision>>count)||run!=ba_packet_.run||seq!=ba_packet_.seq)return true;
                    if(tip!=ba_packet_.stamp||map!=ba_packet_.map||revision!=get_parameter("lvi_m5.expected_map_change").as_int()||count>1000000)throw std::runtime_error("invalid_replay_geometry_revision");
                    std::map<uint64_t,Eigen::Vector3d> positions;
                    for(size_t i=0;i<count;++i){uint64_t id;double x,y,z;if(!(geometry>>id>>x>>y>>z)||!positions.emplace(id,Eigen::Vector3d(x,y,z)).second)throw std::runtime_error("invalid_replay_geometry");}
                    const auto snapshot=lvi_replay_audit.journal.snapshot(ba_packet_.anchorStamp);
                    if(!lvi_replay_audit.journal.current(snapshot)||!snapshot.anchor||
                       !lvi_ba_feedback::same(baState(snapshot.anchor->posterior),ba_packet_.anchorBefore)||
                       std::llabs((snapshot.tail.empty()?snapshot.anchor->stamp:snapshot.tail.back()->stamp)-ba_packet_.stamp)>2000)
                        throw std::runtime_error("stale_delayed_anchor_or_tip");
                    const auto t0=std::chrono::steady_clock::now();
                    const auto anchor=baCorrectedState(snapshot.anchor->posterior,ba_packet_);
                    lvi_replay::Cov C=Eigen::Map<const Eigen::Matrix<double,23,23,Eigen::RowMajor>>(ba_packet_.covariance.data());
                    const auto result=lvi_replay::replay(snapshot,anchor,C,[&](lvi_m2b0::Batch& batch){
                        auto& obs=batch.tracks;obs.erase(std::remove_if(obs.begin(),obs.end(),[&](lvi_m2b0::Observation& o){
                            if(o.is_line)throw std::runtime_error("async_line_replay_not_enabled");
                            auto it=positions.find(o.mp_id);if(it==positions.end())return true;o.pw_odom=it->second;return false;
                        }),obs.end());
                    },NUM_MAX_ITERATIONS);
                    if(!lvi_replay_audit.journal.current(snapshot))throw std::runtime_error("replay_tip_moved");
                    ba_packet_.after=baState(result.state);
                    for(int i=0;i<3;++i){ba_packet_.gravity[i]=result.state.grav[i];ba_packet_.extrinsic[i]=result.state.offset_T_L_I[i];}
                    Eigen::Quaterniond q(result.state.offset_R_L_I.toRotationMatrix());ba_packet_.extrinsic[3]=q.x();ba_packet_.extrinsic[4]=q.y();ba_packet_.extrinsic[5]=q.z();ba_packet_.extrinsic[6]=q.w();
                    for(int i=0;i<23;++i)for(int j=0;j<23;++j)ba_packet_.covariance[i*23+j]=result.covariance(i,j);
                    const auto path=lvi_ba_feedback::directory()+"/replayed";
                    {std::ofstream f(path+".tmp");f<<std::setprecision(17)<<ba_packet_.run<<' '<<ba_packet_.seq<<' '<<ba_packet_.stamp<<'\n';
                    for(auto v:ba_packet_.after)f<<v<<' ';for(auto v:ba_packet_.gravity)f<<v<<' ';for(auto v:ba_packet_.extrinsic)f<<v<<' ';for(auto v:ba_packet_.covariance)f<<v<<' ';f<<'\n';}
                    if(std::rename((path+".tmp").c_str(),path.c_str()))throw std::runtime_error("replayed_publish_failed");
                    std::ofstream audit(lvi_ba_feedback::directory()+"/delayed_replay.csv",std::ios::app);audit<<ba_packet_.seq<<','<<ba_packet_.anchorStamp<<','<<ba_packet_.stamp<<','<<snapshot.tail.size()<<','<<result.prediction_count<<','<<result.visual_count<<','<<result.accepted_observations<<','<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count()<<'\n';
                }
                const Eigen::Vector3d baGravity(ba_packet_.gravity[0],ba_packet_.gravity[1],ba_packet_.gravity[2]);
                if(baGravity.norm()<9 || baGravity.norm()>11)
                    throw std::runtime_error("invalid_fixed_BA_gravity");
                // Validate and prepare both state and covariance before commit.
                const auto beforeState=kf.get_x();
                if(ba_packet_.hasCovariance){
                    const auto& bs=ba_packet_.beforeShared;
                    Eigen::Vector3d bg(bs[0],bs[1],bs[2]),bt(bs[3],bs[4],bs[5]);
                    Eigen::Quaterniond bq(bs[9],bs[6],bs[7],bs[8]);
                    Eigen::Vector3d oldg(beforeState.grav[0],beforeState.grav[1],beforeState.grav[2]);
                    if((oldg-bg).norm()>1e-7||(beforeState.offset_T_L_I-bt).norm()>1e-7||
                       (beforeState.offset_R_L_I.toRotationMatrix()-bq.toRotationMatrix()).norm()>1e-7)
                        throw std::runtime_error("stale_BA_shared_state");
                    ba_covariance_={};ba_covariance_.before=kf.get_P();
                    ba_covariance_.minBefore=lvi_ba_covariance::checkedMinimum(ba_covariance_.before);
                    ba_covariance_.after=Eigen::Map<const Eigen::Matrix<double,23,23,Eigen::RowMajor>>(ba_packet_.covariance.data());
                    ba_covariance_.minAfter=lvi_ba_covariance::checkedMinimum(ba_covariance_.after);
                    ba_covariance_.jacobian=Eigen::MatrixXd::Identity(23,23);
                    Eigen::Matrix<double,23,1> dx;beforeState.boxminus(dx,baCorrectedState(beforeState,ba_packet_));ba_covariance_.displacement=dx;
                }else ba_covariance_=lvi_ba_covariance::recenter(beforeState,
                    baCorrectedState(beforeState,ba_packet_),kf.get_P());
                ba_run_=ba_packet_.run;ba_prepared_=true;
                lvi_ba_feedback::ack("filter",ba_packet_,"prepared");
            }
            if(!lvi_ba_feedback::committed(ba_packet_))return true;
            auto state=kf.get_x();
            if(!lvi_ba_feedback::same(baState(state),ba_packet_.before))
                throw std::runtime_error("filter_moved_during_feedback_barrier");
            const auto before=state;const auto& a=ba_packet_.after;
            if((kf.get_P()-ba_covariance_.before).norm()!=0)
                throw std::runtime_error("covariance_moved_during_feedback_barrier");
            state=baCorrectedState(state,ba_packet_);
            Eigen::Matrix<double,state_ikfom::DOF,state_ikfom::DOF> correctedP=ba_covariance_.after;
            kf.change_x(state);kf.change_P(correctedP);state_point=state;
            lvi_replay_audit.reset(state,correctedP);
            if((kf.get_P()-correctedP).norm()!=0)
                throw std::runtime_error("BA_covariance_application_mismatch");
            lvi_ba_covariance::log(lvi_ba_feedback::directory(),ba_packet_.seq,ba_packet_.stamp,ba_covariance_);
            {std::ofstream f(lvi_ba_feedback::directory()+"/covariance_policy.csv",std::ios::app);
             f<<ba_packet_.seq<<','<<ba_packet_.stamp<<','<<(ba_packet_.hasCovariance?"BA_JOINT_MARGINAL_23":"CONSERVATIVE_RECENTER")<<'\n';}
            geoQuat.x=a[3];geoQuat.y=a[4];geoQuat.z=a[5];geoQuat.w=a[6];
            p_imu->LviApplyBaState(state);
            const Eigen::Matrix3d correction=state.rot.toRotationMatrix()*before.rot.toRotationMatrix().transpose();
            const Eigen::Vector3d shift=state.pos-correction*before.pos;
            {
                std::lock_guard<std::mutex> guard(lvi_local_scan_mutex);
                // Local-rigid correction of the three exposure pose labels;
                // already deskewed local points are not re-estimated here.
                for(auto& scan:lvi_local_scans){
                    auto adjusted=std::make_shared<LocalDepthScan>(*scan);
                    const Eigen::Matrix3d R_WB=scan->R_WL*before.offset_R_L_I.toRotationMatrix().transpose();
                    adjusted->R_WL=correction*R_WB*state.offset_R_L_I.toRotationMatrix();
                    adjusted->t_WL=correction*(scan->t_WL+R_WB*(state.offset_T_L_I-before.offset_T_L_I))+shift;
                    scan=adjusted;
                }
                lvi_static_init_window.clear();
            }
            joint_prepared_.clear();
            lvi_c2c3_on_commit();
            // Explicit second publication at the SAME exposure. Original
            // states.csv remains immutable input provenance; feedback is logged
            // separately and the controller records the final applied state.
            nav_msgs::msg::Odometry corrected=odomAftMapped;
            corrected.header.stamp=rclcpp::Time(ba_packet_.stamp);
            corrected.child_frame_id="body_ba_feedback";
            set_posestamp(corrected.pose);
            corrected.twist.twist.linear.x=state.vel.x();
            corrected.twist.twist.linear.y=state.vel.y();
            corrected.twist.twist.linear.z=state.vel.z();
            pubOdomAftMapped_->publish(corrected);
            std::ofstream trace(lvi_ba_feedback::directory()+"/filter_applied.csv",std::ios::app);
            trace<<std::setprecision(17)<<ba_packet_.run<<','<<ba_packet_.seq<<','<<ba_packet_.stamp;
            for(double x:a)trace<<','<<x;
            trace<<','<<(state.pos-before.pos).norm()<<','
                 <<Eigen::AngleAxisd(correction).angle()<<",retain_covariance_no_second_measurement\n";trace.flush();
            ba_applied_=ba_packet_.seq;ba_prepared_=false;
            lvi_ba_feedback::ack("filter",ba_packet_,"applied");
            RCLCPP_INFO(get_logger(),"[LVI-BA-FEEDBACK-FILTER] seq=%lu stamp=%ld",ba_applied_,ba_packet_.stamp);
            return true;
        }catch(const std::exception& error){
            lvi_ba_feedback::ack("filter",ba_packet_,"rejected",error.what());
            RCLCPP_FATAL(get_logger(),"BA feedback rejected: %s",error.what());
            rclcpp::shutdown();return true;
        }
    }
    void timer_callback() { process_owner(); }

    void process_owner()
    {
        if(batch_owner_imu){
            std::deque<sensor_msgs::msg::Imu::UniquePtr> batch;
            {
                std::lock_guard<std::mutex> lock(pending_owner_imu_mutex);
                batch.swap(pending_owner_imu);
            }
            for(auto& sample:batch)imu_cbk(std::move(sample));
        }
        if(std::getenv("LVI_BA_BARRIER_DIR")){
            static auto reported=std::chrono::steady_clock::now();
            const auto now=std::chrono::steady_clock::now();
            if(now-reported>std::chrono::milliseconds(50)){
                reported=now;std::ostringstream d;
                d<<"imu="<<lvi_latest_imu_ns.load()<<" posterior="<<lvi_v9c2c1_ns(lidar_end_time)
                 <<" syncing="<<syncing_scan_.exposure_end_ns<<" lidar_buffer="<<lidar_buffer.size()
                 <<" packet="<<(exposure_input_meta.empty()?0:exposure_input_meta.front().first)
                 <<" queued="<<lvi_v9c2c2_queue_.oldestEndNs()<<" visual="<<lvi_v9c2c4_visual_.oldestNs()
                 <<" visual_closed="<<raw_visual_end_ns_<<" parked="<<parked_lidar_;
                lvi_ba_barrier_trace("owner_status",d.str());
            }
        }
        if(poll_ba_feedback())return;
        ++diag_timer_calls;

        const double diag_sched_now = omp_get_wtime();
        if (diag_sched_last_report <= 0.0)
            diag_sched_last_report = diag_sched_now;

        if ((diag_sched_now - diag_sched_last_report) >= 1.0)
        {
            const double dt = diag_sched_now - diag_sched_last_report;
            const double lidar_avg_ms = diag_lidar_cb_calls ?
                diag_lidar_cb_ms_sum / double(diag_lidar_cb_calls) : 0.0;
            const double imu_avg_ms = diag_imu_cb_calls ?
                diag_imu_cb_ms_sum / double(diag_imu_cb_calls) : 0.0;

            const double imu_minus_lidar_end_ms =
                (last_timestamp_imu - lidar_end_time) * 1000.0;

            std::cout << std::fixed << std::setprecision(1)
                      << "[FASTLIO-SCHED]"
                      << " window_s=" << dt
                      << " timer_hz=" << (diag_timer_calls / dt)
                      << " sync_call_hz=" << (diag_sync_calls / dt)
                      << " sync_ok_hz=" << (diag_sync_ok / dt)
                      << " empty_lidar=" << diag_sync_empty_lidar
                      << " empty_imu=" << diag_sync_empty_imu
                      << " wait_imu=" << diag_sync_wait_imu
                      << " lidar_cb_hz=" << (diag_lidar_cb_calls / dt)
                      << " imu_cb_hz=" << (diag_imu_cb_calls / dt)
                      << " lidar_cb_avg_ms=" << lidar_avg_ms
                      << " lidar_cb_max_ms=" << diag_lidar_cb_ms_max
                      << " imu_cb_avg_ms=" << imu_avg_ms
                      << " imu_cb_max_ms=" << diag_imu_cb_ms_max
                      << " lidar_buf=" << lidar_buffer.size()
                      << " imu_buf=" << imu_buffer.size()
                      << " imu_minus_lidar_end_ms=" << imu_minus_lidar_end_ms
                      << std::endl;

            diag_timer_calls = 0;
            diag_sync_calls = 0;
            diag_sync_ok = 0;
            diag_sync_empty_lidar = 0;
            diag_sync_empty_imu = 0;
            diag_sync_wait_imu = 0;
            diag_lidar_cb_calls = 0;
            diag_imu_cb_calls = 0;
            diag_lidar_cb_ms_sum = 0.0;
            diag_imu_cb_ms_sum = 0.0;
            diag_lidar_cb_ms_max = 0.0;
            diag_imu_cb_ms_max = 0.0;
            diag_sched_last_report = diag_sched_now;
        }

        const double diag_timer_start = omp_get_wtime();

        if (parked_lidar_) {
            finish_parked_lidar(diag_timer_start);
            return;
        }

        if(sync_packages(syncing_scan_,raw_visual_end_ns_))
        {
            Measures=std::move(syncing_scan_);
            lidar_end_time=Measures.lidar_end_time;
            // Bound the synced input to original C2C1 raw scan + corrected IMU.
            lvi_v9c2c1_sync(Measures); // LVI_V9C2C1_MEASUREMENT_INPUT_STAGING
            if(lvi_v9c2c2_enabled_){
                const auto beg=lvi_v9c2c1_ns(Measures.lidar_beg_time);
                const auto end=raw_joint_mode_ ? Measures.exposure_end_ns : lvi_v9c2c1_ns(Measures.lidar_end_time);
                if(!lvi_v9c2c2_queue_.enqueue(std::move(Measures),beg,end)){
                    RCLCPP_FATAL(this->get_logger(),"[LVI-V9C2C2] scan packet queue rejected duplicate/reordered/overflow scan");
                    rclcpp::shutdown();return;
                }
            }else{
                lvi_v9c2c2_execute_one(diag_timer_start); // same original LiDAR-only body
            }
        }
        if(lvi_v9c2c2_enabled_){
            MeasureGroup next;
            std::int64_t beg=0,end=0;
            std::uint64_t ticket=0;
            const std::int64_t imu_latest=lvi_c2c3_enabled ?
                lvi_latest_imu_ns.load(std::memory_order_relaxed) : 0;
            // Actual first-post-exposure sample replaces the fixed10ms margin.
            const std::int64_t watermark=imu_latest-lvi_c2c3_lag_ns;
            const auto oldest=lvi_v9c2c2_queue_.oldestEndNs();
            const auto visual_oldest=lvi_v9c2c4_visual_.oldestNs();
            const bool lidar_only=exposure_framed_ && oldest &&
                std::binary_search(lidar_only_ns_.begin(),lidar_only_ns_.end(),oldest);
            const bool wait_for_visual=!lidar_only && (!exposure_framed_ || visual_fusion_ready());
            const bool prepare_first=prepare_early_ && wait_for_visual &&
                (!visual_oldest || visual_oldest>=oldest);
            if(raw_joint_mode_ && wait_for_visual && oldest && oldest<=watermark && !prepare_first){
                const auto now=std::chrono::steady_clock::now();
                const auto visual_end=lvi_v9c2c4_visual_.oldestNs();
                if(!raw_lidar_wait_.expired(oldest,now,raw_joint_wait_) &&
                   (exposure_framed_ ? visual_end!=oldest :
                    (!visual_end || visual_end>watermark)))return;
            }
            const bool has_ready=lvi_c2c3_enabled ?
                lvi_v9c2c2_queue_.popReady(watermark,next,beg,end,ticket):
                lvi_v9c2c2_queue_.pop(next,beg,end,ticket);
            if(has_ready){
                if(lvi_c2c3_enabled && lvi_c2c3_csv_.is_open()){
                    lvi_c2c3_csv_<<ticket<<','<<end<<','<<imu_latest<<','
                        <<lvi_c2c3_lag_ns*1e-6<<','<<(imu_latest-end)*1e-6<<','
                        <<lvi_v9c2c2_queue_.pending()<<','<<m5_writes_<<"\n";
                    if(ticket%25==0)lvi_c2c3_csv_.flush();
                }
                Measures=std::move(next);
                lidar_end_time=Measures.lidar_end_time; // restore packet timestamp
                lvi_v9c2c2_active_ticket_=ticket;
                if (prepare_first) {
                    m4_slot_visuals_.clear();
                    p_imu->LviC2C6SetTargets({{end,0}},end);
                    lvi_v9c2c2_execute_one(diag_timer_start,true);
                    if (parked_lidar_) finish_parked_lidar(diag_timer_start);
                } else {
                    lvi_v9c2c4_before_scan(end,ticket);
                    lvi_v9c2c2_execute_one(diag_timer_start);
                }
            }else if(lvi_v9c2c2_queue_.pending()>0 && (!lvi_c2c3_enabled || lvi_v9c2c2_queue_.oldestEndNs()<=watermark)){
                RCLCPP_FATAL(this->get_logger(),"[LVI-V9C2C2] queue state invalid");
                rclcpp::shutdown();return;
            }else if(raw_joint_mode_ && !oldest && !exposure_framed_){
                raw_visual_timeout(watermark);
            }
        }
    }

    bool visual_fusion_ready() const {
        return lvi_c2c5b_ready_sent_ && m5_enabled_ && !m5_map_fault_ &&
            get_parameter("lvi_m5.enable_state_write").as_bool() &&
            get_parameter("lvi_m5.world_alignment_verified").as_bool() &&
            get_parameter("lvi_m5.expected_map_id").as_int()>=0 &&
            get_parameter("lvi_m5.expected_map_change").as_int()>=0;
    }

    void finish_parked_lidar(double timer_start) {
        using lvi_v9c2c4::Decision;
        const auto end=Measures.exposure_end_ns;
        // Use the recorded callback time, never the time of this timer poll.
        const auto now=std::chrono::steady_clock::now();
        const auto visual=lvi_v9c2c4_visual_.arrival(end);
        const auto decision=visual_fusion_ready()
            ? lvi_v9c2c4::decide(parked_ready_,visual,now,raw_joint_wait_)
            : Decision::lidar;
        if (decision==Decision::wait) return;
        lvi_v9c2c4_before_scan(end,lvi_v9c2c2_active_ticket_,true,decision!=Decision::lidar);
        // A prepared exposure packet always reaches the LiDAR update and commit.
        // A vision-first packet can join that update at the same exposure.
        lvi_v9c2c2_execute_one(timer_start);
    }

    void publish_visual_posterior(std::int64_t stamp) {
        state_point=kf.get_x();
        geoQuat.x=state_point.rot.coeffs()[0];
        geoQuat.y=state_point.rot.coeffs()[1];
        geoQuat.z=state_point.rot.coeffs()[2];
        geoQuat.w=state_point.rot.coeffs()[3];
        publish_odometry(pubOdomAftMapped_,tf_broadcaster_,stamp);
        lvi_c2c3_on_commit();
        RCLCPP_INFO(this->get_logger(),"[LVI-RAW] visual-only timeout update at %lld",
                    static_cast<long long>(stamp));
    }

    void raw_visual_timeout(std::int64_t watermark){
        if (exposure_framed_ && !visual_fusion_ready()) return;
        if(!lvi_c2c5b_ready_sent_ ||
           !get_parameter("lvi_m5.enable_state_write").as_bool() ||
           !get_parameter("lvi_m5.world_alignment_verified").as_bool())return;
        const auto t=lvi_v9c2c4_visual_.oldestNs();
        if(!t || t>watermark || imu_buffer.empty())return;
        // An already received earlier LiDAR must close first, even when its
        // IMU bracket has not passed the LiDAR watermark yet.
        if(!exposure_input_meta.empty() && exposure_input_meta.front().first<=t)return;
        const auto imu_ns=[](const auto& msg){
            return rclcpp::Time(msg->header.stamp).nanoseconds();
        };
        const auto after=std::lower_bound(imu_buffer.begin(),imu_buffer.end(),t,
            [&imu_ns](const auto& imu,std::int64_t time){return imu_ns(imu)<time;});
        if(after==imu_buffer.end())return;
        const auto before=after==imu_buffer.begin()?p_imu->LviLastIntegratedImu():*std::prev(after);
        const auto now=std::chrono::steady_clock::now();
        // The unframed visual-only path has no parked exposure scan.
        if(!raw_visual_wait_.expired(t,now,raw_joint_wait_))return;

        const auto previous_end=lidar_end_time;
        raw_visual_only_=true;
        auto restore=lvi_v9c2c2::atExit([this,previous_end]{
            raw_visual_only_=false;
            lidar_end_time=previous_end;
        });
        lvi_v9c2c4_before_scan(t,lvi_v9c2c2_active_ticket_);
        if(m4_slot_visuals_.empty())return;
        if(!before || imu_ns(before)>t){
            RCLCPP_WARN(this->get_logger(),"[LVI-RAW] visual timeout before retained IMU");
            return;
        }

        MeasureGroup visual;
        visual.lidar_beg_time=static_cast<double>(t)*1e-9;
        visual.lidar_end_time=visual.lidar_beg_time;
        visual.imu.assign(imu_buffer.begin(),after);
        const auto after_ns=imu_ns(*after);
        if(after_ns==t){
            visual.imu.push_back(*after);
            imu_buffer.erase(imu_buffer.begin(),std::next(after));
        }else{
            // Exposure can fall between the previous integrated IMU and the
            // first buffered sample. Leave the later real sample for LiDAR.
            auto boundary=std::make_shared<sensor_msgs::msg::Imu>(*before);
            const double fraction=static_cast<double>(t-imu_ns(before))/(after_ns-imu_ns(before));
            auto interpolate=[fraction](auto& value,const auto& next){
                value.x+=fraction*(next.x-value.x);
                value.y+=fraction*(next.y-value.y);
                value.z+=fraction*(next.z-value.z);
            };
            interpolate(boundary->angular_velocity,(*after)->angular_velocity);
            interpolate(boundary->linear_acceleration,(*after)->linear_acceleration);
            boundary->header.stamp=rclcpp::Time(t);
            visual.imu.push_back(std::move(boundary));
            imu_buffer.erase(imu_buffer.begin(),after);
        }
        const auto writes=m5_writes_;
        p_imu->Process(visual,kf,feats_undistort);
        raw_visual_end_ns_=t; // propagation also advances the sole filter
        lidar_end_time=visual.lidar_end_time;
        lvi_c2c6_after_imu();
        if(writes==m5_writes_)return;

        publish_visual_posterior(t);
    }

    // V9-C2C4: admission is executed on the SAME exclusive LiDAR timer thread,
    // BEFORE p_imu->Process(). It never calls kf.predict()/change_x()/change_P().
    void lvi_v9c2c4_before_scan(std::int64_t scan_end_ns,std::uint64_t ticket,bool exact_only=false,bool allow_visual=true){
        if(joint_mode_){
          m4_slot_visuals_.clear();
          if(lvi_c2c6_enabled_)p_imu->LviC2C6SetTargets({{scan_end_ns,0}},scan_end_ns);
          return;
        }
        if(!lvi_v9c2c4_enabled_)return;
        const auto batch=lvi_v9c2c4_visual_.advance(scan_end_ns);
        if(!batch.valid){
            RCLCPP_ERROR(this->get_logger(),"[LVI-V9C2C4] non-increasing scan end timestamp; visual slots withheld");
            return;
        }
        auto row=[this,scan_end_ns,ticket](const lvi_v9c2c4::Visual& v,const char* gate,
                                           bool bracket,bool imu_ok,double max_gap_ms){
            ++lvi_v9c2c4_logged_;
            if(lvi_v9c2c4_csv_.is_open()){
                lvi_v9c2c4_csv_<<ticket<<','<<scan_end_ns<<','<<v.stamp_ns<<','<<v.frame<<','
                    <<v.recv_ns<<','<<(v.recv_ns-v.stamp_ns)*1e-6<<','
                    <<(scan_end_ns-v.stamp_ns)*1e-6<<','<<v.tracks<<','<<v.lidar_inliers<<','
                    <<bracket<<','<<imu_ok<<','<<max_gap_ms<<','<<v.world<<','<<gate<<",0\n";
                if(lvi_v9c2c4_logged_%30==0)lvi_v9c2c4_csv_.flush();
            }
        };
        // Owner-thread only: retain the *exact* admitted message until IMU
        // propagation exposes its image-time prior in this same scan packet.
        m4_slot_visuals_.clear();
        std::vector<lvi_c2c6::Target> c2c6_targets;
        if(lvi_c2c6_enabled_)
            c2c6_targets.push_back({scan_end_ns,0}); // boundary-equivalence proof
        for(const auto& v:batch.late){
            row(v,"LATE_AFTER_SCAN_CLOSED",false,false,-1.);
            if(m5_enabled_ && v.payload){
                const auto msg=std::static_pointer_cast<const lvi_interfaces::msg::VisualTrackArray>(v.payload);
                lvi_m2b0::Report report;report.result="LATE_AFTER_SCAN_CLOSED";
                m5_record(*msg,v.stamp_ns,report);
            }
        }
        for(const auto& v:batch.ready){
            if (!allow_visual || (exact_only && v.stamp_ns!=scan_end_ns)) {
                const char* reason=allow_visual?"LATE_AFTER_LIDAR_PROPAGATION":"LATE_AFTER_FUSION_DEADLINE";
                row(v,reason,false,false,-1.);
                if (m5_enabled_ && v.payload) {
                    const auto msg=std::static_pointer_cast<const lvi_interfaces::msg::VisualTrackArray>(v.payload);
                    lvi_m2b0::Report report;report.result=reason;
                    m5_record(*msg,v.stamp_ns,report);
                }
                continue;
            }
            const auto a=lvi_v9c2c1_ledger.inspectVisual(v.stamp_ns,v.frame);
            const bool has_candidates=v.lidar_inliers>0 || v.has_line_candidates;
            const char* gate=m5_enabled_?"M5_IMAGE_TIME_CHECK_PENDING":"WORLD_PROVENANCE_UNCERTIFIED";
            if(v.stamp_ns==scan_end_ns)gate="EXACT_LIDAR_TIME_TIE";
            else if(!a.found||!a.has_payload)gate="NO_PAYLOAD_IN_LEDGER";
            else if(!a.imu_bracket)gate="NO_IMU_BRACKET";
            else if(!a.imu_gap_ok)gate="IMU_GAP";
            else if(!has_candidates)gate=lvi_esikf_only_visual_pose()?
                "NO_VISUAL_CANDIDATES":"NO_LIDAR_ORIGIN_INLIERS";
            if(lvi_c2c6_enabled_ && a.found && a.has_payload &&
               a.imu_bracket && a.imu_gap_ok && has_candidates)
            {
                c2c6_targets.push_back({v.stamp_ns,v.frame});
                if((m4_visual_audit_enabled_ || m5_enabled_) && v.payload){
                    auto msg=std::static_pointer_cast<const lvi_interfaces::msg::VisualTrackArray>(v.payload);
                    if(msg)m4_slot_visuals_.push_back({v.stamp_ns,v.frame,msg});
                }
            }
            // A string equal to camera_init is NOT provenance certification.
            // Future update must verify creation pose, Atlas map version and
            // landmark covariance/correlation BEFORE making this gate writeable.
            row(v,gate,a.imu_bracket,a.imu_gap_ok,a.max_imu_gap_ns*1e-6);
        }
        if(lvi_c2c6_enabled_)p_imu->LviC2C6SetTargets(
            std::move(c2c6_targets),scan_end_ns);
        if(ticket%100==0){
            const auto s=lvi_v9c2c4_visual_.stats();
            RCLCPP_INFO(this->get_logger(),
                "[LVI-V9C2C4] ticket=%llu rx=%llu slots=%llu late=%llu duplicates=%llu overflow=%llu pending=%zu admission_writes=0",
                (unsigned long long)ticket,(unsigned long long)s.rx,
                (unsigned long long)s.ready,(unsigned long long)s.late,
                (unsigned long long)s.duplicate,(unsigned long long)s.overflow,s.pending);
            if(lvi_v9c2c4_csv_.is_open())lvi_v9c2c4_csv_.flush();
        }
    }

    void lvi_c2c6_after_imu(){
        const auto& probe=p_imu->LviC2C6GetProbe();
        const auto& samples=probe.samples();
        bool end_found=false;
        double end_pos_err=-1.0, end_cov_err=-1.0;
        for(const auto& s:samples) {
            if(s.is_scan_end){
                end_found=true;
                end_pos_err=(s.state.pos-kf.get_x().pos).norm();
                end_cov_err=(s.covariance-kf.get_P()).norm();
            }
            if(m4_visual_audit_enabled_ && !s.is_scan_end){
                bool paired=false;
                for(const auto& v:m4_slot_visuals_){
                    if(v.stamp_ns==s.target.ns && v.frame==s.target.frame && v.msg){
                        m4_visual_audit(s.state,s.covariance,v.stamp_ns,v.frame,*v.msg);
                        paired=true;
                        break;
                    }
                }
                if(!paired && m4_visual_csv_.is_open())
                    m4_visual_csv_<<lvi_v9c2c2_active_ticket_<<','<<s.target.ns<<','
                        <<s.target.frame<<",0,0,0,0,-1,-1,-1,"
                        <<s.covariance.trace()<<",NO_MATCHING_VISUAL_PAYLOAD,0\n";
            }
            if(lvi_c2c6_csv_.is_open()){
                lvi_c2c6_csv_<<lvi_v9c2c2_active_ticket_<<','<<s.target.ns<<','
                    <<s.target.frame<<','<<lvi_v9c2c1_ns(lidar_end_time)<<','
                    <<(s.is_scan_end?"SCAN_END_BOUNDARY":"IMAGE_TIME_IMU_PRIOR")<<','
                    <<s.covariance.trace()<<','<<s.state.pos.x()<<','
                    <<s.state.pos.y()<<','<<s.state.pos.z()<<','
                    <<(s.is_scan_end?end_pos_err:-1.0)<<','
                    <<(s.is_scan_end?end_cov_err:-1.0)<<",UNVERIFIED,0\n";
            }
        }
        if(m4_visual_audit_enabled_ || m5_enabled_){
            if(m5_enabled_)for(const auto& v:m4_slot_visuals_){
                if(raw_joint_mode_ && !raw_visual_only_ && v.stamp_ns==Measures.exposure_end_ns)continue;
                if(!v.attempted && v.msg){
                    lvi_m2b0::Report report;report.result="NO_EXACT_IMU_BRACKET";
                    m5_record(*v.msg,v.stamp_ns,report);
                }
            }
            if(!raw_joint_mode_)m4_slot_visuals_.clear();
            if(m4_visual_csv_.is_open())m4_visual_csv_.flush();
        }
        ++lvi_c2c6_scans_;
        lvi_c2c6_samples_+=samples.size();
        lvi_c2c6_missing_+=probe.skippedCount();
        if(lvi_c2c6_scans_%50==0){
            RCLCPP_INFO(this->get_logger(),
                "[LVI-C2C6] scans=%llu samples=%llu missing=%llu end_found=%d "
                "end_pos_err_m=%.9f end_P_err=%.9f "
                "checkpoint_writes=0 m5_total_writes=%llu",
                (unsigned long long)lvi_c2c6_scans_,
                (unsigned long long)lvi_c2c6_samples_,
                (unsigned long long)lvi_c2c6_missing_,(int)end_found,
                end_pos_err,end_cov_err,(unsigned long long)m5_writes_);
            if(lvi_c2c6_csv_.is_open())lvi_c2c6_csv_.flush();
        }
    }

    // C2C2: the ONLY entry that touches the authoritative kf for a scan.
    // The original processing body below has been moved intact, not re-implemented.
    void lvi_v9c2c2_execute_one(double diag_timer_start,bool prepare_first=false){
        const bool resume=std::exchange(parked_lidar_,false);
        if(!resume){lvi_first_radar_residual_ready_ns=0;lvi_deskew_begin_ns=lvi_deskew_end_ns=lvi_downsample_begin_ns=lvi_downsample_end_ns=lvi_radar_match_begin_ns=0;}
        lvi_v9c2c2_stage_=resume?"PREPARED":"SCAN_INITIALIZATION_OR_SKIP";
        joint_prepared_.clear();joint_gate_="INITIALIZING_OR_SKIPPED";joint_written_=false;joint_min_eig_=0;
        joint_preflight_={};
        auto joint_finish=lvi_v9c2c2::atExit([this]{
          joint_measurement_append=nullptr;
          prepared_lidar_model=nullptr;
          if(joint_mode_ && joint_csv_){
            const auto packet=std::static_pointer_cast<const lvi_interfaces::msg::ExposurePointCloud>(Measures.exposure_packet);
            joint_csv_<<Measures.exposure_end_ns<<','<<lvi_v9c2c2_active_ticket_<<','
              <<(packet?packet->visual.tracking_frame_id:0)<<','<<joint_prepared_.last_rows<<','
              <<joint_prepared_.append_calls<<','<<joint_written_<<','<<joint_min_eig_<<','<<joint_gate_<<'\n';
            joint_csv_.flush();
          }
        });
        lvi_v9c2c2_map_committed_=false;
        if (!resume) {
            lvi_v9c2c2_lease_ok_=false;
            lvi_v9c2c2_raw_points_=0;lvi_v9c2c2_predeskew_points_=0;
        }
        const double c2c2_start=omp_get_wtime();
        const auto profile_start_ns=joint_profile_.is_open()
            ? rclcpp::Clock(RCL_SYSTEM_TIME).now().nanoseconds() : 0;
        auto finished=lvi_v9c2c2::atExit([this,c2c2_start](){
            if(!lvi_v9c2c2_enabled_ || parked_lidar_)return;
            ++lvi_v9c2c2_completed_;
            if(lvi_v9c2c2_csv_.is_open()){
                lvi_v9c2c2_csv_<<lvi_v9c2c2_active_ticket_<<','
                  <<lvi_v9c2c1_ns(Measures.lidar_beg_time)<<','
                  <<lvi_v9c2c1_ns(Measures.lidar_end_time)<<','
                  <<lvi_v9c2c2_raw_points_<<','
                  <<lvi_v9c2c2_predeskew_points_<<','
                  <<Measures.imu.size()<<','<<lvi_v9c2c2_lease_ok_<<','
                  <<lvi_v9c2c2_stage_<<','<<lvi_v9c2c2_map_committed_<<','
                  <<(ikdtree.Root_Node?ikdtree.validnum():0)<<','<<kf.get_P().trace()<<','
                  <<(omp_get_wtime()-c2c2_start)*1000.0<<','
                  <<lvi_v9c2c2_queue_.pending()<<','<<m5_writes_<<"\n";
                if(lvi_v9c2c2_completed_%25==0)lvi_v9c2c2_csv_.flush();
            }
            if(lvi_v9c2c2_completed_%100==0)
                std::cout<<"[LVI-V9C2C2] owned_scans="<<lvi_v9c2c2_completed_
                  <<" committed="<<lvi_v9c2c_owner.commits()
                  <<" queued="<<lvi_v9c2c2_queue_.pending()
                  <<" live_visual_writes="<<m5_writes_<<std::endl;
        });
            if (flg_first_scan)
            {
                first_lidar_time = Measures.lidar_beg_time;
                p_imu->first_lidar_time = first_lidar_time;
                flg_first_scan = false;
                return;
            }

            double t0=c2c2_start,t1=c2c2_start,t3,t5;
            double imu_start=c2c2_start,map_start=c2c2_start;
            if (!resume) {
            match_time = 0;
            kdtree_search_time = 0.0;
            solve_time = 0;
            solve_const_H_time = 0;
            t0 = omp_get_wtime();

            if(lvi_v9c2c2_enabled_){
                lvi_v9c2c1::Scan lease;
                lvi_v9c2c2_lease_ok_=lvi_v9c2c1_ledger.acquireForUpdate(
                    lvi_v9c2c1_ns(Measures.lidar_beg_time),
                    lvi_v9c2c1_ns(Measures.lidar_end_time),
                    Measures.lidar.get(),lease);
                if(!lvi_v9c2c2_lease_ok_){
                    lvi_v9c2c2_stage_="INPUT_LEASE_REJECT";
                    RCLCPP_FATAL(this->get_logger(),"[LVI-V9C2C2] pre-update raw scan lease rejected; stopping node");
                    rclcpp::shutdown();return;
                }
                lvi_v9c2c2_stage_="IMU_PROPAGATION";
                lvi_v9c2c2_raw_points_=lease.raw_points;
                lvi_v9c2c2_predeskew_points_=lease.pre_points;
            }
            imu_start=omp_get_wtime();
            lvi_deskew_begin_ns=lvi_joint::Prepared::wallNs();
            p_imu->Process(Measures, kf, feats_undistort);
            lvi_deskew_end_ns=lvi_joint::Prepared::wallNs();
            if(lvi_c2c6_enabled_)lvi_c2c6_after_imu(); // PRE-LiDAR state only
            state_point = kf.get_x();
            pos_lid = state_point.pos + state_point.rot * state_point.offset_T_L_I;
            if(semantic_enabled_ && !filter_semantic_lidar()){
                lvi_v9c2c2_stage_="SEMANTIC_MASK_SKIP";
                return;
            }

            if (feats_undistort->empty() || (feats_undistort == NULL))
            {
                RCLCPP_WARN(this->get_logger(), "No point, skip this scan!\n");
                return;
            }

            const char* deskew_capture_dir=std::getenv("LVI_LINE_DESKEW_CAPTURE_DIR");
            const char* deskew_capture_end=std::getenv("LVI_LINE_DESKEW_CAPTURE_END_NS");
            if(deskew_capture_dir && deskew_capture_end){
                const auto end_ns=std::strtoll(deskew_capture_end,nullptr,10);
                const auto stamp=Measures.exposure_end_ns;
                if(stamp>0 && stamp<=end_ns && end_ns-stamp<=250000000){
                    const std::string path=std::string(deskew_capture_dir)+"/"+std::to_string(stamp)+".xyz-f32";
                    std::vector<float> xyz;
                    xyz.reserve(feats_undistort->size()*3);
                    for(const auto& point:*feats_undistort){
                        xyz.push_back(point.x);
                        xyz.push_back(point.y);
                        xyz.push_back(point.z);
                    }
                    const auto temporary=path+".tmp";
                    std::ofstream file(temporary,std::ios::binary);
                    file.write(reinterpret_cast<const char*>(xyz.data()),xyz.size()*sizeof(float));
                    file.close();
                    if(!file || std::rename(temporary.c_str(),path.c_str())!=0)
                        RCLCPP_WARN(get_logger(),"[LINE-DESKEW-CAPTURE] unable to write %s",path.c_str());
                }
            }

            if (line_cloud_pub_ && line_cloud_pub_->get_subscription_count() > 0) {
                sensor_msgs::msg::PointCloud2 cloud;
                pcl::toROSMsg(*feats_undistort, cloud);
                cloud.header.stamp = rclcpp::Time(Measures.exposure_end_ns);
                cloud.header.frame_id = "livox_frame";
                line_cloud_pub_->publish(std::move(cloud));
            }

            flg_EKF_inited = (Measures.lidar_beg_time - first_lidar_time) < INIT_TIME ? \
                            false : true;
            map_start=omp_get_wtime();
            /*** Segment the map in lidar FOV ***/
            lasermap_fov_segment();

            /*** downsample the feature points in a scan ***/
            lvi_downsample_begin_ns=lvi_joint::Prepared::wallNs();
            PointCloudXYZI::ConstPtr match_input = feats_undistort;
            if (match_point_stride_ > 1)
            {
                // Keep the deskewed scan intact for depth projection.
                match_scan_->header = feats_undistort->header;
                match_scan_->is_dense = feats_undistort->is_dense;
                const auto point_count = feats_undistort->size();
                match_scan_->resize(1 + (point_count - 1) / match_point_stride_);
                for (std::size_t i = 0; i < match_scan_->size(); ++i)
                    (*match_scan_)[i] = (*feats_undistort)[i * match_point_stride_];
                match_input = match_scan_;
            }
            downSizeFilterSurf.setInputCloud(match_input);
            downSizeFilterSurf.filter(*feats_down_body);
            lvi_downsample_end_ns=lvi_joint::Prepared::wallNs();
            if(semantic_enabled_){
                const auto input=feats_down_body->size();
                const auto removed=remove_semantic_points(*feats_down_body);
                semantic_csv_<<Measures.exposure_end_ns<<','<<input<<','<<removed<<','
                  <<feats_down_body->size()<<",DOWNSAMPLED\n";
                semantic_csv_.flush();
            }
            t1 = omp_get_wtime();
            feats_down_size = feats_down_body->points.size();
            /*** initialize the map kdtree ***/
            if(ikdtree.Root_Node == nullptr)
            {
                RCLCPP_INFO(this->get_logger(), "Initialize the map kdtree");
                if(feats_down_size > 5)
                {
#ifdef LVI_ENABLE_LOOP
                    auto writer = loop_port::writing(Measures.exposure_end_ns);
#endif
                    ikdtree.set_downsample_param(filter_size_map_min);
                    feats_down_world->resize(feats_down_size);
                    for(int i = 0; i < feats_down_size; i++)
                    {
                        pointBodyToWorld(&(feats_down_body->points[i]), &(feats_down_world->points[i]));
                    }
                    ikdtree.Build(feats_down_world->points);
                }
                return;
            }
            int featsFromMapNum = ikdtree.validnum();
            kdtree_size_st = ikdtree.size();
            
            // cout<<"[ mapping ]: In num: "<<feats_undistort->points.size()<<" downsamp "<<feats_down_size<<" Map num: "<<featsFromMapNum<<"effect num:"<<effct_feat_num<<endl;

            /*** ICP and iterated Kalman filter update ***/
            if (feats_down_size < 5)
            {
                RCLCPP_WARN(this->get_logger(), "No point, skip this scan!\n");
                return;
            }
            
            // PCL can return the complete scan when its voxel index overflows.
            // OS0-64 scans may exceed the former 100,000-element scratch limit.
            point_selected_surf.assign(feats_down_size, 1);
            res_last.assign(feats_down_size, -1000.0f);
            normvec->resize(feats_down_size);
            feats_down_world->resize(feats_down_size);

            V3D ext_euler = SO3ToEuler(state_point.offset_R_L_I);
            if(runtime_pos_log)fout_pre<<setw(20)<<Measures.lidar_beg_time - first_lidar_time<<" "<<euler_cur.transpose()<<" "<< state_point.pos.transpose()<<" "<<ext_euler.transpose() << " "<<state_point.offset_T_L_I.transpose()<< " " << state_point.vel.transpose() \
            <<" "<<state_point.bg.transpose()<<" "<<state_point.ba.transpose()<<" "<<state_point.grav<< endl;

            if(0) // If you need to see map point, change to "if(1)"
            {
                PointVector ().swap(ikdtree.PCL_Storage);
                ikdtree.flatten(ikdtree.Root_Node, ikdtree.PCL_Storage, NOT_RECORD);
                featsFromMap->clear();
                featsFromMap->points = ikdtree.PCL_Storage;
            }

            pointSearchInd_surf.resize(feats_down_size);
            Nearest_Points.resize(feats_down_size);
            int  rematch_num = 0;
            bool nearest_search_en = true; //

            if (prepare_first) {
                auto prior=kf.get_x();
                first_lidar_model_.valid=true;
                first_lidar_model_.converge=true;
                h_share_model(prior,first_lidar_model_);
                parked_lidar_=true;
                parked_ready_=std::chrono::steady_clock::now();
                if (joint_profile_.is_open()) {
                    preparation_profile_ << Measures.exposure_end_ns << ',' << profile_start_ns << ','
                        << rclcpp::Clock(RCL_SYSTEM_TIME).now().nanoseconds() << ','
                        << (omp_get_wtime()-c2c2_start)*1000 << ',' << match_time*1000 << '\n';
                }
                return;
            }
            }
            
            /*** iterated state estimation ***/
            double t_update_start = omp_get_wtime();
            double solve_H_time = 0;
            if(lvi_v9c2c2_enabled_)lvi_v9c2c2_stage_="LIDAR_UPDATE";
            if(lvi_replay_audit.enabled)lvi_replay_audit.journal.visual(lvi_replay::Visual{});
            if(joint_mode_)prepare_joint();
            if(raw_joint_mode_){
                joint_prepared_.clear();
                joint_measurement_append=nullptr;
                joint_gate_="NO_EXACT_TIME_VISUAL";
                const auto end_ns=Measures.exposure_end_ns;
                for(const auto& slot:m4_slot_visuals_){
                    if(slot.stamp_ns!=end_ns)continue;
                    prepare_joint_observation(*slot.msg,end_ns);
                    break;
                }
            }
            auto joint_prior_x=kf.get_x();auto joint_prior_P=kf.get_P();
            if (resume) prepared_lidar_model=&first_lidar_model_;
            const double match_before_filter=match_time, jacobian_before_filter=solve_time;
            const double filter_start=omp_get_wtime();
            lvi_lidar_filter_rows=0;
            if(!lvi_v9c2c_apply_lidar(lidar_end_time,solve_H_time)){
                RCLCPP_FATAL(this->get_logger(),"[LVI-V9C2C] LiDAR transaction violation; stopping node");
                rclcpp::shutdown();return;
            } // LVI_V9C2C0_SINGLE_WRITER_TRANSACTION
            const double filter_end=omp_get_wtime();
            if(joint_mode_ || raw_joint_mode_) {
              const auto post=kf.get_P();
              Eigen::SelfAdjointEigenSolver<LviV9c1Cov> eig((post+post.transpose())*.5);
              const auto dx=(kf.get_x().pos-joint_prior_x.pos).norm();
              const auto da=(kf.get_x().rot.toRotationMatrix()-joint_prior_x.rot.toRotationMatrix()).norm();
              const auto ext=(kf.get_x().offset_T_L_I-joint_prior_x.offset_T_L_I).norm()+
                (kf.get_x().offset_R_L_I.toRotationMatrix()-joint_prior_x.offset_R_L_I.toRotationMatrix()).norm();
              joint_min_eig_=eig.info()==Eigen::Success?eig.eigenvalues().minCoeff():-1;
              if(joint_prepared_.failed || !post.allFinite() || joint_min_eig_<-1e-9 ||
                 dx>.5 || da>.3 || ext>1e-9){
                kf.change_x(joint_prior_x);kf.change_P(joint_prior_P);
                joint_gate_="INVALID_JOINT_POSTERIOR_STOP";
                RCLCPP_FATAL(get_logger(),"[JOINT] invalid posterior; rolled back and stopped before map commit");
                rclcpp::shutdown();return;
              }
              if(!joint_prepared_.selected.empty() && joint_prepared_.append_calls==0)joint_gate_="NO_EFFECTIVE_LIDAR_ROWS";
              if(!joint_prepared_.selected.empty() && joint_prepared_.append_calls>0 && joint_prepared_.last_rows>0){
                joint_written_=true;joint_gate_="JOINT_UPDATED";++m5_writes_;
              }
            }
            if(lvi_replay_audit.enabled && lvi_depth_only_posterior())lvi_replay_audit.checkpoint(Measures.exposure_end_ns,kf.get_x(),kf.get_P(),lvi_lidar_filter_rows,NUM_MAX_ITERATIONS);
            lvi_history::history.committed(Measures.exposure_end_ns,joint_prepared_,joint_written_);
            if(residual_source_csv_.is_open()){
                const auto lines=joint_written_ ? std::count_if(joint_prepared_.selected.begin(),
                    joint_prepared_.selected.end(),[](const auto& e){return e.observation.is_line;}) : 0;
                const auto points=joint_written_ ? joint_prepared_.selected.size()-lines : 0;
                residual_source_csv_<<Measures.exposure_end_ns<<','<<lvi_lidar_filter_rows<<','<<points<<','<<lines<<','
                    <<(kf.get_x().pos-joint_prior_x.pos).norm()<<','<<(kf.get_P()-joint_prior_P).norm()<<','
                    <<lvi_depth_only_posterior()<<','<<lvi_first_radar_residual_ready_ns<<','<<joint_prepared_.first_point_ready_ns<<','<<joint_prepared_.first_line_ready_ns<<','<<joint_prepared_.first_append_ns<<','<<lvi_deskew_begin_ns<<','<<lvi_deskew_end_ns<<','<<lvi_downsample_begin_ns<<','<<lvi_downsample_end_ns<<','<<lvi_radar_match_begin_ns<<','<<lvi_cloud_callback_wall[Measures.exposure_end_ns]<<'\n';
                residual_source_csv_.flush();
            }
            // Read-only stage/observation audit: no estimator state or selection changes.
            if(const char* dir=std::getenv("LVI_STAGE_DIAG_DIR")){
                const char* lo=std::getenv("LVI_STAGE_DIAG_START_NS");const char* hi=std::getenv("LVI_STAGE_DIAG_END_NS");
                const auto stamp=Measures.exposure_end_ns;
                if(lo&&hi&&stamp>=std::stoll(lo)&&stamp<=std::stoll(hi)){
                    const auto post=kf.get_x();const auto postP=kf.get_P();
                    std::ofstream states(std::string(dir)+"/filter_stages.csv",std::ios::app);states<<std::setprecision(17);
                    auto write=[&](const char* stage,const state_ikfom& x,const LviV9c1Cov& P){
                        Eigen::Quaterniond q(x.rot.toRotationMatrix());states<<stamp<<','<<stage<<','<<joint_gate_<<','<<joint_prepared_.selected.size();
                        for(int j=0;j<3;++j)states<<','<<x.pos[j];states<<','<<q.x()<<','<<q.y()<<','<<q.z()<<','<<q.w();
                        for(int j=0;j<3;++j)states<<','<<x.vel[j];for(int j=0;j<3;++j)states<<','<<x.bg[j];for(int j=0;j<3;++j)states<<','<<x.ba[j];for(int j=0;j<3;++j)states<<','<<x.grav[j];
                        for(int j=0;j<23;++j)states<<','<<P(j,j);states<<'\n';};
                    write("prior",joint_prior_x,joint_prior_P);write("post",post,postP);
                    std::ofstream fullP(std::string(dir)+"/filter_prior_cov.csv",std::ios::app);fullP<<std::setprecision(17)<<stamp;
                    for(int i=0;i<23;++i)for(int j=0;j<23;++j)fullP<<','<<joint_prior_P(i,j);fullP<<'\n';

                    std::ofstream points(std::string(dir)+"/selected_points.csv",std::ios::app);points<<std::setprecision(17);
                    for(const auto& selected:joint_prepared_.selected){
                        const auto& o=selected.observation;if(o.is_line)continue;
                        lvi_m2b0::Linearized pre,after;if(!lvi_m2b0::linearize(joint_prior_x,joint_prepared_.camera,o,joint_prepared_.options,pre)||!lvi_m2b0::linearize(post,joint_prepared_.camera,o,joint_prepared_.options,after))continue;
                        Eigen::Matrix2d S=pre.H*joint_prior_P*pre.H.transpose()+pre.R;const double nis=pre.residual.dot(S.ldlt().solve(pre.residual));
                        const Eigen::Matrix2d effectiveR=selected.L*selected.L.transpose();const double weight=pre.R.trace()/effectiveR.trace();
                        const double priorCost=pre.residual.dot(effectiveR.ldlt().solve(pre.residual)),postCost=after.residual.dot(effectiveR.ldlt().solve(after.residual));
                        points<<stamp<<','<<o.mp_id<<','<<o.frame_id<<','<<o.octave<<','<<o.sigma_px;
                        for(int j=0;j<3;++j)points<<','<<o.pw_odom[j];for(int j=0;j<2;++j)points<<','<<o.uv_undist[j];
                        for(int j=0;j<2;++j)points<<','<<pre.residual[j];for(int j=0;j<2;++j)points<<','<<after.residual[j];
                        points<<','<<nis<<','<<weight<<','<<effectiveR(0,0)<<','<<effectiveR(0,1)<<','<<effectiveR(1,1)<<','<<priorCost<<','<<postCost<<'\n';
                    }
                }
            }
            state_point = kf.get_x();
            // Functional output state: retained independently of removed diagnostics.
            euler_cur = SO3ToEuler(state_point.rot);
            pos_lid = state_point.pos + state_point.rot * state_point.offset_T_L_I;
            geoQuat.x = state_point.rot.coeffs()[0];
            geoQuat.y = state_point.rot.coeffs()[1];
            geoQuat.z = state_point.rot.coeffs()[2];
            geoQuat.w = state_point.rot.coeffs()[3];

            double t_update_end = omp_get_wtime();

            if(lvi_lidar_latency_csv.is_open()){
                lvi_lidar_latency_csv<<"LIDAR,"<<lvi_v9c2c1_ns(lidar_end_time)<<','
                    <<lvi_v9c2c2_active_ticket_<<','
                    <<rclcpp::Clock(RCL_SYSTEM_TIME).now().nanoseconds()<<'\n';
                if(lvi_v9c2c2_active_ticket_%40==0)lvi_lidar_latency_csv.flush();
            }
            /******* Publish odometry *******/
            if (profile_start_ns) {
                const auto line_constraints=joint_written_ ? std::count_if(joint_prepared_.selected.begin(),
                    joint_prepared_.selected.end(),[](const auto& entry){return entry.observation.is_line;}) : 0;
                const auto point_constraints=joint_written_ ? joint_prepared_.selected.size()-line_constraints : 0;
                joint_profile_ << Measures.exposure_end_ns << ',' << profile_start_ns << ','
                    << (map_start-imu_start)*1000 << ',' << (t_update_start-map_start)*1000 << ','
                    << (filter_start-t_update_start)*1000 << ',' << (match_time-match_before_filter)*1000 << ','
                    << (solve_time-jacobian_before_filter)*1000 << ','
                    << (filter_end-filter_start-(match_time-match_before_filter)-(solve_time-jacobian_before_filter))*1000 << ','
                    << (t_update_end-filter_end)*1000 << ',' << (t_update_end-c2c2_start)*1000 << ','
                    << feats_down_size << ',' << joint_prepared_.append_calls << ',' << joint_written_ << ','
                    << line_constraints << ',' << point_constraints << ','
                    << joint_gate_ << ',' << joint_preflight_.result << ','
                    << joint_preflight_.input << ',' << joint_preflight_.accepted << ',' << joint_preflight_.rejected << ','
                    << joint_preflight_.duplicate_ids << ',' << joint_preflight_.invalid_projection << ',' << joint_preflight_.invalid_innovation << ','
                    << joint_preflight_.rejected_nis_only << ',' << joint_preflight_.rejected_pixel_only << ',' << joint_preflight_.rejected_nis_and_pixel << ','
                    << joint_preflight_.pixel_rmse << ',' << joint_preflight_.dx_position_m << ',' << joint_preflight_.dx_rotation_rad << '\n';
            }
            if(joint_written_){
                if(const char* dir=std::getenv("LVI_DEPTH_STAGE_DIR")){
                    static std::ofstream accepted(std::string(dir)+"/accepted_landmarks.csv");
                    static bool header=false;
                    if(!header){accepted<<"stamp_ns,type,landmark_id\n";header=true;}
                    for(const auto& entry:joint_prepared_.selected){
                        const auto& o=entry.observation;
                        accepted<<Measures.exposure_end_ns<<','<<(o.is_line?"line":"point")<<','<<o.mp_id<<'\n';
                    }
                    accepted.flush();
                }
            }
            const double diag_odom_t0 = omp_get_wtime();
            // Only same-acquisition-time camera observations are eligible.
            // Delayed observations must be replayed in a future ordered offline pump,
            // not applied to the latest LiDAR-time kf.
            state_point = kf.get_x();
            publish_odometry(pubOdomAftMapped_,tf_broadcaster_,raw_joint_mode_?Measures.exposure_end_ns:0);
            lvi_c2c3_on_commit(); // publish next prediction before map insertion
            const auto prediction_done_ns=lvi_pipeline_wall_ns();
            const double diag_odom_pub_ms = (omp_get_wtime() - diag_odom_t0) * 1000.0;

            /*** add the feature points to map kdtree ***/
            t3 = omp_get_wtime();
            if(lvi_v9c2c2_enabled_)lvi_v9c2c2_stage_="MAP_COMMIT";
            if(!lvi_v9c2c_commit_map(lidar_end_time)){
                RCLCPP_FATAL(this->get_logger(),"[LVI-V9C2C] unpaired map commit; stopping node");
                rclcpp::shutdown();return;
            } // LVI_V9C2C0_SINGLE_WRITER_TRANSACTION
            if(lvi_v9c2c2_enabled_){
                lvi_v9c2c2_stage_="MAP_COMMITTED";
                lvi_v9c2c2_map_committed_=true;
            }
            // LVI_C2C5B_LIO_READY: this stamp is the FIRST eligible dense
            // scan timestamp; earlier scan clouds cannot warm the visual map.
            if(!lvi_c2c5b_ready_sent_ && flg_EKF_inited && ikdtree.validnum()>1000){
                nav_msgs::msg::Odometry ready;
                ready.header.stamp=get_ros_time(lidar_end_time);
                ready.header.frame_id="camera_init";
                ready.child_frame_id="lio_post_map_commit_ready";
                lvi_c2c5b_ready_pub_->publish(ready);
                lvi_c2c5b_ready_sent_=true;
                lvi_unified_dense_on_ready(lidar_end_time); // LVI_UNIFIED_DENSE_V1
                RCLCPP_INFO(this->get_logger(),
                    "[C2C5B-LIO-READY] first_eligible_stamp=%.6f map_points=%d visual_writes=0",
                    lidar_end_time,static_cast<int>(ikdtree.validnum()));
            }
            lvi_unified_depth_on_local_scan();
            if(const char* export_dir=std::getenv("LVI_BA_EXPORT_DIR")){
                static std::ofstream timeline(std::string(export_dir)+"/posterior_map_pipeline.csv");static bool header=false;
                if(!header){timeline<<"stamp_ns,prediction_done_ns,map_cache_done_ns\n";header=true;}
                timeline<<Measures.exposure_end_ns<<','<<prediction_done_ns<<','<<lvi_pipeline_wall_ns()<<'\n';timeline.flush();
            }
            t5 = omp_get_wtime();
            
            /******* Publish points *******/
            if (path_en)                         publish_path(pubPath_);
            double diag_cloud_pub_ms = 0.0;
            if (scan_pub_en)
            {
                const double diag_cloud_t0 = omp_get_wtime();
                publish_frame_world(pubLaserCloudFull_);
                diag_cloud_pub_ms = (omp_get_wtime() - diag_cloud_t0) * 1000.0;
            }
            if (scan_pub_en && scan_body_pub_en) publish_frame_body(pubLaserCloudFull_body_);
            if (effect_pub_en) publish_effect_world(pubLaserCloudEffect_);
            // if (map_pub_en) publish_map(pubLaserCloudMap_);

            static uint64_t diag_full_count = 0;
            ++diag_full_count;
            if ((diag_full_count % 10) == 0)
            {
                std::cout << "[FASTLIO-FULL]"
                          << " core_ms=" << (t5 - t0) * 1000.0
                          << " odom_pub_ms=" << diag_odom_pub_ms
                          << " cloud_pub_ms=" << diag_cloud_pub_ms
                          << " timer_total_ms=" << (omp_get_wtime() - diag_timer_start) * 1000.0
                          << " feats=" << feats_undistort->points.size()
                          << " map_valid=" << ikdtree.validnum()
                          << " match_input=" << downSizeFilterSurf.getInputCloud()->size()
                          << std::endl;
            }

            /*** Debug variables ***/
            if (runtime_pos_log && time_log_counter < MAXN)
            {
                frame_num ++;
                kdtree_size_end = ikdtree.size();
                aver_time_consu = aver_time_consu * (frame_num - 1) / frame_num + (t5 - t0) / frame_num;
                aver_time_icp = aver_time_icp * (frame_num - 1)/frame_num + (t_update_end - t_update_start) / frame_num;
                aver_time_match = aver_time_match * (frame_num - 1)/frame_num + (match_time)/frame_num;
                aver_time_incre = aver_time_incre * (frame_num - 1)/frame_num + (kdtree_incremental_time)/frame_num;
                aver_time_solve = aver_time_solve * (frame_num - 1)/frame_num + (solve_time + solve_H_time)/frame_num;
                aver_time_const_H_time = aver_time_const_H_time * (frame_num - 1)/frame_num + solve_time / frame_num;
                T1[time_log_counter] = Measures.lidar_beg_time;
                s_plot[time_log_counter] = t5 - t0;
                s_plot2[time_log_counter] = feats_undistort->points.size();
                s_plot3[time_log_counter] = kdtree_incremental_time;
                s_plot4[time_log_counter] = kdtree_search_time;
                s_plot5[time_log_counter] = kdtree_delete_counter;
                s_plot6[time_log_counter] = kdtree_delete_time;
                s_plot7[time_log_counter] = kdtree_size_st;
                s_plot8[time_log_counter] = kdtree_size_end;
                s_plot9[time_log_counter] = aver_time_consu;
                s_plot10[time_log_counter] = add_point_size;
                time_log_counter ++;
                printf("[ mapping ]: time: IMU + Map + Input Downsample: %0.6f ave match: %0.6f ave solve: %0.6f  ave ICP: %0.6f  map incre: %0.6f ave total: %0.6f icp: %0.6f construct H: %0.6f \n",t1-t0,aver_time_match,aver_time_solve,t3-t1,t5-t3,aver_time_consu,aver_time_icp, aver_time_const_H_time);
                const V3D ext_euler = SO3ToEuler(state_point.offset_R_L_I);
                fout_out << setw(20) << Measures.lidar_beg_time - first_lidar_time << " " << euler_cur.transpose() << " " << state_point.pos.transpose()<< " " << ext_euler.transpose() << " "<<state_point.offset_T_L_I.transpose()<<" "<< state_point.vel.transpose() \
                <<" "<<state_point.bg.transpose()<<" "<<state_point.ba.transpose()<<" "<<state_point.grav<<" "<<feats_undistort->points.size()<<endl;
                if (fp) dump_lio_state_to_log(fp);
            }
    }

    // LVI_M1C_READ_ONLY_V1: execute on the ROS2 executor; do not touch kf or map.
    // LVI_M1C2_TIME_POSE_V1: read-only pose-buffer and reprojection diagnostics.
    struct M1C2Pose
    {
        double t=0;
        Eigen::Vector3d p=Eigen::Vector3d::Zero();
        Eigen::Quaterniond q=Eigen::Quaterniond::Identity();
        Eigen::Vector3d p_BL=Eigen::Vector3d::Zero();
        Eigen::Quaterniond q_BL=Eigen::Quaterniond::Identity();
    };

    static double m1c2_median(std::vector<double> &a)
    {
        if(a.empty()) return -1.0;
        auto mid=a.begin()+a.size()/2;
        std::nth_element(a.begin(),mid,a.end());
        const double v=*mid;
        if(a.size()%2) return v;
        auto lower=std::max_element(a.begin(),mid);
        return (v+*lower)*0.5;
    }

    // LVI_M2A_SHADOW_JAC_V1: read-only LiDAR-world visual measurement model.
    // Transform: P_LIO_W = q_LO * P_ORB_W + t_LO (explicit candidate only).
    // World->camera: P_C = R_CL R_IL^T [R_WI^T (P_W - p_WI) - t_IL] + t_CL.
    // State error order: pos(0:2), right perturbation rot(3:5), LiDAR extrinsics(6:11).
    // This step computes ONLY pos/rot Jacobian; it never reads/writes the live EKF.
    static Eigen::Matrix3d m2a_skew(const Eigen::Vector3d &x)
    {
        Eigen::Matrix3d S;
        S << 0.,-x.z(),x.y(), x.z(),0.,-x.x(), -x.y(),x.x(),0.;
        return S;
    }

    bool m2a_project(const M1C2Pose &s, const Eigen::Vector3d &pw,
                     Eigen::Vector2d &uv, Eigen::Matrix<double,2,6> *H) const
    {
        const Eigen::Matrix3d R_WI=s.q.toRotationMatrix();
        const Eigen::Matrix3d R_IL=s.q_BL.toRotationMatrix();
        const Eigen::Matrix3d A=m1c2_R_CL_*R_IL.transpose();
        const Eigen::Vector3d Q=R_WI.transpose()*(pw-s.p);
        const Eigen::Vector3d pc=A*(Q-s.p_BL)+m1c2_t_CL_;
        if(!pc.allFinite() || pc.z()<0.15) return false;
        const double x=pc.x(),y=pc.y(),z=pc.z();
        uv << m1c2_fx_*x/z+m1c2_cx_,m1c2_fy_*y/z+m1c2_cy_;
        if(!uv.allFinite()) return false;
        if(H)
        {
            Eigen::Matrix<double,2,3> J;
            J << m1c2_fx_/z,0.,-m1c2_fx_*x/(z*z),
                 0.,m1c2_fy_/z,-m1c2_fy_*y/(z*z);
            H->template block<2,3>(0,0)=-J*A*R_WI.transpose();
            H->template block<2,3>(0,3)= J*A*m2a_skew(Q);
        }
        return true;
    }

    double m2a_jacobian_fd_error(const M1C2Pose &s, const Eigen::Vector3d &pw,
                                const Eigen::Matrix<double,2,6> &H) const
    {
        double max_err=0.;
        for(int j=0;j<6;++j)
        {
            M1C2Pose a=s,b=s;
            const double e=j<3?1e-5:1e-6;
            if(j<3){a.p[j]+=e;b.p[j]-=e;}
            else
            {
                const Eigen::Vector3d ax=Eigen::Vector3d::Unit(j-3);
                a.q=(s.q*Eigen::Quaterniond(Eigen::AngleAxisd(e,ax))).normalized();
                b.q=(s.q*Eigen::Quaterniond(Eigen::AngleAxisd(-e,ax))).normalized();
            }
            Eigen::Vector2d ua,ub;
            if(!m2a_project(a,pw,ua,nullptr) || !m2a_project(b,pw,ub,nullptr))
                return -1.;
            max_err=std::max(max_err,((ua-ub)/(2.*e)-H.col(j)).cwiseAbs().maxCoeff());
        }
        return max_err;
    }

    void m5_record(const lvi_interfaces::msg::VisualTrackArray& msg,
                   std::int64_t stamp_ns,const lvi_m2b0::Report& report){
        if(report.state_written)++m5_writes_;
        m5_csv_<<lvi_v9c2c2_active_ticket_<<','<<stamp_ns<<','<<msg.tracking_frame_id<<','
            <<msg.map_id<<','<<msg.map_change_index<<','<<report.accepted<<','
            <<report.nis_mean<<','<<report.pixel_rmse<<','<<report.dx_position_m<<','
            <<report.dx_rotation_rad<<','<<report.trace_p_before<<','<<report.trace_p_after<<','
            <<report.min_eig_p_after<<','<<report.result<<','<<report.state_written<<','<<m5_writes_<<','
            <<report.accepted-report.accepted_lines<<','<<report.accepted_lines<<'\n';
        if(++m5_rows_%50==0 || report.result=="MAP_CHANGED_RESTART_REQUIRED")m5_csv_.flush();
    }

    void add_line_observations(const lvi_interfaces::msg::VisualTrackArray& msg,
                               lvi_m2b0::Batch& batch) const {
        if(!get_parameter("lvi_m5.enable_line_residuals").as_bool())return;
        const double line_sigma=get_parameter("lvi_m5.line_sigma_px").as_double();
        if(!std::isfinite(line_sigma) || line_sigma<0. || line_sigma>10.)return;
        for(const auto& line:msg.lines) {
            lvi_m2b0::Observation o;
            o.mp_id=line.line_id; o.frame_id=msg.tracking_frame_id; o.is_line=true;
            o.sigma_px=line_sigma;
            if(line.covariance_valid){
                using Dense6=Eigen::Matrix<double,6,6,Eigen::RowMajor>;
                const Eigen::Map<const Dense6> cov(line.landmark_covariance.data());
                if(!cov.allFinite() || !cov.isApprox(cov.transpose(),1e-9) ||
                   cov.llt().info()!=Eigen::Success)continue;
                o.cov_pw_odom=cov.topLeftCorner<3,3>();o.cov_end=cov.bottomRightCorner<3,3>();
                o.cov_start_end=cov.topRightCorner<3,3>();o.has_endpoint_covariance=true;
            }
            o.pw_odom={line.world_start.x,line.world_start.y,line.world_start.z};
            o.world_end={line.world_end.x,line.world_end.y,line.world_end.z};
            o.uv_undist={line.u_start,line.v_start};
            o.image_end={line.u_end,line.v_end};
            batch.tracks.push_back(o);
        }
    }

    void prepare_joint(){
      joint_prepared_.clear();joint_measurement_append=nullptr;
      auto packet=std::static_pointer_cast<const lvi_interfaces::msg::ExposurePointCloud>(Measures.exposure_packet);
      joint_gate_="NO_EXPOSURE_PACKET";if(!packet)return;
      joint_gate_=packet->visual_gate;if(!packet->has_visual)return;
      prepare_joint_observation(packet->visual, Measures.exposure_end_ns);
    }

    void prepare_joint_observation(const lvi_interfaces::msg::VisualTrackArray& msg,
                                   std::int64_t update_ns){
      auto reject=[this](const char* reason){joint_gate_=reason;};
      if(!get_parameter("lvi_m5.enable_state_write").as_bool()){reject("LIVE_SWITCH_OFF");return;}
      if(!get_parameter("lvi_m5.world_alignment_verified").as_bool()){reject("WORLD_PROVENANCE_UNCERTIFIED");return;}
      const auto id=get_parameter("lvi_m5.expected_map_id").as_int();
      const auto change=get_parameter("lvi_m5.expected_map_change").as_int();
      if(id<0 || change<0){reject("MAP_NOT_PINNED");return;}
      if(!m5_map_bound_){m5_map_bound_=true;m5_map_id_=id;m5_map_change_=change;}
      if(std::getenv("LVI_ASYNC_BA") && ba_applied_ && msg.map_id==static_cast<std::uint64_t>(id) && msg.map_change_index<change && rclcpp::Time(msg.header.stamp).nanoseconds()<=ba_packet_.stamp){reject("STALE_PRE_BA_VISUAL");return;}
      if(id!=m5_map_id_ || change!=m5_map_change_ || msg.map_id!=static_cast<std::uint64_t>(id) || msg.map_change_index!=change)m5_map_fault_=true;
      if(m5_map_fault_){reject("MAP_CHANGED_RESTART_REQUIRED");return;}
      if(extrinsic_est_en){reject("ONLINE_EXTRINSIC_DESKEW_UNVALIDATED");return;}
      if(!msg.has_local_tracking || msg.header.frame_id!="orb_atlas"){reject("BAD_VISUAL_FRAME");return;}
      const auto t=rclcpp::Time(msg.header.stamp).nanoseconds();
      if(std::llabs(t-update_ns)>512){reject("PAYLOAD_TIME_MISMATCH");return;}
      // Register the actual immutable payload and reuse the input ledger IMU gates.
      lvi_v9c2c1_visual(std::make_shared<const lvi_interfaces::msg::VisualTrackArray>(msg));
      const auto audit=lvi_v9c2c1_ledger.inspectVisual(t,msg.tracking_frame_id);
      if(!audit.imu_bracket || !audit.imu_gap_ok){reject("NO_IMU_BRACKET_OR_GAP");return;}
      lvi_m2b0::Camera cam;cam.use_lidar_chain=true;cam.R_CL=m1c2_R_CL_;cam.t_CL=m1c2_t_CL_;
      cam.fx=m1c2_fx_;cam.fy=m1c2_fy_;cam.cx=m1c2_cx_;cam.cy=m1c2_cy_;
      lvi_m2b0::Batch batch;batch.image_stamp=t*1e-9;batch.map_version=change;batch.world_alignment_verified=true;
      if(const char* dir=std::getenv("LVI_DEPTH_STAGE_DIR")){
          static std::ofstream received(std::string(dir)+"/measurement_covariance.csv");
          static bool header=false;if(!header){received<<"stamp_ns,sequence,points,point_covariances,lines,line_covariances\n";header=true;}
          received<<t<<','<<msg.commit_sequence<<','<<msg.tracks.size()<<','
              <<std::count_if(msg.tracks.begin(),msg.tracks.end(),[](const auto& v){return v.covariance_valid;})<<','
              <<msg.lines.size()<<','<<std::count_if(msg.lines.begin(),msg.lines.end(),[](const auto& v){return v.covariance_valid;})<<'\n'<<std::flush;
      }
      add_line_observations(msg,batch);
      ba_cov_used_=ba_cov_fallback_=ba_point_blocked_=0;
      for(const auto& track:msg.tracks){
        if(!lvi_point_candidate(track))continue;
        lvi_m2b0::Observation o;o.mp_id=track.map_point_id;o.frame_id=msg.tracking_frame_id;
        o.octave=track.octave;o.sigma_px=track.sigma_px;
        o.pw_odom={track.point_world.x,track.point_world.y,track.point_world.z};o.uv_undist={track.u_undist,track.v_undist};
        if(track.covariance_valid)o.cov_pw_odom=Eigen::Map<const Eigen::Matrix<double,3,3,Eigen::RowMajor>>(track.landmark_covariance.data());
        if(baPointQuality(o))batch.tracks.push_back(o);
      }
      if(ba_packet_.hasPointMeta){std::ofstream audit(lvi_ba_feedback::directory()+"/point_quality_usage.csv",std::ios::app);audit<<t<<','<<ba_cov_used_<<','<<ba_cov_fallback_<<','<<ba_point_blocked_<<'\n';}
      if(lvi_history::history.reuse)lvi_history::history.reuse_features(update_ns,msg.tracking_frame_id,batch,kf.get_x(),cam);
      else lvi_history::history.vision(update_ns,msg.tracking_frame_id,batch);
      lvi_m2b0::Options opt;opt.enable_state_write=false;opt.max_clock_error_s=1e-6;
      opt.extra_sigma_px=get_parameter("lvi_m5.extra_sigma_px").as_double();
      opt.limit_pose_step=limit_joint_visual_step_;
      if(lvi_replay_audit.enabled){lvi_replay::Visual v;v.available=true;v.batch=batch;v.camera=cam;v.options=opt;lvi_replay_audit.journal.visual(v);}
      // Validate the visual batch without writing the filter state.
      joint_preflight_=lvi_replay::lowRankPreflight(kf,Measures.lidar_end_time,batch,change,cam,opt);
      if(joint_preflight_.result!="shadow_ok"){joint_gate_="VISUAL_GATE_"+joint_preflight_.result;return;}
      if(!joint_prepared_.prepare(kf.get_x(),kf.get_P(),batch,cam,opt)){reject("INSUFFICIENT_VISUAL_ROWS");return;}
      lvi_history::history.selected(update_ns,joint_prepared_);
      joint_gate_="JOINT_PENDING";
      joint_measurement_append=[this](state_ikfom& x,esekfom::dyn_share_datastruct<double>& d){
        joint_prepared_.append(x,d,lidar_variance);
      };
    }

    bool m5_update_at_image(const lvi_c2c6::Target& target,ImuProcess::LviC2C6Filter& filter){
        // Only this callback, inside p_imu->Process on the C2C2 owner, may submit
        // a visual posterior. No end-of-scan historical snapshot is written back.
        for(auto& slot:m4_slot_visuals_){
            if(slot.stamp_ns!=target.ns || slot.frame!=target.frame || !slot.msg)continue;
            slot.attempted=true;
            const auto& msg=*slot.msg;
            lvi_m2b0::Report report;
            auto reject=[&](const char* gate){report.result=gate;m5_record(msg,target.ns,report);return false;};
            if(&filter!=&kf)return reject("NOT_AUTHORITATIVE_FILTER");
            if(target.ns!=rclcpp::Time(msg.header.stamp).nanoseconds() ||
               target.frame!=msg.tracking_frame_id)return reject("PAYLOAD_TIME_MISMATCH");
            // Startup switch installs scheduling; runtime false is a kill switch.
            if(!this->get_parameter("lvi_m5.enable_state_write").as_bool())return reject("LIVE_SWITCH_OFF");
            if(!this->get_parameter("lvi_m5.world_alignment_verified").as_bool())
                return reject("WORLD_PROVENANCE_UNCERTIFIED");
            const auto map_id=this->get_parameter("lvi_m5.expected_map_id").as_int();
            const auto map_change=this->get_parameter("lvi_m5.expected_map_change").as_int();
            if(map_id<0 || map_change<0)return reject("MAP_NOT_PINNED");
            // Any change after certification latches this run OFF. Changing a
            // parameter cannot silently certify a new Atlas or BA/reset version.
            if(!m5_map_bound_){m5_map_id_=map_id;m5_map_change_=map_change;m5_map_bound_=true;}
            if(map_id!=m5_map_id_ || map_change!=m5_map_change_ ||
               msg.map_id!=static_cast<std::uint64_t>(m5_map_id_) || msg.map_change_index!=m5_map_change_)
                m5_map_fault_=true;
            if(m5_map_fault_)return reject("MAP_CHANGED_RESTART_REQUIRED");
            if(!msg.has_local_tracking || msg.header.frame_id!="orb_atlas")return reject("BAD_VISUAL_FRAME");
            // First live integration fixes L-I calibration during a scan; the
            // kernel's estimated-extrinsics Jacobian is separately FD-tested.
            if(extrinsic_est_en)return reject("ONLINE_EXTRINSIC_DESKEW_UNVALIDATED");
            lvi_m2b0::Camera camera;
            camera.use_lidar_chain=true;camera.R_CL=m1c2_R_CL_;camera.t_CL=m1c2_t_CL_;
            camera.fx=m1c2_fx_;camera.fy=m1c2_fy_;camera.cx=m1c2_cx_;camera.cy=m1c2_cy_;
            lvi_m2b0::Batch batch;
            batch.image_stamp=static_cast<double>(target.ns)*1e-9;
            batch.map_version=msg.map_change_index;batch.world_alignment_verified=true;
            add_line_observations(msg,batch);
            for(const auto& t:msg.tracks){
                if(!lvi_point_candidate(t))continue;
                lvi_m2b0::Observation o;
                o.mp_id=t.map_point_id;o.frame_id=target.frame;o.octave=t.octave;o.sigma_px=t.sigma_px;
                o.pw_odom=Eigen::Vector3d(t.point_world.x,t.point_world.y,t.point_world.z);
                o.uv_undist=Eigen::Vector2d(t.u_undist,t.v_undist);
                if(baPointQuality(o))batch.tracks.push_back(o);
            }
            lvi_m2b0::Options options;
            options.enable_state_write=true;options.estimate_extrinsics=false;
            options.max_clock_error_s=0.; // exact same image clock passed by splitter
            options.extra_sigma_px=this->get_parameter("lvi_m5.extra_sigma_px").as_double();
            report=lvi_m2b0::update(filter,batch.image_stamp,batch,msg.map_change_index,camera,options);
            if(report.state_written && report.accepted_lines)
                RCLCPP_INFO_THROTTLE(get_logger(),*get_clock(),1000,
                    "[LVI-LINE-UPDATE] visual-only accepted_lines=%d",report.accepted_lines);
            m5_record(msg,target.ns,report);
            return report.state_written;
        }
        RCLCPP_ERROR(this->get_logger(),"[M5-LIVE-VISUAL] missing exact payload; no write");
        return false;
    }

    // M4: evaluate actual Guide matches at the C2C6 IMU propagation state.
    // Camera/world-frame equivalence is still an explicit experimental hypothesis;
    // the result is a read-only preflight and NEVER an ESIKF update.
    void m4_visual_audit(const state_ikfom& x,const LviV9c1Cov& cov,
                         std::int64_t stamp_ns,std::uint64_t frame,
                         const lvi_interfaces::msg::VisualTrackArray& msg){
        M1C2Pose pose;
        pose.t=static_cast<double>(stamp_ns)*1e-9;
        pose.p=x.pos;
        pose.q=Eigen::Quaterniond(x.rot.toRotationMatrix()).normalized();
        pose.p_BL=x.offset_T_L_I;
        pose.q_BL=Eigen::Quaterniond(x.offset_R_L_I.toRotationMatrix()).normalized();
        size_t eligible=0,projected=0,passed=0;
        std::vector<double> errors;errors.reserve(128);
        double jacmax=-1.;
        const bool aligned=this->get_parameter("lvi_m2a.candidate_alignment").as_bool();
        const double gate_chi2=this->get_parameter("lvi_m2a.pixel_chi2_gate").as_double();
        const char* gate="SHADOW_GEOMETRY_OK";
        if(!aligned)gate="FRAME_ALIGNMENT_HYPOTHESIS_OFF";
        else if(!msg.has_local_tracking || msg.header.frame_id!="orb_atlas")
            gate="BAD_VISUAL_FRAME";
        else if(!pose.p.allFinite() || !cov.allFinite())gate="BAD_IMU_PRIOR";
        if(std::string(gate)=="SHADOW_GEOMETRY_OK"){
            const auto qv=this->get_parameter("lvi_m2a.q_lio_orb_xyzw").as_double_array();
            const auto tv=this->get_parameter("lvi_m2a.t_lio_orb_xyz").as_double_array();
            if(qv.size()!=4 || tv.size()!=3)gate="BAD_MAP_TRANSFORM";
            else {
                Eigen::Quaterniond qlo(qv[3],qv[0],qv[1],qv[2]);
                const Eigen::Vector3d tlo(tv[0],tv[1],tv[2]);
                if(!qlo.coeffs().allFinite() || std::abs(qlo.norm()-1.)>0.01 || !tlo.allFinite())
                    gate="BAD_MAP_TRANSFORM";
                else {
                    qlo.normalize();
                    const int max_n=128;
                    const size_t stride=std::max<size_t>(1,(msg.tracks.size()+max_n-1)/max_n);
                    for(size_t i=0;i<msg.tracks.size() && eligible<static_cast<size_t>(max_n);i+=stride){
                        const auto& tr=msg.tracks[i];
                        if(!tr.lidar_origin || !tr.orb_opt_inlier)continue;
                        ++eligible;
                        const Eigen::Vector3d pw0(tr.point_world.x,tr.point_world.y,tr.point_world.z);
                        const Eigen::Vector2d uv(tr.u_undist,tr.v_undist);
                        if(!pw0.allFinite() || !uv.allFinite())continue;
                        Eigen::Vector2d predicted;
                        Eigen::Matrix<double,2,6> H;
                        const Eigen::Vector3d pw=qlo*pw0+tlo;
                        if(!m2a_project(pose,pw,predicted,&H))continue;
                        ++projected;
                        const double err=(uv-predicted).norm();
                        errors.push_back(err);
                        const double raw_sigma=static_cast<double>(tr.sigma_px);
                        if(std::isfinite(raw_sigma) && raw_sigma>0. && raw_sigma<=10.){
                            const double sigma=std::max(0.5,raw_sigma);
                            if(err*err/(sigma*sigma)<gate_chi2)++passed;
                        }
                        const double fd=m2a_jacobian_fd_error(pose,pw,H);
                        if(fd<0.){jacmax=std::numeric_limits<double>::infinity();}
                        else jacmax=std::max(jacmax,fd);
                    }
                    if(projected<8)gate="TOO_FEW_PROJECTED";
                    else if(jacmax<0. || jacmax>1e-3)gate="JACOBIAN_NOT_VALIDATED";
                    else if(passed<8)gate="PIXEL_GATE_FAILED";
                }
            }
        }
        const double p50=m1c2_median(errors);
        double p90=-1.;
        if(!errors.empty()){
            const size_t idx=static_cast<size_t>(std::ceil(0.9*errors.size()))-1;
            std::nth_element(errors.begin(),errors.begin()+idx,errors.end());
            p90=errors[idx];
        }
        if(m4_visual_csv_.is_open()){
            m4_visual_csv_<<lvi_v9c2c2_active_ticket_<<','<<stamp_ns<<','<<frame<<','
                <<msg.tracks.size()<<','<<eligible<<','<<projected<<','<<passed<<','
                <<p50<<','<<p90<<','<<jacmax<<','<<cov.trace()<<','<<gate<<",0\n";
        }
        ++m4_processed_;
        if(m4_processed_%30==0)RCLCPP_INFO(this->get_logger(),
            "[M4-IMU-VISUAL-PRIOR] frames=%llu projected=%zu passed=%zu p50=%.3f p90=%.3f jac=%.3e gate=%s writes=0",
            (unsigned long long)m4_processed_,projected,passed,p50,p90,jacmax,gate);
    }

    std::size_t remove_semantic_points(PointCloudXYZI& cloud){
        const auto input=cloud.size();
        auto& points=cloud.points;
        points.erase(std::remove_if(points.begin(),points.end(),[&](const PointType& point){
            const Eigen::Vector3d lidar(point.x,point.y,point.z);
            return lvi_semantic::masked(m1c2_R_CL_*lidar+m1c2_t_CL_,
                                       *semantic_active_mask_,*semantic_active_camera_);
        }),points.end());
        cloud.width=points.size();
        cloud.height=1;
        return input-points.size();
    }

    bool filter_semantic_lidar(){
        const auto stamp=Measures.exposure_end_ns;
        sensor_msgs::msg::Image::ConstSharedPtr mask;
        sensor_msgs::msg::CameraInfo::ConstSharedPtr camera;
        {
            std::unique_lock<std::mutex> lock(semantic_mtx_);
            const bool ready=semantic_cv_.wait_for(lock,semantic_wait_,[&]{
                return semantic_camera_ && semantic_masks_.count(stamp)>0;
            });
            if(ready){
                mask=semantic_masks_.at(stamp);
                camera=semantic_camera_;
            }
        }
        const auto input=feats_undistort->size();
        const char* failure=nullptr;
        if(!mask) failure="TIMEOUT_SKIP";
        else if(mask->header.frame_id!=camera->header.frame_id ||
                static_cast<std::uint64_t>(mask->width)*camera->height!=
                static_cast<std::uint64_t>(mask->height)*camera->width)
            failure="CAMERA_MISMATCH_SKIP";
        if(failure){
            semantic_csv_<<stamp<<','<<input<<",0,0,"<<failure<<'\n';
            semantic_csv_.flush();
            return false;
        }
        semantic_active_mask_=mask;
        semantic_active_camera_=camera;
        const auto removed=remove_semantic_points(*feats_undistort);
        semantic_csv_<<stamp<<','<<input<<','<<removed<<','<<feats_undistort->size()<<",APPLIED\n";
        semantic_csv_.flush();
        return true;
    }

    bool semantic_enabled_=false;
    std::chrono::milliseconds semantic_wait_{40};
    std::mutex semantic_mtx_;
    std::condition_variable semantic_cv_;
    std::map<std::int64_t,sensor_msgs::msg::Image::ConstSharedPtr> semantic_masks_;
    sensor_msgs::msg::CameraInfo::ConstSharedPtr semantic_camera_;
    sensor_msgs::msg::Image::ConstSharedPtr semantic_active_mask_;
    sensor_msgs::msg::CameraInfo::ConstSharedPtr semantic_active_camera_;
    rclcpp::CallbackGroup::SharedPtr semantic_group_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr semantic_sub_;
    rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr semantic_camera_sub_;
    std::ofstream semantic_csv_;

    std::size_t match_point_stride_=1;
    PointCloudXYZI::Ptr match_scan_{new PointCloudXYZI()};

    // LVI_V9C2C2_LIDAR_PACKET_EXECUTOR: packet ownership, NEVER a second kf.
    bool lvi_v9c2c2_enabled_=false;
    lvi_v9c2c2::Scheduler<MeasureGroup> lvi_v9c2c2_queue_;
    MeasureGroup syncing_scan_;
    std::ofstream lvi_v9c2c2_csv_;
    std::ofstream lvi_c2c3_csv_; // LVI_V9C2C3_DELAYED_OWNER_AND_PREDICTION
    bool lvi_c2c6_enabled_=false;
    bool m4_visual_audit_enabled_=false;
    bool joint_mode_=false,raw_joint_mode_=false,joint_written_=false;
    bool limit_joint_visual_step_=true;
    std::chrono::milliseconds raw_joint_wait_{40};
    std::vector<std::int64_t> lidar_only_ns_;
    lvi_v9c2c4::Wait raw_lidar_wait_,raw_visual_wait_;
    std::ofstream residual_source_csv_;
    bool raw_visual_only_=false;
    bool exposure_framed_=false;
    bool prepare_early_=false,parked_lidar_=false;
    lvi_v9c2c4::ReadyTime parked_ready_{};
    esekfom::dyn_share_datastruct<double> first_lidar_model_;
    std::ofstream preparation_profile_;
    std::ofstream joint_profile_;
    std::int64_t raw_visual_end_ns_=0;
    double joint_min_eig_=0;std::string joint_gate_;
    lvi_m2b0::Report joint_preflight_;
    lvi_joint::Prepared joint_prepared_;std::ofstream joint_csv_;
    rclcpp::Subscription<lvi_interfaces::msg::ExposurePointCloud>::SharedPtr sub_joint_;
    bool m5_enabled_=false,m5_map_bound_=false,m5_map_fault_=false;
    int64_t m5_map_id_=-1,m5_map_change_=-1;
    std::uint64_t m5_writes_=0,m5_rows_=0;
    std::ofstream m5_csv_;
    struct M4SlotVisual {
        std::int64_t stamp_ns=0;
        std::uint64_t frame=0;
        lvi_interfaces::msg::VisualTrackArray::ConstSharedPtr msg;
        bool attempted=false;
    };
    std::vector<M4SlotVisual> m4_slot_visuals_; // owner-thread only
    std::ofstream m4_visual_csv_;
    std::uint64_t m4_processed_=0;
    std::ofstream lvi_c2c6_csv_;
    std::uint64_t lvi_c2c6_scans_=0,lvi_c2c6_samples_=0,lvi_c2c6_missing_=0;
    bool lvi_v9c2c4_enabled_=false;
    lvi_v9c2c4::Timeline lvi_v9c2c4_visual_;
    std::ofstream lvi_v9c2c4_csv_;
    std::uint64_t lvi_v9c2c4_logged_=0; // LVI_V9C2C4_VISUAL_INTERVAL_OWNER
    std::uint64_t lvi_v9c2c2_active_ticket_=0;
    std::uint64_t lvi_v9c2c2_completed_=0;
    bool lvi_v9c2c2_lease_ok_=false;
    bool lvi_v9c2c2_map_committed_=false;
    std::uint64_t lvi_v9c2c2_raw_points_=0,lvi_v9c2c2_predeskew_points_=0;
    const char* lvi_v9c2c2_stage_="UNSTARTED";
    void lvi_tracks_callback(const lvi_interfaces::msg::VisualTrackArray::ConstSharedPtr msg)
    {
        if (!msg || joint_mode_) return;
        lvi_v9c2c1_visual(msg); // LVI_V9C2C1_MEASUREMENT_INPUT_STAGING
        if(lvi_v9c2c4_enabled_){
            lvi_v9c2c4::Visual v;
            v.stamp_ns=static_cast<std::int64_t>(msg->header.stamp.sec)*1000000000LL+
                       static_cast<std::int64_t>(msg->header.stamp.nanosec);
            v.arrived=std::chrono::steady_clock::now();
            v.recv_ns=rclcpp::Clock(RCL_SYSTEM_TIME).now().nanoseconds();
            v.frame=msg->tracking_frame_id;v.map_id=msg->map_id;
            v.map_change=msg->map_change_index;
            v.world=msg->header.frame_id;v.tracks=msg->tracks.size();
            for(const auto& p:msg->tracks)
                if(lvi_esikf_only_visual_pose() ? lvi_point_candidate(p) : p.lidar_origin && p.orb_opt_inlier)
                    ++v.lidar_inliers;
            v.has_line_candidates=lvi_esikf_only_visual_pose() &&
                get_parameter("lvi_m5.enable_line_residuals").as_bool() &&
                !msg->lines.empty();
            v.payload=std::static_pointer_cast<const void>(msg);
            lvi_v9c2c4_visual_.push(std::move(v));
        }
        // Reception only. M4 runs (when explicitly enabled) on the owner;
        // M5 computes the sole formal measurement at the actual image time.
    }

    void map_publish_callback()
    {
        if (map_pub_en) publish_map(pubLaserCloudMap_);
    }

    void map_save_callback(std_srvs::srv::Trigger::Request::ConstSharedPtr req, std_srvs::srv::Trigger::Response::SharedPtr res)
    {
        RCLCPP_INFO(this->get_logger(), "Saving map to %s...", map_file_path.c_str());
        if (pcd_save_en)
        {
            save_to_pcd();
            res->success = true;
            res->message = "Map saved.";
        }
        else
        {
            res->success = false;
            res->message = "Map save disabled.";
        }
    }

private:
    rclcpp::Subscription<lvi_interfaces::msg::VisualTrackArray>::SharedPtr sub_lvi_tracks_;
    double m1c2_fx_=1747.69347364481, m1c2_fy_=1737.76015139898;
    double m1c2_cx_=630.211223436373, m1c2_cy_=514.310760535528;
    Eigen::Matrix3d m1c2_R_CL_=Eigen::Matrix3d::Identity();
    Eigen::Vector3d m1c2_t_CL_=Eigen::Vector3d::Zero();

    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr line_cloud_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudFull_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudFull_body_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudEffect_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudMap_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pubOdomAftMapped_;
    // LVI_C2C5B_LIO_READY
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr lvi_c2c5b_ready_pub_;
    bool lvi_c2c5b_ready_sent_=false;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr pubPath_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr sub_imu_;
    rclcpp::CallbackGroup::SharedPtr exposure_event_group_;
    rclcpp::Subscription<lvi_interfaces::msg::ExposureEvent>::SharedPtr sub_exposure_event_;
    int64_t previous_exposure_event_ns_=0;
    uint64_t previous_exposure_event_frame_=0;
    rclcpp::CallbackGroup::SharedPtr preview_imu_group_, visual_receive_group_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr sub_preview_imu_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_pcl_pc_;
    rclcpp::Subscription<livox_ros_driver2::msg::CustomMsg>::SharedPtr sub_pcl_livox_;

    std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
    rclcpp::CallbackGroup::SharedPtr dense_query_group_;
    rclcpp::Service<lvi_interfaces::srv::QueryDenseDepth>::SharedPtr dense_query_srv_;
    rclcpp::TimerBase::SharedPtr timer_;
    rclcpp::TimerBase::SharedPtr map_pub_timer_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr map_save_srv_;

    bool effect_pub_en = false, map_pub_en = false;
    int effect_feat_num = 0, frame_num = 0;
    double deltaT, deltaR, aver_time_consu = 0, aver_time_icp = 0, aver_time_match = 0, aver_time_incre = 0, aver_time_solve = 0, aver_time_const_H_time = 0;
    bool flg_EKF_converged, EKF_stop_flg = 0;
    double epsi[23] = {0.001};

    FILE *fp;
    ofstream fout_pre, fout_out, fout_dbg;
};

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);

    signal(SIGINT, SigHandle);

    auto node=std::make_shared<LaserMappingNode>();
#ifdef LVI_ENABLE_LOOP
    loop_port::start(ikdtree);
#endif
    if(lvi_unified_dense_enabled()){
        // Dedicated groups serve immutable depth snapshots and IMU preview.
        rclcpp::executors::MultiThreadedExecutor executor(
            rclcpp::ExecutorOptions(),lvi_c2c3_separate_imu?4:2);
        // On a successful playback stop the executor first. This keeps ROS
        // and DDS alive through callback, tree-port and node destruction.
        // Signals remain available for interrupted or failed sessions.
        rclcpp::TimerBase::SharedPtr finish;
        if (const char* stop_path = std::getenv("LVI_REPLAY_FINISH_FILE")) {
            finish = node->create_wall_timer(std::chrono::milliseconds(250),
                [path=std::string(stop_path), &executor]() {
                    if (::access(path.c_str(), F_OK)==0) executor.cancel();
                });
        }
        executor.add_node(node);
        executor.spin();
        if(finish) finish->cancel();
        executor.remove_node(node);
        std::cerr<<"[LVI-FINISH] callbacks stopped"<<std::endl;
    }else{
        rclcpp::spin(node); // preserve previous execution semantics
    }

    // The prediction publishers are process globals. Release their NodeBase
    // references while the ROS context still exists, not during static teardown
    // after main (FastDDS destroy_participant can otherwise dereference a freed
    // participant). Executors above have already stopped and joined callbacks.
#ifdef LVI_ENABLE_LOOP
    loop_port::stop();
#endif
    std::cerr<<"[LVI-FINISH] tree port stopped"<<std::endl;
    p_imu->LviM5SetUpdate({});
    lvi_c2c3_pub.reset();
    node.reset();
    std::cerr<<"[LVI-FINISH] node released"<<std::endl;
    tree_owner.reset();
    std::cerr<<"[LVI-FINISH] tree released"<<std::endl;
    if (rclcpp::ok())
        rclcpp::shutdown();
    std::cerr<<"[LVI-FINISH] ROS stopped"<<std::endl;
    /**************** save map ****************/
    /* 1. make sure you have enough memories
    /* 2. pcd save will largely influence the real-time performences **/

    if (pcl_wait_save->size() > 0 && pcd_save_en)
    {
        string file_name = string("scans.pcd");
        time_t now = time(0);
        tm *ltm = localtime(&now);
        char time_buf[64];
        strftime(time_buf, sizeof(time_buf), "%Y%m%d_%H%M%S", ltm);

        string all_points_dir =
            string("./mid360_map_") +
            string(time_buf) +
            string(".pcd");
        pcl::PCDWriter pcd_writer;
        cout << "current scan saved to " << all_points_dir << endl;
        pcd_writer.writeBinary(all_points_dir, *pcl_wait_save);
    }

    if (runtime_pos_log)
    {
        vector<double> t, s_vec, s_vec2, s_vec3, s_vec4, s_vec5, s_vec6, s_vec7;    
        FILE *fp2;
        string log_dir = root_dir + "/Log/fast_lio_time_log.csv";
        fp2 = fopen(log_dir.c_str(),"w");
        if (!fp2) return 1;
        fprintf(fp2,"time_stamp, total time, scan point size, incremental time, search time, delete size, delete time, tree size st, tree size end, add point size, preprocess time\n");
        for (int i = 0;i<time_log_counter; i++){
            fprintf(fp2,"%0.8f,%0.8f,%d,%0.8f,%0.8f,%d,%0.8f,%d,%d,%d,%0.8f\n",T1[i],s_plot[i],int(s_plot2[i]),s_plot3[i],s_plot4[i],int(s_plot5[i]),s_plot6[i],int(s_plot7[i]),int(s_plot8[i]), int(s_plot10[i]), s_plot11[i]);
            t.push_back(T1[i]);
            s_vec.push_back(s_plot9[i]);
            s_vec2.push_back(s_plot3[i] + s_plot6[i]);
            s_vec3.push_back(s_plot4[i]);
            s_vec5.push_back(s_plot[i]);
        }
        fclose(fp2);
    }

    return 0;
}
