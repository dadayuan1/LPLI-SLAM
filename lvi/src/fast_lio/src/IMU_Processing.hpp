// Modified for LVI localization, 2026-12-20. See docs/changes.md.
// 2026-12-29: restore parallel backward deskew, retaining the exposure IMU boundaries.
#include <cmath>
#include <iomanip>
#include "lvi_imu_boundary.hpp"
#include <functional>
#include <math.h>
#include <deque>
#include <mutex>
#include <thread>
#include <fstream>
#include <csignal>
#include <so3_math.h>
#include "backward_deskew.hpp"
#include <Eigen/Eigen>
#include <common_lib.h>
#include <pcl/common/io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <condition_variable>
#include <nav_msgs/msg/odometry.hpp>
#include <pcl/common/transforms.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl_conversions/pcl_conversions.h>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <geometry_msgs/msg/vector3.hpp>
#include "use-ikfom.hpp"
#include "lvi_c2c6_image_time_probe.hpp" // C2C6 image-time IMU prior audit

/// *************Preconfiguration

#define MAX_INI_COUNT (10)

/// *************IMU Process and undistortion
class ImuProcess
{
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  ImuProcess();
  ~ImuProcess();
  
  void Reset();
  // void Reset(double start_timestamp, const sensor_msgs::ImuConstPtr &lastimu);
  void Reset(double start_timestamp, const sensor_msgs::msg::Imu::ConstSharedPtr &lastimu);
  void set_extrinsic(const V3D &transl, const M3D &rot);
  void set_extrinsic(const V3D &transl);
  void set_extrinsic(const MD(4,4) &T);
  void set_gyr_cov(const V3D &scaler);
  void set_acc_cov(const V3D &scaler);
  void set_gyr_bias_cov(const V3D &b_g);
  void set_acc_bias_cov(const V3D &b_a);
  Eigen::Matrix<double, 12, 12> Q;
  void Process(const MeasureGroup &meas,  esekfom::esekf<state_ikfom, 12, input_ikfom> &kf_state, PointCloudXYZI::Ptr pcl_un_);
  // Read-only image-time predictions; both state and 23x23 covariance retained.
  using LviC2C6Filter=esekfom::esekf<state_ikfom,12,input_ikfom>;
  using LviC2C6Probe=lvi_c2c6::ImageTimeProbe<LviC2C6Filter,
      Eigen::Matrix<double,12,12>,input_ikfom>;
  void LviC2C6SetTargets(std::vector<lvi_c2c6::Target> targets,
                          std::int64_t scan_end_ns) {
      lvi_c2c6_probe_.setTargets(std::move(targets),scan_end_ns);
  }
  // Installed only for explicit M5 live experiments. Invoked by the unique
  // C2C2 owner while the authoritative filter is exactly at image time.
  using LviM5Update=std::function<bool(const lvi_c2c6::Target&,LviC2C6Filter&)>;
  void LviM5SetUpdate(LviM5Update update){lvi_m5_update_=std::move(update);}
  void LviRetainDeskewHistory(bool enabled) { retain_deskew_history_ = enabled; }
  const auto& LviLastIntegratedImu() const { return last_imu_; }
  void LviApplyBaState(const state_ikfom& state) {
      if(!last_imu_)throw std::runtime_error("BA reset lacks previous IMU");
      const auto& a=last_imu_->linear_acceleration;const auto& w=last_imu_->angular_velocity;
      angvel_last=V3D(w.x,w.y,w.z)-state.bg;
      acc_s_last=state.rot*(V3D(a.x,a.y,a.z)*LviV9bAccelScale()-state.ba);
      for(int i=0;i<3;++i)acc_s_last[i]+=state.grav[i];
      // Old deskew histories cannot span a corrected state. Local scan points
      // remain unchanged; their committed pose labels are updated by owner.
      IMUpose.clear();history_origin_=last_lidar_end_time_;
  }

  const LviC2C6Probe& LviC2C6GetProbe() const {return lvi_c2c6_probe_;}


  // LVI_V9B1R1_ACCEL_SCALE_FIX: expose initialization scale read-only.
  double LviV9bRawAccelNorm() const { return mean_acc.norm(); }
  double LviV9bAccelScale() const {
    const double n=mean_acc.norm();
    return n>1.e-6 ? (G_m_s2/n) : 1.0;
  }
  ofstream fout_imu;
  V3D cov_acc;
  V3D cov_gyr;
  V3D cov_acc_scale;
  V3D cov_gyr_scale;
  V3D cov_bias_gyr;
  V3D cov_bias_acc;
  double first_lidar_time;

 private:
  LviC2C6Probe lvi_c2c6_probe_;
  LviM5Update lvi_m5_update_;
  void IMU_init(const MeasureGroup &meas, esekfom::esekf<state_ikfom, 12, input_ikfom> &kf_state, int &N);
  void UndistortPcl(const MeasureGroup &meas, esekfom::esekf<state_ikfom, 12, input_ikfom> &kf_state, PointCloudXYZI &pcl_in_out);

  PointCloudXYZI::Ptr cur_pcl_un_;
  // sensor_msgs::ImuConstPtr last_imu_;
  sensor_msgs::msg::Imu::ConstSharedPtr last_imu_;
  deque<sensor_msgs::msg::Imu::ConstSharedPtr> v_imu_;
  vector<Pose6D> IMUpose;
  bool retain_deskew_history_ = false;
  double history_origin_ = 0.0;
  vector<M3D>    v_rot_pcl_;
  M3D Lidar_R_wrt_IMU;
  V3D Lidar_T_wrt_IMU;
  V3D mean_acc;
  V3D mean_gyr;
  V3D angvel_last;
  V3D acc_s_last;
  double start_timestamp_;
  double last_lidar_end_time_ = 0.0;
  int    init_iter_num = 1;
  bool   b_first_frame_ = true;
  bool   imu_need_init_ = true;
};

ImuProcess::ImuProcess()
    : b_first_frame_(true), imu_need_init_(true), start_timestamp_(-1)
{
  init_iter_num = 1;
  Q = process_noise_cov();
  cov_acc       = V3D(0.1, 0.1, 0.1);
  cov_gyr       = V3D(0.1, 0.1, 0.1);
  cov_bias_gyr  = V3D(0.0001, 0.0001, 0.0001);
  cov_bias_acc  = V3D(0.0001, 0.0001, 0.0001);
  mean_acc      = V3D(0, 0, -1.0);
  mean_gyr      = V3D(0, 0, 0);
  angvel_last     = Zero3d;
  Lidar_T_wrt_IMU = Zero3d;
  Lidar_R_wrt_IMU = Eye3d;
  last_imu_.reset(new sensor_msgs::msg::Imu());
}

ImuProcess::~ImuProcess() {}

void ImuProcess::Reset() 
{
  // ROS_WARN("Reset ImuProcess");
  mean_acc      = V3D(0, 0, -1.0);
  mean_gyr      = V3D(0, 0, 0);
  angvel_last       = Zero3d;
  imu_need_init_    = true;
  start_timestamp_  = -1;
  init_iter_num     = 1;
  v_imu_.clear();
  IMUpose.clear();
  history_origin_ = 0.0;
  last_lidar_end_time_ = 0.0;
  last_imu_.reset(new sensor_msgs::msg::Imu());
  cur_pcl_un_.reset(new PointCloudXYZI());
}

void ImuProcess::set_extrinsic(const MD(4,4) &T)
{
  Lidar_T_wrt_IMU = T.block<3,1>(0,3);
  Lidar_R_wrt_IMU = T.block<3,3>(0,0);
}

void ImuProcess::set_extrinsic(const V3D &transl)
{
  Lidar_T_wrt_IMU = transl;
  Lidar_R_wrt_IMU.setIdentity();
}

void ImuProcess::set_extrinsic(const V3D &transl, const M3D &rot)
{
  Lidar_T_wrt_IMU = transl;
  Lidar_R_wrt_IMU = rot;
}

void ImuProcess::set_gyr_cov(const V3D &scaler)
{
  cov_gyr_scale = scaler;
}

void ImuProcess::set_acc_cov(const V3D &scaler)
{
  cov_acc_scale = scaler;
}

void ImuProcess::set_gyr_bias_cov(const V3D &b_g)
{
  cov_bias_gyr = b_g;
}

void ImuProcess::set_acc_bias_cov(const V3D &b_a)
{
  cov_bias_acc = b_a;
}

void ImuProcess::IMU_init(const MeasureGroup &meas, esekfom::esekf<state_ikfom, 12, input_ikfom> &kf_state, int &N)
{
  /** 1. initializing the gravity, gyro bias, acc and gyro covariance
   ** 2. normalize the acceleration measurenments to unit gravity **/
  
  V3D cur_acc, cur_gyr;
  
  if (b_first_frame_)
  {
    Reset();
    N = 1;
    b_first_frame_ = false;
    const auto &imu_acc = meas.imu.front()->linear_acceleration;
    const auto &gyr_acc = meas.imu.front()->angular_velocity;
    mean_acc << imu_acc.x, imu_acc.y, imu_acc.z;
    mean_gyr << gyr_acc.x, gyr_acc.y, gyr_acc.z;
    first_lidar_time = meas.lidar_beg_time;
  }

  for (const auto &imu : meas.imu)
  {
    const auto &imu_acc = imu->linear_acceleration;
    const auto &gyr_acc = imu->angular_velocity;
    cur_acc << imu_acc.x, imu_acc.y, imu_acc.z;
    cur_gyr << gyr_acc.x, gyr_acc.y, gyr_acc.z;

    mean_acc      += (cur_acc - mean_acc) / N;
    mean_gyr      += (cur_gyr - mean_gyr) / N;

    cov_acc = cov_acc * (N - 1.0) / N + (cur_acc - mean_acc).cwiseProduct(cur_acc - mean_acc) * (N - 1.0) / (N * N);
    cov_gyr = cov_gyr * (N - 1.0) / N + (cur_gyr - mean_gyr).cwiseProduct(cur_gyr - mean_gyr) * (N - 1.0) / (N * N);

    // cout<<"acc norm: "<<cur_acc.norm()<<" "<<mean_acc.norm()<<endl;

    N ++;
  }
  state_ikfom init_state = kf_state.get_x();
  init_state.grav = S2(- mean_acc / mean_acc.norm() * G_m_s2);
  
  //state_inout.rot = Eye3d; // Exp(mean_acc.cross(V3D(0, 0, -1 / scale_gravity)));
  init_state.bg  = mean_gyr;
  init_state.offset_T_L_I = Lidar_T_wrt_IMU;
  init_state.offset_R_L_I = Lidar_R_wrt_IMU;
  kf_state.change_x(init_state);

  esekfom::esekf<state_ikfom, 12, input_ikfom>::cov init_P = kf_state.get_P();
  init_P.setIdentity();
  init_P(6,6) = init_P(7,7) = init_P(8,8) = 0.00001;
  init_P(9,9) = init_P(10,10) = init_P(11,11) = 0.00001;
  init_P(15,15) = init_P(16,16) = init_P(17,17) = 0.0001;
  init_P(18,18) = init_P(19,19) = init_P(20,20) = 0.001;
  init_P(21,21) = init_P(22,22) = 0.00001; 
  kf_state.change_P(init_P);
  last_imu_ = meas.imu.back();

}

void ImuProcess::UndistortPcl(const MeasureGroup &meas, esekfom::esekf<state_ikfom, 12, input_ikfom> &kf_state, PointCloudXYZI &pcl_out)
{
  /*** add the imu of the last frame-tail to the of current frame-head ***/
  auto v_imu = meas.imu;
  v_imu.push_front(last_imu_);
  // Interpolate only the frame-end value from actual bracketing samples.
  // This derived integration boundary is never published as a sensor sample.
  int64_t boundary_left_ns=0,boundary_right_ns=0;double boundary_alpha=0;
  if(meas.imu_after_exposure && meas.exposure_end_ns){
    const auto left=meas.imu_before_exposure?meas.imu_before_exposure:v_imu.back(),right=meas.imu_after_exposure;
    boundary_left_ns=rclcpp::Time(left->header.stamp).nanoseconds();
    boundary_right_ns=rclcpp::Time(right->header.stamp).nanoseconds();
    boundary_alpha=lvi_imu_boundary::alpha(boundary_left_ns,boundary_right_ns,meas.exposure_end_ns);
    if(boundary_left_ns<meas.exposure_end_ns){
      auto edge=std::make_shared<sensor_msgs::msg::Imu>(*left);edge->header.stamp=rclcpp::Time(meas.exposure_end_ns);
      for(int i=0;i<3;++i){
        double* av=i==0?&edge->linear_acceleration.x:i==1?&edge->linear_acceleration.y:&edge->linear_acceleration.z;
        double* gv=i==0?&edge->angular_velocity.x:i==1?&edge->angular_velocity.y:&edge->angular_velocity.z;
        const double ar=i==0?right->linear_acceleration.x:i==1?right->linear_acceleration.y:right->linear_acceleration.z;
        const double gr=i==0?right->angular_velocity.x:i==1?right->angular_velocity.y:right->angular_velocity.z;
        *av=lvi_imu_boundary::lerp(*av,ar,boundary_alpha);*gv=lvi_imu_boundary::lerp(*gv,gr,boundary_alpha);
      }
      v_imu.push_back(edge);
    }
  }
  const double &imu_beg_time = rclcpp::Time(v_imu.front()->header.stamp).seconds();
  const double &imu_end_time = rclcpp::Time(v_imu.back()->header.stamp).seconds();
  const double &pcl_beg_time = meas.lidar_beg_time;
  const double &pcl_end_time = meas.lidar_end_time;
  
  /*** sort point clouds by offset time ***/
  pcl_out = *(meas.lidar);
  const bool ordered = lvi_deskew::order_points(pcl_out.points);
  // cout<<"[ IMU Process ]: Process lidar from "<<pcl_beg_time<<" to "<<pcl_end_time<<", " \
  //          <<meas.imu.size()<<" imu msgs from "<<imu_beg_time<<" to "<<imu_end_time<<endl;

  /*** Initialize IMU pose ***/
  state_ikfom imu_state = kf_state.get_x();
  double anchor = 0.0;
  if (retain_deskew_history_) {
    const auto shift = history_origin_ - pcl_beg_time;
    for (auto& pose : IMUpose) pose.offset_time += shift;
    history_origin_ = pcl_beg_time;
    anchor = last_lidar_end_time_ - pcl_beg_time;
    const auto keep = std::lower_bound(IMUpose.begin(), IMUpose.end(), anchor - 5.0,
        [](const Pose6D& pose, double time) { return pose.offset_time < time; });
    if (keep != IMUpose.begin()) IMUpose.erase(IMUpose.begin(), std::prev(keep));
  } else {
    IMUpose.clear();
  }
  IMUpose.push_back(set_pose6d(anchor, acc_s_last, angvel_last, imu_state.vel,
                              imu_state.pos, imu_state.rot.toRotationMatrix()));

  /*** forward propagation at each imu point ***/
  V3D angvel_avr, acc_avr;

  double dt = 0;

  input_ikfom in;
  double maximum_integrated_time=last_lidar_end_time_;
  auto predict_segment=[&](double start,double end){
    if(meas.imu_after_exposure && (end>pcl_end_time+1e-6 || end<start))throw std::runtime_error("IMU propagated beyond exposure boundary");
    maximum_integrated_time=std::max(maximum_integrated_time,end);
    if(!lvi_m5_update_){
      if(lvi_c2c6_probe_.targetCount()!=0)
        lvi_c2c6_probe_.predictSegment(start,end,kf_state,Q,in);
      double step=end-start;kf_state.predict(step,Q,in);
      return;
    }
    lvi_c2c6_probe_.predictAndUpdateSegment(start,end,kf_state,Q,in,
      [&](const lvi_c2c6::Target& t,LviC2C6Filter& filter){
        const auto before=filter.get_x();
        if(!lvi_m5_update_(t,filter))return;
        const double offset=static_cast<double>(t.ns)*1e-9-pcl_beg_time;
        if(offset<0. && !retain_deskew_history_)return;
        // Both sides of the correction are needed: backward deskew must not
        // interpolate across a visual posterior jump as if it were IMU motion.
        auto checkpoint=[&](const state_ikfom& state){
          const V3D omega=in.gyro-state.bg;
          V3D acc=state.rot*(in.acc-state.ba);
          for(int axis=0;axis<3;++axis)acc[axis]+=state.grav[axis];
          IMUpose.push_back(set_pose6d(offset,acc,omega,state.vel,state.pos,
                                      state.rot.toRotationMatrix()));
        };
        checkpoint(before);checkpoint(filter.get_x());
      });
  };
  for (auto it_imu = v_imu.begin(); it_imu < (v_imu.end() - 1); it_imu++)
  {
    auto &&head = *(it_imu);
    auto &&tail = *(it_imu + 1);

    double tail_stamp = rclcpp::Time(tail->header.stamp).seconds();
    double head_stamp = rclcpp::Time(head->header.stamp).seconds();
    if(meas.imu_after_exposure){
      if(rclcpp::Time(tail->header.stamp).nanoseconds()==meas.exposure_end_ns)tail_stamp=pcl_end_time;
      if(std::abs(head_stamp-last_lidar_end_time_)<1e-6)head_stamp=last_lidar_end_time_;
    }

    if (tail_stamp < last_lidar_end_time_)    continue;
    
    angvel_avr<<0.5 * (head->angular_velocity.x + tail->angular_velocity.x),
                0.5 * (head->angular_velocity.y + tail->angular_velocity.y),
                0.5 * (head->angular_velocity.z + tail->angular_velocity.z);
    acc_avr   <<0.5 * (head->linear_acceleration.x + tail->linear_acceleration.x),
                0.5 * (head->linear_acceleration.y + tail->linear_acceleration.y),
                0.5 * (head->linear_acceleration.z + tail->linear_acceleration.z);

    // fout_imu << setw(10) << head->header.stamp.toSec() - first_lidar_time << " " << angvel_avr.transpose() << " " << acc_avr.transpose() << endl;

    acc_avr     = acc_avr * G_m_s2 / mean_acc.norm(); // - state_inout.ba;

    if(head_stamp < last_lidar_end_time_)
    {
      dt = tail_stamp - last_lidar_end_time_;
      // dt = tail->header.stamp.toSec() - pcl_beg_time;
    }
    else
    {
      dt = tail_stamp - head_stamp;
    }
    
    in.acc = acc_avr;
    in.gyro = angvel_avr;
    Q.block<3, 3>(0, 0).diagonal() = cov_gyr;
    Q.block<3, 3>(3, 3).diagonal() = cov_acc;
    Q.block<3, 3>(6, 6).diagonal() = cov_bias_gyr;
    Q.block<3, 3>(9, 9).diagonal() = cov_bias_acc;
    // Optional mixed-IMU input. Positive message diagonals are expressed in
    // the same nominal200Hz convention as configured Q. Zero keeps Bosch Q.
    static const bool use_message_noise=std::getenv("LVI_IMU_USE_MESSAGE_COVARIANCE")!=nullptr;
    bool supplemental_noise=false;
    if(use_message_noise){
      for(int axis=0;axis<3;++axis){
        const auto slot=static_cast<size_t>(axis*4);
        const double gyro=std::max(head->angular_velocity_covariance[slot],tail->angular_velocity_covariance[slot]);
        const double accel=std::max(head->linear_acceleration_covariance[slot],tail->linear_acceleration_covariance[slot]);
        if(std::isfinite(gyro)&&gyro>0.){Q(axis,axis)=std::max(Q(axis,axis),gyro);supplemental_noise=true;}
        if(std::isfinite(accel)&&accel>0.){Q(axis+3,axis+3)=std::max(Q(axis+3,axis+3),accel);supplemental_noise=true;}
      }
      if(supplemental_noise){
        static std::ofstream trace=[](){std::ofstream f;if(const char* dir=std::getenv("LVI_DEPTH_STAGE_DIR")){f.open(std::string(dir)+"/imu_source_noise.csv");f<<"head_ns,tail_ns,gyro_x,gyro_y,gyro_z,acc_x,acc_y,acc_z\n";}return f;}();
        if(trace.is_open()){trace<<rclcpp::Time(head->header.stamp).nanoseconds()<<','<<rclcpp::Time(tail->header.stamp).nanoseconds();for(int i=0;i<6;++i)trace<<','<<Q(i,i);trace<<'\n'<<std::flush;}
      }
    }
    predict_segment(tail_stamp-dt,tail_stamp);

    /* save the poses at each IMU measurements */
    imu_state = kf_state.get_x();
    angvel_last = angvel_avr - imu_state.bg;
    acc_s_last  = imu_state.rot * (acc_avr - imu_state.ba);
    for(int i=0; i<3; i++)
    {
      acc_s_last[i] += imu_state.grav[i];
    }
    double &&offs_t = tail_stamp - pcl_beg_time;
    IMUpose.push_back(set_pose6d(offs_t, acc_s_last, angvel_last, imu_state.vel, imu_state.pos, imu_state.rot.toRotationMatrix()));
  }

  /*** calculated the pos and attitude prediction at the frame-end ***/
  double note = pcl_end_time > imu_end_time ? 1.0 : -1.0;
  dt = note * (pcl_end_time - imu_end_time);
  if(meas.imu_after_exposure){
    if(std::abs(imu_end_time-pcl_end_time)>1e-6)throw std::runtime_error("missing exact interpolated end IMU");
    // Already integrated exactly to exposure, with no negative-time fallback.
  }else if(pcl_end_time>=imu_end_time)predict_segment(pcl_end_time-dt,pcl_end_time);
  else kf_state.predict(dt,Q,in); // legacy path for non-exposure input
  
  imu_state = kf_state.get_x();
  if (retain_deskew_history_) {
    IMUpose.push_back(set_pose6d(pcl_end_time - pcl_beg_time, acc_s_last,
        angvel_last, imu_state.vel, imu_state.pos, imu_state.rot.toRotationMatrix()));
  }
  last_imu_ = v_imu.back();
  if(meas.imu_after_exposure){
    static std::ofstream audit=[](){std::ofstream f;const char* d=std::getenv("LVI_BA_EXPORT_DIR");if(d){f.open(std::string(d)+"/imu_boundary_audit.csv");f<<"exposure_ns,left_real_ns,first_after_ns,alpha,integration_tail_ns,maximum_integrated_time,exposure_time\n";}return f;}();
    if(audit.is_open()){audit<<std::setprecision(17)<<meas.exposure_end_ns<<','<<boundary_left_ns<<','<<boundary_right_ns<<','<<boundary_alpha<<','<<rclcpp::Time(last_imu_->header.stamp).nanoseconds()<<','<<maximum_integrated_time<<','<<pcl_end_time<<'\n';audit.flush();}
  }
  last_lidar_end_time_ = pcl_end_time;

  // Only the output copy is deskewed. The input and IMU history remain read-only.
  lvi_deskew::backward(pcl_out.points, IMUpose, imu_state, ordered);
}

void ImuProcess::Process(const MeasureGroup &meas,  esekfom::esekf<state_ikfom, 12, input_ikfom> &kf_state, PointCloudXYZI::Ptr cur_pcl_un_)
{
  double t1,t2,t3;
  t1 = omp_get_wtime();

  if(meas.imu.empty() && (imu_need_init_ || !meas.imu_after_exposure || !last_imu_)) {return;};
  assert(meas.lidar != nullptr);

  if (imu_need_init_)
  {
    /// The very first lidar frame
    IMU_init(meas, kf_state, init_iter_num);

    imu_need_init_ = true;
    
    last_imu_   = meas.imu.back();

    state_ikfom imu_state = kf_state.get_x();
    if (init_iter_num > MAX_INI_COUNT)
    {
      cov_acc *= pow(G_m_s2 / mean_acc.norm(), 2);
      imu_need_init_ = false;
      if (retain_deskew_history_)
        last_lidar_end_time_ = rclcpp::Time(last_imu_->header.stamp).seconds();

      cov_acc = cov_acc_scale;
      cov_gyr = cov_gyr_scale;
      std::cout << "IMU Initial Done" << std::endl;
      // ROS_INFO("IMU Initial Done: Gravity: %.4f %.4f %.4f %.4f; state.bias_g: %.4f %.4f %.4f; acc covarience: %.8f %.8f %.8f; gry covarience: %.8f %.8f %.8f",\
      //          imu_state.grav[0], imu_state.grav[1], imu_state.grav[2], mean_acc.norm(), cov_bias_gyr[0], cov_bias_gyr[1], cov_bias_gyr[2], cov_acc[0], cov_acc[1], cov_acc[2], cov_gyr[0], cov_gyr[1], cov_gyr[2]);
      fout_imu.open(DEBUG_FILE_DIR("imu.txt"),ios::out);
    }

    return;
  }

  UndistortPcl(meas, kf_state, *cur_pcl_un_);

  t2 = omp_get_wtime();
  t3 = omp_get_wtime();
  
  // cout<<"[ IMU Process ]: Time: "<<t3 - t1<<endl;
}
