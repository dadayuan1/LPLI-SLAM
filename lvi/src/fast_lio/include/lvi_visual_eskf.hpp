#pragma once
// M2-B0: visual measurement update kernel for FAST-LIO2's state_ikfom.
// Not a scheduler: NEVER invoke it for delayed observations on a newer state.
// Written for IKFoM state_ikfom; inspect local headers before integration.
#include <use-ikfom.hpp>
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include <string>
#include <vector>

namespace lvi_m2b0 {
using Vec23 = Eigen::Matrix<double, 23, 1>;
using Mat23 = Eigen::Matrix<double, 23, 23>;
using Mat2x23 = Eigen::Matrix<double, 2, 23>;
using Filter = esekfom::esekf<state_ikfom, 12, input_ikfom>;
static_assert(state_ikfom::DOF == 23, "unexpected state_ikfom DOF");

struct Camera {
  // M5 uses the calibrated camera<-LiDAR chain, including estimated L-I
  // extrinsics in x. Legacy callers retain their fixed camera<-IMU model.
  bool use_lidar_chain=false;
  Eigen::Matrix3d R_CL=Eigen::Matrix3d::Identity();
  Eigen::Vector3d t_CL=Eigen::Vector3d::Zero();
  Eigen::Matrix3d R_IC = Eigen::Matrix3d::Identity(); // C->I, p_I=R_IC*p_C+t_IC
  Eigen::Vector3d t_IC = Eigen::Vector3d::Zero();
  double fx=0.0, fy=0.0, cx=0.0, cy=0.0; // UNDISTORTED pixel model
};

struct Observation {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  std::uint64_t mp_id=0;
  std::uint64_t frame_id=0;
  std::uint64_t birth_frame_id=0;
  int octave=0;
  double sigma_px=1.0;
  Eigen::Vector3d pw_odom = Eigen::Vector3d::Zero();
  Eigen::Vector2d uv_undist = Eigen::Vector2d::Zero();
  Eigen::Matrix3d cov_pw_odom = Eigen::Matrix3d::Identity()*0.0025;
  bool is_line=false,has_endpoint_covariance=false;
  Eigen::Matrix3d cov_end=Eigen::Matrix3d::Identity()*.0025;
  Eigen::Matrix3d cov_start_end=Eigen::Matrix3d::Zero();
  Eigen::Vector3d world_end=Eigen::Vector3d::Zero();
  Eigen::Vector2d image_end=Eigen::Vector2d::Zero();
};
using Observations = std::vector<Observation, Eigen::aligned_allocator<Observation>>;

struct Batch {
  double image_stamp=0.0;   // common corrected acquisition-time clock
  int map_version=-1;
  bool world_alignment_verified=false;
  Observations tracks;
};

struct Options {
  bool estimate_extrinsics=false;
  double huber_nis_radius=1.5;
  double max_pixel_error=20.0;
  bool enable_state_write=false;           // SAFE BY DEFAULT
  double max_clock_error_s=0.001;          // no applying a delayed observation
  int max_observations=0;                 // 0: use every observation passing the gates
  int min_observations=1;
  double base_sigma_px=1.0;
  double extra_sigma_px=3.0;              // conservative, not independent-state cure
  double chi2_gate_2d=5.991;
  bool limit_pose_step=true;
  double max_position_step_m=0.03;
  double max_rotation_step_rad=0.005;
  double reset_difference_epsilon=1e-6;
};

struct Report {
  std::string result="not_run";
  int input=0, accepted=0, rejected=0, accepted_lines=0;
  int duplicate_ids=0, invalid_projection=0, invalid_innovation=0;
  int rejected_nis_only=0, rejected_pixel_only=0, rejected_nis_and_pixel=0;
  double nis_mean=0.0, pixel_rmse=0.0, dx_position_m=0.0;
  double dx_rotation_rad=0.0, trace_p_before=0.0, trace_p_after=0.0;
  double min_eig_p_after=std::numeric_limits<double>::quiet_NaN();
  bool state_written=false;
};

inline Eigen::Matrix3d skew(const Eigen::Vector3d &v) {
  Eigen::Matrix3d s;
  s << 0.,-v.z(),v.y(),v.z(),0.,-v.x(),-v.y(),v.x(),0.;
  return s;
}

struct Linearized {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  Eigen::Vector2d residual;
  Mat2x23 H;
  Eigen::Matrix2d R;
};

// Predicted u(x), residual = observed - predicted, H = d(predicted)/d(error state).
inline bool linearizePoint(const state_ikfom &x, const Camera &cam,
                      const Observation &o, const Options &opt, Linearized &a) {
  if (cam.fx<=0 || cam.fy<=0 || !o.pw_odom.allFinite() ||
      !o.uv_undist.allFinite() || !o.cov_pw_odom.allFinite()) return false;
  if ((o.cov_pw_odom - o.cov_pw_odom.transpose()).norm()>1e-7) return false;
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> check(o.cov_pw_odom);
  if (check.info()!=Eigen::Success || check.eigenvalues().minCoeff()<0) return false;
  const Eigen::Matrix3d R_WI=x.rot.toRotationMatrix();
  const Eigen::Vector3d p_WI=x.pos;
  const Eigen::Vector3d y=R_WI.transpose()*(o.pw_odom-p_WI);
  const Eigen::Matrix3d R_IL=x.offset_R_L_I.toRotationMatrix();
  Eigen::Matrix3d R_CI=cam.R_IC.transpose();
  if(cam.use_lidar_chain)R_CI=cam.R_CL*R_IL.transpose();
  const Eigen::Vector3d ql=R_IL.transpose()*(y-x.offset_T_L_I);
  const Eigen::Vector3d pc=cam.use_lidar_chain?
      (cam.R_CL*ql+cam.t_CL).eval():(R_CI*(y-cam.t_IC)).eval();
  if (!pc.allFinite() || pc.z()<0.1) return false;
  const double z=pc.z(), z2=z*z;
  const Eigen::Vector2d pred(cam.fx*pc.x()/z+cam.cx, cam.fy*pc.y()/z+cam.cy);
  Eigen::Matrix<double,2,3> Jproj;
  Jproj << cam.fx/z, 0., -cam.fx*pc.x()/z2,
           0.,cam.fy/z,-cam.fy*pc.y()/z2;
  a.residual=o.uv_undist-pred;
  a.H.setZero();
  a.H.template block<2,3>(0,0)=Jproj*(-R_CI*R_WI.transpose());
  a.H.template block<2,3>(0,3)=Jproj*(R_CI*skew(y)); // right SO(3) error
  if(cam.use_lidar_chain && opt.estimate_extrinsics){
    a.H.template block<2,3>(0,6)=Jproj*cam.R_CL*skew(ql);
    a.H.template block<2,3>(0,9)=-Jproj*R_CI;
  }
  const Eigen::Matrix<double,2,3> JP=Jproj*R_CI*R_WI.transpose();
  if(!std::isfinite(o.sigma_px)||o.sigma_px<0. || (!o.is_line && o.sigma_px==0.) || o.sigma_px>10. ||
     o.octave<0 || o.octave>8)return false;
  // Line localization noise is configured independently of the ORB octave
  // floor. Preserve the original point model, including its 1px base floor.
  const double sigma=o.is_line ? o.sigma_px : std::max(o.sigma_px,
      opt.base_sigma_px*std::pow(1.2,o.octave));
  a.R=JP*o.cov_pw_odom*JP.transpose();
  a.R.diagonal().array() += sigma*sigma+opt.extra_sigma_px*opt.extra_sigma_px;
  return a.residual.allFinite() && a.H.allFinite() && a.R.allFinite();
}

inline bool linearizeHistoricalLine(const state_ikfom& x,const Camera& cam,const Observation& o,
                      const Options& opt,Linearized& a) {
  if(!o.is_line) return linearizePoint(x,cam,o,opt,a);
  if (!(cam.fx>0. && cam.fy>0.) || !o.uv_undist.allFinite() ||
      !o.image_end.allFinite() || (o.image_end-o.uv_undist).norm()<30. ||
      !o.pw_odom.cross(o.world_end-o.pw_odom).allFinite() || !(o.world_end-o.pw_odom).allFinite() ||
      !o.cov_pw_odom.allFinite() || !std::isfinite(o.sigma_px) ||
      o.sigma_px<0. || o.sigma_px>10. || o.octave<0 || o.octave>8) return false;
  const double dir_norm=(o.world_end-o.pw_odom).norm();
  if (!(dir_norm>1e-9) || !std::isfinite(dir_norm)) return false;
  const Eigen::Vector3d d_w=(o.world_end-o.pw_odom)/dir_norm;
  const Eigen::Vector3d n_w=o.pw_odom.cross(o.world_end-o.pw_odom)/dir_norm;
  if (std::abs(n_w.dot(d_w))>1e-8*(1.+n_w.norm())) return false;

  const Eigen::Matrix3d R_IW=x.rot.toRotationMatrix().transpose();
  const Eigen::Matrix3d R_LI=x.offset_R_L_I.toRotationMatrix().transpose();
  Eigen::Matrix3d R_CI=cam.R_IC.transpose();
  if(cam.use_lidar_chain) R_CI=cam.R_CL*R_LI;
  Eigen::Vector3d t_CI=-R_CI*cam.t_IC;
  if(cam.use_lidar_chain) t_CI=cam.t_CL-R_CI*x.offset_T_L_I;
  const Eigen::Vector3d d_i=R_IW*d_w;
  const Eigen::Vector3d n_i=R_IW*(n_w-x.pos.cross(d_w));
  const Eigen::Vector3d d_c=R_CI*d_i;
  const Eigen::Vector3d n_c=R_CI*n_i+t_CI.cross(d_c);
  const Eigen::Vector3d foot=d_c.cross(n_c);

  Eigen::Matrix3d inv_Kt;
  inv_Kt << 1./cam.fx, 0., 0.,
             0., 1./cam.fy, 0.,
             -cam.cx/cam.fx, -cam.cy/cam.fy, 1.;
  const Eigen::Vector3d image_line=inv_Kt*n_c;
  const double normal_length=image_line.head<2>().norm();
  if (!(normal_length>1e-9)) return false;

  Eigen::Matrix<double,3,23> J=Eigen::Matrix<double,3,23>::Zero();
  const Eigen::Matrix3d J_position=R_CI*R_IW*skew(d_w);
  J.block<3,3>(0,0)=J_position;
  J.block<3,3>(0,3)=R_CI*skew(n_i)+skew(t_CI)*R_CI*skew(d_i);
  if (cam.use_lidar_chain && opt.estimate_extrinsics) {
    const Eigen::Vector3d d_l=R_LI*d_i;
    const Eigen::Vector3d n_l=R_LI*(n_i-x.offset_T_L_I.cross(d_i));
    J.block<3,3>(0,6)=cam.R_CL*skew(n_l)+skew(cam.t_CL)*cam.R_CL*skew(d_l);
    J.block<3,3>(0,9)=R_CI*skew(d_i);
  }

  const double sigma=o.sigma_px;
  a.R.setZero();
  for (int i=0;i<2;++i) {
    const Eigen::Vector2d uv=i==0 ? o.uv_undist : o.image_end;
    const Eigen::Vector3d ray=Eigen::Vector3d((uv.x()-cam.cx)/cam.fx,
                                            (uv.y()-cam.cy)/cam.fy,1.).normalized();
    const double separation=1.-std::pow(ray.dot(d_c),2);
    if (!(separation>1e-10) || !(foot.dot(ray)*ray.z()/separation>.1)) return false;
    const Eigen::Vector3d pixel(uv.x(),uv.y(),1.);
    const double residual=pixel.dot(image_line)/normal_length;
    Eigen::RowVector3d dr=pixel.transpose()/normal_length;
    dr.head<2>()-=residual*image_line.head<2>().transpose()/(normal_length*normal_length);
    const Eigen::RowVector3d dm=dr*inv_Kt;
    a.residual[i]=residual;
    // The filter expects H = -dr/dx for the observed-minus-predicted residual.
    a.H.row(i)=-dm*J;
    const Eigen::RowVector3d map_shift=dm*J_position;
    const double map_variance=(map_shift*o.cov_pw_odom*map_shift.transpose())(0,0);
    if (!(map_variance>=0.)) return false;
    // Only a position covariance is available for map lines. Inflate the
    // diagonal marginals to account for their shared geometry.
    a.R(i,i)=2.*(map_variance+sigma*sigma+opt.extra_sigma_px*opt.extra_sigma_px);
  }
  return a.residual.allFinite() && a.H.allFinite() && a.R.allFinite();
}

// A line contributes two perpendicular distances. Its endpoints are not
// independent point correspondences and have no along-line residual.
inline bool linearize(const state_ikfom& x,const Camera& cam,const Observation& o,
                      const Options& opt,Linearized& a) {
  if(!o.is_line) return linearizePoint(x,cam,o,opt,a);
  const char* historical=std::getenv("LVI_AB_HISTORICAL_LINE_MODEL");
  if(historical && std::string(historical)=="1")
    return linearizeHistoricalLine(x,cam,o,opt,a);

  const Eigen::Vector2d tangent=o.image_end-o.uv_undist;
  const double image_length=tangent.norm();
  if(!std::isfinite(image_length) || image_length<30. ||
     !o.world_end.allFinite() || (o.world_end-o.pw_odom).norm()<.10) return false;
  const Eigen::Vector2d normal(-tangent.y()/image_length,tangent.x()/image_length);
  Linearized first,second;
  Observation endpoint=o;
  if(o.has_endpoint_covariance)endpoint.cov_pw_odom=o.cov_end;
  endpoint.pw_odom=o.world_end;
  endpoint.uv_undist=o.image_end;
  if(!linearizePoint(x,cam,o,opt,first)||!linearizePoint(x,cam,endpoint,opt,second))return false;
  a.residual << normal.dot(first.residual),normal.dot(second.residual);
  a.H.row(0)=normal.transpose()*first.H;
  a.H.row(1)=normal.transpose()*second.H;
  // Inflate both marginals to bound an unknown cross-correlation.
  a.R.setZero();
  a.R(0,0)=2.*normal.dot(first.R*normal);
  a.R(1,1)=2.*normal.dot(second.R*normal);
  if(o.has_endpoint_covariance){
    if(!o.cov_start_end.allFinite())return false;
    // The landmark Jacobian is the negative world-translation Jacobian.
    const Eigen::RowVector3d ja=-normal.transpose()*first.H.block<2,3>(0,0);
    const Eigen::RowVector3d jb=-normal.transpose()*second.H.block<2,3>(0,0);
    const double cross=(ja*o.cov_start_end*jb.transpose())(0,0);
    a.R(0,0)=normal.dot(first.R*normal);a.R(1,1)=normal.dot(second.R*normal);
    a.R(0,1)=a.R(1,0)=cross;
    if(a.R.determinant()<=0.)return false;
  }
  return a.residual.allFinite() && a.H.allFinite() && a.R.allFinite();
}

// Reset Jacobian of e_new=(x_prior boxplus e_old) boxminus x_after,
// evaluated at e_old=dx. Numerical differentiation handles both SO(3) and S2.
inline Mat23 resetJacobian(const state_ikfom &prior, const state_ikfom &after,
                          const Vec23 &dx, double eps) {
  Mat23 G;
  for (int j=0; j<23; ++j) {
    Vec23 ep=dx, em=dx;
    ep(j)+=eps; em(j)-=eps;
    state_ikfom xp=prior, xm=prior;
    xp.boxplus(ep); xm.boxplus(em);
    Vec23 rp=Vec23::Zero(), rm=Vec23::Zero();
    xp.boxminus(rp,after); xm.boxminus(rm,after);
    G.col(j)=(rp-rm)/(2.0*eps);
  }
  return G;
}

// Caller MUST exclusively own kf, supply true image-time kf state/covariance,
// odom-aligned persistent landmarks, and prevent repeat delivery of a frame.
inline Report update(Filter &kf, double state_stamp, const Batch &batch,
                     int expected_map_version, const Camera &cam,
                     const Options &opt=Options{}) {
  Report out;
  out.input=static_cast<int>(batch.tracks.size());
  if (!std::isfinite(state_stamp) || !std::isfinite(batch.image_stamp) ||
      std::fabs(state_stamp-batch.image_stamp)>opt.max_clock_error_s) {
    out.result="wrong_state_time"; return out;
  }
  if (!batch.world_alignment_verified || batch.map_version!=expected_map_version ||
      expected_map_version<0) {
    out.result="world_or_map_version_unverified"; return out;
  }
  if (opt.max_observations<0 || opt.min_observations<1 ||
      (opt.max_observations>0 && opt.max_observations<opt.min_observations) ||
      !std::isfinite(opt.reset_difference_epsilon) || opt.reset_difference_epsilon<=0 ||
      !std::isfinite(opt.max_clock_error_s) || opt.max_clock_error_s<0. ||
      !std::isfinite(opt.chi2_gate_2d) || opt.chi2_gate_2d<=0. ||
      !std::isfinite(opt.huber_nis_radius) || opt.huber_nis_radius<=0. ||
      !std::isfinite(opt.max_pixel_error) || opt.max_pixel_error<=0. ||
      !std::isfinite(opt.base_sigma_px) || opt.base_sigma_px<=0. ||
      !std::isfinite(opt.extra_sigma_px) || opt.extra_sigma_px<0. ||
      (opt.limit_pose_step &&
       (!std::isfinite(opt.max_position_step_m) || opt.max_position_step_m<=0. ||
        !std::isfinite(opt.max_rotation_step_rad) || opt.max_rotation_step_rad<=0.))) {
    out.result="invalid_options"; return out;
  }
  const state_ikfom x0=kf.get_x();
  const Mat23 P0=kf.get_P();
  if (!P0.allFinite() || (P0-P0.transpose()).norm()>1e-5) {
    out.result="invalid_prior_covariance"; return out;
  }
  Eigen::SelfAdjointEigenSolver<Mat23> prior_eig(P0);
  if(prior_eig.info()!=Eigen::Success || prior_eig.eigenvalues().minCoeff()<0.){
    out.result="invalid_prior_covariance";return out;
  }
  out.trace_p_before=P0.trace();
  std::vector<Linearized, Eigen::aligned_allocator<Linearized>> good;
  std::set<std::pair<bool,std::uint64_t>> used_ids;
  double total_nis=0.0, total_sq=0.0;
  for (const auto &o:batch.tracks) {
    if (opt.max_observations>0 && static_cast<int>(good.size())>=opt.max_observations) break;
    // ORB MapPoint id zero is valid. Persistent matching quality is checked
    // by the caller; no fabricated per-MP birth provenance is required.
    if (!used_ids.emplace(o.is_line,o.mp_id).second) {
      ++out.rejected; ++out.duplicate_ids; continue;
    }
    Linearized a;
    if (!linearize(x0,cam,o,opt,a)) { ++out.rejected; ++out.invalid_projection; continue; }
    Eigen::Matrix2d S=a.H*P0*a.H.transpose()+a.R;
    Eigen::LDLT<Eigen::Matrix2d> l(S);
    if(l.info()!=Eigen::Success || l.vectorD().minCoeff()<=0) {
      ++out.rejected; ++out.invalid_innovation; continue;
    }
    const double nis=a.residual.dot(l.solve(a.residual));
    const bool bad_nis=!std::isfinite(nis) || nis<0. || nis>opt.chi2_gate_2d;
    const bool bad_pixel=a.residual.norm()>opt.max_pixel_error;
    if (bad_nis || bad_pixel) {
      ++out.rejected;
      if (bad_nis && bad_pixel) ++out.rejected_nis_and_pixel;
      else if (bad_nis) ++out.rejected_nis_only;
      else ++out.rejected_pixel_only;
      continue;
    }
    // Huber downweighting after hard NIS/pixel rejection; do not enlarge gates.
    const double weight=std::min(1.,opt.huber_nis_radius/std::sqrt(std::max(nis,1e-12)));
    a.R/=weight;
    total_nis+=nis; total_sq+=a.residual.squaredNorm(); good.push_back(a);
    if(o.is_line)++out.accepted_lines;
  }
  out.accepted=static_cast<int>(good.size());
  out.nis_mean=out.accepted?total_nis/out.accepted:0.0;
  out.pixel_rmse=out.accepted?std::sqrt(total_sq/(2*out.accepted)):0.0;
  if (out.accepted<opt.min_observations) {out.result="insufficient_inliers"; return out;}
  const int m=2*out.accepted;
  Eigen::MatrixXd H=Eigen::MatrixXd::Zero(m,23);
  Eigen::MatrixXd R=Eigen::MatrixXd::Zero(m,m);
  Eigen::VectorXd residual(m);
  for (int i=0;i<out.accepted;++i) {
    H.block(i*2,0,2,23)=good[i].H;
    R.block<2,2>(i*2,i*2)=good[i].R;
    residual.segment<2>(2*i)=good[i].residual;
  }
  const Eigen::MatrixXd S=H*P0*H.transpose()+R;
  Eigen::LDLT<Eigen::MatrixXd> ldlt(S);
  if (ldlt.info()!=Eigen::Success || ldlt.vectorD().minCoeff()<=0) {
    out.result="singular_innovation"; return out;
  }
  Eigen::MatrixXd K=ldlt.solve(H*P0).transpose(); // 23 x 2N
  // Schmidt-style fixed calibration: do not move fixed extrinsics through
  // pose/extrinsic cross-covariances. Joseph form below retains their covariance.
  if(cam.use_lidar_chain && !opt.estimate_extrinsics)K.middleRows(6,6).setZero();
  const Vec23 dx=K*residual;
  out.dx_position_m=dx.segment<3>(0).norm();
  out.dx_rotation_rad=dx.segment<3>(3).norm();
  if (!dx.allFinite() ||
      (opt.limit_pose_step &&
       (out.dx_position_m>opt.max_position_step_m || out.dx_rotation_rad>opt.max_rotation_step_rad))) {
    out.result="unsafe_large_correction"; return out;
  }
  state_ikfom xnew=x0;
  xnew.boxplus(dx);
  Vec23 state_check=Vec23::Zero();xnew.boxminus(state_check,x0);
  if(!state_check.allFinite()){out.result="state_invalid";return out;}
  const Mat23 I=Mat23::Identity();
  const Mat23 A=I-K*H;
  Mat23 Pnew=A*P0*A.transpose()+K*R*K.transpose(); // Joseph form
  const Mat23 G=resetJacobian(x0,xnew,dx,opt.reset_difference_epsilon);
  if (!G.allFinite()) {out.result="reset_jacobian_invalid"; return out;}
  Pnew=G*Pnew*G.transpose();
  Pnew=0.5*(Pnew+Pnew.transpose()).eval();
  Eigen::SelfAdjointEigenSolver<Mat23> eig(Pnew);
  if (eig.info()!=Eigen::Success || !Pnew.allFinite()) {
    out.result="covariance_invalid"; return out;
  }
  out.min_eig_p_after=eig.eigenvalues().minCoeff();
  out.trace_p_after=Pnew.trace();
  if (out.min_eig_p_after < -1e-9) {out.result="covariance_not_psd"; return out;}
  if (!opt.enable_state_write) {out.result="shadow_ok"; return out;}
  kf.change_x(xnew);
  kf.change_P(Pnew);
  out.state_written=true;
  out.result="updated";
  return out;
}
} // namespace lvi_m2b0
