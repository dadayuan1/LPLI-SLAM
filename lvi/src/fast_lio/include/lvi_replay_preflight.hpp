#pragma once
#include "lvi_visual_eskf.hpp"
namespace lvi_replay {
using namespace lvi_m2b0;
inline Report lowRankPreflight(Filter &kf, double state_stamp, const Batch &batch,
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
  // R is block diagonal and the prior has rank <= 23. Woodbury avoids
  // constructing/factorizing a 2N-by-2N innovation matrix. Keep the SAME
  // individual gates, Huber weights, fixed-calibration mask and Joseph/reset.
  Mat23 information=Mat23::Zero();
  for(const auto& a:good){
    Eigen::LDLT<Eigen::Matrix2d> r(a.R);
    if(r.info()!=Eigen::Success||r.vectorD().minCoeff()<=0){out.result="singular_innovation";return out;}
    information.noalias()+=a.H.transpose()*r.solve(a.H);
  }
  const Mat23 root=prior_eig.eigenvectors()*prior_eig.eigenvalues().cwiseMax(0.).cwiseSqrt().asDiagonal();
  const Mat23 reduced=(Mat23::Identity()+root.transpose()*information*root).eval();
  Eigen::LDLT<Mat23> factor(reduced);
  if(factor.info()!=Eigen::Success||factor.vectorD().minCoeff()<=0){out.result="singular_innovation";return out;}
  const Mat23 posterior=(root*factor.solve(root.transpose())).eval();
  Vec23 dx=Vec23::Zero();Mat23 KH=Mat23::Zero(),KRK=Mat23::Zero();
  for(const auto& a:good){
    Eigen::LDLT<Eigen::Matrix2d> r(a.R);
    Eigen::Matrix<double,23,2> K=posterior*r.solve(a.H).transpose();
    if(cam.use_lidar_chain&&!opt.estimate_extrinsics)K.middleRows(6,6).setZero();
    dx.noalias()+=K*a.residual;KH.noalias()+=K*a.H;KRK.noalias()+=K*a.R*K.transpose();
  }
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
  const Mat23 A=I-KH;
  Mat23 Pnew=A*P0*A.transpose()+KRK; // Joseph form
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
}
