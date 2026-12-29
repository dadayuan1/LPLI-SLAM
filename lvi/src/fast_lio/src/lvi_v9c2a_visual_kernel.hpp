#pragma once
// LVI_V9C2A_VISUAL_KERNEL: bounded 23-D error-state Kalman update computation.
// Pure Eigen; NO ROS, state or map mutation. Designed for shadow numerical tests.
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <vector>
namespace lvi_v9c2a {
using V23=Eigen::Matrix<double,23,1>;
using M23=Eigen::Matrix<double,23,23>;
struct Observation {
    Eigen::Matrix<double,2,23> H=Eigen::Matrix<double,2,23>::Zero();
    Eigen::Vector2d innovation=Eigen::Vector2d::Zero();
    double sigma_px=1.0;
};
struct Result {
    bool valid=false;
    int used=0;
    V23 dx=V23::Zero();
    M23 Ppost=M23::Zero();
    double innovation_rms_px=-1;
    double posterior_trace=-1;
    const char* gate="NO_OBSERVATIONS";
};
inline Result compute(const M23& prior,const std::vector<Observation>& obs){
    Result out;out.used=static_cast<int>(obs.size());
    if(obs.size()<8 || obs.size()>48){out.gate="TRACK_COUNT";return out;}
    if(!prior.allFinite()){out.gate="NONFINITE_PRIOR";return out;}
    // Dynamic H and S are small: at most 96 measurement dimensions.
    const Eigen::Index n=static_cast<Eigen::Index>(obs.size()*2);
    Eigen::MatrixXd H=Eigen::MatrixXd::Zero(n,23);
    Eigen::VectorXd y=Eigen::VectorXd::Zero(n);
    Eigen::MatrixXd R=Eigen::MatrixXd::Zero(n,n);
    for(std::size_t k=0;k<obs.size();++k){
        const auto& m=obs[k];
        if(!m.H.allFinite()||!m.innovation.allFinite()||
           !std::isfinite(m.sigma_px)||m.sigma_px<0.1||m.sigma_px>10.0){
            out.gate="BAD_MEASUREMENT";return out;
        }
        const Eigen::Index i=static_cast<Eigen::Index>(2*k);
        H.block(i,0,2,23)=m.H;
        y.segment(i,2)=m.innovation;
        // Cautious inflation for correlated map-origin observations. NOT a proof
        // of independent map/pose uncertainty; never use as live covariance yet.
        const double var=8.0*std::max(1.0,m.sigma_px*m.sigma_px);
        R(i,i)=var; R(i+1,i+1)=var;
    }
    const M23 P=0.5*(prior+prior.transpose());
    Eigen::MatrixXd S=H*P*H.transpose()+R;
    Eigen::LDLT<Eigen::MatrixXd> ldlt(S);
    if(ldlt.info()!=Eigen::Success || (ldlt.vectorD().array()<=1e-12).any()){
        out.gate="ILL_CONDITIONED";return out;
    }
    const Eigen::MatrixXd PHt=P*H.transpose();
    const Eigen::MatrixXd K=ldlt.solve(PHt.transpose()).transpose();
    out.dx=K*y;
    const M23 I=M23::Identity();
    const M23 A=I-K*H;
    out.Ppost=A*P*A.transpose()+K*R*K.transpose(); // Joseph form
    out.Ppost=0.5*(out.Ppost+out.Ppost.transpose());
    out.innovation_rms_px=std::sqrt(y.squaredNorm()/static_cast<double>(n));
    out.posterior_trace=out.Ppost.trace();
    if(!out.dx.allFinite()||!out.Ppost.allFinite()||
       !std::isfinite(out.posterior_trace)||out.posterior_trace<=0){
        out.gate="NONFINITE_RESULT";return out;
    }
    // Hard cap: diagnostic only, never silently saturate a live correction.
    if(out.dx.segment<3>(0).norm()>0.10 || out.dx.segment<3>(3).norm()>0.035){
        out.gate="LARGE_CORRECTION";return out;
    }
    out.valid=true;out.gate="SHADOW_UPDATE_OK";return out;
}
} // namespace lvi_v9c2a
