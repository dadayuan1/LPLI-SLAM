#pragma once
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <chrono>
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>

namespace lvi_ba_covariance {
// BA and ESIKF reuse observations, and the fixed-boundary BA has no calibrated
// marginal covariance. Do NOT perform an independent Kalman information update.
// Instead approximate the old distribution's second moment about the new
// nominal state. This is a conservative recentering policy, NOT a BA posterior:
// f(e)=(x_old boxplus e) boxminus x_BA; d=f(0), J=df/de at zero;
// P_new=J P_old J^T + d d^T. Keep all 23-state cross terms, including S2 gravity.
// The extra PSD term represents disagreement; it is not additional measurement
// information or a guarantee of nonlinear statistical consistency.
struct Result {
 Eigen::MatrixXd before, jacobian, transported, after;
 Eigen::VectorXd displacement;
 double minBefore=0,minAfter=0,jacobianError=0,elapsedMs=0;
};
inline double checkedMinimum(const Eigen::MatrixXd& p){
 if(!p.allFinite()||p.rows()!=p.cols()||(p-p.transpose()).norm()>1e-8*std::max(1.,p.norm()))
  throw std::runtime_error("BA_covariance_nonfinite_or_asymmetric");
 Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(p);
 if(es.info()!=Eigen::Success||es.eigenvalues().minCoeff()<=0)
  throw std::runtime_error("BA_covariance_not_positive_definite");
 return es.eigenvalues().minCoeff();
}
template<class State,class Covariance>
Result recenter(const State& oldState,const State& newState,const Covariance& covariance){
 const auto start=std::chrono::steady_clock::now();
 constexpr int N=State::DOF;
 using Tangent=Eigen::Matrix<typename State::scalar,N,1>;
 Result r;r.before=covariance;
 if(r.before.rows()!=N||r.before.cols()!=N)throw std::runtime_error("BA_covariance_dimension");
 r.minBefore=checkedMinimum(r.before);
 Tangent d;oldState.boxminus(d,newState);r.displacement=d;
 if(!d.allFinite())throw std::runtime_error("BA_covariance_invalid_displacement");
 auto derivative=[&](double h){
  Eigen::MatrixXd j(N,N);
  for(int k=0;k<N;++k){
   Tangent e=Tangent::Zero(),plus,minus;e[k]=h;
   State a=oldState,b=oldState;a.boxplus(e);e[k]=-h;b.boxplus(e);
   a.boxminus(plus,newState);b.boxminus(minus,newState);
   j.col(k)=(plus-minus)/(2*h);
  }
  return j;
 };
 if(d.norm()<1e-14)r.jacobian=Eigen::MatrixXd::Identity(N,N);
 else {
  r.jacobian=derivative(1e-5);const Eigen::MatrixXd coarse=derivative(2e-5);
  r.jacobianError=(r.jacobian-coarse).norm();
  if(!r.jacobian.allFinite()||!coarse.allFinite()||r.jacobianError>1e-6*std::max(1.,r.jacobian.norm()))
   throw std::runtime_error("BA_covariance_unstable_manifold_jacobian");
 }
 r.transported=r.jacobian*((r.before+r.before.transpose())*.5)*r.jacobian.transpose();
 r.after=r.transported+d*d.transpose();
 r.after=((r.after+r.after.transpose())*.5).eval();
 r.minAfter=checkedMinimum(r.after);
 r.elapsedMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
 return r;
}
inline void log(const std::string& directory,uint64_t seq,int64_t stamp,const Result& r){
 const auto path=directory+"/filter_covariance.csv";
 std::ifstream existing(path);const bool fresh=!existing.good();existing.close();
 std::ofstream f(path,std::ios::app);if(!f)throw std::runtime_error("BA_covariance_log_open");
 const int n=r.before.rows();
 if(fresh){
  f<<"seq,stamp_ns,compute_ms,min_before,min_after,jacobian_error";
  for(const char* name:{"before","jacobian","after"})for(int i=0;i<n;++i)for(int j=0;j<n;++j)f<<','<<name<<'_'<<i<<'_'<<j;
  for(int i=0;i<n;++i)f<<",delta_"<<i;f<<'\n';
 }
 f<<std::setprecision(17)<<seq<<','<<stamp<<','<<r.elapsedMs<<','<<r.minBefore<<','<<r.minAfter<<','<<r.jacobianError;
 for(const Eigen::MatrixXd* p:{&r.before,&r.jacobian,&r.after})for(int i=0;i<n;++i)for(int j=0;j<n;++j)f<<','<<(*p)(i,j);
 for(int i=0;i<n;++i)f<<','<<r.displacement[i];f<<'\n';f.flush();
 if(!f)throw std::runtime_error("BA_covariance_log_write");
}
}
