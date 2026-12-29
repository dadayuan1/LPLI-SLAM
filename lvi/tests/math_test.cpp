#include "Marginalization.hpp"
#include <iostream>
#include <random>
struct Linear:ceres::SizedCostFunction<4,3,3>{Eigen::Matrix<double,4,6> J;Linear(){J.setRandom();}bool Evaluate(double const* const* p,double* r,double** j)const override{Eigen::Map<Eigen::Vector4d> y(r);y=J.leftCols<3>()*Eigen::Map<const Eigen::Vector3d>(p[0])+J.rightCols<3>()*Eigen::Map<const Eigen::Vector3d>(p[1]);if(j){if(j[0]){Eigen::Map<Eigen::Matrix<double,4,3,Eigen::RowMajor>> out(j[0]);out=J.leftCols<3>();}if(j[1]){Eigen::Map<Eigen::Matrix<double,4,3,Eigen::RowMajor>> out(j[1]);out=J.rightCols<3>();}}return true;}};
int main(){
 for(int trial=0;trial<30;++trial){
  Eigen::MatrixXd J=Eigen::MatrixXd::Random(100,24);J.array()*=(Eigen::MatrixXd::Random(100,24).array()>.4).cast<double>();J.topRows(24)+=Eigen::MatrixXd::Identity(24,24);Eigen::VectorXd r=Eigen::VectorXd::Random(100);
  if(trial%3==0)J.col(3)=J.col(2);
  unsetenv("LVI_BA_SPARSE_POSTERIOR");auto a=marginal::eliminate(J,r,12,{});setenv("LVI_BA_SPARSE_POSTERIOR","1",1);auto b=marginal::eliminate(J,r,12,{});
  if((a.A.transpose()*a.A-b.A.transpose()*b.A).norm()>1e-8 ||(a.A.transpose()*a.b-b.A.transpose()*b.b).norm()>1e-8)throw std::runtime_error("prior_information_mismatch");
  double x[3]={1,2,3},y[3]={4,5,6};ceres::Problem p;for(int k=0;k<20;++k)p.AddResidualBlock(new Linear,new ceres::HuberLoss(10),x,y);
  unsetenv("LVI_BA_SPARSE_POSTERIOR");auto c=marginal::covariance(p,{x,y});setenv("LVI_BA_SPARSE_POSTERIOR","1",1);auto d=marginal::covariance(p,{x,y});if((c-d).norm()>1e-9*c.norm())throw std::runtime_error("selected_covariance_mismatch");
 }
 std::cout<<"PASS 30 robust full covariance and QR prior information equivalence cases; fast="<<marginal::sparseCovUsed<<" fallback="<<marginal::sparseCovFallback<<std::endl;
}
