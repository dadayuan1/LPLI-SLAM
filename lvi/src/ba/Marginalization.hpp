#pragma once
#include <ceres/ceres.h>
#include <ceres/covariance.h>
#include <ceres/sphere_manifold.h>
#include <ceres/product_manifold.h>
#include <Eigen/QR>
#include <Eigen/SparseQR>
#include <Eigen/SparseCholesky>
#include <cstdlib>
#include <Eigen/Eigenvalues>
#include <map>
#include <set>
#include <memory>
#include <stdexcept>
namespace marginal {
inline bool fastMath(){const char* v=std::getenv("LVI_BA_SPARSE_POSTERIOR");return v&&std::string(v)=="1";}
inline thread_local int sparseCovUsed=0,sparseCovFallback=0;

struct Block {
 std::string key;int kind=0,size=3;std::vector<double> reference;
 int tangent()const{return kind==1?3:kind==2?2:kind==3?4:size;}
 std::unique_ptr<ceres::Manifold> manifold()const {
  if(kind==1)return std::unique_ptr<ceres::Manifold>(new ceres::QuaternionManifold);
  if(kind==2)return std::unique_ptr<ceres::Manifold>(new ceres::SphereManifold<3>);
  if(kind==3)return std::unique_ptr<ceres::Manifold>(new ceres::ProductManifold<ceres::QuaternionManifold,ceres::EuclideanManifold<1>>);
  return {};
 }
 Eigen::VectorXd minus(const double* value)const {
  Eigen::VectorXd out(tangent());auto m=manifold();
  if(m)m->Minus(value,reference.data(),out.data());
  else for(int i=0;i<size;++i)out[i]=value[i]-reference[i];
  return out;
 }
 void normalize(std::vector<double>& x)const{
  if(kind==1||kind==3){double n=0;for(int i=0;i<4;++i)n+=x[i]*x[i];n=std::sqrt(n);for(int i=0;i<4;++i)x[i]/=n;}
  if(kind==2){double n=0,r=0;for(int i=0;i<3;++i){n+=x[i]*x[i];r+=reference[i]*reference[i];}for(int i=0;i<3;++i)x[i]*=std::sqrt(r/n);}
 }
 Eigen::MatrixXd minusJacobian(const double* value)const {
  Eigen::MatrixXd j=Eigen::MatrixXd::Zero(tangent(),size);
  if(kind==0){j.setIdentity();return j;}
  constexpr double h=1e-6;
  for(int k=0;k<size;++k){std::vector<double>a(value,value+size),b=a;a[k]+=h;b[k]-=h;normalize(a);normalize(b);j.col(k)=(minus(a.data())-minus(b.data()))/(2*h);}
  return j;
 }
};
struct Prior {
 std::vector<Block> blocks;Eigen::MatrixXd A;Eigen::VectorXd b;
 bool empty()const{return blocks.empty();}
};
struct PriorCost:ceres::CostFunction {
 Prior p;
 explicit PriorCost(const Prior& prior):p(prior){set_num_residuals(p.A.rows());for(auto& b:p.blocks)mutable_parameter_block_sizes()->push_back(b.size);}
 bool Evaluate(double const* const* values,double* residual,double** jacobians)const override {
  Eigen::VectorXd dx(p.A.cols());int offset=0;
  for(size_t i=0;i<p.blocks.size();++i){const auto& b=p.blocks[i];dx.segment(offset,b.tangent())=b.minus(values[i]);
   if(jacobians&&jacobians[i]){Eigen::Map<Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>> j(jacobians[i],p.A.rows(),b.size);j=p.A.middleCols(offset,b.tangent())*b.minusJacobian(values[i]);}offset+=b.tangent();}
  Eigen::Map<Eigen::VectorXd> r(residual,p.A.rows());r=p.A*dx+p.b;return r.allFinite();
 }
};
// Orthogonal projection removes eliminated variables without forming J^T J.
inline Prior eliminate(const Eigen::MatrixXd& J,const Eigen::VectorXd& residual,int eliminated,std::vector<Block> kept){
 if(J.rows()!=residual.size()||eliminated<0||eliminated>J.cols()||!J.allFinite()||!residual.allFinite())throw std::runtime_error("invalid marginal linearization");
 Eigen::MatrixXd tail(J.rows(),J.cols()-eliminated+1);tail.leftCols(J.cols()-eliminated)=J.rightCols(J.cols()-eliminated);tail.rightCols(1)=residual;
 if(eliminated && fastMath()){
   Eigen::SparseMatrix<double> left=J.leftCols(eliminated).sparseView();
   Eigen::SparseQR<Eigen::SparseMatrix<double>,Eigen::COLAMDOrdering<int>> qr;
   double scale=0;for(int c=0;c<eliminated;++c)scale=std::max(scale,J.col(c).norm());
   qr.setPivotThreshold(1e-10*scale);qr.compute(left);
   if(qr.info()!=Eigen::Success)throw std::runtime_error("sparse_marginal_QR_failed");
   const int rank=qr.rank();tail=(qr.matrixQ().transpose()*tail).eval();tail=tail.bottomRows(J.rows()-rank).eval();
 }else if(eliminated){Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(J.leftCols(eliminated));qr.setThreshold(1e-10);const int rank=qr.rank();tail=(qr.householderQ().adjoint()*tail).eval();tail=tail.bottomRows(J.rows()-rank).eval();}
 const int n=J.cols()-eliminated;
 if(!tail.rows()||!n)throw std::runtime_error("empty marginal prior");
 Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(tail.leftCols(n));qr.setThreshold(1e-10);const int rank=qr.rank();
 if(!rank)throw std::runtime_error("zero rank marginal prior");
 Eigen::MatrixXd compressed=qr.householderQ().adjoint()*tail;
 Prior p;p.blocks=std::move(kept);p.A=compressed.topRows(rank).leftCols(n);p.b=compressed.topRows(rank).rightCols(1);
 return p;
}
inline Prior fromProblem(ceres::Problem& problem,const std::vector<ceres::ResidualBlockId>& residuals,
 const std::vector<double*>& removed,const std::vector<double*>& retained,std::vector<Block> blocks){
 ceres::Problem::EvaluateOptions options;options.apply_loss_function=true;options.residual_blocks=residuals;options.parameter_blocks=removed;options.parameter_blocks.insert(options.parameter_blocks.end(),retained.begin(),retained.end());
 std::vector<double> r;ceres::CRSMatrix jac;double cost;
 if(!problem.Evaluate(options,&cost,&r,nullptr,&jac))throw std::runtime_error("marginal Evaluate failed");
 Eigen::MatrixXd J=Eigen::MatrixXd::Zero(jac.num_rows,jac.num_cols);
 for(int i=0;i<jac.num_rows;++i)for(int k=jac.rows[i];k<jac.rows[i+1];++k)J(i,jac.cols[k])=jac.values[k];
 int n=0;for(auto* x:removed)n+=problem.ParameterBlockTangentSize(x);
 for(size_t i=0;i<blocks.size();++i)blocks[i].reference.assign(retained[i],retained[i]+blocks[i].size);
 return eliminate(J,Eigen::Map<Eigen::VectorXd>(r.data(),r.size()),n,std::move(blocks));
}
// Selected inverse columns of the full tangent Hessian. No diagonal
// approximation or fixed landmarks. Ill-conditioned systems fall back to QR.
inline Eigen::MatrixXd sparseSelectedCovariance(ceres::Problem& problem,const std::vector<double*>& target){
 std::vector<double*> all,variable;problem.GetParameterBlocks(&all);std::map<double*,int> offsets;int n=0;
 for(auto* b:all)if(!problem.IsParameterBlockConstant(b)){offsets[b]=n;variable.push_back(b);n+=problem.ParameterBlockTangentSize(b);}
 ceres::Problem::EvaluateOptions op;op.apply_loss_function=true;op.parameter_blocks=variable;ceres::CRSMatrix crs;double cost;
 if(!problem.Evaluate(op,&cost,nullptr,nullptr,&crs)||crs.num_cols!=n)throw std::runtime_error("sparse_cov_evaluate");
 std::vector<Eigen::Triplet<double>> entries;entries.reserve(crs.values.size());
 for(int r=0;r<crs.num_rows;++r)for(int k=crs.rows[r];k<crs.rows[r+1];++k)entries.emplace_back(r,crs.cols[k],crs.values[k]);
 Eigen::SparseMatrix<double> J(crs.num_rows,n);J.setFromTriplets(entries.begin(),entries.end());
 Eigen::SparseMatrix<double> H=J.transpose()*J;
 Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> factor;factor.compute(H);
 if(factor.info()!=Eigen::Success||!factor.vectorD().allFinite()||factor.vectorD().minCoeff()<=0||factor.vectorD().minCoeff()<factor.vectorD().maxCoeff()*1e-12)throw std::runtime_error("sparse_cov_conditioning");
 std::vector<int> index;for(auto* b:target){auto it=offsets.find(b);if(it==offsets.end())throw std::runtime_error("constant_cov_target");for(int j=0;j<problem.ParameterBlockTangentSize(b);++j)index.push_back(it->second+j);}
 Eigen::MatrixXd rhs=Eigen::MatrixXd::Zero(n,index.size());for(size_t i=0;i<index.size();++i)rhs(index[i],i)=1;
 Eigen::MatrixXd x=factor.solve(rhs);if(!x.allFinite()||(H*x-rhs).norm()>1e-6*rhs.norm())throw std::runtime_error("sparse_cov_solve_residual");
 Eigen::MatrixXd C(index.size(),index.size());for(size_t i=0;i<index.size();++i)C.row(i)=x.row(index[i]);
 C=((C+C.transpose())*.5).eval();Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> e(C);
 if(e.info()!=Eigen::Success||e.eigenvalues().minCoeff()<=0)throw std::runtime_error("sparse_cov_not_SPD");return C;
}
inline Eigen::MatrixXd covariance(ceres::Problem& problem,const std::vector<double*>& blocks,const std::vector<double*>& landmarks={},std::vector<Eigen::Matrix3d>* landmarkCov=nullptr){
 if(fastMath()&&landmarks.empty()&&!landmarkCov){try{auto C=sparseSelectedCovariance(problem,blocks);++sparseCovUsed;return C;}catch(const std::exception&){++sparseCovFallback;}}
 ceres::Covariance::Options options;options.algorithm_type=ceres::SPARSE_QR;options.apply_loss_function=true;options.num_threads=1;
 ceres::Covariance cov(options);std::vector<std::pair<const double*,const double*>> pairs;
 for(size_t i=0;i<blocks.size();++i)for(size_t j=i;j<blocks.size();++j)pairs.emplace_back(blocks[i],blocks[j]);
 for(auto* p:landmarks)pairs.emplace_back(p,p);
 if(!cov.Compute(pairs,&problem))throw std::runtime_error("marginal covariance rank failure");
 int n=0;for(auto* b:blocks)n+=problem.ParameterBlockTangentSize(b);Eigen::MatrixXd result(n,n);int oi=0;
 for(size_t i=0;i<blocks.size();++i){int ni=problem.ParameterBlockTangentSize(blocks[i]),oj=oi;
  for(size_t j=i;j<blocks.size();++j){int nj=problem.ParameterBlockTangentSize(blocks[j]);Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor> block(ni,nj);
   if(!cov.GetCovarianceBlockInTangentSpace(blocks[i],blocks[j],block.data()))throw std::runtime_error("missing covariance block");
   result.block(oi,oj,ni,nj)=block;result.block(oj,oi,nj,ni)=block.transpose();oj+=nj;}oi+=ni;}
 result=((result+result.transpose())*.5).eval();Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(result);
 if(!result.allFinite()||es.info()!=Eigen::Success||es.eigenvalues().minCoeff()<=0)throw std::runtime_error("invalid marginal covariance");
 if(landmarkCov){landmarkCov->clear();for(auto* p:landmarks){Eigen::Matrix<double,3,3,Eigen::RowMajor> C;if(!cov.GetCovarianceBlockInTangentSpace(p,p,C.data()))throw std::runtime_error("missing_point_covariance");Eigen::Matrix3d M=(C+C.transpose())*.5;Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> e(M);if(!M.allFinite()||e.info()!=Eigen::Success||e.eigenvalues()[0]<=0)throw std::runtime_error("invalid_point_marginal");landmarkCov->push_back(M);}}
 return result;
}
}
