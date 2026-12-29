#pragma once
#include "lvi_visual_eskf.hpp"
#include <chrono>
namespace lvi_joint {
template<class D> auto whiten(const Eigen::MatrixBase<D>& a,const Eigen::Matrix2d& L,double common_variance){
 return (std::sqrt(common_variance)*L.triangularView<Eigen::Lower>().solve(a)).eval();
}
struct Selected {lvi_m2b0::Observation observation;Eigen::Matrix2d L;};
struct Prepared {
 lvi_m2b0::Camera camera;lvi_m2b0::Options options;
 std::vector<Selected,Eigen::aligned_allocator<Selected>> selected;
 bool failed=false;int append_calls=0,last_rows=0;
 int64_t first_append_ns=0,first_point_ready_ns=0,first_line_ready_ns=0;
 static int64_t wallNs(){return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();}
 void clear(){selected.clear();failed=false;append_calls=last_rows=0;first_append_ns=first_point_ready_ns=first_line_ready_ns=0;}
 bool prepare(const state_ikfom& x,const lvi_m2b0::Mat23& P,
              const lvi_m2b0::Batch& batch,const lvi_m2b0::Camera& cam,const lvi_m2b0::Options& opt){
  clear();camera=cam;options=opt;std::set<std::pair<bool,std::uint64_t>> used;
  for(const auto&o:batch.tracks){
   if(opt.max_observations>0 && static_cast<int>(selected.size())>=opt.max_observations)break;
   if(!used.emplace(o.is_line,o.mp_id).second)continue;
   lvi_m2b0::Linearized a;if(!lvi_m2b0::linearize(x,cam,o,opt,a))continue;
   Eigen::Matrix2d S=a.H*P*a.H.transpose()+a.R;Eigen::LDLT<Eigen::Matrix2d> ld(S);
   if(ld.info()!=Eigen::Success || ld.vectorD().minCoeff()<=0)continue;
   const double nis=a.residual.dot(ld.solve(a.residual));
   if(!std::isfinite(nis)||nis<0||nis>opt.chi2_gate_2d||a.residual.norm()>opt.max_pixel_error)continue;
   const double weight=std::min(1.,opt.huber_nis_radius/std::sqrt(std::max(nis,1e-12)));
   Eigen::LLT<Eigen::Matrix2d> chol(a.R/weight);if(chol.info()!=Eigen::Success)continue;
   selected.push_back({o,chol.matrixL()});
  }
  if(static_cast<int>(selected.size())<opt.min_observations){clear();return false;}
  auto read_weight=[](const char* key){
   const char* text=std::getenv(key);
   if(!text)throw std::invalid_argument(key);
   std::size_t used=0;double value=std::stod(text,&used);
   if(text[used] || !std::isfinite(value) || value<=0)throw std::invalid_argument(key);
   return value;
  };
  const double point_weight=read_weight("LVI_CONST_POINT");
  const double line_weight=read_weight("LVI_CONST_LINE");
  for(auto& s:selected)s.L/=std::sqrt(s.observation.is_line?line_weight:point_weight);
  return true;
 }
 template<class Data> void append(const state_ikfom& x,Data& d,double common_variance){
  if(selected.empty())return;
  const bool first=append_calls==0;
  int last_point=-1,last_line=-1;
  if(first){first_append_ns=wallNs();for(size_t i=0;i<selected.size();++i){if(selected[i].observation.is_line)last_line=i;else last_point=i;}}
  ++append_calls;const int n=d.h.rows();last_rows=2*selected.size();
  d.h_x.conservativeResize(n+last_rows,12);d.h.conservativeResize(n+last_rows);
  for(std::size_t i=0;i<selected.size();++i){
   const auto&s=selected[i];lvi_m2b0::Linearized a;
   if(!lvi_m2b0::linearize(x,camera,s.observation,options,a)){failed=true;d.valid=false;return;}
   d.h_x.block(n+2*i,0,2,12)=whiten(a.H.template leftCols<12>(),s.L,common_variance);
   d.h.segment(n+2*i,2)=whiten(a.residual,s.L,common_variance);
   if(first && static_cast<int>(i)==last_line)first_line_ready_ns=wallNs();
   if(first && static_cast<int>(i)==last_point)first_point_ready_ns=wallNs();
  }
 }
};
}
