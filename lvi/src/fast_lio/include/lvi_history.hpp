#pragma once
#include "lvi_history_features.hpp"
#include <array>
#include <unordered_map>
#include <fstream>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <cmath>
// Frozen historical surfaces are in the current odometry coordinates.
// Never assign a second residual to a return already used by the live map.
namespace lvi_history {
using Vec=Eigen::Vector3d;
using Key=std::array<int,3>;
struct Hash {
 size_t operator()(const Key& k)const{
   return unsigned(k[0])*73856093u ^ unsigned(k[1])*19349663u ^ unsigned(k[2])*83492791u;
 }
};
struct Patch { Vec c,n;double var=0; };
static Key cell(const Vec& v){
 return {int(std::floor(v[0]/.45)),int(std::floor(v[1]/.45)),int(std::floor(v[2]/.45))};
}
struct History {
 const char* base=std::getenv("LVI_HISTORY_DIR");
 int mask=base?std::atoi(std::getenv("LVI_HISTORY_MASK")?std::getenv("LVI_HISTORY_MASK"):"0"):0;
 bool robust=std::getenv("LVI_HISTORY_ROBUST")!=nullptr;
 int64_t last=-1,start=0,end=0,epoch=-1;
 bool active=false;
 std::unordered_map<Key,std::vector<Patch>,Hash> grid;
 std::ofstream log;
 void record(int64_t t,const char* stage,int a,int b=0){
    if(!log.is_open())log.open("history_filter.csv");
    log<<t<<','<<epoch<<','<<stage<<','<<a<<','<<b<<std::endl;
 }
 bool begin(int64_t t){
    if(!mask)return false;
    if(t==last)return active;
    last=t;active=false;
    int64_t e,b,u;int count;
    if(!(std::ifstream(std::string(base)+"/active")>>e>>b>>u>>count)
        ||t<=b||t>u||e<epoch||count<0||count>200000||u-b>5000000000LL)return false;
    if(e!=epoch){
      grid.clear();
      if(mask&1){
        std::ifstream f(std::string(base)+"/"+std::to_string(e)+".planes",std::ios::binary);
        std::ifstream var;
        if(robust)var.open(std::string(base)+"/"+std::to_string(e)+".var",std::ios::binary);
        for(int i=0;i<count;++i){
          double p[6];if(!f.read(reinterpret_cast<char*>(p),sizeof p))return false;
          Patch a{{p[0],p[1],p[2]},{p[3],p[4],p[5]}};
          if(!a.c.allFinite()||!a.n.allFinite()||std::abs(a.n.norm()-1.)>1e-4)return false;
          if(robust && (!var.read(reinterpret_cast<char*>(&a.var),sizeof(double))||a.var<0||!std::isfinite(a.var)))return false;
          grid[cell(a.c)].push_back(a);
        }
      }
      epoch=e;start=b;end=u;
    }
    return active=t>start&&t<=end;
 }
 template<class State,class Data,class Cloud>
 void radar(int64_t t,const State& s,Data& d,const Cloud& cloud,const std::vector<uint8_t>& recent,double variance){
    if(!(mask&1)||!begin(t))return;
    struct Row{Vec n,a;double r,weight;};
    std::unordered_map<Key,size_t,Hash> owners;
    int passed=0;
    std::vector<Row> rows;
    for(size_t i=0;i<recent.size();++i){
       if(recent[i])continue;
       const auto& q=cloud[i];
       Vec body=s.offset_R_L_I*Vec(q.x,q.y,q.z)+s.offset_T_L_I;
       Vec world=s.rot*body+s.pos;
       if(!world.allFinite())continue;
       Key k=cell(world);double best=.45*.45;const Patch* found=nullptr;
       for(int x=-1;x<=1;x++)for(int y=-1;y<=1;y++)for(int z=-1;z<=1;z++){
           auto it=grid.find(Key{k[0]+x,k[1]+y,k[2]+z});
           if(it==grid.end())continue;
           for(const auto& p:it->second){
             double dist=(world-p.c).squaredNorm();
             if(dist<best){found=&p;best=dist;}
           }
       }
       if(!found)continue;
       double r=found->n.dot(world-found->c);
       if(std::abs(r)>=std::min(.10,std::sqrt(body.norm())/9.))continue;
       ++passed;
       double weight=variance/(variance+.05*.05);
       if(robust){
           const double cosi=std::abs(found->n.dot(world-s.pos))/std::max(.01,body.norm());
           if(cosi<.20)continue;
           double noise=variance/(cosi*cosi)+.05*.05+found->var;
           // Plane quality, registration uncertainty and Cauchy influence.
           weight=variance/(noise+r*r)*(1.-best/(.45*.45));
       }
       Row row{found->n,body.cross(s.rot.conjugate()*found->n),r,weight};
       if(robust){
           auto owner=owners.emplace(cell(found->c),rows.size());
           if(!owner.second){
               auto& prev=rows[owner.first->second];
               if(row.weight>prev.weight)prev=row;
               continue;
           }
       }
       rows.push_back(row);
    }
    if(robust)record(t,"radar_gate",passed,int(rows.size()));
    record(t,"radar",int(rows.size()),int(d.h.rows()));
    if(rows.empty())return;
    // Conservative floor for uncertainty of historical planes and loop alignment.

    int n=d.h.rows();d.h_x.conservativeResize(n+rows.size(),12);d.h.conservativeResize(n+rows.size());
    for(const auto& r:rows){
      const double w=std::sqrt(r.weight);
      d.h_x.row(n).setZero();
      d.h_x.row(n).segment(0,3)=w*r.n.transpose();
      d.h_x.row(n).segment(3,3)=w*r.a.transpose();
      d.h(n++)=-w*r.r;
    }
 }
 static bool same(const lvi_m2b0::Observation& a,const lvi_m2b0::Observation& b){
    if(a.is_line!=b.is_line)return false;
    if(a.mp_id==b.mp_id)return true;
    if(!a.is_line)return (a.uv_undist-b.uv_undist).squaredNorm()<4.;
    Eigen::Vector2d u=a.image_end-a.uv_undist,v=b.image_end-b.uv_undist;
    double l=u.norm(),m=v.norm();if(l<1||m<1)return true;
    u/=l;Eigen::Vector2d p=b.uv_undist-a.uv_undist,q=p+v;
    if(std::abs(u.dot(v))<.98*m)return false;
    Eigen::Vector2d n(-u.y(),u.x());
    if(std::max(std::abs(n.dot(p)),std::abs(n.dot(q)))>3)return false;
    return std::min(l,std::max(u.dot(p),u.dot(q)))-std::max(0.,std::min(u.dot(p),u.dot(q)))>.25*std::min(l,m);
 }
 std::set<std::pair<bool,uint64_t>> extra;
 bool reuse=std::getenv("LVI_HISTORY_REUSE")!=nullptr;
 int64_t loaded=-1;
 std::vector<history_features::Landmark> landmarks[2];
 void reuse_features(int64_t t,uint64_t frame,lvi_m2b0::Batch& batch,const state_ikfom& x,const lvi_m2b0::Camera& cam){
    using namespace history_features;
    extra.clear();
    if(!(mask&6)||!begin(t))return;
    auto tic=lvi_joint::Prepared::wallNs();
    std::string prefix=std::string(base)+"/"+std::to_string(epoch);
    if(loaded!=epoch){
       for(int k=1;k<=2;k++)if(mask&(1<<k)){
          if(!load(prefix+".map"+std::to_string(k),epoch,landmarks[k-1])){record(t,"map_missing",k);return;}
       }
       loaded=epoch;
    }
    const Eigen::Matrix3d R=cam.R_CL*x.offset_R_L_I.toRotationMatrix().transpose();
    const Eigen::Matrix3d A=R*x.rot.toRotationMatrix().transpose();
    const Vec b=cam.t_CL-R*x.offset_T_L_I-A*x.pos;
    auto project=[&](const double* xyz,double& u,double& v){
       Vec q=A*Eigen::Map<const Vec>(xyz)+b;if(q.z()<=.2||!q.allFinite())return false;
       u=cam.fx*q.x()/q.z()+cam.cx;v=cam.fy*q.y()/q.z()+cam.cy;
       return std::isfinite(u)&&std::isfinite(v);
    };
    int matched[2]={},added[2]={},missing=0;
    for(int k=1;k<=2;k++){
       if(!(mask&(1<<k)))continue;
       std::vector<history_features::Feature> f;
       if(!load(history_features::path(base,k,t),t,f)){missing|=1<<k;continue;}
       const auto& map=landmarks[k-1];
       auto candidates=associate(k,map,f,project);
       std::vector<bool> used(f.size());
       for(const auto& c:candidates){
          if(used[c.pixel])continue;
          used[c.pixel]=true;matched[k-1]++;
          const auto& m=map[c.landmark];auto p=f[c.pixel].uv;
          lvi_m2b0::Observation o;o.mp_id=m.id;o.frame_id=frame;o.is_line=k==2;
          o.pw_odom=Eigen::Map<const Vec>(m.xyz);o.world_end=Eigen::Map<const Vec>(m.xyz+3);
          o.uv_undist={p[0],p[1]};o.image_end={p[2],p[3]};o.sigma_px=std::max(2.,m.sigma);
          if(std::any_of(batch.tracks.begin(),batch.tracks.end(),[&](const auto& r){return same(o,r);}))continue;
          batch.tracks.push_back(o);extra.emplace(o.is_line,m.id);added[k-1]++;
       }
    }
    record(t,"vision_matched",matched[0],matched[1]);
    if(missing)record(t,"vision_late",bool(missing&2),bool(missing&4));
    record(t,"vision_extra",added[0],added[1]);
    record(t,"vision_us",int((lvi_joint::Prepared::wallNs()-tic)/1000));
 }
 void committed(int64_t t,const lvi_joint::Prepared& batch,bool written){
    if(!reuse||!active||last!=t)return;
    int n[2]={};
    if(written)for(const auto& v:batch.selected){
      const auto& o=v.observation;
      if(extra.count({o.is_line,o.mp_id}))++n[o.is_line];
    }
    record(t,"vision_written",n[0],n[1]);
 }
 void vision(int64_t t,uint64_t frame,lvi_m2b0::Batch& batch){
    extra.clear();
    if(!(mask&6)||!begin(t))return;
    std::ifstream f(std::string(base)+"/"+std::to_string(epoch)+"-"+std::to_string(t)+".obs");
    if(!f){record(t,"vision_late",0);return;}
    int kind;uint64_t id;double p[11];int a=0,b=0;
    while(f>>kind>>id){
       for(auto& x:p)if(!(f>>x)||!std::isfinite(x))return;
       if((kind!=1&&kind!=2)||!(mask&(1<<kind)))continue;
       lvi_m2b0::Observation o;o.mp_id=id;o.frame_id=frame;o.is_line=kind==2;
       o.pw_odom={p[0],p[1],p[2]};o.world_end={p[3],p[4],p[5]};
       o.uv_undist={p[6],p[7]};o.image_end={p[8],p[9]};o.sigma_px=std::max(2.,p[10]);
       if(std::any_of(batch.tracks.begin(),batch.tracks.end(),[&](const auto& r){return same(o,r);}))continue;
       batch.tracks.push_back(o);extra.emplace(o.is_line,id);
       if(o.is_line)++b;else ++a;
    }
    record(t,"vision_extra",a,b);
 }
 void selected(int64_t t,const lvi_joint::Prepared& batch){
    if(extra.empty()||last!=t)return;
    int a=0,b=0;
    for(const auto& v:batch.selected){
       const auto& o=v.observation;
       if(extra.count({o.is_line,o.mp_id})){if(o.is_line)++b;else ++a;}
    }
    record(t,"vision_selected",a,b);
 }
};
static History history;
}
