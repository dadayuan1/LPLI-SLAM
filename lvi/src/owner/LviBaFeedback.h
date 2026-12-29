#pragma once
// Experimental synchronous feedback protocol. Enabled only by an explicit
// per-run local control directory. No sensor residual is added by this code.
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/Eigenvalues>
#include <map>
#include <iomanip>
#include <array>
#include <vector>
#include <set>
#include <string>
#include <fstream>
#include <stdexcept>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <cstdint>
namespace lvi_ba_feedback {
using State=std::array<double,16>; // p xyz, quaternion xyzw, v xyz, bg xyz, ba xyz
struct Keyframe { uint64_t id=0; int64_t stamp=0; State camera{}; };
struct Point { uint64_t id=0; std::array<double,3> p{}; };
struct Line { uint64_t id=0; std::array<double,6> nd{}; };
struct PointCovariance {uint64_t id=0;std::array<double,9> c{};};
struct Rejection {uint64_t kf=0,id=0;};
struct Packet {
    uint64_t run=0,seq=0,map=0,kf=0;int64_t stamp=0,readyStamp=0;
    bool delayed=false;int64_t anchorStamp=0;State anchorBefore{};
    State before{},after{};std::array<double,3> gravity{};
    bool hasPointMeta=false;std::vector<Rejection> rejections;std::vector<PointCovariance> pointCovariances;
    bool hasCovariance=false;std::array<double,529> covariance{};
    std::array<double,7> extrinsic{};std::array<double,10> beforeShared{};
    std::vector<Keyframe> keyframes;std::vector<Point> points;std::vector<Line> lines;
};
inline std::string directory(){const char* p=std::getenv("LVI_BA_FEEDBACK_DIR");return p?p:"";}
inline Eigen::Vector3d position(const State& s){return {s[0],s[1],s[2]};}
inline Eigen::Quaterniond rotation(const State& s){return Eigen::Quaterniond(s[6],s[3],s[4],s[5]).normalized();}
template<size_t N> inline void numbers(std::istream& in,std::array<double,N>& a){
    for(auto& x:a)if(!(in>>x)||!std::isfinite(x))throw std::runtime_error("invalid_numeric_payload");
}
inline void state(std::istream& in,State& s){
    numbers(in,s);double n=0;for(int i=3;i<7;++i)n+=s[i]*s[i];
    if(std::abs(n-1)>1e-4)throw std::runtime_error("invalid_quaternion");
}
inline bool read(Packet& p,uint64_t alreadyApplied=0){
    const auto dir=directory();if(dir.empty())return false;
    std::ifstream f(dir+"/prepare");if(!f)return false;
    std::string magic;size_t nk=0,np=0,nl=0;
    if(!(f>>magic>>p.run>>p.seq>>p.stamp>>p.map>>p.kf>>p.readyStamp) || (magic!="LVI_BA_V1"&&magic!="LVI_BA_V2"&&magic!="LVI_BA_V3"&&magic!="LVI_BA_V4") || !p.run || !p.seq || p.stamp<=0 || p.readyStamp<=0)
        throw std::runtime_error("invalid_transaction_header");
    if(p.seq<=alreadyApplied)return false;
    p.delayed=magic=="LVI_BA_V4";p.anchorStamp=p.stamp;
    if(p.delayed){if(!(f>>p.anchorStamp)||p.anchorStamp>p.stamp)throw std::runtime_error("invalid_anchor_stamp");state(f,p.anchorBefore);}
    state(f,p.before);state(f,p.after);numbers(f,p.gravity);
    p.hasCovariance=magic!="LVI_BA_V1";p.hasPointMeta=magic=="LVI_BA_V3";p.rejections.clear();p.pointCovariances.clear();
    if(p.hasCovariance){
        numbers(f,p.beforeShared);numbers(f,p.extrinsic);numbers(f,p.covariance);
        double n=0;for(int i=3;i<7;++i)n+=p.extrinsic[i]*p.extrinsic[i];
        if(std::abs(n-1)>1e-4)throw std::runtime_error("invalid_BA_extrinsic_quaternion");
        n=0;for(int i=6;i<10;++i)n+=p.beforeShared[i]*p.beforeShared[i];
        if(std::abs(n-1)>1e-4)throw std::runtime_error("invalid_before_extrinsic_quaternion");
    }
    if(!(f>>nk>>np>>nl)||nk==0||nk>10000||np>1000000||nl>100000)throw std::runtime_error("invalid_payload_counts");
    p.keyframes.resize(nk);p.points.resize(np);p.lines.resize(nl);
    std::set<uint64_t> ids;bool found=false;
    for(auto& k:p.keyframes){
        if(!(f>>k.id>>k.stamp)||!ids.insert(k.id).second||k.stamp<=0||k.stamp>p.stamp+2000)throw std::runtime_error("invalid_keyframe_payload");
        state(f,k.camera);if(k.id==p.kf && std::llabs(k.stamp-p.anchorStamp)<=2000)found=true;
    }
    if(!found)throw std::runtime_error("missing_target_keyframe");
    ids.clear();for(auto& x:p.points){if(!(f>>x.id)||!ids.insert(x.id).second)throw std::runtime_error("duplicate_point");numbers(f,x.p);}
    ids.clear();for(auto& x:p.lines){
        if(!(f>>x.id)||!ids.insert(x.id).second)throw std::runtime_error("duplicate_line");numbers(f,x.nd);
        Eigen::Vector3d n(x.nd[0],x.nd[1],x.nd[2]),d(x.nd[3],x.nd[4],x.nd[5]);
        if(std::abs(d.norm()-1)>1e-4||std::abs(n.dot(d))>1e-4)throw std::runtime_error("invalid_plucker_line");
    }
    if(p.hasPointMeta){size_t nr=0,nc=0;if(!(f>>nr>>nc)||nr>1000000||nc>1000000)throw std::runtime_error("invalid_point_meta_counts");
        std::set<std::pair<uint64_t,uint64_t>> pairs;p.rejections.resize(nr);p.pointCovariances.resize(nc);
        for(auto& r:p.rejections)if(!(f>>r.kf>>r.id)||r.kf>p.kf||!pairs.emplace(r.kf,r.id).second)throw std::runtime_error("invalid_point_rejection");
        ids.clear();for(auto& c:p.pointCovariances){if(!(f>>c.id)||!ids.insert(c.id).second)throw std::runtime_error("invalid_point_covariance_id");numbers(f,c.c);
            Eigen::Map<const Eigen::Matrix<double,3,3,Eigen::RowMajor>> C(c.c.data());Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> e(C);
            if((C-C.transpose()).norm()>1e-8||e.info()!=Eigen::Success||e.eigenvalues()[0]<0)throw std::runtime_error("invalid_point_covariance");}
    }
    std::string tail;if(f>>tail)throw std::runtime_error("trailing_payload");
    return true;
}
inline bool committed(const Packet& p){
    std::ifstream f(directory()+"/commit");uint64_t run=0,seq=0;return bool(f>>run>>seq)&&run==p.run&&seq==p.seq;
}
inline void ack(const std::string& owner,const Packet& p,const std::string& phase,const std::string& detail="ok"){
    const auto path=directory()+"/"+owner+".ack",tmp=path+".tmp";
    {std::ofstream f(tmp);if(!f)throw std::runtime_error("ack_open_failed");f<<p.run<<' '<<p.seq<<' '<<p.stamp<<' '<<phase<<' '<<detail<<'\n';f.flush();if(!f)throw std::runtime_error("ack_write_failed");}
    if(std::rename(tmp.c_str(),path.c_str()))throw std::runtime_error("ack_publish_failed");
}
// The visual owner publishes this snapshot before its applied ACK. The filter
// consumes it under the same run/sequence/map revision barrier.
inline void writePointState(const Packet& p,const std::map<uint64_t,Eigen::Matrix3d>& covs,const std::set<uint64_t>& bad){
    const auto path=directory()+"/visual_point_state",tmp=path+".tmp";
    {std::ofstream f(tmp);f<<std::setprecision(17)<<p.run<<' '<<p.seq<<' '<<p.map<<' '<<p.stamp<<' '<<covs.size()<<' '<<bad.size()<<'\n';
     for(const auto& kv:covs){f<<kv.first;for(int i=0;i<3;++i)for(int j=0;j<3;++j)f<<' '<<kv.second(i,j);f<<'\n';}for(auto id:bad)f<<id<<'\n';f.flush();if(!f)throw std::runtime_error("point_state_write_failed");}
    if(std::rename(tmp.c_str(),path.c_str()))throw std::runtime_error("point_state_publish_failed");
}
inline void readPointState(const Packet& p,std::map<uint64_t,Eigen::Matrix3d>& covs,std::set<uint64_t>& bad){
    std::ifstream f(directory()+"/visual_point_state");uint64_t run,seq,map;int64_t stamp;size_t nc,nb;
    if(!(f>>run>>seq>>map>>stamp>>nc>>nb)||run!=p.run||seq!=p.seq||map!=p.map||stamp!=p.stamp||nc>1000000||nb>1000000)throw std::runtime_error("stale_point_state");
    std::map<uint64_t,Eigen::Matrix3d> next;std::set<uint64_t> deleted;
    for(size_t k=0;k<nc;++k){uint64_t id;std::array<double,9> a;if(!(f>>id)||next.count(id))throw std::runtime_error("invalid_point_state_id");numbers(f,a);Eigen::Matrix3d C=Eigen::Map<const Eigen::Matrix<double,3,3,Eigen::RowMajor>>(a.data());Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> e(C);if((C-C.transpose()).norm()>1e-8||e.info()!=Eigen::Success||e.eigenvalues()[0]<0)throw std::runtime_error("invalid_point_state_covariance");next[id]=C;}
    for(size_t k=0;k<nb;++k){uint64_t id;if(!(f>>id)||!deleted.insert(id).second||next.count(id))throw std::runtime_error("invalid_deleted_point");}
    std::string tail;if(f>>tail)throw std::runtime_error("point_state_trailing_payload");covs.swap(next);bad.insert(deleted.begin(),deleted.end());
}
inline void replayed(const Packet& p,State& stateOut,std::array<double,3>& g,std::array<double,7>& e,std::array<double,529>& cov){
 std::ifstream f(directory()+"/replayed");uint64_t run=0,seq=0;int64_t stamp=0;
 if(!(f>>run>>seq>>stamp)||run!=p.run||seq!=p.seq||stamp!=p.stamp)throw std::runtime_error("stale_replayed_result");
 state(f,stateOut);numbers(f,g);numbers(f,e);numbers(f,cov);
}
inline bool same(const State& a,const State& b,double tolerance=1e-5){
    for(int i=0;i<16;++i)if(i<3||i>6)if(std::abs(a[i]-b[i])>tolerance)return false;
    return Eigen::AngleAxisd(rotation(a).conjugate()*rotation(b)).angle()<tolerance;
}
} // namespace lvi_ba_feedback
