#pragma once
// DA-LVI-SLAM architecture foundation. C++14, ROS/OpenCV/IKFoM independent.
// Does NOT perform formal visual ESIKF writes; adapters must enforce the contract.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace lvi_unified {
using Stamp = int64_t;
constexpr Stamp kSec = 1000000000LL;
inline bool validTime(Stamp t) { return t>0; }
inline Stamp seconds(double s) { return static_cast<Stamp>(std::llround(s*1.e9)); }

struct V3 {
    double x=0,y=0,z=0;
    V3()=default; V3(double a,double b,double c):x(a),y(b),z(c){}
    V3 operator+(V3 b)const{return {x+b.x,y+b.y,z+b.z};}
    V3 operator-(V3 b)const{return {x-b.x,y-b.y,z-b.z};}
    V3 operator*(double a)const{return {x*a,y*a,z*a};}
    double norm()const{return std::sqrt(x*x+y*y+z*z);}
    bool finite()const{return std::isfinite(x)&&std::isfinite(y)&&std::isfinite(z);}
};
struct Q {
    // Quaternion rotates body coordinates into world coordinates.
    double w=1,x=0,y=0,z=0;
    Q()=default; Q(double W,double X,double Y,double Z):w(W),x(X),y(Y),z(Z){}
    Q conjugate()const{return {w,-x,-y,-z};}
    Q operator*(Q b)const{return {w*b.w-x*b.x-y*b.y-z*b.z,
        w*b.x+x*b.w+y*b.z-z*b.y,w*b.y-x*b.z+y*b.w+z*b.x,
        w*b.z+x*b.y-y*b.x+z*b.w};}
    Q normalized()const{
        const double n=std::sqrt(w*w+x*x+y*y+z*z);
        if(!(n>1.e-12))throw std::runtime_error("zero quaternion");
        return {w/n,x/n,y/n,z/n};
    }
    V3 rotate(V3 p)const{
        const Q q=normalized(), v(0,p.x,p.y,p.z),r=q*v*q.conjugate();
        return {r.x,r.y,r.z};
    }
    static Q integrate(V3 rate,double dt){
        const double a=rate.norm()*dt;
        if(a<1.e-10)return Q(1,rate.x*dt*.5,rate.y*dt*.5,rate.z*dt*.5).normalized();
        const double s=std::sin(a*.5)/rate.norm();
        return Q(std::cos(a*.5),rate.x*s,rate.y*s,rate.z*s);
    }
};
struct Pose {
    Q q;V3 p;
    V3 transform(V3 v)const{return q.rotate(v)+p;}
    V3 inverseTransform(V3 v)const{return q.conjugate().rotate(v-p);}
};
struct NavPosterior {
    Stamp stamp=0;
    uint64_t worldEpoch=0,mapVersion=0;
    Pose worldFromImu;
    V3 velocity,gyroBias,accelBias,gravity{0,0,-9.81};
    bool lioCommitted=false,visualUpdated=false;
};
struct ImuSample{Stamp stamp=0;V3 gyro,accel;};


// Exact image-time posterior archive; interpolation is NOT an authority for
// permanent MP birth. Keeps only completed formal ESIKF states.
class PosteriorHistory {
    mutable std::mutex mu_;
    std::deque<NavPosterior> states_;
    size_t maxStates_;
public:
    explicit PosteriorHistory(size_t maxStates=2048):maxStates_(maxStates){}
    void reset(){std::lock_guard<std::mutex> lk(mu_);states_.clear();}
    bool append(const NavPosterior &p){
        std::lock_guard<std::mutex> lk(mu_);
        if(!p.lioCommitted||p.stamp<=0||p.worldEpoch==0||
           (!states_.empty() && (p.stamp<=states_.back().stamp ||
            p.worldEpoch!=states_.back().worldEpoch)))return false;
        states_.push_back(p);
        while(states_.size()>maxStates_)states_.pop_front();
        return true;
    }
    bool exact(Stamp t,NavPosterior &out)const{
        std::lock_guard<std::mutex> lk(mu_);
        for(auto it=states_.rbegin();it!=states_.rend();++it){
            if(it->stamp==t){out=*it;return true;}
            if(it->stamp<t)break;
        }
        return false;
    }
    bool latestBefore(Stamp t,NavPosterior &out)const{
        std::lock_guard<std::mutex> lk(mu_);
        for(auto it=states_.rbegin();it!=states_.rend();++it)
            if(it->stamp<=t){out=*it;return true;}
        return false;
    }
};

struct KeyframeQuality {
    bool trackingOk=false,bootstrap=false;
    uint64_t imageId=0,lastKfImageId=0;
    unsigned historicMatches=0,totalFeatures=0,unmappedFeatures=0;
    double changedViewRatio=0;
};
struct KeyframePolicy{
    unsigned minFrameGap=8,minimumMatches=30;
    double minUnmappedFraction=.25,minViewChange=.12;
    bool needed(const KeyframeQuality&q)const{
        if(q.bootstrap)return true;
        if(!q.trackingOk||q.totalFeatures<minimumMatches||
           q.historicMatches<minimumMatches||
           q.imageId<q.lastKfImageId+minFrameGap)return false;
        const double uncovered=double(q.unmappedFeatures)/q.totalFeatures;
        return uncovered>=minUnmappedFraction||q.changedViewRatio>=minViewChange;
    }
};

// Search-only propagation from an actual formally committed posterior, never a map authority.
class PreviewPropagator {
public:
    static bool predict(const NavPosterior &anchor,const std::vector<ImuSample>&imu,
                        Stamp imageTime,NavPosterior &out,Stamp maxGap=seconds(.025)){
        if(!anchor.lioCommitted || !validTime(anchor.stamp) || imageTime<anchor.stamp ||
           (imageTime>anchor.stamp && imu.size()<2))return false;
        out=anchor;out.visualUpdated=false;
        if(imageTime==anchor.stamp)return true;
        if(imu.front().stamp>anchor.stamp || imu.back().stamp<imageTime)return false;
        Stamp current=anchor.stamp;
        // Piecewise constant IMU (left held). A live adapter should use the
        // existing FAST-LIO C2C3 propagation and full covariance, not this preview.
        for(size_t i=0;i+1<imu.size() && current<imageTime;++i){
            if(imu[i+1].stamp<=imu[i].stamp)return false;
            const Stamp a=std::max(current,imu[i].stamp);
            const Stamp b=std::min(imageTime,imu[i+1].stamp);
            if(b<=a)continue;
            if(b-a>maxGap)return false;
            const double dt=(b-a)*1.e-9;
            const V3 w=imu[i].gyro-anchor.gyroBias;
            const V3 acc=imu[i].accel-anchor.accelBias;
            const V3 aw=out.worldFromImu.q.rotate(acc)+anchor.gravity;
            out.worldFromImu.p=out.worldFromImu.p+out.velocity*dt+aw*(dt*dt*.5);
            out.velocity=out.velocity+aw*dt;
            out.worldFromImu.q=(out.worldFromImu.q*Q::integrate(w,dt)).normalized();
            current=b;
        }
        if(current!=imageTime)return false;
        out.stamp=imageTime;return true;
    }
};

struct PointXYZ {float x=0,y=0,z=0;};
struct DenseScan {
    Stamp begin=0,end=0;
    uint64_t id=0,worldEpoch=0,mapVersion=0;
    // Points are motion-compensated, world-registered using an authenticated
    // per-point trajectory. Never take raw or pre-update body points here.
    std::shared_ptr<const std::vector<PointXYZ>> worldPoints;
    bool formallyCommitted=false;
};
struct DenseSnapshot {
    Stamp imageStamp=0;
    uint64_t worldEpoch=0,latestMapVersion=0;
    std::vector<std::shared_ptr<const DenseScan>> scans;
    size_t pointCount=0;
};
class DenseScanBuffer {
    mutable std::mutex mu_;
    std::deque<std::shared_ptr<const DenseScan>> scans_;
    Stamp readyStamp_=0,last_=0;
    uint64_t epoch_=0;
    size_t maxPoints_, points_=0;
    Stamp span_,minActiveSpan_;
    unsigned minScans_;
    bool warmedOnce_=false;
public:
    explicit DenseScanBuffer(size_t maxPoints=600000,Stamp span=seconds(5.0),
                             Stamp minActiveSpan=seconds(4.6),unsigned minScans=42)
     :maxPoints_(maxPoints),span_(span),minActiveSpan_(minActiveSpan),minScans_(minScans){}
    void onLioReady(Stamp stamp,uint64_t epoch){
        if(!validTime(stamp)||epoch==0)throw std::invalid_argument("invalid LIO ready epoch");
        std::lock_guard<std::mutex> lk(mu_);
        scans_.clear();points_=0;readyStamp_=stamp;last_=0;epoch_=epoch;warmedOnce_=false;
    }
    void reset(){std::lock_guard<std::mutex> lk(mu_);
        scans_.clear();points_=0;readyStamp_=0;last_=0;++epoch_;warmedOnce_=false;}
    bool insert(std::shared_ptr<const DenseScan> s){
        std::lock_guard<std::mutex> lk(mu_);
        if(!s||!s->formallyCommitted||!s->worldPoints||s->worldPoints->empty()||
           readyStamp_==0||s->worldEpoch!=epoch_||s->begin<readyStamp_||
           s->end<=last_||s->end<s->begin||s->worldPoints->size()>maxPoints_)return false;
        scans_.push_back(std::move(s));last_=scans_.back()->end;
        points_+=scans_.back()->worldPoints->size();
        // Keep the first 5s startup window until the first valid warmup.
        if(!warmedOnce_ && last_-readyStamp_>=span_)warmedOnce_=true;
        trim();return true;
    }
    bool isReady()const{
        std::lock_guard<std::mutex> lk(mu_);return readyUnsafe();
    }
    bool snapshot(Stamp imageTime,DenseSnapshot &out)const{
        std::lock_guard<std::mutex> lk(mu_);
        if(!readyUnsafe() || !validTime(imageTime) || imageTime<readyStamp_)return false;
        DenseSnapshot s;s.imageStamp=imageTime;s.worldEpoch=epoch_;
        for(const auto &scan:scans_){
            if(scan->end>imageTime)break;
            if(scan->end<imageTime-span_)continue;
            s.scans.push_back(scan);s.pointCount+=scan->worldPoints->size();
            s.latestMapVersion=std::max(s.latestMapVersion,scan->mapVersion);
        }
        if(s.scans.size()<minScans_ || s.scans.back()->end-s.scans.front()->end<minActiveSpan_)
            return false;
        out=std::move(s);return true;
    }
    Stamp startupStamp()const{std::lock_guard<std::mutex> lk(mu_);return readyStamp_;}
    uint64_t epoch()const{std::lock_guard<std::mutex> lk(mu_);return epoch_;}
    size_t scanCount()const{std::lock_guard<std::mutex> lk(mu_);return scans_.size();}
private:
    bool readyUnsafe()const {
        return warmedOnce_ && scans_.size()>=minScans_ &&
            scans_.back()->end-scans_.front()->end>=minActiveSpan_;
    }
    void trim(){
        while(scans_.size()>1 && (scans_.front()->end<last_-span_ || points_>maxPoints_)){
            points_-=scans_.front()->worldPoints->size();scans_.pop_front();
        }
    }
};

enum class InitPhase{WAIT_IMU,WAIT_LIO,DENSE_WARMUP,VISUAL_BOOTSTRAP,VISUAL_VERIFY,LVI_RUNNING};
class InitMachine{
    mutable std::mutex mu_;InitPhase phase_=InitPhase::WAIT_IMU;
    uint64_t epoch_=0;unsigned verified_=0;unsigned needed_;
public:
    explicit InitMachine(unsigned needed=3):needed_(needed){}
    InitPhase phase()const{std::lock_guard<std::mutex> lk(mu_);return phase_;}
    void reset(uint64_t epoch){std::lock_guard<std::mutex> lk(mu_);
        epoch_=epoch;verified_=0;phase_=InitPhase::WAIT_IMU;}
    bool imuReady(){std::lock_guard<std::mutex> lk(mu_);
        if(phase_!=InitPhase::WAIT_IMU)return false;
        phase_=InitPhase::WAIT_LIO;return true;}
    bool lioReady(uint64_t epoch){std::lock_guard<std::mutex> lk(mu_);
        if(phase_!=InitPhase::WAIT_LIO||epoch==0)return false;
        epoch_=epoch;phase_=InitPhase::DENSE_WARMUP;return true;}
    bool depthReady(uint64_t epoch){std::lock_guard<std::mutex> lk(mu_);
        if(phase_!=InitPhase::DENSE_WARMUP||epoch!=epoch_)return false;
        phase_=InitPhase::VISUAL_BOOTSTRAP;return true;}
    bool initialMapCommitted(uint64_t epoch,size_t n){std::lock_guard<std::mutex> lk(mu_);
        if(phase_!=InitPhase::VISUAL_BOOTSTRAP||epoch!=epoch_||n==0)return false;
        phase_=InitPhase::VISUAL_VERIFY;return true;}
    bool newFrameVerified(uint64_t epoch,bool tracksValid,bool formalVisualBackendReady){
        std::lock_guard<std::mutex> lk(mu_);
        if(phase_!=InitPhase::VISUAL_VERIFY||epoch!=epoch_)return false;
        verified_=tracksValid?verified_+1:0;
        if(verified_>=needed_ && formalVisualBackendReady){phase_=InitPhase::LVI_RUNNING;return true;}
        return false;
    }
    uint64_t epoch()const{std::lock_guard<std::mutex> lk(mu_);return epoch_;}
};

struct VisualMatch{
    uint64_t mapPointId=0;
    V3 world; double u=0,v=0,sigmaPx=1;
    uint64_t landmarkWorldEpoch=0,landmarkMapVersion=0;
    bool independentlyCertified=false;
};
struct VisualEvent{
    Stamp stamp=0;uint64_t imageId=0,worldEpoch=0,mapVersion=0;
    std::vector<VisualMatch> matches;
};
struct LidarEvent{
    Stamp begin=0,end=0;uint64_t scanId=0,worldEpoch=0;
};
struct Event{
    enum class Kind{VISUAL,LIDAR} kind=Kind::VISUAL;
    Stamp stamp=0;uint64_t id=0,epoch=0;
    // LiDAR scans own an interval. End-time ordering alone does NOT
    // resolve a visual event inside that interval; the adapter must split
    // propagation and deskew consistently before enabling visual writes.
    Stamp scanBegin=0;
};
class TimeScheduler{
    mutable std::mutex mu_;
    // Stable same-stamp tie rule: LiDAR first, Visual second, then event ID.
    std::map<std::tuple<Stamp,int,uint64_t>,Event> events_;
    std::set<std::pair<int,uint64_t>> seen_;
    std::deque<std::pair<int,uint64_t>> recent_;
    Stamp lastConsumed_=0;
    uint64_t epoch_=0;
    size_t maxPending_;
public:
    explicit TimeScheduler(size_t maxPending=256):maxPending_(maxPending){}
    void reset(uint64_t epoch){std::lock_guard<std::mutex> lk(mu_);
        events_.clear();seen_.clear();recent_.clear();lastConsumed_=0;epoch_=epoch;}
    bool enqueue(const Event &e){std::lock_guard<std::mutex> lk(mu_);
        const auto key=std::make_pair(static_cast<int>(e.kind),e.id);
        if(!validTime(e.stamp)||!e.id||e.epoch!=epoch_||e.stamp<lastConsumed_||
           (e.kind==Event::Kind::LIDAR && (e.scanBegin<=0||e.scanBegin>e.stamp))||
           events_.size()>=maxPending_||!seen_.insert(key).second)return false;
        recent_.push_back(key);
        // Bound duplicate tracking while retaining enough IDs to cover queues.
        if(recent_.size()>maxPending_*16+256){
            seen_.erase(recent_.front());recent_.pop_front();
        }
        const int priority=e.kind==Event::Kind::LIDAR?0:1;
        events_.emplace(std::make_tuple(e.stamp,priority,e.id),e);return true;
    }
    bool popBeforeWatermark(Stamp watermark,Event &out){std::lock_guard<std::mutex> lk(mu_);
        if(events_.empty()||std::get<0>(events_.begin()->first)>watermark)return false;
        auto it=events_.begin();out=it->second;events_.erase(it);
        if(out.stamp<lastConsumed_)return false;
        lastConsumed_=out.stamp;return true;
    }
    Stamp committedThrough()const{std::lock_guard<std::mutex> lk(mu_);return lastConsumed_;}
    size_t pending()const{std::lock_guard<std::mutex> lk(mu_);return events_.size();}
};

struct DepthSeed{size_t featureIndex=0;V3 world;double z=0,sigmaZ=0;};
struct BirthCandidate{
    Stamp imageStamp=0;uint64_t imageId=0,worldEpoch=0,mapVersion=0;
    std::vector<DepthSeed> seeds;
};
// A map-writer-owned commit guard. It never edits ORB Atlas itself.
inline bool canCommitBirth(const BirthCandidate &birth,const NavPosterior &post,
                           uint64_t activeEpoch,bool initialMap,
                           bool formalVisualBackendEnabled){
    if(!validTime(birth.imageStamp)||birth.imageStamp!=post.stamp||
       birth.worldEpoch!=activeEpoch||birth.worldEpoch!=post.worldEpoch||
       birth.mapVersion!=post.mapVersion||!post.lioCommitted||birth.seeds.empty())return false;
    if(!initialMap && (!formalVisualBackendEnabled||!post.visualUpdated))return false;
    for(const auto &s:birth.seeds)if(!s.world.finite()||!(s.z>0)||!(s.sigmaZ>0))return false;
    return true;
}

struct CameraModel {
    unsigned width=0,height=0; double fx=0,fy=0,cx=0,cy=0;
    bool valid()const{return width>0&&height>0&&fx>0&&fy>0;}
};
struct DepthPixel{size_t featureIndex=0;double z=0,sigmaZ=0;V3 sourceWorld;};
// Depth samples on a rectified pinhole image, NOT a claim about full intrinsic
// distortion or occlusion validation. The adapter must pass rectified features.
inline std::vector<DepthPixel> projectDepthCandidates(const DenseSnapshot &snap,
    const Pose &worldFromCam,const CameraModel &camera,
    const std::vector<std::pair<double,double>> &features,
    int searchRadius=3,double maxDepthSpan=.35){
    if(!camera.valid()||searchRadius<0||searchRadius>10||snap.scans.empty())return {};
    const size_t N=static_cast<size_t>(camera.width)*camera.height;
    const double inf=std::numeric_limits<double>::infinity();
    std::vector<double> zmap(N,inf);
    std::vector<V3> source(N);
    for(const auto &scan:snap.scans){
        if(scan->end>snap.imageStamp||scan->worldEpoch!=snap.worldEpoch)continue;
        for(const auto &point:*scan->worldPoints){
            const V3 w(point.x,point.y,point.z),p=worldFromCam.inverseTransform(w);
            if(!p.finite()||p.z<=.2||p.z>40.)continue;
            const int u=static_cast<int>(std::lround(camera.fx*p.x/p.z+camera.cx));
            const int v=static_cast<int>(std::lround(camera.fy*p.y/p.z+camera.cy));
            if(u<0||v<0||u>=static_cast<int>(camera.width)||v>=static_cast<int>(camera.height))continue;
            const size_t idx=static_cast<size_t>(v)*camera.width+u;
            if(p.z<zmap[idx]){zmap[idx]=p.z;source[idx]=w;}
        }
    }
    std::vector<DepthPixel> depths;
    for(size_t i=0;i<features.size();++i){
        const int u=static_cast<int>(std::lround(features[i].first));
        const int v=static_cast<int>(std::lround(features[i].second));
        double best=inf,zmin=inf,zmax=0;V3 src;unsigned hits=0;
        for(int dy=-searchRadius;dy<=searchRadius;++dy){
            const int yy=v+dy;if(yy<0||yy>=static_cast<int>(camera.height))continue;
            for(int dx=-searchRadius;dx<=searchRadius;++dx){
                const int xx=u+dx;if(xx<0||xx>=static_cast<int>(camera.width))continue;
                const size_t idx=static_cast<size_t>(yy)*camera.width+xx;
                if(!std::isfinite(zmap[idx]))continue;
                const double dist=dx*dx+dy*dy;
                if(dist<best){best=dist;src=source[idx];}
                zmin=std::min(zmin,zmap[idx]);zmax=std::max(zmax,zmap[idx]);++hits;
            }
        }
        if(hits<2||zmax-zmin>maxDepthSpan||!std::isfinite(zmin))continue;
        const V3 c=worldFromCam.inverseTransform(src);
        if(c.z<=0)continue;
        DepthPixel d;d.featureIndex=i;d.z=c.z;d.sigmaZ=.02+(zmax-zmin)*.5;
        d.sourceWorld=src;depths.push_back(d);
    }
    return depths;
}
} // namespace lvi_unified
