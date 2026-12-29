#include "RecentLandmarks.h"
#include "JointMap.h"
#include <algorithm>
#include <deque>
#include <fstream>
#include <limits>
#include <unordered_set>
#include <unordered_map>
namespace joint {
namespace {
struct Entry {
    std::shared_ptr<const Snapshot> latest;
    std::map<int64_t,std::shared_ptr<const Snapshot>> frames;
    std::map<int64_t,LineSupport> support;
    std::map<uint64_t,uint64_t> aliases;
    std::map<uint64_t,Resolved> liveLines;
    std::unordered_map<uint64_t,MapPoint*> knownPoints;
    std::map<uint64_t,std::array<double,36>> lineCovariance;
    std::map<uint64_t,double> pointVariance;
};
std::mutex lock;
std::map<uint64_t,Entry> maps;
thread_local int64_t currentStamp=0;
thread_local uint64_t projectionMap=0;
thread_local std::shared_ptr<const Snapshot> projectionSnapshot;
uint64_t sequence=0;
template<class T> auto near(T& values,int64_t stamp)->decltype(values.begin()){
    auto it=values.lower_bound(stamp-2000);
    return it!=values.end() && it->first<=stamp+2000?it:values.end();
}
}
namespace {
std::map<const void*,std::set<uint64_t>> recent;
std::map<const void*,LineIndex> indexes;
std::mutex recentMutex;
}
std::set<uint64_t>& recentLines(const void* store){
    std::lock_guard<std::mutex> guard(recentMutex);return recent[store];
}
LineIndex& lineIndex(const void* store){
    std::lock_guard<std::mutex> guard(recentMutex);return indexes[store];
}
void forgetRecent(const void* store){
    std::lock_guard<std::mutex> guard(recentMutex);recent.erase(store);indexes.erase(store);
}
void count(int64_t stamp,bool line,const char* stage,size_t n){
    const char* dir=std::getenv("LVI_DEPTH_STAGE_DIR");if(!dir)return;
    static std::mutex mu;std::lock_guard<std::mutex> guard(mu);
    static std::ofstream file(std::string(dir)+"/feature_stages.csv");
    static bool head=false;if(!head){file<<"stamp_ns,type,stage,count\n";head=true;}
    file<<stamp<<','<<(line?"line":"point")<<','<<stage<<','<<n<<'\n'<<std::flush;
}
namespace {
std::mutex reviewMutex;
std::ofstream& reviewFile(const char* dir){
    static std::ofstream f(std::string(dir)+"/feature_review.csv");
    static bool header=false;if(!header){f<<"stamp_ns,type,id,reason\n";header=true;}return f;
}
}
void reviewed(int64_t stamp,bool line,uint64_t id,const char* reason){
    const char* dir=std::getenv("LVI_DEPTH_STAGE_DIR");if(!dir)return;
    std::lock_guard<std::mutex> guard(reviewMutex);
    reviewFile(dir)<<stamp<<','<<(line?"line":"point")<<','<<id<<','<<reason<<'\n';
}
void endReview(int64_t stamp,bool line,size_t confirmed){
    const char* dir=std::getenv("LVI_DEPTH_STAGE_DIR");if(!dir)return;
    {std::lock_guard<std::mutex> guard(reviewMutex);reviewFile(dir).flush();}
    count(stamp,line,"posterior_confirmed",confirmed);
}
uint64_t latestSequence(uint64_t map){
    std::lock_guard<std::mutex> guard(lock);
    auto it=maps.find(map);return it!=maps.end()&&it->second.latest?it->second.latest->sequence:0;
}
Resolved resolve(uint64_t map,bool line,uint64_t id){
    // Don't call into MapPoint while holding the snapshot registry mutex.
    MapPoint* point=nullptr;
    {
        std::lock_guard<std::mutex> guard(lock);auto found=maps.find(map);
        if(found==maps.end())return {};
        auto& entry=found->second;
        if(line){
            uint64_t dest=id;
            while(entry.aliases.count(dest))dest=entry.aliases.at(dest);
            auto it=entry.liveLines.find(dest);if(it==entry.liveLines.end())return {};
            Resolved result=it->second;
            result.state=dest==id?LandmarkState::Active:LandmarkState::Replaced;
            return result;
        }
        auto it=entry.knownPoints.find(id);if(it==entry.knownPoints.end())return {};
        point=it->second;
    }
    while(point && point->isBad())point=point->GetReplaced();
    if(!point)return {};
    Resolved result;result.id=point->mnId;result.state=result.id==id?LandmarkState::Active:LandmarkState::Replaced;
    if(result.state==LandmarkState::Active)return result;
    Eigen::Vector3f xyz=point->GetWorldPos();result.a={{xyz.x(),xyz.y(),xyz.z()}};
    result.observations=point->GetObservations().size();return result;
}
void rememberPoint(uint64_t map,uint64_t id,double span){
    const double sigma=std::isfinite(span)?std::max(0.,span)*.5:0.;
    std::lock_guard<std::mutex> guard(lock);maps[map].pointVariance[id]=.0025+sigma*sigma;
}
bool pointCov(uint64_t map,uint64_t id,std::array<double,9>& cov){
    std::lock_guard<std::mutex> guard(lock);auto& values=maps[map].pointVariance;auto i=values.find(id);
    double variance=i==values.end()?.0025:i->second;
    cov.fill(0.);cov[0]=cov[4]=cov[8]=variance;return true;
}
void rememberLine(uint64_t map,uint64_t id,const std::array<double,3>& a,const std::array<double,3>& b,double rms,unsigned support){
    Eigen::Vector3d delta=Eigen::Vector3d(b.data())-Eigen::Vector3d(a.data());
    const double length=delta.norm();if(!std::isfinite(length)||length<.01)return;
    Eigen::Vector3d u=delta/length;
    const double fit=std::max(.005,rms),extent=std::max(fit,length/std::max(2u,support));
    Eigen::Matrix3d scatter=Eigen::Matrix3d::Identity()*fit*fit+(extent*extent-fit*fit)*u*u.transpose();
    // Both endpoints share the local cloud's translational uncertainty.
    Eigen::Matrix<double,6,6,Eigen::RowMajor> cov;
    const Eigen::Matrix3d common=Eigen::Matrix3d::Identity()*.0025;
    cov<<common+scatter,common,common,common+scatter;
    std::array<double,36> values;std::copy(cov.data(),cov.data()+36,values.begin());
    std::lock_guard<std::mutex> guard(lock);maps[map].lineCovariance[id]=values;
}
bool lineCov(uint64_t map,uint64_t id,std::array<double,36>& cov){
    std::lock_guard<std::mutex> guard(lock);auto& values=maps[map].lineCovariance;auto i=values.find(id);
    if(i==values.end())return false;
    cov=i->second;return true;
}
Identity identity(uint64_t map,int64_t stamp){
    auto s=read(map,stamp);Identity id;
    if(s){id.valid=true;id.change=s->change;id.sequence=s->sequence;id.epoch=s->epoch;}return id;
}
bool current(uint64_t map,const Identity& id){
    std::lock_guard<std::mutex> guard(lock);auto it=maps.find(map);
    return it!=maps.end() && it->second.latest && id.valid && it->second.latest->change==id.change && it->second.latest->epoch==id.epoch;
}
namespace {
void retirement(uint64_t map,bool line,uint64_t from,uint64_t to,bool replaced){
    const char* dir=std::getenv("LVI_DEPTH_STAGE_DIR");if(!dir)return;
    static std::mutex m;std::lock_guard<std::mutex> guard(m);
    static std::ofstream events(std::string(dir)+"/landmark_retirements.csv");
    static bool header=false;if(!header){events<<"map,type,id,state,replacement\n";header=true;}
    events<<map<<','<<(line?"line":"point")<<','<<from<<','<<(replaced?"replaced":"invalid")<<',';
    if(replaced)events<<to;
    events<<'\n';
}
}
void pointRetired(uint64_t map,MapPoint* point){
    auto replacement=point->GetReplaced();
    retirement(map,false,point->mnId,replacement?replacement->mnId:0,replacement!=nullptr);
}
void reset(uint64_t map){std::lock_guard<std::mutex> guard(lock);maps.erase(map);}
void exposure(int64_t stamp){currentStamp=stamp;projectionSnapshot.reset();}
std::shared_ptr<const Snapshot> read(uint64_t map,int64_t stamp){
    std::lock_guard<std::mutex> guard(lock);
    auto& entry=maps[map];
    if(!stamp)stamp=currentStamp;
    if(stamp<=0)return entry.latest;
    auto it=near(entry.frames,stamp);
    if(it!=entry.frames.end())return it->second;
    entry.frames[stamp]=entry.latest;
    while(entry.frames.size()>32)entry.frames.erase(entry.frames.begin());
    return entry.latest;
}
bool inView(uint64_t map,uint64_t id,const std::array<double,3>& center,double pixels){
    if(std::getenv("LVI_AB_GLOBAL_LINES"))return true;
    if(!projectionSnapshot || projectionMap!=map){projectionSnapshot=read(map);projectionMap=map;}
    const auto& snap=projectionSnapshot;
    if(!snap)return true;
    auto it=snap->range.find(id);
    if(it==snap->range.end())return false;
    auto& r=it->second;
    Eigen::Vector3d ray=r.midpoint-Eigen::Vector3d(center.data());
    double distance=ray.norm();
    return pixels>=16. && distance>=r.near && distance<=r.far &&
        (r.direction.isZero() || ray.dot(r.direction)>=.5*distance);
}
void lineSupport(uint64_t map,int64_t stamp,const LineSupport& value){
    std::lock_guard<std::mutex> guard(lock);
    auto& table=maps[map].support;
    auto old=near(table,stamp);
    if(old!=table.end() && old->second.confirmed>=0 && value.confirmed<0)return;
    table[stamp]=value;
    while(table.size()>40)table.erase(table.begin());
}
LineSupport support(uint64_t map,int64_t stamp){
    std::lock_guard<std::mutex> guard(lock);
    auto& table=maps[map].support;auto it=near(table,stamp);
    return it==table.end()?LineSupport{}:it->second;
}
int completedLineMatches(uint64_t map,int64_t stamp){
    std::lock_guard<std::mutex> guard(lock);
    auto m=maps.find(map);if(m==maps.end())return -1;
    auto it=near(m->second.support,stamp);
    return it==m->second.support.end()?-1:it->second.matches;
}
void redirect(uint64_t map,LviLineFrame& frame){
    std::lock_guard<std::mutex> guard(lock);
    const auto& aliases=maps[map].aliases;
    auto resolve=[&](uint64_t id){
        auto it=aliases.find(id);
        while(it!=aliases.end()){id=it->second;it=aliases.find(id);}
        return id;
    };
    std::set<uint64_t> ids;
    for(auto& m:frame.matches)m.id=resolve(m.id);
    frame.matches.erase(std::remove_if(frame.matches.begin(),frame.matches.end(),
        [&](const LviLineMatch& m){return !ids.insert(m.id).second;}),frame.matches.end());
    for(auto& id:frame.visible)id=resolve(id);
    for(auto& id:frame.inliers)id=resolve(id);
}
namespace {
// Project into the raw ELSED image. Use the same Brown distortion model
// as the line frontend rather than comparing pinhole pixels to raw pixels.
bool agrees(const MapLine& source,const LinePixel& observed,KeyFrame* camera){
    auto pose=camera->GetPose();
    Eigen::Vector2d image[2];int i=0;
    for(const auto& endpoint:{source.a,source.b}){
        Eigen::Vector3f v=pose*Eigen::Vector3d(endpoint.data()).cast<float>();
        if(!v.allFinite() || v.z()<=.2)return false;
        double x=v.x()/v.z(),y=v.y()/v.z(),r=x*x+y*y;
        auto coeff=[&](int index){
            const auto& d=camera->mDistCoef;
            if(size_t(index)>=d.total())return 0.;
            return d.depth()==CV_32F?double(d.ptr<float>()[index]):d.ptr<double>()[index];
        };
        double radial=1+r*(coeff(0)+r*(coeff(1)+r*coeff(4)));
        image[i++]={camera->fx*(x*radial+2*coeff(2)*x*y+coeff(3)*(r+2*x*x))+camera->cx,
                    camera->fy*(y*radial+coeff(2)*(r+2*y*y)+2*coeff(3)*x*y)+camera->cy};
    }
    Eigen::Vector2d a(observed[0],observed[1]),b(observed[2],observed[3]);
    Eigen::Vector2d tangent=b-a,projected=image[1]-image[0];
    double len=tangent.norm(),span=projected.norm();if(len<1. || span<1.)return false;
    tangent/=len;if(std::abs(tangent.dot(projected))<.97*span)return false;
    Eigen::Vector2d normal(-tangent.y(),tangent.x());
    double t[2];
    for(i=0;i<2;++i){
        if(std::abs(normal.dot(image[i]-a))>2.)return false;
        t[i]=tangent.dot(image[i]-a);
    }
    if(t[0]>t[1])std::swap(t[0],t[1]);
    return std::min(len,t[1])-std::max(0.,t[0])>=.3*std::min(len,span);
}
}
void publish(Map* map,KeyFrame* current,LviMapLineStore& store,const std::set<KeyFrame*>& live,int change,bool fuse){
    auto snap=std::make_shared<Snapshot>();
    const auto& lines=store.landmarks();
    auto& index=lineIndex(&store);
    index.sync(store.revision(),lines);
    auto& kfs=index.frames;
    // During normal insertion and erasure the owner edits the membership.
    // An imported map or isolated test store may have no membership yet.
    if(kfs.size()!=live.size() || !kfs.count(current->mnId)){
        kfs.clear();
        for(auto* k:live)kfs.emplace(k->mnId,k);
    }
    // Use one eligibility decision per keyframe for all votes and ranges
    // in this publication, without visiting every frame in the global map.
    std::unordered_map<uint64_t,bool> eligible;
    const auto valid=[&](uint64_t id)->bool{
        auto known=eligible.find(id);
        if(known!=eligible.end())return known->second;
        auto it=kfs.find(id);
        const bool ok=it!=kfs.end() && live.count(it->second) && !it->second->isBad();
        eligible.emplace(id,ok);
        return ok;
    };
    std::map<uint64_t,std::array<unsigned,2>> counts;
    // Preserve first encounter order in the output vector. The hash table
    // is used for membership only and never determines traversal order.
    const auto currentPoints=current->GetMapPointMatches();
    std::unordered_set<MapPoint*> points;
    points.reserve(currentPoints.size());
    for(auto* p:currentPoints){
        if(!p || p->isBad() || !points.insert(p).second)continue;
        for(const auto& item:p->GetObservations())if(valid(item.first->mnId))++counts[item.first->mnId][0];
    }
    // Take a stable, ordered copy. A successful fusion below edits the index.
    const auto currentLines=index.ids(current->mnId);
    for(auto id:currentLines)
        for(const auto& o:lines.at(id).observations)++counts[o.first][1];
    const auto anchor=counts[current->mnId];
    std::vector<std::pair<double,uint64_t>> ranked;
    for(const auto& c:counts)if(c.first!=current->mnId && valid(c.first)){
        double score=double(c.second[0])/std::max(1u,anchor[0])+double(c.second[1])/std::max(1u,anchor[1]);
        ranked.emplace_back(score,c.first);
    }
    std::sort(ranked.rbegin(),ranked.rend());
    snap->keyframes.reserve(std::min<size_t>(32,1+ranked.size()));
    snap->keyframes.push_back(current);
    for(const auto& v:ranked){if(snap->keyframes.size()==32)break;snap->keyframes.push_back(kfs.at(v.second));}
    // Only newly born IDs are probed against older, covisible observations.
    // An ambiguous geometric/LBD match is left separate.
    std::set<uint64_t> older;
    for(size_t i=1;i<snap->keyframes.size();++i){
        const auto& ids=index.ids(snap->keyframes[i]->mnId);older.insert(ids.begin(),ids.end());
    }
    // Decode each neighbouring ID once. Map insertion does not move these
    // nodes, and we only erase incoming lines observed by the current KF.
    // A retained candidate may gain the current observation during this pass.
    std::vector<const MapLine*> candidates;
    if(fuse){
        candidates.reserve(older.size());
        for(auto id:older){
            const auto& old=lines.at(id);
            if(!old.observations.count(current->mnId))candidates.push_back(&old);
        }
    }
    std::map<uint64_t,uint64_t> replacements;
    if(fuse)for(uint64_t id:currentLines){
        const auto& line=lines.at(id);if(line.firstKeyFrame!=current->mnId)continue;
        uint64_t target=0;unsigned matches=0;
        for(const auto* prior:candidates){
            const auto& candidate=*prior;
            const auto other=candidate.id;
            if(candidate.observations.count(current->mnId))continue;
            if(!store.mergeablePair(candidate,line))continue;
            KeyFrame* observing=nullptr;
            for(size_t i=1;i<snap->keyframes.size();++i){
                if(candidate.observations.count(snap->keyframes[i]->mnId)){observing=snap->keyframes[i];break;}
            }
            if(!observing || !agrees(candidate,line.observations.at(current->mnId),current) ||
               !agrees(line,candidate.observations.at(observing->mnId),observing))continue;
            target=other;if(++matches>1)break;
        }
        if(matches==1){
            store.replace(target,id);replacements[id]=target;
            auto row=LviBaExport::row();
            row<<map->GetId()<<','<<id<<','<<target<<','<<current->mnId<<','<<std::llround(current->mTimeStamp*1e9);
            LviBaExport::write("line_aliases.csv",LviBaExport::key(map->GetId(),id),row.str());
        }
    }
    // Every reverse insertion/deletion is checked at its mutation site.
    for(auto id:index.dirty){
        auto item=lines.find(id);
        if(item==lines.end())continue;
        for(const auto& obs:item->second.observations)
            if(!index.ids(obs.first).count(id))throw std::logic_error("missing reverse observation on commit");
    }
#ifdef LVI_INDEX_CHECK
    std::map<uint64_t,LineIndex::Ids> reference;
    for(const auto& item:lines)for(const auto& obs:item.second.observations)
        reference[obs.first].insert(item.first);
    if(reference!=index.byFrame)throw std::logic_error("incremental line index differs from full scan");
    for(auto* k:live)if(kfs.at(k->mnId)!=k)throw std::logic_error("stale keyframe membership");
#endif
    if(const char* dir=std::getenv("LVI_DEPTH_STAGE_DIR")){
        static std::ofstream edges(std::string(dir)+"/joint_neighbors.csv");
        static bool header=false;
        if(!header){edges<<"kf,neighbor,rank,point_votes,line_votes,points_in_anchor,lines_in_anchor,score,selected\n";header=true;}
        for(size_t rank=0;rank<ranked.size();++rank){
            const auto neighbor=ranked[rank].second;const auto& votes=counts[neighbor];
            edges<<current->mnId<<','<<neighbor<<','<<rank<<','<<votes[0]<<','<<votes[1]<<','
                <<anchor[0]<<','<<anchor[1]<<','<<std::setprecision(12)<<ranked[rank].first<<','<<(rank<31)<<'\n';
        }
        edges.flush();
    }
    points.clear();
    snap->points.reserve(currentPoints.size());
    // Match the original snapshot read point, including the current KF.
    for(auto* k:snap->keyframes){
        for(auto* p:k->GetMapPointMatches())if(p && !p->isBad() && points.insert(p).second)snap->points.push_back(p);
    }
    // If fusion did change memberships, reconstruct this local set from the
    // authoritative post-merge index. Otherwise use the existing sorted union.
    std::set<uint64_t> selectedLines;
    if(replacements.empty())selectedLines.swap(older);
    else for(size_t i=1;i<snap->keyframes.size();++i){
        const auto& ids=index.ids(snap->keyframes[i]->mnId);
        selectedLines.insert(ids.begin(),ids.end());
    }
    const auto& currentIds=index.ids(current->mnId);
    selectedLines.insert(currentIds.begin(),currentIds.end());
    snap->lines.reserve(selectedLines.size());
    std::map<uint64_t,Eigen::Vector3d> centers;
    // Pose changes do not require an observation change. Read each contributing
    // camera centre once per publication, including those outside the local set.
    for(auto id:selectedLines){
        const auto& l=lines.at(id);
        snap->lines.push_back({id,l.a,l.b,l.observations.size(),l.descriptor});
        auto& r=snap->range[id];
        r.midpoint=.5*(Eigen::Vector3d(l.a.data())+Eigen::Vector3d(l.b.data()));
        r.direction.setZero();r.near=std::numeric_limits<double>::max();r.far=0.;
        for(const auto& o:l.observations){
            auto c=centers.find(o.first);
            if(c==centers.end()){
                if(!valid(o.first))continue;
                c=centers.emplace(o.first,kfs.at(o.first)->GetCameraCenter().cast<double>()).first;
            }
            Eigen::Vector3d v=r.midpoint-c->second;double d=v.norm();if(d<1e-6)continue;
            r.direction+=v/d;r.near=std::min(r.near,d*.5);r.far=std::max(r.far,d*2.);
        }
        r.direction.normalize();
    }
    snap->epoch=store.revision();snap->change=change;
    const auto mapId=map->GetId();
    std::lock_guard<std::mutex> guard(lock);
    auto& entry=maps[mapId];
    const bool rebuild=!entry.latest || entry.latest->epoch!=snap->epoch;
    if(rebuild){
        for(const auto& it:entry.liveLines)index.dirty.insert(it.first);
        for(const auto& it:lines)index.dirty.insert(it.first);
    }
    entry.aliases.insert(replacements.begin(),replacements.end());
    for(auto id:index.dirty){
        auto it=lines.find(id);
        if(it==lines.end()){
            if(entry.liveLines.erase(id) && !replacements.count(id))retirement(mapId,true,id,0,false);
            continue;
        }
        const auto& l=it->second;
        auto& r=entry.liveLines[id];
        r.id=id;r.a=l.a;r.b=l.b;r.observations=l.observations.size();r.state=LandmarkState::Active;
    }
    for(const auto& item:replacements)retirement(mapId,true,item.first,item.second,true);
    if(entry.liveLines.size()!=lines.size())throw std::logic_error("live line index size differs from line map");
#ifdef LVI_INDEX_CHECK
    for(const auto& l:lines){
        const auto& r=entry.liveLines.at(l.first);
        if(r.id!=l.first || r.a!=l.second.a || r.b!=l.second.b || r.observations!=l.second.observations.size())
            throw std::logic_error("incremental live line mismatch");
    }
#endif
    index.dirty.clear();
    snap->sequence=++sequence;entry.latest=snap;
    for(auto* p:snap->points)if(!entry.knownPoints.count(p->mnId))entry.knownPoints.emplace(p->mnId,p);
    std::cout<<"[JOINT-SNAPSHOT] kf="<<current->mnId<<" sequence="<<sequence<<" kfs="<<snap->keyframes.size()
        <<" fused="<<replacements.size()<<" points="<<snap->points.size()<<" lines="<<snap->lines.size()<<" map_lines="<<lines.size()<<std::endl;
}
}
