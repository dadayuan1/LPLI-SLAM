#pragma once

#include <array>
#include <algorithm>
#include <iostream>
#include <limits>
#include <boost/serialization/version.hpp>
#include "LviLandmarkLifecycle.h"
#include "LviBaExport.h"
#include <boost/serialization/array.hpp>
#include <boost/serialization/map.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <map>
#include <set>
#include <utility>
#include <vector>

namespace ORB_SLAM3 {
using LinePixel = std::array<float,4>;
using LinePoint = std::array<double,3>;
constexpr int DefaultLineLbdMaxHamming = 50;

inline bool reverseLineForDescriptor(const LinePixel& pixels) {
    const float dx=pixels[2]-pixels[0],dy=pixels[3]-pixels[1];
    return std::abs(dx)>=std::abs(dy) ? dx<0.f : dy<0.f;
}

struct LinePlucker {
    LinePoint moment{}, direction{};
    LinePlucker()=default;
    LinePlucker(const LinePoint& n,const LinePoint& d):moment(n),direction(d){}

    static LinePoint cross(const LinePoint& a, const LinePoint& b) {
        return {{a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]}};
    }
    static double dot(const LinePoint& a, const LinePoint& b) {
        return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
    }
    static LinePlucker normalized(LinePoint n, LinePoint d) {
        const double length = std::sqrt(dot(d,d));
        if (!(length > 1e-9) || !std::isfinite(length)) return {};
        for (std::size_t i=0;i<3;++i) { n[i]/=length; d[i]/=length; }
        const double along=dot(n,d);
        if (!std::isfinite(along)) return {};
        for (std::size_t i=0;i<3;++i) n[i]-=along*d[i];
        return {n,d};
    }
    static LinePlucker fromEndpoints(const LinePoint& a,const LinePoint& b) {
        const LinePoint d{{b[0]-a[0],b[1]-a[1],b[2]-a[2]}};
        return normalized(cross(a,d),d);
    }
    bool valid() const { return dot(direction,direction) > 0.5; }
    LinePoint foot() const { return cross(direction,moment); }
    LinePoint at(double s) const {
        auto point=foot();
        for (std::size_t i=0;i<3;++i) point[i]+=s*direction[i];
        return point;
    }
    template<class Transform>
    LinePlucker transformed(Transform move) const {
        if (!valid()) return {};
        return fromEndpoints(move(at(0.)),move(at(1.)));
    }
    template<class Archive> void serialize(Archive& ar,const unsigned int) {
        ar & moment & direction;
    }
};

struct LineDescriptor {
    // Slot 0 holds the canonical LBD. Slot 1 is retained for loading old Atlases.
    std::array<std::array<uint8_t,32>,2> directions{};
    bool valid=false;

    int distanceTo(const std::array<uint8_t,32>& query) const {
        int hamming=0;
        for(size_t offset=0;offset<query.size();offset+=sizeof(uint64_t)){
            uint64_t left,right;
            std::memcpy(&left,query.data()+offset,sizeof(left));
            std::memcpy(&right,directions[0].data()+offset,sizeof(right));
            hamming+=__builtin_popcountll(left^right);
        }
        return hamming;
    }

    int distance(const LineDescriptor& other) const {
        return distanceTo(other.directions[0]);
    }

    bool compatible(const LineDescriptor& other,int maxHamming) const {
        return !valid || !other.valid || distance(other)<=maxHamming;
    }

    template<class Archive> void serialize(Archive& ar,const unsigned int) {
        ar & directions & valid;
    }
};

struct MapLine {
    uint64_t id=0, firstKeyFrame=0;
    LinePoint a{}, b{};
    LinePlucker geometry;
    uint64_t visible=1, found=1;
    int64_t lastQualityStamp=0;
    bool recent=true;
    std::map<uint64_t,LinePixel> observations;
    std::map<uint64_t,LineDescriptor> observationDescriptors;
    LineDescriptor descriptor;

    std::pair<LinePoint,LinePoint> displayEndpoints() const {
        if (!geometry.valid()) return {a,b};
        const LinePoint span{{b[0]-a[0],b[1]-a[1],b[2]-a[2]}};
        const double half_length=.5*std::sqrt(LinePlucker::dot(span,span));
        const double center=.5*(LinePlucker::dot(a,geometry.direction)+LinePlucker::dot(b,geometry.direction));
        return {geometry.at(center-half_length),geometry.at(center+half_length)};
    }

    bool addObservation(uint64_t keyframe,const LinePixel& pixels,const LineDescriptor& lbd) {
        const bool added=observations.emplace(keyframe,pixels).second;
        if(added && lbd.valid){
            observationDescriptors.emplace(keyframe,lbd);
            updateDescriptor();
        }
        return added;
    }

    void updateDescriptor() {
        descriptor={};
        if(observationDescriptors.empty())return;
        // Like a MapPoint, use the observed descriptor with the lowest median distance.
        std::vector<int> distances(observationDescriptors.size());
        int best=257;
        for(const auto& candidate:observationDescriptors){
            auto out=distances.begin();
            for(const auto& observation:observationDescriptors)
                *out++=candidate.second.distance(observation.second);
            auto median=distances.begin()+(distances.size()-1)/2;
            std::nth_element(distances.begin(),median,distances.end());
            if(*median<best){best=*median;descriptor=candidate.second;}
        }
    }

    template<class Archive> void serialize(Archive& ar,const unsigned int version) {
        ar & id & firstKeyFrame & a & b & observations;
        if(version>=1) ar & visible & found & lastQualityStamp & recent;
        if(version>=2) ar & observationDescriptors;
        if(version>=3) ar & geometry;
        else if(Archive::is_loading::value) geometry=LinePlucker::fromEndpoints(a,b);
        if(Archive::is_loading::value && version<4) {
            for(auto& item:observationDescriptors) {
                const auto pixels=observations.find(item.first);
                if(pixels!=observations.end() && reverseLineForDescriptor(pixels->second))
                    item.second.directions[0]=item.second.directions[1];
                item.second.directions[1]={};
            }
        }
    }
};

struct LviMapLineView {
    uint64_t id;
    LinePoint a,b;
    std::size_t observationCount;
    LineDescriptor descriptor;
    LinePlucker geometry;
};

struct LviLineMapSnapshot {
    uint64_t mapId=0, revision=0;
    int64_t lidarReadyNs=0;
    bool valid=false;
    std::vector<LviMapLineView> lines;
};

struct LviLineMatch {
    uint64_t id; LinePixel pixels; LineDescriptor descriptor;
    bool baPixelsValid=false;LinePixel baPixels{};
    LviLineMatch()=default;
    LviLineMatch(uint64_t value,const LinePixel& image,const LineDescriptor& lbd)
        :id(value),pixels(image),descriptor(lbd){}
};
struct LviLineSeed {
    LinePoint a,b; LinePixel pixels; LineDescriptor descriptor;
    LinePlucker geometry;
    bool baDepthValid=false;LinePoint baCameraA{},baCameraB{};LinePixel baPixels{};
    size_t baDetection=0,baScans=0,baSupport=0,baCandidates=0,baInliers=0;
    double baSpan=0.,baRms=0.;
    LviLineSeed()=default;
    LviLineSeed(const LinePoint& first,const LinePoint& second,const LinePixel& image,const LineDescriptor& lbd)
        :a(first),b(second),pixels(image),descriptor(lbd),geometry(LinePlucker::fromEndpoints(first,second)){}
};
struct LviLineFrame {
    double timestamp=0;
    uint64_t baMapId=0; // Filled by the owning Map for optional export only.
    int64_t lidarReadyNs=0;
    bool trackingOnly=false;
    std::vector<uint64_t> visible, inliers;
    std::vector<LviLineMatch> matches;
    std::vector<LviLineSeed> seeds;
    int maxLbdHamming=DefaultLineLbdMaxHamming;
    std::size_t initialMaxNewLines=std::numeric_limits<std::size_t>::max();
    std::size_t maxNewLines=std::numeric_limits<std::size_t>::max();
};

// Owned by a single Atlas Map and synchronized by its map mutex.
class LviMapLineStore {
public:
    template<class Archive> void serialize(Archive& ar,const unsigned int) {
        ar & next_id_ & lidarReadyNs_ & lines_;
    }
    void rebuildKeyFrames(const std::map<uint64_t,double>& frames) {
        keyframes_.clear();
        applied_.clear();
        pending_.clear();
        ++revision_;
        for(const auto& item:frames) keyframes_.emplace(timeKey(item.second),item.first);
        for(auto it=lines_.begin();it!=lines_.end();) {
            auto& observations=it->second.observations;
            for(auto obs=observations.begin();obs!=observations.end();) {
                if(!frames.count(obs->first)){
                    it->second.observationDescriptors.erase(obs->first);
                    obs=observations.erase(obs);
                }
                else {applied_.insert(obs->first); ++obs;}
            }
            if(observations.empty())it=lines_.erase(it);
            else {it->second.updateDescriptor();++it;}
        }
    }
    uint64_t revision() const { return revision_; }
    int64_t lidarReadyNs() const { return lidarReadyNs_; }
    std::vector<LviMapLineView> snapshot() const {
        std::vector<LviMapLineView> result;
        result.reserve(lines_.size());
        for(const auto& item:lines_){
            const auto& line=item.second;
            if (!line.geometry.valid()) continue;
            const auto display=line.displayEndpoints();
            result.push_back({line.id,display.first,display.second,line.observations.size(),
                              line.descriptor,line.geometry});
        }
        return result;
    }

    void addKeyFrame(uint64_t id,double timestamp) {
        keyframes_.emplace(timeKey(timestamp),id);
        const auto match=near(pending_,timestamp);
        if(match!=pending_.end()){
            apply(id,match->second);
            pending_.erase(match);
        }
    }

    void submit(LviLineFrame frame) {
        if(!std::isfinite(frame.timestamp) || frame.lidarReadyNs<=0) return;
        if(!lidarReadyNs_)lidarReadyNs_=frame.lidarReadyNs;
        if(frame.lidarReadyNs!=lidarReadyNs_)return;
        if(frame.trackingOnly){
            const auto stamp=timeKey(frame.timestamp);
            const std::set<uint64_t> visible(frame.visible.begin(),frame.visible.end());
            const std::set<uint64_t> inliers(frame.inliers.begin(),frame.inliers.end());
            for(auto id:visible){auto it=lines_.find(id);if(it==lines_.end())continue;
                auto& line=it->second;
                if(stamp<=line.lastQualityStamp)continue;
                line.lastQualityStamp=stamp;++line.visible;
                if(inliers.count(id))++line.found;
            }
            return;
        }
        const auto keyframe=near(keyframes_,frame.timestamp);
        if(keyframe!=keyframes_.end()){
            apply(keyframe->second,frame);
            return;
        }
        pending_.emplace(timeKey(frame.timestamp),std::move(frame));
        while(pending_.size()>32)pending_.erase(pending_.begin());
    }

    void eraseKeyFrame(uint64_t id,double timestamp) {
        const auto key=timeKey(timestamp);
        keyframes_.erase(key);
        applied_.erase(id);
        pending_.erase(key);
        for(auto it=lines_.begin();it!=lines_.end();){
            it->second.observations.erase(id);
            if(it->second.observationDescriptors.erase(id))it->second.updateDescriptor();
            if(it->second.observations.empty())it=lines_.erase(it);
            else ++it;
        }
    }

    void clear() {
        lines_.clear();
        keyframes_.clear();
        applied_.clear();
        lidarReadyNs_=0;
        pending_.clear();
        ++revision_;
    }

    template<class Transform>
    void applyBa(const std::map<uint64_t,std::array<double,6>>& geometry,Transform transform_point) {
        for(auto& item:lines_){
            auto& line=item.second;
            const auto move=[&](const LinePoint& p){return transform_point(line.firstKeyFrame,p);};
            line.a=move(line.a);
            line.b=move(line.b);
            line.geometry=line.geometry.transformed(move);
            auto found=geometry.find(item.first);if(found==geometry.end())continue;
            const auto& nd=found->second;
            auto optimized=LinePlucker::normalized({{nd[0],nd[1],nd[2]}},{{nd[3],nd[4],nd[5]}});
            if (!optimized.valid()) continue;
            if (LinePlucker::dot(optimized.direction,line.geometry.direction)<0.)
                for(std::size_t i=0;i<3;++i){optimized.direction[i]*=-1.;optimized.moment[i]*=-1.;}
            line.geometry=optimized;
        }
        pending_.clear();++revision_;
    }

    template<class Transform>
    void transform(Transform transform_point) {
        for(auto& item:lines_){
            item.second.a=transform_point(item.second.a);
            item.second.b=transform_point(item.second.b);
            item.second.geometry=item.second.geometry.transformed(transform_point);
        }
        pending_.clear();
        ++revision_;
    }

private:
    // Sub-microsecond tolerance for conversions between ROS time and doubles.
    static int64_t timeKey(double timestamp){return std::llround(timestamp*1e6);}
    template<class M>
    static typename M::iterator near(M& values,double timestamp) {
        const auto key=timeKey(timestamp);
        const auto exact=values.find(key);
        if(exact!=values.end())return exact;
        const auto later=values.lower_bound(key-1);
        return later!=values.end() && later->first<=key+1?later:values.end();
    }

    static bool duplicate(const LinePoint& a,const LinePoint& b,const MapLine& line) {
        constexpr double max_distance_m=.01;
        const auto display=line.displayEndpoints();
        LinePoint u{},v{},w{};double lu=0,lv=0,dot=0;
        for(int k=0;k<3;++k){u[k]=b[k]-a[k];v[k]=display.second[k]-display.first[k];lu+=u[k]*u[k];lv+=v[k]*v[k];dot+=u[k]*v[k];}
        if(lu<1e-8 || lv<1e-8 || dot*dot<.97*.97*lu*lv)return false;
        double lo=1e100,hi=-1e100;
        for(const auto& p:{display.first,display.second}){
            double t=0,n=0;for(int k=0;k<3;++k){w[k]=p[k]-a[k];t+=w[k]*u[k];n+=w[k]*w[k];}
            if(n-t*t/lu>max_distance_m*max_distance_m)return false;
            t/=std::sqrt(lu);lo=std::min(lo,t);hi=std::max(hi,t);
        }
        return std::min(std::sqrt(lu),hi)-std::max(0.,lo)>=.30*std::min(std::sqrt(lu),std::sqrt(lv));
    }
    static bool opposite(const MapLine& line,const LinePoint& a,const LinePoint& b) {
        double dot=0.;
        for(std::size_t k=0;k<a.size();++k) dot+=line.geometry.direction[k]*(b[k]-a[k]);
        return dot<0.;
    }
    static void reverseObservation(LinePixel& pixels) {
        std::swap(pixels[0],pixels[2]);
        std::swap(pixels[1],pixels[3]);
    }
    static void exportObservation(uint64_t id,const LviLineFrame& frame,
                                  const MapLine& line,const LinePixel& pixels) {
        if(!LviBaExport::requested())return;
        auto row=LviBaExport::row();row<<frame.baMapId<<','<<id<<','<<line.id;
        for(auto v:pixels)row<<','<<v;row<<",1";
        const auto display=line.displayEndpoints();
        for(auto v:display.first)row<<','<<v;for(auto v:display.second)row<<','<<v;
        LviBaExport::write("line_observations.csv",LviBaExport::key(frame.baMapId,id,line.id),row.str());
    }
    static void exportDepth(uint64_t id,const LviLineFrame& frame,const MapLine& line,
                            const LviLineSeed& seed,bool reverse) {
        if(!LviBaExport::requested() || !seed.baDepthValid)return;
        auto row=LviBaExport::row();row<<frame.baMapId<<','<<id<<','<<line.id;
        for(auto v:reverse?seed.baCameraB:seed.baCameraA)row<<','<<v;
        for(auto v:reverse?seed.baCameraA:seed.baCameraB)row<<','<<v;
        row<<','<<LviBaExport::lineSigma()<<','<<seed.baDetection<<','<<seed.baScans
           <<','<<seed.baSupport<<','<<seed.baCandidates<<','<<seed.baInliers
           <<','<<seed.baSpan<<','<<seed.baRms;
        LviBaExport::write("line_depths.csv",LviBaExport::key(frame.baMapId,id,line.id),row.str());
    }
    void apply(uint64_t id,const LviLineFrame& frame) {
        if(!applied_.insert(id).second)return;
        const bool audit=std::getenv("LVI_LINE_SEED_AUDIT")!=nullptr;
        for(const auto& match:frame.matches){
            auto it=lines_.find(match.id);
            if(it!=lines_.end()){
                const bool added=it->second.addObservation(id,match.pixels,match.descriptor);
                if(added && match.baPixelsValid)exportObservation(id,frame,it->second,match.baPixels);
            }
        }
        // Birth/reuse first, then cull, then fuse: same stages as LocalMapping MPs.
        const auto max_new=keyframes_.begin()->second==id ? frame.initialMaxNewLines : frame.maxNewLines;
        std::size_t created=0, capped=0;
        int reused=0,low=0,obs1=0,mature=0,fused=0;
        for(size_t index=0;index<frame.seeds.size();++index){
            const auto& seed=frame.seeds[index];
            const auto record=[&](const char* status,uint64_t line_id,bool observation_added){
                if(audit)std::cout<<"[LINE-SEED-COMMIT] kf="<<id<<" index="<<index
                    <<" status="<<status<<" line="<<line_id<<" obs_added="<<observation_added<<std::endl;
            };
            if(!seed.geometry.valid() ||
               !std::all_of(seed.a.begin(),seed.a.end(),[](double x){return std::isfinite(x);}) ||
               !std::all_of(seed.b.begin(),seed.b.end(),[](double x){return std::isfinite(x);})){
                record("NON_FINITE_SEED",0,false);
                continue;
            }
            auto dupe=std::find_if(lines_.begin(),lines_.end(),[&](const std::pair<const uint64_t,MapLine>& item){
                return duplicate(seed.a,seed.b,item.second) &&
                       seed.descriptor.compatible(item.second.descriptor,frame.maxLbdHamming);
            });
            if(dupe!=lines_.end()){
                auto pixels=seed.pixels;
                const bool reverse=opposite(dupe->second,seed.a,seed.b);
                if(reverse) reverseObservation(pixels);
                const bool added=dupe->second.addObservation(id,pixels,seed.descriptor);
                if(seed.baDepthValid){
                    auto baPixels=seed.baPixels;
                    if(reverse){std::swap(baPixels[0],baPixels[2]);std::swap(baPixels[1],baPixels[3]);}
                    if(added)exportObservation(id,frame,dupe->second,baPixels);
                    exportDepth(id,frame,dupe->second,seed,reverse);
                }
                record("REUSED",dupe->first,added);
                ++reused;
                continue;
            }
            if(created>=max_new){
                ++capped;
                record("NEW_LINE_CAP",0,false);
                continue;
            }
            MapLine line;
            line.id=next_id_++;
            line.firstKeyFrame=id;
            line.a=seed.a;
            line.b=seed.b;
            line.geometry=seed.geometry;
            line.addObservation(id,seed.pixels,seed.descriptor);
            const auto line_id=line.id;
            if(seed.baDepthValid){exportObservation(id,frame,line,seed.baPixels);exportDepth(id,frame,line,seed,false);}
            lines_.emplace(line_id,std::move(line));++created;
            record("CREATED",line_id,true);
        }
        for(auto it=lines_.begin();it!=lines_.end();){
            auto& line=it->second;
            if(!line.recent){++it;continue;}
            const auto decision=LviLandmarkLifecycle::evaluate(int64_t(id)-int64_t(line.firstKeyFrame),line.observations.size(),double(line.found)/line.visible);
            if(decision==LviLandmarkLifecycle::LowFound || decision==LviLandmarkLifecycle::SingleObservation){
                if(audit)std::cout<<"[LINE-MAP-DROP] kf="<<id<<" line="<<line.id
                    <<" status="<<(decision==LviLandmarkLifecycle::LowFound?"LOW_FOUND":"SINGLE_OBS")
                    <<" kept=0"<<std::endl;
                if(decision==LviLandmarkLifecycle::LowFound)++low;else ++obs1;
                it=lines_.erase(it);continue;
            }
            if(decision==LviLandmarkLifecycle::Mature){line.recent=false;++mature;}
            ++it;
        }
        // Fuse only geometrically overlapping lines connected to this KF.
        for(auto a=lines_.begin();a!=lines_.end();++a){
            const auto extent=a->second.displayEndpoints();
            auto b=std::next(a);
            while(b!=lines_.end()){
                if((a->second.observations.count(id)||b->second.observations.count(id)) &&
                   duplicate(extent.first,extent.second,b->second) &&
                   a->second.descriptor.compatible(b->second.descriptor,frame.maxLbdHamming)){
                    auto& keep=a->second;auto& drop=b->second;
                    const auto dropped_extent=drop.displayEndpoints();
                    const bool reverse=opposite(keep,dropped_extent.first,dropped_extent.second);
                    for(const auto& obs:drop.observations){
                        auto pixels=obs.second;
                        const auto it=drop.observationDescriptors.find(obs.first);
                        if(reverse)reverseObservation(pixels);
                        if(!keep.observations.emplace(obs.first,pixels).second)continue;
                        if(it!=drop.observationDescriptors.end())keep.observationDescriptors.emplace(obs.first,it->second);
                    }
                    keep.updateDescriptor();
                    keep.visible+=drop.visible;keep.found+=drop.found;
                    keep.firstKeyFrame=std::min(keep.firstKeyFrame,drop.firstKeyFrame);
                    keep.recent=keep.recent&&drop.recent;
                    if(audit)std::cout<<"[LINE-MAP-DROP] kf="<<id<<" line="<<drop.id
                        <<" status=FUSED kept="<<keep.id<<std::endl;
                    if(LviBaExport::requested()){
                        auto row=LviBaExport::row();row<<frame.baMapId<<','<<drop.id<<','<<keep.id
                            <<','<<id<<','<<std::llround(frame.timestamp*1e9);
                        LviBaExport::write("line_aliases.csv",LviBaExport::key(frame.baMapId,drop.id,keep.id),row.str());
                    }
                    b=lines_.erase(b);++fused;
                }else ++b;
            }
        }
        std::cout<<"[LVI-LINE-LIFECYCLE] kf="<<id<<" created="<<created<<" reused="<<reused
                 <<" low_found="<<low<<" obs1="<<obs1<<" mature_release="<<mature<<" fused="<<fused<<" total="<<lines_.size()
                 <<" new_cap="<<max_new<<" capped="<<capped<<std::endl;
        if(LviBaExport::requested())
            LviBaExport::complete(frame.baMapId,id,std::llround(frame.timestamp*1e9),"line");
    }

    uint64_t next_id_=1,revision_=0;
    int64_t lidarReadyNs_=0;
    std::map<int64_t,uint64_t> keyframes_;
    std::set<uint64_t> applied_;
    std::map<int64_t,LviLineFrame> pending_;
    std::map<uint64_t,MapLine> lines_;
};
}

BOOST_CLASS_VERSION(ORB_SLAM3::MapLine, 4)
