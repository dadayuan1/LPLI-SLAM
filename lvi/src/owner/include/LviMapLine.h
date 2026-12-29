#pragma once
#include "LviKfTiming.h"
#include "JointPolicy.h"
#include "RecentLandmarks.h"
#include "LineIndex.h"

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

struct LineDescriptor {
    // One 256-bit LBD per endpoint order.
    std::array<std::array<uint8_t,32>,2> directions{};
    bool valid=false;

    int distanceTo(const std::array<uint8_t,32>& query) const {
        int best=256;
        for(const auto& direction:directions){
            int hamming=0;
            for(size_t offset=0;offset<query.size();offset+=sizeof(uint64_t)){
                uint64_t left,right;
                std::memcpy(&left,query.data()+offset,sizeof(left));
                std::memcpy(&right,direction.data()+offset,sizeof(right));
                hamming+=__builtin_popcountll(left^right);
            }
            best=std::min(best,hamming);
        }
        return best;
    }

    int distance(const LineDescriptor& other) const {
        return std::min(distanceTo(other.directions[0]),distanceTo(other.directions[1]));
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
    uint64_t visible=1, found=1;
    int64_t lastQualityStamp=0;
    bool recent=true;
    std::map<uint64_t,LinePixel> observations;
    std::map<uint64_t,LineDescriptor> observationDescriptors;
    LineDescriptor descriptor;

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
    }
};

struct LviMapLineView {
    uint64_t id;
    LinePoint a,b;
    std::size_t observationCount;
    LineDescriptor descriptor;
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
    bool baDepthValid=false;LinePoint baCameraA{},baCameraB{};LinePixel baPixels{};
    size_t baDetection=0,baScans=0,baSupport=0,baCandidates=0,baInliers=0;
    double baSpan=0.,baRms=0.;
    LviLineSeed()=default;
    LviLineSeed(const LinePoint& first,const LinePoint& second,const LinePixel& image,const LineDescriptor& lbd)
        :a(first),b(second),pixels(image),descriptor(lbd){}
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
        // A reloaded map can reuse both the old keyframe IDs and the
        // address of its owner. Discard all cached pointers and membership.
        joint::forgetRecent(this);
        auto& recent=joint::recentLines(this);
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
            else {it->second.updateDescriptor();if(it->second.recent)recent.insert(it->first);++it;}
        }
    }
    const std::map<uint64_t,MapLine>& landmarks() const {return lines_;}
    bool mergeable(uint64_t retained,uint64_t incoming) const {
        if(retained==incoming)return false;
        return mergeablePair(lines_.at(retained),lines_.at(incoming));
    }
    static bool mergeablePair(const MapLine& a,const MapLine& b){
        if(a.id==b.id)return false;
        for(size_t i=0;i<3;++i){
            if(std::min(a.a[i],a.b[i])>std::max(b.a[i],b.b[i])+.011 ||
               std::min(b.a[i],b.b[i])>std::max(a.a[i],a.b[i])+.011)return false;
        }
        if(!a.descriptor.valid || !b.descriptor.valid)return false;
        for(const auto& obs:b.observations)if(a.observations.count(obs.first))return false;
        return duplicate(b.a,b.b,a) && duplicate(a.a,a.b,b) && a.descriptor.distance(b.descriptor)<=50;
    }
    void replace(uint64_t retained,uint64_t incoming){
        auto& a=lines_.at(retained);const auto& b=lines_.at(incoming);
        auto& index=joint::lineIndex(this);
        index.sync(revision_,lines_);
        for(const auto& obs:b.observations){
            index.drop(obs.first,incoming);
            if(!a.observations.count(obs.first))index.add(obs.first,retained);
        }
        a.observations.insert(b.observations.begin(),b.observations.end());
        a.observationDescriptors.insert(b.observationDescriptors.begin(),b.observationDescriptors.end());
        a.found+=b.found;a.visible+=b.visible;
        a.lastQualityStamp=std::max(a.lastQualityStamp,b.lastQualityStamp);
        a.updateDescriptor();
        lines_.erase(incoming);
    }
    uint64_t revision() const { return revision_; }
    int64_t lidarReadyNs() const { return lidarReadyNs_; }
    std::vector<LviMapLineView> snapshot() const {
        std::vector<LviMapLineView> result;
        result.reserve(lines_.size());
        for(const auto& item:lines_){
            const auto& line=item.second;
            result.push_back({line.id,line.a,line.b,line.observations.size(),line.descriptor});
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
        auto& index=joint::lineIndex(this);
        index.sync(revision_,lines_);
        auto bucket=index.byFrame.find(id);
        if(bucket!=index.byFrame.end()){
            for(auto lid:bucket->second){
                auto& line=lines_.at(lid);
                if(line.observations.erase(id)!=1)throw std::logic_error("invalid reverse observation on keyframe removal");
                if(line.observationDescriptors.erase(id))line.updateDescriptor();
                if(line.observations.empty())lines_.erase(lid);
                index.dirty.insert(lid);
            }
            index.byFrame.erase(bucket);
        }
        index.frames.erase(id);
    }

    void clear() {
        joint::forgetRecent(this);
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
            // Birth remains immutable for recent-landmark aging. Pick a live
            // observing keyframe for pose corrections after KF deletion or reload.
            const auto reference=line.observations.begin()->first;
            line.a=transform_point(reference,line.a);
            line.b=transform_point(reference,line.b);
            auto found=geometry.find(item.first);if(found==geometry.end())continue;
            const auto& nd=found->second;
            LinePoint d{{nd[3],nd[4],nd[5]}};
            LinePoint foot{{d[1]*nd[2]-d[2]*nd[1],d[2]*nd[0]-d[0]*nd[2],d[0]*nd[1]-d[1]*nd[0]}};
            // d is unit. Keep support extent, projecting support onto the
            // optimized infinite line; the endpoints themselves are not BA DoFs.
            for(auto* endpoint:{&line.a,&line.b}){
                double t=0;for(int i=0;i<3;++i)t+=((*endpoint)[i]-foot[i])*d[i];
                for(int i=0;i<3;++i)(*endpoint)[i]=foot[i]+t*d[i];
            }
        }
        pending_.clear();++revision_;
    }

    template<class Transform>
    void transform(Transform transform_point) {
        for(auto& item:lines_){
            item.second.a=transform_point(item.second.a);
            item.second.b=transform_point(item.second.b);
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
        LinePoint u{},v{},w{};double lu=0,lv=0,dot=0;
        for(int k=0;k<3;++k){u[k]=b[k]-a[k];v[k]=line.b[k]-line.a[k];lu+=u[k]*u[k];lv+=v[k]*v[k];dot+=u[k]*v[k];}
        if(lu<1e-8 || lv<1e-8 || dot*dot<.97*.97*lu*lv)return false;
        double lo=1e100,hi=-1e100;
        for(const auto& p:{line.a,line.b}){
            double t=0,n=0;for(int k=0;k<3;++k){w[k]=p[k]-a[k];t+=w[k]*u[k];n+=w[k]*w[k];}
            if(n-t*t/lu>max_distance_m*max_distance_m)return false;
            t/=std::sqrt(lu);lo=std::min(lo,t);hi=std::max(hi,t);
        }
        return std::min(std::sqrt(lu),hi)-std::max(0.,lo)>=.30*std::min(std::sqrt(lu),std::sqrt(lv));
    }
    static bool opposite(const MapLine& line,const LinePoint& a,const LinePoint& b) {
        double dot=0.;
        for(std::size_t k=0;k<a.size();++k) dot+=(line.b[k]-line.a[k])*(b[k]-a[k]);
        return dot<0.;
    }
    static void reverseObservation(LinePixel& pixels,LineDescriptor& descriptor) {
        std::swap(pixels[0],pixels[2]);
        std::swap(pixels[1],pixels[3]);
        std::swap(descriptor.directions[0],descriptor.directions[1]);
    }
    static void exportObservation(uint64_t id,const LviLineFrame& frame,
                                  const MapLine& line,const LinePixel& pixels) {
        if(!LviBaExport::requested())return;
        auto row=LviBaExport::row();row<<frame.baMapId<<','<<id<<','<<line.id;
        for(auto v:pixels)row<<','<<v;row<<",1";
        for(auto v:line.a)row<<','<<v;for(auto v:line.b)row<<','<<v;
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
        const auto detail_begin=lvi_kf_detail::now();
        auto& delta=joint::lineIndex(this);
        delta.sync(revision_,lines_);
        const bool audit=std::getenv("LVI_LINE_SEED_AUDIT")!=nullptr;
        for(const auto& match:frame.matches){
            auto it=lines_.find(match.id);
            if(it!=lines_.end()){
                const bool added=it->second.addObservation(id,match.pixels,match.descriptor);
                if(added)delta.add(id,match.id);
                if(added && match.baPixelsValid)exportObservation(id,frame,it->second,match.baPixels);
            }
        }
        const auto observations_end=lvi_kf_detail::now();
        // Association -> observation, or unmatched seed -> birth; keep recent-line culling.
        const auto max_new=keyframes_.begin()->second==id ? frame.initialMaxNewLines : frame.maxNewLines;
        std::size_t created=0, capped=0;
        int reused=0,low=0,obs1=0,mature=0,fused=0;
        for(size_t index=0;index<frame.seeds.size();++index){
            const auto& seed=frame.seeds[index];
            const auto record=[&](const char* status,uint64_t line_id,bool observation_added){
                if(audit)std::cout<<"[LINE-SEED-COMMIT] kf="<<id<<" index="<<index
                    <<" status="<<status<<" line="<<line_id<<" obs_added="<<observation_added<<std::endl;
            };
            if(!std::all_of(seed.a.begin(),seed.a.end(),[](double x){return std::isfinite(x);}) ||
               !std::all_of(seed.b.begin(),seed.b.end(),[](double x){return std::isfinite(x);})){
                record("NON_FINITE_SEED",0,false);
                continue;
            }
            // Association was decided in the image frontend; unmatched valid seeds are new.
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
            line.addObservation(id,seed.pixels,seed.descriptor);
            const auto line_id=line.id;
            joint::rememberLine(frame.baMapId,line_id,seed.a,seed.b,seed.baRms,seed.baSupport);
            if(seed.baDepthValid){exportObservation(id,frame,line,seed.baPixels);exportDepth(id,frame,line,seed,false);}
            lines_.emplace(line_id,std::move(line));joint::recentLines(this).insert(line_id);++created;
            delta.add(id,line_id);
            record("CREATED",line_id,true);
        }
        const auto seeds_end=lvi_kf_detail::now();
        auto& recent=joint::recentLines(this);
        for(auto it=recent.begin();it!=recent.end();){
            auto entry=lines_.find(*it);
            if(entry==lines_.end()){it=recent.erase(it);continue;}
            auto& line=entry->second;
            auto decision=LviLandmarkLifecycle::evaluate(int64_t(id)-int64_t(line.firstKeyFrame),
                line.observations.size(),double(line.found)/line.visible);
            joint::advanceRecent(recent,it,decision,[&]{
                if(decision==LviLandmarkLifecycle::LowFound)++low;else ++obs1;
                for(const auto& o:line.observations)delta.drop(o.first,entry->first);
                lines_.erase(entry);
            },[&]{line.recent=false;++mature;});
        }
        const auto cull_end=lvi_kf_detail::now();
        // No global pairwise fusion: existing associations only add observations.
        std::cout<<"[LVI-LINE-LIFECYCLE] kf="<<id<<" created="<<created<<" reused="<<reused
                 <<" low_found="<<low<<" obs1="<<obs1<<" mature_release="<<mature<<" fused="<<fused<<" total="<<lines_.size()
                 <<" new_cap="<<max_new<<" capped="<<capped<<" strategy=OBS_OR_BIRTH_BEFORE_NEIGHBOR_FUSION"<<std::endl;
        const auto before_export=lvi_kf_detail::now();
        if(LviBaExport::requested() && !std::getenv("LVI_LOCAL_MAPPING_LINES"))
            LviBaExport::complete(frame.baMapId,id,std::llround(frame.timestamp*1e9),"line");
        const auto after_export=lvi_kf_detail::now();
        lvi_kf_detail::writeLine(id,std::llround(frame.timestamp*1e9),detail_begin,observations_end,seeds_end,cull_end,before_export,after_export,frame.matches.size(),frame.seeds.size(),lines_.size());
    }

    uint64_t next_id_=1,revision_=0;
    int64_t lidarReadyNs_=0;
    std::map<int64_t,uint64_t> keyframes_;
    std::set<uint64_t> applied_;
    std::map<int64_t,LviLineFrame> pending_;
    std::map<uint64_t,MapLine> lines_;
};
}

BOOST_CLASS_VERSION(ORB_SLAM3::MapLine, 2)
