#pragma once
#include "JointPolicy.h"
#include <lvi_interfaces/msg/visual_track_array.hpp>
#include <chrono>
#include <fstream>
#include <cstdlib>
#include <map>
#include <set>
#include <mutex>
#include <vector>

class VisualFrames {
public:
    using Packet=lvi_interfaces::msg::VisualTrackArray;
    using Clock=std::chrono::steady_clock;
    struct Result {Packet packet;int64_t pointReady=0;};
    void start(int64_t stamp,bool lines){
        std::lock_guard<std::mutex> guard(mu_);
        if(stamp<=newest_)return;
        newest_=stamp;
        Entry e;e.deadline=Clock::now()+std::chrono::milliseconds(150);
        if(!lines)e.lineStatus=Packet::EMPTY;
        pending_.emplace(stamp,std::move(e));
    }
    void beginEpoch(int64_t stamp){
        std::lock_guard<std::mutex> guard(mu_);
        if(epoch_ && epoch_!=stamp){pending_.clear();newest_=0;}
        epoch_=stamp;
    }
    void clear(){
        std::lock_guard<std::mutex> guard(mu_);pending_.clear();newest_=0;
    }
    void points(int64_t stamp,Packet msg,int64_t wall){
        std::lock_guard<std::mutex> guard(mu_);
        auto it=pending_.find(stamp);if(it==pending_.end() || it->second.pointStatus)return;
        auto& e=it->second;e.pointReady=wall;
        e.pointId=joint::identity(msg.map_id,stamp);
        traceMatches(stamp,"point",msg.tracks,[](const auto& t){return t.map_point_id;});
        e.pointStatus=msg.tracks.empty()?(msg.has_local_tracking?Packet::EMPTY:Packet::FAILED):Packet::READY;
        e.packet=std::move(msg);shorten(e);
    }
    void lines(int64_t stamp,uint64_t map,joint::Identity id,std::vector<lvi_interfaces::msg::VisualLine> lines,bool failed){
        std::lock_guard<std::mutex> guard(mu_);
        auto it=pending_.find(stamp);if(it==pending_.end() || it->second.lineStatus)return;
        auto& e=it->second;e.lineMap=map;e.id=id;
        traceMatches(stamp,"line",lines,[](const auto& t){return t.line_id;});
        e.lineStatus=failed?Packet::FAILED:(lines.empty()?Packet::EMPTY:Packet::READY);
        e.lines=std::move(lines);shorten(e);
    }
    std::vector<Result> drain(Clock::time_point now=Clock::now()){
        std::lock_guard<std::mutex> guard(mu_);std::vector<Result> out;
        for(auto it=pending_.begin();it!=pending_.end();){
            auto& e=it->second;
            if(!(e.pointStatus && e.lineStatus) && now<e.deadline)break;
            if(e.pointStatus || e.lineStatus){
                auto& msg=e.packet;
                if(!e.pointStatus || (e.pointStatus==Packet::FAILED && e.lineStatus==Packet::READY)){
                    msg.header.stamp.sec=it->first/1000000000;
                    msg.header.stamp.nanosec=it->first%1000000000;
                    msg.header.frame_id="orb_atlas";
                    // Timestamp is the identity when the ORB frontend supplied no frame ID.
                    msg.tracking_frame_id=uint64_t(it->first);msg.map_id=e.lineMap;
                    msg.map_change_index=e.id.change;
                }
                if(e.lineStatus==Packet::READY){
                    if(msg.map_id==e.lineMap && e.id.valid && msg.map_change_index==e.id.change && joint::current(e.lineMap,e.id))
                        msg.lines=std::move(e.lines);
                    else e.lineStatus=Packet::FAILED;
                }
                if(!msg.lines.empty()){
                    std::set<uint64_t> seen;
                    auto& lines=msg.lines;
                    lines.erase(std::remove_if(lines.begin(),lines.end(),[&](auto& value){
                        auto r=joint::resolve(msg.map_id,true,value.line_id);
                        if(r.state==joint::LandmarkState::Invalid || !seen.insert(r.id).second)return true;
                        if(r.state==joint::LandmarkState::Replaced){
                            value.line_id=r.id;value.world_start.x=r.a[0];value.world_start.y=r.a[1];value.world_start.z=r.a[2];
                            value.world_end.x=r.b[0];value.world_end.y=r.b[1];value.world_end.z=r.b[2];
                            value.observation_count=r.observations;
                            value.covariance_valid=joint::lineCov(msg.map_id,r.id,value.landmark_covariance);
                        }
                        return false;
                    }),lines.end());
                    if(lines.empty())e.lineStatus=Packet::EMPTY;
                }
                if(!msg.tracks.empty() && (!joint::current(msg.map_id,e.pointId) || msg.map_change_index!=e.pointId.change)){
                    msg.tracks.clear();e.pointStatus=Packet::FAILED;
                }
                if(!msg.tracks.empty()){
                    std::set<uint64_t> seen;
                    auto& tracks=msg.tracks;
                    tracks.erase(std::remove_if(tracks.begin(),tracks.end(),[&](auto& value){
                        auto r=joint::resolve(msg.map_id,false,value.map_point_id);
                        if(r.state==joint::LandmarkState::Invalid || !seen.insert(r.id).second)return true;
                        if(r.state==joint::LandmarkState::Replaced){
                            value.map_point_id=r.id;value.point_world.x=r.a[0];value.point_world.y=r.a[1];value.point_world.z=r.a[2];
                            value.observation_count=r.observations;value.covariance_valid=joint::pointCov(msg.map_id,r.id,value.landmark_covariance);
                        }
                        return false;
                    }),tracks.end());
                    if(tracks.empty())e.pointStatus=Packet::EMPTY;
                }
                const bool hadLines=!msg.lines.empty();
                selectMatureFirst(it->first,msg);
                if(e.pointStatus==Packet::READY && msg.tracks.empty())e.pointStatus=Packet::EMPTY;
                if(e.lineStatus==Packet::READY && msg.lines.empty())e.lineStatus=Packet::EMPTY;
                msg.point_status=e.pointStatus?e.pointStatus:Packet::TIMEOUT;
                msg.line_status=e.lineStatus?e.lineStatus:Packet::TIMEOUT;
                msg.commit_sequence=hadLines?e.id.sequence:e.pointId.sequence;
                msg.has_local_tracking=msg.has_local_tracking || !msg.lines.empty();
                if(e.pointStatus || !msg.lines.empty())out.push_back({std::move(msg),e.pointReady});
            }
            it=pending_.erase(it);
        }
        return out;
    }
private:
    template<class Rows>
    static size_t countMature(const Rows& rows){
        return std::count_if(rows.begin(),rows.end(),[](const auto& r){return r.observation_count>=2;});
    }
    template<class Rows>
    static size_t countSingle(const Rows& rows){
        return std::count_if(rows.begin(),rows.end(),[](const auto& r){return r.observation_count==1;});
    }
    template<class Rows>
    static void retain(Rows& rows,size_t singles,size_t quota){
        // Sample throughout the available single-observation rows in frontend order.
        size_t phase=singles/2;
        rows.erase(std::remove_if(rows.begin(),rows.end(),[&](const auto& r){
            if(r.observation_count>=2)return false;
            if(r.observation_count!=1)return true;
            phase+=quota;
            if(phase<singles)return true;
            phase-=singles;
            return false;
        }),rows.end());
    }
    void selectMatureFirst(int64_t stamp,Packet& msg){
        const char* covariance=std::getenv("LVI_LINE_ENDPOINT_COVARIANCE");
        if(covariance && std::string(covariance)=="0")
            for(auto& line:msg.lines)line.covariance_valid=false;
        const char* sendPoints=std::getenv("LVI_SEND_POINT_OBSERVATIONS");
        if(sendPoints && std::string(sendPoints)=="0")msg.tracks.clear();
        const char* sendLines=std::getenv("LVI_SEND_LINE_OBSERVATIONS");
        if(sendLines && std::string(sendLines)=="0")msg.lines.clear();
        static const size_t target=joint::budget("LVI_MATURE_OBSERVATION_TARGET",100);
        const size_t mp=countMature(msg.tracks), ml=countMature(msg.lines);
        const size_t sp=countSingle(msg.tracks), sl=countSingle(msg.lines);
        const size_t available=sp+sl;
        const size_t mature=mp+ml;
        const size_t fill=mature<target?std::min(target-mature,available):0;
        const size_t points=available?(fill*sp+available/2)/available:0;
        retain(msg.tracks,sp,points);
        retain(msg.lines,sl,fill-points);
        if(const char* dir=std::getenv("LVI_DEPTH_STAGE_DIR")){
            if(!maturity_.is_open()){
                maturity_.open(std::string(dir)+"/visual_maturity.csv");
                maturity_<<"stamp_ns,target,mature_points,mature_lines,single_points_available,single_lines_available,single_points_sent,single_lines_sent\n";
            }
            maturity_<<stamp<<','<<target<<','<<mp<<','<<ml<<','<<sp<<','<<sl<<','<<points<<','<<(fill-points)<<'\n'<<std::flush;
        }
    }
    std::ofstream maturity_;
    // Calls run under mu_. Persist matches before posterior review and ID redirection.
    template<class Observations,class Id>
    void traceMatches(int64_t stamp,const char* type,const Observations& values,Id id){
        const char* dir=std::getenv("LVI_DEPTH_STAGE_DIR");
        if(!dir)return;
        if(!matches_.is_open()){
            matches_.open(std::string(dir)+"/frontend_matches.csv");
            matches_<<"stamp_ns,type,id\n";
        }
        for(const auto& v:values)matches_<<stamp<<','<<type<<','<<id(v)<<'\n';
        matches_.flush();
    }
    std::ofstream matches_;
    struct Entry {
        Packet packet;
        std::vector<lvi_interfaces::msg::VisualLine> lines;
        joint::Identity id,pointId;
        uint64_t lineMap=0;
        uint8_t pointStatus=0,lineStatus=0;
        int64_t pointReady=0;
        Clock::time_point deadline;
    };
    static void shorten(Entry& e){e.deadline=std::min(e.deadline,Clock::now()+std::chrono::milliseconds(60));}
    std::mutex mu_;int64_t epoch_=0,newest_=0;std::map<int64_t,Entry> pending_;
};
