#include <limits>
#include <stdexcept>
#pragma once
// Optional immutable measurements for an independent local-BA experiment.
// This writer never changes a pose, landmark, association, or filter noise.
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <sys/stat.h>

namespace ORB_SLAM3 { namespace LviBaExport {
inline bool requested() {
    static const bool value=[] { const char* p=std::getenv("LVI_BA_EXPORT_DIR"); return p && *p; }();
    return value;
}
inline double configuredSigma(const char* name,double fallback) {
    const char* p=std::getenv(name); if(!p || !*p)return fallback;
    char* end=nullptr; const double value=std::strtod(p,&end);
    return end && !*end && std::isfinite(value) && value>0. && value<=100. ? value:fallback;
}
inline double pointSigma(double span) {
    static const double base=configuredSigma("LVI_BA_DEPTH_SIGMA_M",.05);
    return std::max(base,std::isfinite(span)?std::max(0.,span)*.5:base);
}
inline double lineSigma() {
    static const double value=configuredSigma("LVI_BA_LINE_DEPTH_SIGMA_M",.05);
    return value;
}
inline std::ostringstream row() { std::ostringstream out; out<<std::setprecision(17);return out; }
inline std::string key(uint64_t map,uint64_t kf,uint64_t landmark=0) {
    return std::to_string(map)+":"+std::to_string(kf)+":"+std::to_string(landmark);
}
struct State {
    std::mutex mutex;
    std::map<std::string,std::unique_ptr<std::ofstream>> files;
    std::map<std::string,std::set<std::string>> seen;
    bool ready=false;
    State() {
        if(!requested())return;
        const std::string dir=std::getenv("LVI_BA_EXPORT_DIR");
        struct stat st;
        if(::stat(dir.c_str(),&st)!=0 || !S_ISDIR(st.st_mode)){
            std::cerr<<"[LVI-BA-EXPORT] disabled: directory must already exist: "<<dir<<std::endl;return;
        }
        const std::pair<const char*,const char*> definitions[]={
            {"keyframes.csv","map_id,kf_id,stamp_ns,tx,ty,tz,qx,qy,qz,qw,fx,fy,cx,cy"},
            {"point_observations.csv","map_id,kf_id,point_id,u,v,sigma_px,world_x,world_y,world_z,feature_index"},
            {"point_depths.csv","map_id,kf_id,point_id,z,sigma_z,depth_mode,neighbors,nearest_px,span_m,feature_index"},
            {"line_observations.csv","map_id,kf_id,line_id,u1,v1,u2,v2,sigma_px,ax,ay,az,bx,by,bz"},
            {"line_depths.csv","map_id,kf_id,line_id,ax_cam,ay_cam,az_cam,bx_cam,by_cam,bz_cam,sigma_m,candidate_index,source_scans,support_count,fit_candidates,fit_inliers,fit_span,fit_rms_m"},
            {"point_aliases.csv","map_id,from_point_id,to_point_id,event_kf_id,stamp_ns"},
            {"line_aliases.csv","map_id,from_line_id,to_line_id,event_kf_id,stamp_ns"},
            {"keyframe_ready.csv","map_id,kf_id,stamp_ns,stage,ready_sys_ns,ready_steady_ns,keyframes_end,point_observations_end,point_depths_end,line_observations_end,line_depths_end,point_aliases_end,line_aliases_end"}
        };
        // A replay must use a fresh output directory. Refuse mixed/reused logs.
        for(const auto& item:definitions)if(::stat((dir+"/"+item.first).c_str(),&st)==0){
            std::cerr<<"[LVI-BA-EXPORT] disabled: existing CSV would mix runs: "<<dir<<"/"<<item.first<<std::endl;return;
        }
        for(const auto& item:definitions){
            std::unique_ptr<std::ofstream> file(new std::ofstream(dir+"/"+item.first,std::ios::out));
            if(!*file){std::cerr<<"[LVI-BA-EXPORT] disabled: cannot open "<<item.first<<std::endl;return;}
            *file<<item.second<<'\n';file->flush();files.emplace(item.first,std::move(file));
        }
        ready=true;
        std::cerr<<"[LVI-BA-EXPORT] enabled directory="<<dir
                 <<" point_sigma=heuristic_max_base_half_span line_sigma=heuristic"
                 <<" depth_only_export=1 live_writeback=0"<<std::endl;
    }
};
inline State& state() { static State instance;return instance; }
inline void write(const char* filename,const std::string& unique,const std::string& data) {
    if(!requested())return;
    auto& s=state();std::lock_guard<std::mutex> lock(s.mutex);
    if(!s.ready || !s.seen[filename].insert(unique).second)return;
    const auto it=s.files.find(filename);if(it!=s.files.end())*it->second<<data<<'\n';
}
inline void flush() {
    if(!requested())return;
    auto& s=state();std::lock_guard<std::mutex> lock(s.mutex);
    if(s.ready)for(auto& item:s.files)item.second->flush();
}
// Commit a read-only KF-stage snapshot. The CSV byte ends describe exactly
// the flushed prefixes visible before this marker, even if other KF writers
// append before a parallel consumer gets CPU time. They are byte offsets on
// the Linux host (CSV files use no newline translation).
inline void complete(uint64_t map,uint64_t kf,int64_t stamp_ns,const char* stage) {
    if(!requested())return;
    const std::string stageName=stage?stage:"";
    if(stageName!="point" && stageName!="line")return;
    auto& s=state();std::lock_guard<std::mutex> lock(s.mutex);
    if(!s.ready)return;
    const char* filename="keyframe_ready.csv";
    const auto unique=key(map,kf)+":"+stageName;
    if(s.seen[filename].count(unique))return;
    // Keep this flush, tellp, clock sample and marker append under one mutex:
    // no measurement row can slip between the snapshot and its ready marker.
    for(auto& item:s.files){
        item.second->flush();
        if(!*item.second){
            s.ready=false;
            std::cerr<<"[LVI-BA-EXPORT] disabled: flush failed before KF-ready marker: "
                     <<item.first<<std::endl;return;
        }
    }
    const char* measurementFiles[]={"keyframes.csv","point_observations.csv",
        "point_depths.csv","line_observations.csv","line_depths.csv",
        "point_aliases.csv","line_aliases.csv"};
    int64_t ends[7];
    for(size_t i=0;i<7;++i){
        const auto it=s.files.find(measurementFiles[i]);
        if(it==s.files.end()){s.ready=false;return;}
        const std::streamoff end=it->second->tellp();
        if(end<0){
            s.ready=false;
            std::cerr<<"[LVI-BA-EXPORT] disabled: tellp failed before KF-ready marker: "
                     <<measurementFiles[i]<<std::endl;return;
        }
        ends[i]=static_cast<int64_t>(end);
    }
    const auto ready_sys_ns=std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    const auto ready_steady_ns=std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    auto out=row();out<<map<<','<<kf<<','<<stamp_ns<<','<<stageName
        <<','<<ready_sys_ns<<','<<ready_steady_ns;
    for(const auto end:ends)out<<','<<end;
    auto& marker=*s.files.at(filename);marker<<out.str()<<'\n';marker.flush();
    if(!marker){
        s.ready=false;
        std::cerr<<"[LVI-BA-EXPORT] disabled: KF-ready marker write failed"<<std::endl;return;
    }
    s.seen[filename].insert(unique);
}
inline void pointDepth(uint64_t map,uint64_t kf,uint64_t id,size_t feature,
                       double z,int mode,int neighbors,double nearest,double span,
                       double sigmaOverride=std::numeric_limits<double>::quiet_NaN()) {
    if(!requested() || !std::isfinite(z) || z<=0)return;
    if(mode==80 && (!std::isfinite(sigmaOverride)||sigmaOverride<=0))throw std::runtime_error("stereo_depth_missing_sigma");
    const double sigma=std::isfinite(sigmaOverride)&&sigmaOverride>0?sigmaOverride:pointSigma(span);
    auto out=row();out<<map<<','<<kf<<','<<id<<','<<z<<','<<sigma
        <<','<<mode<<','<<neighbors<<','<<nearest<<','<<span<<','<<feature;
    write("point_depths.csv",key(map,kf,id),out.str());
}
} }
