// Modified for LVI, 2026-12-29. Batch BoW only on the local mapping thread.
#include "LocalMapping.h"
#include "KeyFrame.h"
#include "LviKfTiming.h"
#include "FastBow.h"
#include <dlfcn.h>
#include <fstream>
#include <map>
#include <mutex>
#include <cstdlib>
#include <stdexcept>
namespace lvi_kf_detail {
thread_local Profile current;
static std::mutex queue_mutex,file_mutex;
static std::map<void*,int64_t> queued;
template<class Fn> Fn original(const char* name){auto p=dlsym(RTLD_NEXT,name);if(!p)throw std::runtime_error(std::string("missing_original:")+name);return reinterpret_cast<Fn>(p);}
void writeLine(uint64_t id,int64_t stamp,int64_t begin,int64_t observations_end,int64_t seeds_end,int64_t cull_end,int64_t before_export,int64_t after_export,size_t matches,size_t seeds,size_t total){
 const char* dir=std::getenv("LVI_BA_EXPORT_DIR");if(!dir)return;
 std::lock_guard<std::mutex> lock(file_mutex);
 static std::ofstream out(std::string(dir)+"/line_apply_detail.csv");static bool head=false;
 if(!head){out<<"kf_id,stamp_ns,apply_begin_ns,observations_end_ns,seeds_end_ns,cull_end_ns,before_export_ns,after_export_ns,matches,seeds,total\n";head=true;}
 out<<id<<','<<stamp<<','<<begin<<','<<observations_end<<','<<seeds_end<<','<<cull_end<<','<<before_export<<','<<after_export<<','<<matches<<','<<seeds<<','<<total<<'\n'<<std::flush;
}
void writeProfile(){
 const auto p=current;const char* dir=std::getenv("LVI_BA_EXPORT_DIR");if(!dir)return;
 std::lock_guard<std::mutex> lock(file_mutex);static std::ofstream out(std::string(dir)+"/kf_backend_detail.csv");static bool head=false;
 if(!head){out<<"kf_id,stamp_ns,queue_request_ns,process_begin_ns,bow_begin_ns,bow_end_ns,points_snapshot_begin_ns,points_snapshot_locked_ns,points_snapshot_end_ns,connections_begin_ns,connections_end_ns,map_add_begin_ns,map_add_locked_ns,line_register_begin_ns,line_register_end_ns,map_add_end_ns,process_end_ns\n";head=true;}
 out<<p.id<<','<<p.stamp<<','<<p.queued<<','<<p.process_begin<<','<<p.bow_begin<<','<<p.bow_end<<','<<p.points_begin<<','<<p.points_locked<<','<<p.points_end<<','<<p.connections_begin<<','<<p.connections_end<<','<<p.map_begin<<','<<p.map_locked<<','<<p.line_register_begin<<','<<p.line_register_end<<','<<p.map_end<<','<<p.process_end<<'\n'<<std::flush;
}
}
namespace ORB_SLAM3 {
void LocalMapping::InsertKeyFrame(KeyFrame* k){
 using Fn=void(*)(LocalMapping*,KeyFrame*);static auto f=lvi_kf_detail::original<Fn>("_ZN9ORB_SLAM312LocalMapping14InsertKeyFrameEPNS_8KeyFrameE");
 {std::lock_guard<std::mutex> lock(lvi_kf_detail::queue_mutex);lvi_kf_detail::queued[k]=lvi_kf_detail::now();}
 f(this,k);
}
void KeyFrame::ComputeBoW(){
 using Fn=void(*)(KeyFrame*);static auto f=lvi_kf_detail::original<Fn>("_ZN9ORB_SLAM38KeyFrame10ComputeBoWEv");auto& p=lvi_kf_detail::current;
 const bool active=p.active && (!p.keyframe || p.keyframe==this);
 if(active){p.keyframe=this;p.id=mnId;p.stamp=std::llround(mTimeStamp*1e9);p.bow_begin=lvi_kf_detail::now();
  std::lock_guard<std::mutex> lock(lvi_kf_detail::queue_mutex);auto it=lvi_kf_detail::queued.find(this);if(it!=lvi_kf_detail::queued.end()){p.queued=it->second;lvi_kf_detail::queued.erase(it);}}
 // All other callers and unsupported vocabularies use the original ORB method.
 const bool accelerated=active && mpORBvocabulary && (mBowVec.empty() || mFeatVec.empty()) &&
     fastbow::Access::transform(*mpORBvocabulary,mDescriptors,mBowVec,mFeatVec);
 if(!accelerated)f(this);
 if(active)p.bow_end=lvi_kf_detail::now();
}
void KeyFrame::UpdateConnections(bool parent){
 using Fn=void(*)(KeyFrame*,bool);static auto f=lvi_kf_detail::original<Fn>("_ZN9ORB_SLAM38KeyFrame17UpdateConnectionsEb");auto& p=lvi_kf_detail::current;const bool active=p.active && p.keyframe==this;
 if(active)p.connections_begin=lvi_kf_detail::now();f(this,parent);if(active)p.connections_end=lvi_kf_detail::now();
}
}
