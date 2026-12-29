#pragma once
#include <cstdint>
#include <cstddef>
#include <chrono>
namespace lvi_kf_detail {
inline int64_t now(){return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();}
struct Profile {
 bool active=false;void* keyframe=nullptr;uint64_t id=0;int64_t stamp=0;
 int64_t queued=0,process_begin=0,process_end=0,bow_begin=0,bow_end=0;
 int64_t points_begin=0,points_locked=0,points_end=0,connections_begin=0,connections_end=0;
 int64_t map_begin=0,map_locked=0,line_register_begin=0,line_register_end=0,map_end=0;
};
extern thread_local Profile current;
void writeProfile();
void writeLine(uint64_t id,int64_t stamp,int64_t begin,int64_t observations_end,int64_t seeds_end,int64_t cull_end,int64_t before_export,int64_t after_export,size_t matches,size_t seeds,size_t total);
}
