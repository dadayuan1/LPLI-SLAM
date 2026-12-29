#pragma once
#include "LviMapLine.h"
#include <cstdint>
namespace ORB_SLAM3 {class Map;}
namespace lvi_local_mapping {
struct LinePacket {uint64_t revision=0;ORB_SLAM3::LviLineFrame frame;int64_t enqueue_ns=0;size_t matches=0,seeds=0;};
bool enabled();
bool publish(ORB_SLAM3::Map*,uint64_t,ORB_SLAM3::LviLineFrame);
LinePacket take(ORB_SLAM3::Map*,uint64_t,int64_t);
void cancel(ORB_SLAM3::Map*);
void record(uint64_t,int64_t,const LinePacket&,int64_t,int64_t,int64_t,int64_t);
}
