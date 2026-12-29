#pragma once
#include "Map.h"
#include "JointPolicy.h"
#include <memory>
namespace joint {
using namespace ORB_SLAM3;
struct Snapshot{
    uint64_t sequence=0,epoch=0;int change=0;
    std::vector<KeyFrame*> keyframes;
    std::vector<MapPoint*> points;
    std::vector<LviMapLineView> lines;
    struct Range{Eigen::Vector3d midpoint,direction;double near,far;};
    std::map<uint64_t,Range> range;
};
std::shared_ptr<const Snapshot> read(uint64_t map,int64_t stamp=0);
void reset(uint64_t map);
void publish(Map*,KeyFrame*,LviMapLineStore&,const std::set<KeyFrame*>&,int change,bool fuse=true);
void pointRetired(uint64_t map,MapPoint* point);
void redirect(uint64_t map,LviLineFrame&);
}
