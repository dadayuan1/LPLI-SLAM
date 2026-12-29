#pragma once
#include "LviLandmarkLifecycle.h"
#include <set>
namespace joint {
std::set<uint64_t>& recentLines(const void* owner);
void forgetRecent(const void* owner);
// All decisions advance the current iterator exactly once. A mature
// landmark leaves the monitoring queue while its map observation survives.
template<class Queue,class Iter,class Drop,class Mature>
void advanceRecent(Queue& queue,Iter& it,ORB_SLAM3::LviLandmarkLifecycle::Decision decision,Drop drop,Mature mature){
    using Life=ORB_SLAM3::LviLandmarkLifecycle;
    if(decision==Life::KeepRecent){++it;return;}
    if(decision==Life::Mature)mature();
    else drop();
    it=queue.erase(it);
}
}
