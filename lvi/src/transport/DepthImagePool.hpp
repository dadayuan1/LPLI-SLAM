#pragma once
#include <opencv2/core.hpp>
#include <mutex>
#include <vector>
namespace depth_transport {
class ImagePool {
 struct Entry {cv::Mat depth,world;};std::mutex mutex;std::vector<Entry> entries;
public:
 void acquire(int height,int width,cv::Mat& depth,cv::Mat& world){
  std::lock_guard<std::mutex> lock(mutex);
  for(auto& e:entries)if(e.depth.rows==height && e.depth.cols==width && e.depth.u && e.world.u &&
    __atomic_load_n(&e.depth.u->refcount,__ATOMIC_ACQUIRE)==1 && __atomic_load_n(&e.world.u->refcount,__ATOMIC_ACQUIRE)==1){depth=e.depth;world=e.world;return;}
  Entry e;e.depth.create(height,width,CV_32FC1);e.world.create(height,width,CV_32FC3);
  depth=e.depth;world=e.world;if(entries.size()<8)entries.push_back(std::move(e));
 }
};
}
