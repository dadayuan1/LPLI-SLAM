#pragma once
#include <ikd-Tree/ikd_Tree.h>
#include <cstdint>
#include <mutex>
namespace loop_port {
using Tree = KD_TREE<pcl::PointXYZINormal>;
void start(Tree &);
void stop();
std::unique_lock<std::mutex> writing(int64_t stamp);
void publish(int64_t stamp, const Tree::PointVector &scan, const double *pose);
} // namespace loop_port
