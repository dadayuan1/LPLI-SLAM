#pragma once
#include <opencv2/core.hpp>
#include <cstdint>
#include <functional>
#include <string>
namespace lvi_depth {
struct LviDenseQuery {
    uint64_t id=0;
    double stamp=0,readyStamp=0;
    int width=0,height=0,margin=0;
    cv::Mat K,D,Rwc,twc; // camera frame in camera_init
    double minZ=.3,maxZ=30.;
};
struct LviDenseReply {
    cv::Mat depth,sourceWorld; // CV_32FC1 and CV_32FC3
    uint64_t epoch=0,version=0;
    size_t scans=0,points=0,pixels=0;
    std::string status;
};
using LviDenseQueryFn = std::function<bool(const LviDenseQuery&,LviDenseReply&)>;
}
