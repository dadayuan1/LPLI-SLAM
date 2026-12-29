#pragma once

#include <opencv2/core.hpp>
#include <vector>

namespace lidar_guided_orb
{

struct LidarInitResult
{
    bool success=false;

    cv::Mat rvec;
    cv::Mat tvec;

    int correspondences=0;
    int inliers=0;

    std::vector<cv::Point3f> map_points;
};


class LidarInitializer
{
public:

    bool initialize(
        const std::vector<cv::KeyPoint>& kp,
        const cv::Mat& desc,
        const std::vector<cv::Point3f>& p3,
        const std::vector<uint8_t>& has_depth,
        const cv::Mat& K,
        const cv::Mat& D,
        LidarInitResult& result
    );

};

}
