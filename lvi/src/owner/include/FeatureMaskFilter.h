#ifndef FEATURE_MASK_FILTER_H
#define FEATURE_MASK_FILTER_H

#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>

namespace ORB_SLAM3
{

// allowedMask semantics:
//   255 = keep features in this pixel
//   0   = reject features in this pixel
//
// An empty mask means "do not filter" so existing non-masked
// ORB-SLAM3 paths remain unchanged.
void FilterFeaturesByAllowedMask(
    const cv::Mat& allowedMask,
    std::vector<cv::KeyPoint>& keypoints,
    cv::Mat& descriptors);

} // namespace ORB_SLAM3

#endif // FEATURE_MASK_FILTER_H
