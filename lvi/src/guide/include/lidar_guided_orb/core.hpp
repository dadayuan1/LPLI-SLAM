#pragma once
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <vector>

namespace lidar_guided_orb {
struct GuidedMatchResult {
  int index=-1, best_distance=999, second_distance=999, candidate_count=0;
};

cv::Point3f backProject(const cv::Point2f&, float, const cv::Mat&, const cv::Mat&);
bool projectCameraPoint(const cv::Point3f&, const cv::Mat&, const cv::Mat&, cv::Point2f&);
cv::Point3f transformPoint(const cv::Point3f&, const cv::Mat&, const cv::Mat&);
GuidedMatchResult findBestGuidedMatch(
  const cv::Point2f&, const cv::Mat&, const std::vector<cv::KeyPoint>&,
  const cv::Mat&, float, int, float, const std::vector<uint8_t>*);
}
