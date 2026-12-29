#include "FeatureMaskFilter.h"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace
{

void ValidateMask(const cv::Mat& allowedMask)
{
    if(allowedMask.empty())
        return;

    if(allowedMask.type() != CV_8UC1)
    {
        throw std::invalid_argument(
            "allowed feature mask must be CV_8UC1");
    }

    for(int y = 0; y < allowedMask.rows; ++y)
    {
        const unsigned char* row =
            allowedMask.ptr<unsigned char>(y);

        for(int x = 0; x < allowedMask.cols; ++x)
        {
            if(row[x] != 0 && row[x] != 255)
            {
                throw std::invalid_argument(
                    "allowed feature mask must contain only 0 and 255");
            }
        }
    }
}

void ValidateFeatureStorage(
    const std::vector<cv::KeyPoint>& keypoints,
    const cv::Mat& descriptors)
{
    if(keypoints.empty())
    {
        if(!descriptors.empty() && descriptors.rows != 0)
        {
            throw std::invalid_argument(
                "descriptor rows do not match empty keypoint vector");
        }
        return;
    }

    if(descriptors.empty())
    {
        throw std::invalid_argument(
            "descriptors are empty while keypoints are not empty");
    }

    if(descriptors.rows != static_cast<int>(keypoints.size()))
    {
        throw std::invalid_argument(
            "descriptor row count does not match keypoint count");
    }
}

} // namespace

namespace ORB_SLAM3
{

void FilterFeaturesByAllowedMask(
    const cv::Mat& allowedMask,
    std::vector<cv::KeyPoint>& keypoints,
    cv::Mat& descriptors)
{
    ValidateFeatureStorage(keypoints, descriptors);

    if(allowedMask.empty() || keypoints.empty())
        return;

    ValidateMask(allowedMask);

    std::vector<cv::KeyPoint> keptKeypoints;
    std::vector<int> keptRows;
    keptKeypoints.reserve(keypoints.size());
    keptRows.reserve(keypoints.size());

    for(size_t index = 0; index < keypoints.size(); ++index)
    {
        const cv::KeyPoint& keypoint = keypoints[index];

        if(!std::isfinite(keypoint.pt.x) ||
           !std::isfinite(keypoint.pt.y))
        {
            throw std::invalid_argument(
                "keypoint contains non-finite coordinates");
        }

        const int x = cvRound(keypoint.pt.x);
        const int y = cvRound(keypoint.pt.y);

        if(x < 0 || x >= allowedMask.cols ||
           y < 0 || y >= allowedMask.rows)
        {
            throw std::out_of_range(
                "keypoint lies outside allowed feature mask");
        }

        if(allowedMask.at<unsigned char>(y, x) == 255)
        {
            keptKeypoints.push_back(keypoint);
            keptRows.push_back(static_cast<int>(index));
        }
    }

    cv::Mat keptDescriptors;
    if(!keptRows.empty())
    {
        keptDescriptors.create(
            static_cast<int>(keptRows.size()),
            descriptors.cols,
            descriptors.type());

        for(size_t outputRow = 0;
            outputRow < keptRows.size();
            ++outputRow)
        {
            descriptors.row(keptRows[outputRow]).copyTo(
                keptDescriptors.row(
                    static_cast<int>(outputRow)));
        }
    }

    keypoints.swap(keptKeypoints);
    descriptors = keptDescriptors;

    if(descriptors.rows != static_cast<int>(keypoints.size()))
    {
        throw std::runtime_error(
            "feature filtering produced inconsistent storage");
    }
}

} // namespace ORB_SLAM3
