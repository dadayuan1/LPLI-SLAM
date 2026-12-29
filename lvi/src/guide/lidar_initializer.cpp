#include "lidar_guided_orb/lidar_initializer.hpp"

#include <opencv2/calib3d.hpp>


namespace lidar_guided_orb
{


bool LidarInitializer::initialize(
    const std::vector<cv::KeyPoint>& kp,
    const cv::Mat& desc,
    const std::vector<cv::Point3f>& p3,
    const std::vector<uint8_t>& has_depth,
    const cv::Mat& K,
    const cv::Mat& D,
    LidarInitResult& result)
{

    std::vector<cv::Point3f> obj;
    std::vector<cv::Point2f> img;


    for(size_t i=0;i<kp.size();i++)
    {
        if(i>=has_depth.size()) continue;

        if(!has_depth[i]) continue;


        obj.push_back(p3[i]);
        img.push_back(kp[i].pt);
    }


    result.correspondences=obj.size();


    if(obj.size()<6)
        return false;



    cv::Mat rvec,tvec;
    std::vector<int> inliers;


    bool ok=cv::solvePnPRansac(
        obj,
        img,
        K,
        D,
        rvec,
        tvec,
        false,
        100,
        4.0,
        0.99,
        inliers
    );


    if(!ok)
        return false;



    result.success=true;
    result.rvec=rvec.clone();
    result.tvec=tvec.clone();

    result.inliers=inliers.size();


    result.map_points=obj;


    return true;
}


}
