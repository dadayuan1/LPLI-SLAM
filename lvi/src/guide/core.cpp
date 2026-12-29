#include "lidar_guided_orb/core.hpp"
#include <opencv2/calib3d.hpp>
#include <cmath>

namespace lidar_guided_orb {
cv::Point3f backProject(const cv::Point2f& px,float z,const cv::Mat& K,const cv::Mat& D){
  std::vector<cv::Point2f> a{px}, n; cv::undistortPoints(a,n,K,D);
  return {n[0].x*z,n[0].y*z,z};
}
bool projectCameraPoint(const cv::Point3f& p,const cv::Mat& K,const cv::Mat& D,cv::Point2f& px){
  if(!std::isfinite(p.x)||!std::isfinite(p.y)||!std::isfinite(p.z)||p.z<=1e-6f) return false;
  std::vector<cv::Point3f> P{p}; std::vector<cv::Point2f> uv;
  cv::Mat z=cv::Mat::zeros(3,1,CV_64F); cv::projectPoints(P,z,z,K,D,uv);
  if(uv.empty()||!std::isfinite(uv[0].x)||!std::isfinite(uv[0].y)) return false;
  px=uv[0]; return true;
}
cv::Point3f transformPoint(const cv::Point3f& p,const cv::Mat& r,const cv::Mat& t){
  cv::Mat R; cv::Rodrigues(r,R);
  cv::Mat x=(cv::Mat_<double>(3,1)<<p.x,p.y,p.z), y=R*x+t;
  return {(float)y.at<double>(0),(float)y.at<double>(1),(float)y.at<double>(2)};
}
GuidedMatchResult findBestGuidedMatch(
  const cv::Point2f& pred,const cv::Mat& q,const std::vector<cv::KeyPoint>& kps,
  const cv::Mat& desc,float radius,int max_hamming,float ratio,const std::vector<uint8_t>* used){
  GuidedMatchResult out; if(q.empty()||desc.empty()||desc.rows!=(int)kps.size()) return out;
  float r2=radius*radius;
  for(int i=0;i<(int)kps.size();++i){
    if(used && i<(int)used->size() && (*used)[i]) continue;
    auto d=kps[i].pt-pred; if(d.dot(d)>r2) continue;
    ++out.candidate_count;
    int hd=(int)cv::norm(q,desc.row(i),cv::NORM_HAMMING);
    if(hd<out.best_distance){out.second_distance=out.best_distance; out.best_distance=hd; out.index=i;}
    else if(hd<out.second_distance) out.second_distance=hd;
  }
  if(out.index<0||out.best_distance>max_hamming){out.index=-1; return out;}
  if(out.second_distance<999 && (float)out.best_distance>=ratio*(float)out.second_distance) out.index=-1;
  return out;
}
}
