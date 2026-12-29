#pragma once
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <deque>
#include <algorithm>

namespace lidar_guided_orb {

struct ImageQuality{
  double sharpness=-1.0;
  double brightness=-1.0;
  double contrast=-1.0;
};

inline ImageQuality computeImageQuality(const cv::Mat& src){
  ImageQuality q;
  if(src.empty()) return q;
  cv::Mat g;
  if(src.channels()==1) g=src;
  else cv::cvtColor(src,g,cv::COLOR_BGR2GRAY);

  cv::Scalar mean,stddev;
  cv::meanStdDev(g,mean,stddev);
  q.brightness=mean[0];
  q.contrast=stddev[0];

  cv::Mat lap;
  cv::Laplacian(g,lap,CV_64F);
  cv::Scalar lm,ls;
  cv::meanStdDev(lap,lm,ls);
  q.sharpness=ls[0]*ls[0];
  return q;
}

struct GyroSample{
  double stamp_s=0.0;
  double norm_rad_s=0.0;
};

inline void gyroStats(const std::deque<GyroSample>& buf,double t0,double t1,
                      double& mean,double& maxv,int& n){
  mean=-1.0;maxv=-1.0;n=0;
  if(t1<=t0) return;
  double sum=0.0,mx=0.0;
  for(const auto&s:buf){
    if(s.stamp_s<=t0) continue;
    if(s.stamp_s>t1) break;
    sum+=s.norm_rad_s;
    mx=std::max(mx,s.norm_rad_s);
    ++n;
  }
  if(n>0){mean=sum/n;maxv=mx;}
}

} // namespace lidar_guided_orb
