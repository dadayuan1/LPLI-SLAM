#pragma once
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <algorithm>
#include <cmath>
#include <vector>

namespace lidar_guided_orb {

struct FailedWindowDiag {
  int candidate_count=0;
  int best_index=-1;
  double best_pixel=-1.0;
  double best_hamming=-1.0;
  double best_ratio=-1.0;
};

inline FailedWindowDiag inspectFailedWindow(
    const cv::Point2f& q,const cv::Mat& query_desc,
    const std::vector<cv::KeyPoint>& kp,const cv::Mat& desc,
    float radius,const std::vector<unsigned char>* used=nullptr){
  FailedWindowDiag o;
  if(query_desc.empty()||desc.empty()) return o;
  const double r2=(double)radius*radius;
  double best=1e18,second=1e18;
  for(int j=0;j<(int)kp.size()&&j<desc.rows;++j){
    if(used&&j<(int)used->size()&&(*used)[j]) continue;
    double dx=kp[j].pt.x-q.x,dy=kp[j].pt.y-q.y;
    double p2=dx*dx+dy*dy;
    if(p2>r2) continue;
    ++o.candidate_count;
    double h=cv::norm(query_desc,desc.row(j),cv::NORM_HAMMING);
    if(h<best){
      second=best; best=h; o.best_index=j; o.best_pixel=std::sqrt(p2);
    }else if(h<second) second=h;
  }
  if(o.best_index>=0){
    o.best_hamming=best;
    if(std::isfinite(second)&&second<1e17&&second>0) o.best_ratio=best/second;
  }
  return o;
}

inline double medianDiag(std::vector<double> v){
  if(v.empty()) return -1.0;
  std::sort(v.begin(),v.end());
  const size_t n=v.size();
  return n%2?v[n/2]:0.5*(v[n/2-1]+v[n/2]);
}

} // namespace lidar_guided_orb
