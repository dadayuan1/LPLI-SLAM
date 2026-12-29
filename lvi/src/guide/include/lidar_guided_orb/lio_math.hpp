#pragma once
#include <opencv2/core.hpp>
#include <opencv2/calib3d.hpp>
#include <cmath>
namespace lidar_guided_orb {

inline cv::Mat quatToR(double x,double y,double z,double w){
  double n=std::sqrt(x*x+y*y+z*z+w*w);
  if(n<1e-12) return cv::Mat::eye(3,3,CV_64F);
  x/=n; y/=n; z/=n; w/=n;
  return (cv::Mat_<double>(3,3) <<
    1-2*(y*y+z*z), 2*(x*y-z*w),   2*(x*z+y*w),
    2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w),
    2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y));
}

// FAST-LIO: P_B = R_BL * P_L + t_BL
// Camera calib: P_C = R_CL * P_L + t_CL
// Odometry: P_W = R_WB * P_B + t_WB
inline void cameraPoseWorld(const cv::Mat& R_WB,const cv::Mat& t_WB,
                            const cv::Mat& R_BL,const cv::Mat& t_BL,
                            const cv::Mat& R_CL,const cv::Mat& t_CL,
                            cv::Mat& R_WC,cv::Mat& t_WC){
  cv::Mat R_CB=R_CL*R_BL.t();
  cv::Mat t_CB=t_CL-R_CB*t_BL;
  R_WC=R_WB*R_CB.t();
  t_WC=t_WB-R_WC*t_CB;
}

// Previous camera -> current camera, for project/guided().
inline void relativeCameraPose(const cv::Mat& R_WC0,const cv::Mat& t_WC0,
                               const cv::Mat& R_WC1,const cv::Mat& t_WC1,
                               cv::Mat& rvec,cv::Mat& tvec){
  cv::Mat R=R_WC1.t()*R_WC0;
  tvec=R_WC1.t()*(t_WC0-t_WC1);
  cv::Rodrigues(R,rvec);
}

inline void interpolatePose(const cv::Mat&R0,const cv::Mat&p0,
                            const cv::Mat&R1,const cv::Mat&p1,double a,
                            cv::Mat&R,cv::Mat&p){
  cv::Mat dR=R0.t()*R1,rv;
  cv::Rodrigues(dR,rv);
  cv::Mat da=rv*a,Ra;
  cv::Rodrigues(da,Ra);
  R=R0*Ra;
  p=p0+(p1-p0)*a;
}

} // namespace lidar_guided_orb
