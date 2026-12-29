#pragma once
#include <opencv2/opencv.hpp>
#include <map>
#include <fstream>
#include <iomanip>
#include <cstdlib>
#include <chrono>
#include <mutex>
#include <stdexcept>
#include <cstdint>
namespace ORB_SLAM3 { namespace LviStereoDepth {
inline bool enabled(){const char* p=std::getenv("LVI_STEREO_DEPTH_DIR");return p&&*p;}
struct Config {
 cv::Matx33d R,K;double f,cx,cy,B,sigmaD;std::map<int64_t,std::pair<std::string,std::string>> pairs;
 Config(){const char* dir=std::getenv("LVI_STEREO_DEPTH_DIR");if(!dir)throw std::runtime_error("stereo_depth_not_configured");cv::FileStorage fs(std::string(dir)+"/stereo.yaml",cv::FileStorage::READ);if(!fs.isOpened())throw std::runtime_error("stereo_calibration_missing");cv::Mat r,k;fs["R_rect_from_original"]>>r;fs["K_original"]>>k;R=r;K=k;fs["f_rect"]>>f;fs["cx_rect"]>>cx;fs["cy_rect"]>>cy;fs["baseline_m"]>>B;fs["sigma_disparity_px"]>>sigmaD;
  if(!(f>0&&B>0&&sigmaD>0)||std::abs(cv::determinant(r)-1)>1e-6)throw std::runtime_error("stereo_invalid_calibration");
  std::ifstream p(std::string(dir)+"/pairs.txt");int64_t ns,last=0;std::string l,rr;while(p>>ns>>l>>rr){if(ns<=last)throw std::runtime_error("stereo_pair_stamp_order");pairs.emplace(ns,std::make_pair(l,rr));last=ns;}if(pairs.empty()||!p.eof())throw std::runtime_error("stereo_pair_file_invalid");
 }
};
inline const Config& config(){static const Config c;return c;}
struct Match {double x=0,score=0,gap=0;};
// Zero-mean normalized patch correlation along the rectified epipolar row.
inline bool match1D(const cv::Mat& source,const cv::Mat& target,double x,double y,int lo,int hi,Match& m){
 constexpr int radius=5,size=11;
 if(x<radius+1||y<radius+1||x>=source.cols-radius-1||y>=source.rows-radius-1)return false;
 lo=std::max(radius+1,lo);hi=std::min(target.cols-radius-2,hi);if(hi-lo<4)return false;
 cv::Mat patch,strip,response;cv::getRectSubPix(source,cv::Size(size,size),cv::Point2f(x,y),patch,CV_32F);cv::Scalar mean,sd;cv::meanStdDev(patch,mean,sd);if(sd[0]<8.)return false;
 cv::getRectSubPix(target,cv::Size(hi-lo+size,size),cv::Point2f((lo+hi)*.5,y),strip,CV_32F);cv::matchTemplate(strip,patch,response,cv::TM_CCOEFF_NORMED);
 double best;cv::Point loc;cv::minMaxLoc(response,nullptr,&best,nullptr,&loc);int i=loc.x;if(i<=0||i>=response.cols-1||best<.85)return false;
 double second=-1.;for(int j=0;j<response.cols;++j)if(std::abs(j-i)>2)second=std::max(second,double(response.at<float>(0,j)));
 if(best-second<.04)return false;
 const double a=response.at<float>(0,i-1),b=response.at<float>(0,i),c=response.at<float>(0,i+1),den=a-2*b+c;
 if(den>=-1e-5)return false;const double delta=.5*(a-c)/den;if(!std::isfinite(delta)||std::abs(delta)>1.)return false;
 m.x=lo+i+delta;m.score=best;m.gap=best-second;return true;
}
class Frame {
 cv::Mat left_,right_;int64_t stamp_=0;std::string stage_;size_t queries_=0,valid_=0,bounds_=0,forward_=0,reverse_=0,geometry_=0;double ioMs_=0,matchMs_=0;std::chrono::steady_clock::time_point begin_=std::chrono::steady_clock::now();
public:
 Frame(int64_t stamp,const std::string& stage):stamp_(stamp),stage_(stage){const auto& c=config();auto it=c.pairs.lower_bound(stamp);auto best=it;if(it!=c.pairs.begin()){auto p=std::prev(it);if(it==c.pairs.end()||std::llabs(p->first-stamp)<std::llabs(it->first-stamp))best=p;}if(best==c.pairs.end()||std::llabs(best->first-stamp)>2000)throw std::runtime_error("stereo_missing_same_exposure_pair");left_=cv::imread(best->second.first,cv::IMREAD_GRAYSCALE);right_=cv::imread(best->second.second,cv::IMREAD_GRAYSCALE);if(left_.empty()||right_.size()!=left_.size()||left_.size()!=cv::Size(720,540))throw std::runtime_error("stereo_invalid_image_pair");ioMs_=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin_).count();}
 bool sample(const cv::Point2f& original,float& z,float& sigma){const auto t=std::chrono::steady_clock::now();++queries_;const auto& c=config();const cv::Vec3d ray=c.R*cv::Vec3d((original.x-c.K(0,2))/c.K(0,0),(original.y-c.K(1,2))/c.K(1,1),1.);bool ok=false;
  if(ray[2]<=0){++geometry_;return false;}const double u=c.f*ray[0]/ray[2]+c.cx,v=c.f*ray[1]/ray[2]+c.cy;
  if(u<6||v<6||u>=left_.cols-6||v>=left_.rows-6){++bounds_;return false;}
  const double minD=std::max(2.,c.f*c.B/(30.*ray[2])),maxD=c.f*c.B/(.3*ray[2]);Match right,left;
  if(!match1D(left_,right_,u,v,int(std::ceil(u-maxD)),int(std::floor(u-minD)),right))++forward_;
  else if(!match1D(right_,left_,right.x,v,int(std::ceil(right.x+minD)),int(std::floor(right.x+maxD)),left)||std::abs(left.x-u)>1.)++reverse_;
  else{const double d=u-right.x;z=c.f*c.B/d/ray[2];sigma=c.f*c.B/(d*d)*c.sigmaD/ray[2];if(!std::isfinite(z)||z<.3||z>30||sigma/z>.2)++geometry_;else {++valid_;ok=true;}}
  matchMs_+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();return ok;
 }
 ~Frame(){const char* path=std::getenv("LVI_STEREO_DEPTH_AUDIT");if(!path)return;static std::mutex mutex;std::lock_guard<std::mutex> lock(mutex);std::ofstream o(path,std::ios::app);o<<std::setprecision(17)<<stamp_<<','<<stage_<<','<<queries_<<','<<valid_<<','<<bounds_<<','<<forward_<<','<<reverse_<<','<<geometry_<<','<<ioMs_<<','<<matchMs_<<','<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin_).count()<<'\n';}
};
} }
