#pragma once
#include <cerrno>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include "HikrobotFrameSavePolicy.h"
class HikrobotFrameRecorder{
public:
HikrobotFrameRecorder(const std::string& d,double dt):dir_(d),img_(d+"/images"),mask_(d+"/masks"),policy_(dt){mk(dir_);mk(img_);mk(mask_);csv_.open((dir_+"/frames.csv").c_str());if(!csv_)throw std::runtime_error("Cannot open frames.csv");csv_<<"image_name,processed_frame,camera_frame_number,timestamp_sec\n";}
bool saveIfDue(const cv::Mat& b,const cv::Mat& m,std::uint64_t p,std::uint64_t c,double t){if(!policy_.shouldSave(t))return false;if(m.empty()||m.type()!=CV_8UC1||m.size()!=b.size())throw std::runtime_error("invalid mask");std::ostringstream n;n<<std::setw(6)<<std::setfill('0')<<(++saved_)<<".jpg";if(!cv::imwrite(img_+"/"+n.str(),b))throw std::runtime_error("imwrite failed");if(!cv::imwrite(mask_+"/"+n.str()+".png",m))throw std::runtime_error("mask imwrite failed");csv_<<n.str()<<","<<p<<","<<c<<","<<std::fixed<<std::setprecision(6)<<t<<"\n";csv_.flush();return true;}
private:
static void mk(const std::string& p){if(::mkdir(p.c_str(),0755)!=0&&errno!=EEXIST)throw std::runtime_error("mkdir failed");}
std::string dir_,img_,mask_;HikrobotFrameSavePolicy policy_;std::ofstream csv_;std::uint64_t saved_=0;
};
