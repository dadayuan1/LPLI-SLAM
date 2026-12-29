#pragma once
#include <cstdint>
#include <stdexcept>
namespace lvi_imu_boundary {
inline double alpha(std::int64_t left,std::int64_t right,std::int64_t target){
 if(right<=left || target<left || target>right)throw std::invalid_argument("invalid actual IMU boundary bracket");
 return double(target-left)/double(right-left);
}
inline double lerp(double a,double b,double w){return a+(b-a)*w;}
}
