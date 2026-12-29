#pragma once
#include <vector>
#include <algorithm>
#include <cmath>
namespace lidar_guided_orb {
inline std::vector<unsigned char> makeInlierMask(size_t n,const std::vector<int>& ids){
  std::vector<unsigned char> m(n,0); for(int i:ids) if(i>=0&&i<(int)n)m[(size_t)i]=1; return m;
}
inline std::vector<double> finiteSorted(const std::vector<double>&x){
  std::vector<double>v;for(double a:x)if(std::isfinite(a))v.push_back(a);std::sort(v.begin(),v.end());return v;
}
inline double medianFinite(const std::vector<double>&x){auto v=finiteSorted(x);return v.empty()?-1.0:v[v.size()/2];}
inline double quantileFinite(const std::vector<double>&x,double q){
  auto v=finiteSorted(x);if(v.empty())return -1.0;q=std::max(0.0,std::min(1.0,q));
  return v[(size_t)std::floor(q*(v.size()-1)+1e-12)];
}
}
