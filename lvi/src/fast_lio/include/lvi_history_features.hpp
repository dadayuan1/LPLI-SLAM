#pragma once
#include <cstring>
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <array>
namespace history_features {
using Bytes=std::array<uint8_t,32>;
struct Feature {float uv[4]; Bytes desc;};
struct Landmark {uint64_t id;double xyz[6],sigma;Bytes desc;};
static_assert(sizeof(Feature)==48 && sizeof(Landmark)==96,"feature ABI");
inline std::string path(const std::string& base,int kind,int64_t t){
    return base+"/"+std::to_string((t+500000)/1000000)+"."+std::to_string(kind);
}
template<class T> bool load(const std::string& p,int64_t stamp,std::vector<T>& v){
    v.clear();std::ifstream f(p,std::ios::binary);
    int64_t header[2];
    if(!f.read((char*)header,sizeof header)||std::llabs(stamp-header[0])>2000||
        header[1]<0||header[1]>50000)return false;
    v.resize(header[1]);
    if(!f.read((char*)v.data(),v.size()*sizeof(T))){v.clear();return false;}
    return true;
}
inline int distance(const Bytes& a,const Bytes& b){
    int n=0;for(int i=0;i<32;i+=8){
       uint64_t x,y;std::memcpy(&x,a.data()+i,8);std::memcpy(&y,b.data()+i,8);
       n+=__builtin_popcountll(x^y);
    }return n;
}
struct Match {double cost;int pixel,landmark;};
inline bool order(const Match& a,const Match& b){
    if(a.cost!=b.cost)return a.cost<b.cost;
    if(a.pixel!=b.pixel)return a.pixel<b.pixel;
    return a.landmark<b.landmark;
}
template<class Project>
std::vector<Match> associate(int kind,const std::vector<Landmark>& map,const std::vector<Feature>& f,Project project){
    std::vector<Match> result;
    for(int i=0;i<int(map.size());++i){
        double x,y,u=0,v=0;if(!project(map[i].xyz,x,y))continue;
        if(kind==2&&!project(map[i].xyz+3,u,v))continue;
        const double dx=u-x,dy=v-y,len2=dx*dx+dy*dy;
        if(kind==2&&len2<64.)continue;
        int best=-1,h=257,h2=257;double score=1e10;
        for(int j=0;j<int(f.size());++j){
            auto a=f[j].uv;double rx=x-a[0],ry=y-a[1],err;
            if(kind==1){
                double r2=rx*rx+ry*ry;if(r2>64.)continue;
                err=std::sqrt(r2);
            }else{
                double ex=a[2]-a[0],ey=a[3]-a[1],l2=ex*ex+ey*ey,dot=ex*dx+ey*dy;
                if(l2<17.5*17.5||dot*dot<.98*.98*l2*len2)continue;
                double d=rx*ey-ry*ex;
                err=std::max(std::abs(d),std::abs(d+dx*ey-dy*ex));
                if(err*err>16*l2)continue;
                double s=rx*ex+ry*ey,t=s+dot;
                if(std::min(l2,std::max(s,t))-std::max(0.,std::min(s,t))<.25*std::min(l2,std::sqrt(l2*len2)))continue;
                err/=std::sqrt(l2);
            }
            int ham=distance(map[i].desc,f[j].desc);
            double c=ham+err*.1;
            if(c<score){h2=std::min(h2,h);best=j;h=ham;score=c;}
            else h2=std::min(h2,ham);
        }
        if(best>=0 && h<=50 && (kind==2||h<.8*h2))result.push_back({score,best,i});
    }
    std::sort(result.begin(),result.end(),order);
    return result;
}
}
