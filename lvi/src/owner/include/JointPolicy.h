#pragma once
#include <array>
#include <algorithm>
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <cstring>
namespace joint {
template<class Groups,class Better>
std::vector<size_t> coverageOrder(Groups& groups,Better better){
    std::vector<size_t> order;
    size_t layers=0;
    for(auto& group:groups){
        std::stable_sort(group.begin(),group.end(),better);
        layers=std::max(layers,group.size());
    }
    for(size_t layer=0;layer<layers;++layer){
        auto begin=order.size();
        for(const auto& group:groups)if(layer<group.size())order.push_back(group[layer]);
        std::stable_sort(order.begin()+begin,order.end(),better);
    }
    return order;
}
enum class LandmarkState { Invalid, Active, Replaced };
struct Resolved {LandmarkState state=LandmarkState::Invalid;uint64_t id=0;std::array<double,3> a{},b{};size_t observations=0;};
Resolved resolve(uint64_t map,bool line,uint64_t id);
inline unsigned budget(const char* key,unsigned fallback){
    auto value=std::getenv(key);
    if(!value)return fallback;
    char* end=nullptr;
    auto parsed=std::strtol(value,&end,10);
    if(end==value || *end || parsed<0 || parsed>10000)throw std::runtime_error(std::string("invalid landmark budget ")+key);
    return static_cast<unsigned>(parsed);
}
struct Budgets {
    unsigned points=budget("LVI_NEW_POINTS",180);
    unsigned initialLines=budget("LVI_INITIAL_LINES",60);
    unsigned lines=budget("LVI_NEW_LINES",50);
};
inline const Budgets& budgets(){static const Budgets b;return b;}
void count(int64_t stamp,bool line,const char* stage,size_t n);
uint64_t latestSequence(uint64_t map);
void endReview(int64_t stamp,bool line,size_t confirmed);
void reviewed(int64_t stamp,bool line,uint64_t id,const char* reason);
template<class Found>
void review(int64_t stamp,bool line,uint64_t id,const char* reason,Found found){
    if(std::strcmp(reason,"INLIER")==0)found();
    reviewed(stamp,line,id,reason);
}
struct LineSupport {int matches=0,confirmed=0,cells=0,directions=0,visible=0,detected=0;
    bool strong()const{return confirmed>=8 && cells>=3 && directions>=2;}
};
inline bool commitSupport(bool pointSupport,const LineSupport& line){return pointSupport || line.strong();}
void lineSupport(uint64_t map, int64_t stamp,const LineSupport& value);
int completedLineMatches(uint64_t map,int64_t stamp);
LineSupport support(uint64_t map,int64_t stamp);
struct Identity {uint64_t sequence=0,epoch=0;int change=0;bool valid=false;};
Identity identity(uint64_t map,int64_t stamp);
bool current(uint64_t map,const Identity& identity);
void rememberLine(uint64_t map,uint64_t id,const std::array<double,3>& a,const std::array<double,3>& b,double rms,unsigned support);
bool lineCov(uint64_t map,uint64_t id,std::array<double,36>& covariance);
void rememberPoint(uint64_t map,uint64_t id,double span);
bool pointCov(uint64_t map,uint64_t id,std::array<double,9>& covariance);
void exposure(int64_t stamp);
bool inView(uint64_t map,uint64_t id,const std::array<double,3>& center,double pixels);
}
