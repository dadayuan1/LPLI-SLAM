#pragma once
// V9-C2B: segment and timestamp policy for a persistent visual-IMU SHADOW.
// LiDAR events are REFERENCE ONLY; no LiDAR posterior is assimilated into this
// shadow except at explicit segment initialization/reset.
#include <cstdint>
namespace lvi_v9c2b {
struct Decision {
  bool accept=false;
  bool reset=false;
  const char *gate="BAD_STAMP";
};
class SegmentPolicy {
public:
  Decision inspect(std::int64_t t) const {
    if(t<=0) return {};
    if(last_>0 && t<=last_) return {false,false,"NONMONOTONIC"};
    if(last_==0) return {true,true,"INITIAL_ANCHOR"};
    if(t-last_>250000000LL) return {true,true,"EVENT_GAP_RESET"};
    if(t-start_>2000000000LL) return {true,true,"SEGMENT_LIMIT_RESET"};
    return {true,false,"CONTINUE"};
  }
  void commit(std::int64_t t,bool reset){
    if(reset || start_==0){start_=t;++segment_;updates_=0;}
    last_=t;
  }
  void markVisualUpdate(){++updates_;}
  std::uint64_t segment() const{return segment_;}
  std::uint64_t updates() const{return updates_;}
  std::int64_t last() const{return last_;}
  void invalidate(){last_=0;start_=0;updates_=0;}
private:
  std::int64_t last_=0,start_=0;
  std::uint64_t segment_=0,updates_=0;
};
}
