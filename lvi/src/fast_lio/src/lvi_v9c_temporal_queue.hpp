#pragma once
// V9-C0: bounded time-ordered LIO/Visual measurement staging, SHADOW ONLY.
// Independent of ROS and IKFoM. NEVER updates state, covariance or maps.
// A future fusion owner must propagate IMU on this event timeline BEFORE writes.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace lvi_v9c {
struct Event {
  enum Kind { Lidar=0, Visual=1 } kind=Lidar;
  std::int64_t stamp_ns=0;
  std::int64_t received_ns=0;
  std::uint64_t id=0;         // scan sequence or ORB tracking frame id
  std::size_t n_tracks=0;
  std::size_t n_inliers=0;
  std::uint64_t map_id=0;
  int map_change_index=0;
  std::string source_frame;
  // Keep the immutable original visual message alive for the future fusion stage.
  std::shared_ptr<const void> visual_payload;
};
struct Stats {
  std::uint64_t recv_lidar=0,recv_visual=0;
  std::uint64_t ready_lidar=0,ready_visual=0;
  std::uint64_t late_lidar=0,late_visual=0;
  std::uint64_t duplicate=0,overflow=0,invalid_time=0;
  std::size_t pending=0,max_pending=0;
  std::int64_t newest_lidar_ns=0,last_ready_ns=0;
};
class TemporalQueue {
 public:
  explicit TemporalQueue(std::int64_t holdback_ns=300000000, std::size_t cap=1024)
    : holdback_ns_(holdback_ns),cap_(cap) {}
  // Arrival order may differ from measurement-time order. Both add() and drain()
  // are mutex protected and can be called on independent ROS executor threads.
  bool add(Event event) {
    std::lock_guard<std::mutex> lock(mu_);
    if(event.stamp_ns<=0){++stats_.invalid_time;return false;}
    if(event.kind==Event::Lidar) {
      ++stats_.recv_lidar;
      newest_lidar_ns_=std::max(newest_lidar_ns_,event.stamp_ns);
    } else ++stats_.recv_visual;
    // Once an event timestamp has been dispatched, it cannot be reinserted.
    if(have_ready_ && event.stamp_ns<=last_ready_ns_) {
      if(event.kind==Event::Lidar)++stats_.late_lidar;
      else ++stats_.late_visual;
      return false;
    }
    const auto same=std::find_if(pending_.begin(),pending_.end(),[&](const Event& e){
      return e.kind==event.kind && e.id==event.id && e.stamp_ns==event.stamp_ns;
    });
    if(same!=pending_.end()){++stats_.duplicate;return false;}
    if(pending_.size()>=cap_){++stats_.overflow;return false;}
    auto p=std::lower_bound(pending_.begin(),pending_.end(),event,
      [](const Event& a,const Event& b){
        if(a.stamp_ns!=b.stamp_ns)return a.stamp_ns<b.stamp_ns;
        if(a.kind!=b.kind)return a.kind<b.kind;
        return a.id<b.id;
      });
    pending_.insert(p,std::move(event));
    stats_.max_pending=std::max(stats_.max_pending,pending_.size());
    return true;
  }
  // The LIO state itself is NOT held back here: this is an ordering shadow.
  // Real fixed-lag fusion must later hold IMU/LIO commits and map insertions too.
  std::vector<Event> drain() {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<Event> out;
    if(newest_lidar_ns_<=holdback_ns_)return out;
    const auto watermark=newest_lidar_ns_-holdback_ns_;
    auto p=std::upper_bound(pending_.begin(),pending_.end(),watermark,
      [](std::int64_t t,const Event& e){return t<e.stamp_ns;});
    for(auto it=pending_.begin();it!=p;++it){
      if(it->kind==Event::Lidar)++stats_.ready_lidar;
      else ++stats_.ready_visual;
      last_ready_ns_=it->stamp_ns;
      have_ready_=true;
    }
    out.insert(out.end(),std::make_move_iterator(pending_.begin()),std::make_move_iterator(p));
    pending_.erase(pending_.begin(),p);
    return out;
  }
  Stats stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    Stats s=stats_;s.pending=pending_.size();s.newest_lidar_ns=newest_lidar_ns_;
    s.last_ready_ns=have_ready_?last_ready_ns_:0;return s;
  }
 private:
  mutable std::mutex mu_;
  std::vector<Event> pending_;
  const std::int64_t holdback_ns_;
  const std::size_t cap_;
  std::int64_t newest_lidar_ns_=0,last_ready_ns_=0;
  bool have_ready_=false;
  Stats stats_;
};
}
