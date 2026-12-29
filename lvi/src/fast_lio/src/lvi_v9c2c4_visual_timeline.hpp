#pragma once
// C2C4: input-time ordering boundary only. Never touches the authoritative ESIKF.
// A future time-correct visual update MUST first split IMU propagation in
// IMU_Processing.hpp; this queue does not claim to do that.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <deque>
#include <memory>
#include <iterator>
#include <mutex>
#include <optional>
#include <string>
#include <vector>
namespace lvi_v9c2c4 {
using ReadyTime = std::chrono::steady_clock::time_point;
enum class Decision { wait, lidar, visual, joint };
inline Decision decide(std::optional<ReadyTime> lidar,std::optional<ReadyTime> visual,
                       ReadyTime now,std::chrono::milliseconds wait) {
    if (!lidar && !visual) return Decision::wait;
    if (lidar && visual) {
        if (*lidar<=*visual)
            return *visual<=*lidar+wait ? Decision::joint : Decision::lidar;
        return *lidar<=*visual+wait ? Decision::joint : Decision::visual;
    }
    if (lidar) return now>=*lidar+wait ? Decision::lidar : Decision::wait;
    return now>=*visual+wait ? Decision::visual : Decision::wait;
}
struct Visual {
    std::int64_t stamp_ns=0,recv_ns=0;
    ReadyTime arrived{};
    std::uint64_t frame=0,map_id=0;
    int map_change=0;
    unsigned tracks=0,lidar_inliers=0;
    bool has_line_candidates=false;
    std::string world;
    std::shared_ptr<const void> payload;
};
struct Drain {
    std::vector<Visual> ready,late;
    std::int64_t previous_end=0,scan_end=0;
    bool valid=false;
};
struct Counters {
    std::uint64_t rx=0,ready=0,late=0,duplicate=0,overflow=0,invalid=0,bad_scan=0;
    std::size_t pending=0;
};
class Wait {
public:
    bool expired(std::int64_t stamp, std::chrono::steady_clock::time_point now,
                 std::chrono::milliseconds duration) {
        if (stamp_ != stamp) {
            stamp_ = stamp;
            deadline_ = now + duration;
        }
        return now >= deadline_;
    }

private:
    std::int64_t stamp_ = 0;
    std::chrono::steady_clock::time_point deadline_{};
};

class Timeline {
public:
    explicit Timeline(std::size_t max_pending=128):max_pending_(max_pending?max_pending:1){}
    bool push(Visual v){
        std::lock_guard<std::mutex> lk(mu_);
        if(v.stamp_ns<=0||!v.payload){++s_.invalid;return false;}
        ++s_.rx;
        if(v.stamp_ns<=closed_){late_.push_back(std::move(v));++s_.late;
            while(late_.size()>max_pending_){late_.pop_front();++s_.overflow;}
            return true;}
        const auto dup=std::find_if(pending_.begin(),pending_.end(),[&v](const Visual& x){
            return x.stamp_ns==v.stamp_ns&&x.frame==v.frame;});
        if(dup!=pending_.end()){++s_.duplicate;return false;}
        auto it=std::upper_bound(pending_.begin(),pending_.end(),v.stamp_ns,
            [](std::int64_t t,const Visual& x){return t<x.stamp_ns;});
        pending_.insert(it,std::move(v));
        while(pending_.size()>max_pending_){pending_.pop_front();++s_.overflow;}
        return true;
    }
    Drain advance(std::int64_t end){
        std::lock_guard<std::mutex> lk(mu_);
        Drain d;d.previous_end=closed_;d.scan_end=end;
        if(end<=0 || end<=closed_){++s_.bad_scan;return d;}
        d.valid=true;
        d.late.assign(std::make_move_iterator(late_.begin()),
                      std::make_move_iterator(late_.end()));
        late_.clear();
        while(!pending_.empty() && pending_.front().stamp_ns<=end){
            d.ready.push_back(std::move(pending_.front()));
            pending_.pop_front();++s_.ready;
        }
        closed_=end;
        return d;
    }
    std::optional<ReadyTime> arrival(std::int64_t stamp) const {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it=std::lower_bound(pending_.begin(),pending_.end(),stamp,
            [](const Visual& v,std::int64_t t){return v.stamp_ns<t;});
        if (it==pending_.end() || it->stamp_ns!=stamp) return std::nullopt;
        return it->arrived;
    }
    bool hasPending(std::int64_t stamp) const {
        return arrival(stamp).has_value();
    }
    std::int64_t oldestNs() const {
        std::lock_guard<std::mutex> lk(mu_);
        return pending_.empty() ? 0 : pending_.front().stamp_ns;
    }
    Counters stats()const{
        std::lock_guard<std::mutex> lk(mu_);
        auto v=s_;v.pending=pending_.size();return v;
    }
private:
    const std::size_t max_pending_;
    mutable std::mutex mu_;
    std::int64_t closed_=0;
    std::deque<Visual> pending_,late_;
    Counters s_;
};
} // namespace lvi_v9c2c4
