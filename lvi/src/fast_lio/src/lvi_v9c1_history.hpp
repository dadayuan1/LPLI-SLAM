#pragma once
// V9-C1A_FUSION_HISTORY_SHADOW
// Lock-protected, bounded IMU history + immutable POST-LIO state/cov snapshots.
// No edits to live ESIKF, maps, or ROS messages. C1A DOES NOT REPLAY OBSERVATIONS.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <utility>
#include <vector>

namespace lvi_v9c1 {
struct ImuSample {
    std::int64_t t_ns=0;
    double wx=0,wy=0,wz=0,ax=0,ay=0,az=0;
};
struct Report {
    bool bracket=false,imu_covered=false;
    std::int64_t left_ns=0,right_ns=0;
    double left_gap_ms=-1,right_gap_ms=-1,imu_max_gap_ms=-1;
    std::size_t imu_interval_samples=0;
    std::uint64_t snapshots_total=0,imu_total=0,imu_resets=0,commit_resets=0;
};
struct Stats {
    std::size_t imu_buffer=0,state_buffer=0;
    std::uint64_t imu_total=0,commits_total=0,imu_resets=0,commit_resets=0;
    std::int64_t newest_imu_ns=0,newest_commit_ns=0;
};

template <typename State,typename Cov>
class History {
public:
    struct Snapshot {
        std::int64_t t_ns;
        State state;
        Cov covariance;
    };
    explicit History(std::size_t max_imu=2400,std::size_t max_state=256)
        : max_imu_(max_imu),max_state_(max_state) {}
    void addImu(const ImuSample &s){
        if(s.t_ns<=0)return;
        std::lock_guard<std::mutex> lk(mu_);
        if(!imu_.empty() && s.t_ns<=imu_.back().t_ns){
            if(s.t_ns==imu_.back().t_ns)return;
            imu_.clear();++imu_resets_;
        }
        imu_.push_back(s);++imu_total_;
        while(imu_.size()>max_imu_)imu_.pop_front();
    }
    bool addCommit(std::int64_t t,const State &x,const Cov &P){
        if(t<=0)return false;
        std::lock_guard<std::mutex> lk(mu_);
        if(!commits_.empty() && t<=commits_.back().t_ns){
            if(t==commits_.back().t_ns)return false;
            commits_.clear();++commit_resets_;
        }
        commits_.push_back(Snapshot{t,x,P});++commits_total_;
        while(commits_.size()>max_state_)commits_.pop_front();
        return true;
    }
    // A read-only snapshot usable as future replay anchor. No exposure of internals.
    bool latestAtOrBefore(std::int64_t t,Snapshot &out) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto i=std::upper_bound(commits_.begin(),commits_.end(),t,
            [](std::int64_t q,const Snapshot &v){return q<v.t_ns;});
        if(i==commits_.begin())return false;
        out=*(--i);return true;
    }
    // Copy a complete, time-ordered IMU interval for a future isolated replay.
    // Includes sample preceding t0 and first sample at/after t1.
    bool getImuRange(std::int64_t t0,std::int64_t t1,std::vector<ImuSample> &out) const {
        out.clear();
        if(t0<=0 || t1<t0)return false;
        std::lock_guard<std::mutex> lk(mu_);
        if(imu_.empty())return false;
        auto b=std::upper_bound(imu_.begin(),imu_.end(),t0,
            [](std::int64_t q,const ImuSample &v){return q<v.t_ns;});
        if(b==imu_.begin())return false;
        --b;
        auto e=std::lower_bound(imu_.begin(),imu_.end(),t1,
            [](const ImuSample &v,std::int64_t q){return v.t_ns<q;});
        if(e==imu_.end())return false;
        out.assign(b,e+1);
        return !out.empty() && out.front().t_ns<=t0 && out.back().t_ns>=t1;
    }
    Report inspect(std::int64_t t,std::int64_t max_lidar_gap_ns=200000000,
                   std::int64_t max_imu_gap_ns=30000000) const {
        std::lock_guard<std::mutex> lk(mu_);
        Report r;
        r.snapshots_total=commits_total_;r.imu_total=imu_total_;
        r.imu_resets=imu_resets_;r.commit_resets=commit_resets_;
        if(commits_.empty())return r;
        auto right=std::lower_bound(commits_.begin(),commits_.end(),t,
           [](const Snapshot& a,std::int64_t q){return a.t_ns<q;});
        if(right==commits_.end())return r;
        if(right->t_ns==t){r.left_ns=r.right_ns=t;}
        else {
            if(right==commits_.begin())return r;
            const auto left=right-1;
            r.left_ns=left->t_ns;r.right_ns=right->t_ns;
        }
        r.left_gap_ms=(t-r.left_ns)*1e-6;
        r.right_gap_ms=(r.right_ns-t)*1e-6;
        if(t-r.left_ns>max_lidar_gap_ns || r.right_ns-t>max_lidar_gap_ns)return r;
        r.bracket=true;
        // Require actual corrected IMU samples spanning the whole bracket.
        if(imu_.empty())return r;
        auto begin=std::upper_bound(imu_.begin(),imu_.end(),r.left_ns,
              [](std::int64_t q,const ImuSample &v){return q<v.t_ns;});
        if(begin==imu_.begin())return r;
        --begin;
        auto end=std::lower_bound(imu_.begin(),imu_.end(),r.right_ns,
              [](const ImuSample &v,std::int64_t q){return v.t_ns<q;});
        if(end==imu_.end())return r;
        if(begin->t_ns>r.left_ns || end->t_ns<r.right_ns)return r;
        std::int64_t largest=0;
        auto prev=begin;
        r.imu_interval_samples=1;
        for(auto cur=begin+1;cur<=end;++cur){
            largest=std::max(largest,cur->t_ns-prev->t_ns);
            prev=cur;++r.imu_interval_samples;
        }
        r.imu_max_gap_ms=largest*1e-6;
        r.imu_covered=largest<=max_imu_gap_ns;
        return r;
    }
    Stats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        Stats s;s.imu_buffer=imu_.size();s.state_buffer=commits_.size();
        s.imu_total=imu_total_;s.commits_total=commits_total_;
        s.imu_resets=imu_resets_;s.commit_resets=commit_resets_;
        if(!imu_.empty())s.newest_imu_ns=imu_.back().t_ns;
        if(!commits_.empty())s.newest_commit_ns=commits_.back().t_ns;
        return s;
    }
private:
    const std::size_t max_imu_,max_state_;
    mutable std::mutex mu_;
    std::deque<ImuSample> imu_;
    std::deque<Snapshot> commits_;
    std::uint64_t imu_total_=0,commits_total_=0,imu_resets_=0,commit_resets_=0;
};
}
