#pragma once
// V9-C2C0: live LiDAR single-writer transaction ledger.
// No delayed visual fusion and no independent LiDAR replay is performed here.
#include <cstdint>
#include <cmath>

namespace lvi_v9c2c {
struct Receipt {
    std::uint64_t scan_id=0;
    std::int64_t stamp_ns=0;
    std::uint64_t raw_points=0, down_points=0;
    std::uint64_t map_before=0, map_after=0;
    double prior_trace=0., posterior_trace=0., correction_m=0.;
};
class SingleWriter {
public:
    enum Phase {Idle, Begun, Updated};
    bool begin(std::int64_t t,std::uint64_t raw,std::uint64_t down,
               std::uint64_t map_count,double prior_trace) {
        if(phase_!=Idle || t<=last_committed_ || t<=0 || !std::isfinite(prior_trace)){
            ++rejects_;return false;
        }
        pending_=Receipt{};
        pending_.scan_id=++seq_;
        pending_.stamp_ns=t;
        pending_.raw_points=raw;
        pending_.down_points=down;
        pending_.map_before=map_count;
        pending_.prior_trace=prior_trace;
        phase_=Begun;
        return true;
    }
    bool updated(std::int64_t t,double posterior_trace,double correction_m) {
        if(phase_!=Begun || t!=pending_.stamp_ns || !std::isfinite(posterior_trace) ||
            !std::isfinite(correction_m) || posterior_trace<0. || correction_m<0.){
            ++rejects_;return false;
        }
        pending_.posterior_trace=posterior_trace;
        pending_.correction_m=correction_m;
        phase_=Updated;
        return true;
    }
    bool canCommit(std::int64_t t) const {
        return phase_==Updated && t==pending_.stamp_ns && t>last_committed_;
    }
    bool commit(std::int64_t t,std::uint64_t map_after,Receipt &r) {
        if(!canCommit(t)){++rejects_;return false;}
        pending_.map_after=map_after;
        r=pending_;
        last_committed_=t;
        phase_=Idle;
        ++commits_;
        return true;
    }
    Phase phase()const{return phase_;}
    std::uint64_t commits()const{return commits_;}
    std::uint64_t rejected()const{return rejects_;}
    std::int64_t lastCommitted()const{return last_committed_;}
private:
    Phase phase_=Idle;
    Receipt pending_{};
    std::int64_t last_committed_=0;
    std::uint64_t seq_=0,commits_=0,rejects_=0;
};
}
