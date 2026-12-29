#pragma once
// C2C6/M5: image-time checkpoints inside the EXACT IMU prediction intervals
// already executed by the authoritative FAST-LIO IKFoM. No official state writes.
// Do NOT confuse an image-time IMU PRIOR with a fused image-time POSTERIOR.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace lvi_c2c6 {
struct Target {
    std::int64_t ns=0;
    std::uint64_t frame=0;
};

template<class Filter, class Noise, class Input>
class ImageTimeProbe {
public:
    using State=typename std::decay<decltype(std::declval<const Filter&>().get_x())>::type;
    using Cov=typename std::decay<decltype(std::declval<const Filter&>().get_P())>::type;
    struct Sample {
        Target target;
        State state;
        Cov covariance;
        double segment_start_s=0.0;
        double segment_end_s=0.0;
        bool is_scan_end=false;
    };

    void setTargets(std::vector<Target> targets, std::int64_t scan_end_ns) {
        targets_.clear();samples_.clear();scan_end_ns_=scan_end_ns;
        std::sort(targets.begin(),targets.end(),[](const Target& a,const Target& b){
            if(a.ns!=b.ns)return a.ns<b.ns;
            if(a.frame==0 || b.frame==0)return a.frame!=0 && b.frame==0;
            return a.frame<b.frame;
        });
        for(const auto& t:targets) {
            if(t.ns<=0 || t.ns>scan_end_ns)continue;
            if(!targets_.empty()&&targets_.back().ns==t.ns && targets_.back().frame==t.frame)continue;
            targets_.push_back(t);
        }
        next_=0;
    }
    void clear(){targets_.clear();samples_.clear();next_=0;scan_end_ns_=0;}
    // Called immediately before real kf.predict(), using the exact dt and input
    // of the authoritative integrator. A replica is advanced by the partial dt.
    // Invariants: clone is never returned to, nor written into, official kf.
    void predictSegment(double start_s, double end_s, const Filter& official_before,
                        const Noise& noise, const Input& input) {
        if(next_>=targets_.size() || !std::isfinite(start_s) || !std::isfinite(end_s) ||
           end_s<start_s || end_s-start_s>0.5)return;
        constexpr double eps=0.0000005; // 0.5 us timestamp rounding
        while(next_<targets_.size()) {
            const Target t=targets_[next_];
            const double stamp_s=static_cast<double>(t.ns)*1e-9;
            if(stamp_s>end_s+eps)break;
            ++next_;
            if(stamp_s<start_s-eps)continue; // no safe IMU bracket
            double dt=std::max(0.0,std::min(end_s-start_s,stamp_s-start_s));
            Filter replica=official_before;
            Noise q=noise;
            replica.predict(dt,q,input);
            Sample s;
            s.target=t;
            s.state=replica.get_x();
            s.covariance=replica.get_P();
            s.segment_start_s=start_s;
            s.segment_end_s=end_s;
            s.is_scan_end=(t.ns==scan_end_ns_ && t.frame==0);
            samples_.push_back(std::move(s));
        }
    }
    // M5 owner-only path: advance the ACTUAL filter to each accepted image,
    // invoke the measurement update there, then propagate its posterior onward.
    // The caller only enables this for a live experiment; diagnostic/off mode
    // retains the original single-predict path and replica checkpoints above.
    template<class Update>
    void predictAndUpdateSegment(double start_s,double end_s,Filter& official,
                                 Noise& noise,const Input& input,Update update) {
        if(!std::isfinite(start_s)||!std::isfinite(end_s)||end_s<start_s ||
           end_s-start_s>0.5) {
            // Preserve the original integrator for invalid/no-safe brackets;
            // never call a visual update in such an interval.
            double dt=end_s-start_s;
            official.predict(dt,noise,input);
            return;
        }
        constexpr double eps=0.0000005; // double epoch timestamp rounding only
        double cursor=start_s;
        while(next_<targets_.size()) {
            const Target t=targets_[next_];
            const double stamp_s=static_cast<double>(t.ns)*1e-9;
            if(stamp_s>end_s+eps)break;
            ++next_;
            if(stamp_s<start_s-eps)continue;
            const double at=std::max(cursor,std::min(end_s,stamp_s));
            double dt=at-cursor;
            if(dt>0.)official.predict(dt,noise,input);
            cursor=at;
            Sample s;
            s.target=t;s.state=official.get_x();s.covariance=official.get_P();
            s.segment_start_s=start_s;s.segment_end_s=end_s;
            s.is_scan_end=(t.ns==scan_end_ns_ && t.frame==0);
            samples_.push_back(s);
            if(!s.is_scan_end)update(t,official);
        }
        double dt=end_s-cursor;
        if(dt>0.)official.predict(dt,noise,input);
    }
    const std::vector<Sample>& samples()const{return samples_;}
    std::size_t targetCount()const{return targets_.size();}
    std::size_t skippedCount()const{return targets_.size()-samples_.size();}
private:
    std::vector<Target> targets_;
    std::vector<Sample> samples_;
    std::size_t next_=0;
    std::int64_t scan_end_ns_=0;
};
} // namespace lvi_c2c6
