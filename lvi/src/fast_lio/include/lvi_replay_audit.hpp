#pragma once
#include "lvi_delayed_replay.hpp"
#include <future>
#include <fstream>
#include <iomanip>
namespace lvi_replay {
// Read-only live audit. No delayed result can reach the authoritative filter
// until this kernel has reproduced native states AND all 529 covariance terms.
class Audit {
    std::future<void> worker_;
    uint64_t count_=0;
public:
    Journal journal;
    const bool enabled=std::getenv("LVI_DELAYED_REPLAY_AUDIT_DIR")!=nullptr || std::getenv("LVI_ASYNC_BA")!=nullptr;
    void checkpoint(int64_t stamp,const state_ikfom& x,const Cov& p,int lidar_rows,int iterations){
        if(!enabled)return;
        journal.finish(stamp,x,p,lidar_rows);
        if(!std::getenv("LVI_DELAYED_REPLAY_AUDIT_DIR"))return;
        if(worker_.valid()){
            if(worker_.wait_for(std::chrono::seconds(0))!=std::future_status::ready)return;
            worker_.get(); // Identity failure stops before any experimental write.
        }
        auto snapshot=journal.recent(20);
        if(snapshot.tail.empty())return;
        const std::string directory=std::getenv("LVI_DELAYED_REPLAY_AUDIT_DIR");
        const auto id=++count_;
        worker_=std::async(std::launch::async,[snapshot,directory,id,iterations]{
            const auto start=std::chrono::steady_clock::now();
            const auto result=replay(snapshot,snapshot.anchor->posterior,snapshot.anchor->covariance,{},iterations);
            double stateError=0,covError=0;
            for(const auto& errors:result.identity_errors){stateError=std::max(stateError,errors.first);covError=std::max(covError,errors.second);}
            const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            std::ofstream log(directory+"/identity.csv",std::ios::app);
            log<<std::setprecision(17)<<id<<','<<snapshot.anchor->stamp<<','<<snapshot.tail.back()->stamp<<','<<snapshot.tail.size()<<','
               <<result.prediction_count<<','<<result.visual_count<<','<<stateError<<','<<covError<<','<<ms<<'\n';log.flush();
            if(!log)throw std::runtime_error("replay_audit_log_failed");
            if(stateError>1e-9||covError>1e-9)throw std::runtime_error("native_replay_identity_failed");
        });
    }
    void reset(const state_ikfom& x,const Cov& p){
        if(!enabled)return;
        auto s=journal.recent(0);if(!s.anchor)return;
        if(!journal.resetAfterCommit(s,x,p))throw std::runtime_error("replay_reset_not_at_exposure_boundary");
    }
};
}
