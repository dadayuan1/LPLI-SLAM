#pragma once
// Replay the actual native prediction inputs and visual candidates. This is
// deliberately independent of ROS scheduling and never writes the live filter.
#include <omp.h>
#include "lvi_joint_visual.hpp"
#include "lvi_replay_preflight.hpp"
#include <deque>
#include <memory>
#include <mutex>
#include <functional>
#include <stdexcept>

namespace lvi_replay {
using Filter=lvi_m2b0::Filter;
using Cov=lvi_m2b0::Mat23;
using Noise=Eigen::Matrix<double,12,12>;
struct Prediction {
    double dt=0;
    Noise noise;
    input_ikfom input;
};
struct Visual {
    bool available=false;
    lvi_m2b0::Batch batch;
    lvi_m2b0::Camera camera;
    lvi_m2b0::Options options;
};
struct Frame {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    uint64_t sequence=0,epoch=0;
    int64_t stamp=0;
    state_ikfom posterior;
    Cov covariance;
    std::vector<Prediction,Eigen::aligned_allocator<Prediction>> predictions;
    Visual visual;
    int lidar_rows=0;
};
struct Snapshot {
    uint64_t epoch=0,tip=0;
    std::shared_ptr<const Frame> anchor;
    std::vector<std::shared_ptr<const Frame>> tail;
};
// The estimator owner calls record/finish; workers only obtain immutable copies.
// An incomplete current exposure is NEVER included in a snapshot/commit token.
class Journal {
    std::mutex mutex_;
    std::deque<std::shared_ptr<const Frame>> frames_;
    Frame pending_;
    uint64_t epoch_=0,sequence_=0;
    size_t capacity_;
public:
    explicit Journal(size_t capacity=200):capacity_(capacity){
        if(capacity<2)throw std::invalid_argument("replay_capacity_too_small");
    }
    void prediction(double dt,const Noise& q,const input_ikfom& input){
        if(!std::isfinite(dt)||dt<0||!q.allFinite())throw std::runtime_error("invalid_prediction_record");
        std::lock_guard<std::mutex> lock(mutex_);
        pending_.predictions.push_back({dt,q,input});
    }
    void visual(const Visual& visual){
        std::lock_guard<std::mutex> lock(mutex_);pending_.visual=visual;
    }
    void finish(int64_t stamp,const state_ikfom& x,const Cov& p,int lidar_rows){
        std::lock_guard<std::mutex> lock(mutex_);
        if(!frames_.empty()&&stamp<=frames_.back()->stamp)throw std::runtime_error("nonmonotonic_replay_frame");
        pending_.sequence=++sequence_;pending_.epoch=epoch_;pending_.stamp=stamp;
        pending_.posterior=x;pending_.covariance=p;pending_.lidar_rows=lidar_rows;
        frames_.push_back(std::make_shared<const Frame>(std::move(pending_)));pending_=Frame{};
        while(frames_.size()>capacity_)frames_.pop_front();
    }
    Snapshot snapshot(int64_t anchor) {
        std::lock_guard<std::mutex> lock(mutex_);
        Snapshot s;s.epoch=epoch_;s.tip=sequence_;
        for(const auto& frame:frames_){
            if(std::llabs(frame->stamp-anchor)<=2000)s.anchor=frame;
            else if(s.anchor)s.tail.push_back(frame);
        }
        if(!s.anchor)throw std::runtime_error("replay_anchor_expired_or_missing");
        return s;
    }
    Snapshot recent(size_t lookback){
        std::lock_guard<std::mutex> lock(mutex_);
        Snapshot s;s.epoch=epoch_;s.tip=sequence_;
        if(frames_.empty())return s;
        const auto first=frames_.size()>lookback?frames_.size()-lookback-1:0;
        s.anchor=frames_[first];
        for(size_t i=first+1;i<frames_.size();++i)s.tail.push_back(frames_[i]);
        return s;
    }
    bool current(const Snapshot& s){
        std::lock_guard<std::mutex> lock(mutex_);
        return s.epoch==epoch_&&s.tip==sequence_&&pending_.predictions.empty()&&!pending_.visual.available;
    }
    // Only call from the single estimator owner, after map + filter transaction.
    // Returning false forbids application: another exposure/transaction won.
    bool resetAfterCommit(const Snapshot& s,const state_ikfom& x,const Cov& p){
        std::lock_guard<std::mutex> lock(mutex_);
        if(s.epoch!=epoch_||s.tip!=sequence_||!pending_.predictions.empty()||pending_.visual.available)return false;
        Frame frame=*frames_.back();frame.posterior=x;frame.covariance=p;
        frame.epoch=++epoch_;frame.predictions.clear();frame.visual=Visual{};
        frames_.clear();frames_.push_back(std::make_shared<const Frame>(std::move(frame)));
        return true;
    }
};

struct Result {
    state_ikfom state;
    Cov covariance;
    std::vector<std::pair<double,double>> identity_errors;
    std::vector<std::shared_ptr<const Frame>> frames;
    size_t prediction_count=0,visual_count=0,accepted_observations=0;
};
inline thread_local lvi_joint::Prepared* active=nullptr;
inline thread_local double common_variance=.001;
inline void measurement(state_ikfom& x,esekfom::dyn_share_datastruct<double>& d){
    d.h.resize(0);d.h_x.resize(0,12);
    if(!active||active->selected.empty()){d.valid=false;return;}
    active->append(x,d,common_variance);
}
inline void initialize(Filter& filter,int iterations=4){
    double limits[23];std::fill(limits,limits+23,.001);
    filter.init_dyn_share(get_f,df_dx,df_dw,measurement,iterations,limits);
}
inline void checkCovariance(const Cov& p){
    Eigen::SelfAdjointEigenSolver<Cov> eig((p+p.transpose())*.5);
    if(!p.allFinite()||(p-p.transpose()).norm()>1e-7||eig.info()!=Eigen::Success||eig.eigenvalues()[0]<-1e-9)
        throw std::runtime_error("invalid_replayed_covariance");
}
inline void checkState(const state_ikfom& x){
    const Eigen::Matrix3d rotation=x.rot.toRotationMatrix(),extrinsic=x.offset_R_L_I.toRotationMatrix();
    const Eigen::Vector3d gravity(x.grav[0],x.grav[1],x.grav[2]);
    if(!x.pos.allFinite()||!x.vel.allFinite()||!x.bg.allFinite()||!x.ba.allFinite()||
       !x.offset_T_L_I.allFinite()||!rotation.allFinite()||!extrinsic.allFinite()||!gravity.allFinite()||
       std::abs(rotation.determinant()-1)>1e-6||std::abs(extrinsic.determinant()-1)>1e-6||
       (rotation.transpose()*rotation-Eigen::Matrix3d::Identity()).norm()>1e-6||
       (extrinsic.transpose()*extrinsic-Eigen::Matrix3d::Identity()).norm()>1e-6||gravity.norm()<9||gravity.norm()>11)
        throw std::runtime_error("invalid_replayed_state");
}
// Map transformer must use the EXACT geometry/covariance revision the visual
// owner will commit, including ref-KF corrections for points outside the BA.
// Empty transformer means identity audit only, not a corrected-map writeback.
using Transform=std::function<void(lvi_m2b0::Batch&)>;
inline Result replay(const Snapshot& s,const state_ikfom& anchor,const Cov& covariance,
                     const Transform& transform={},int iterations=4){
    if(!s.anchor||s.anchor->epoch!=s.epoch)throw std::runtime_error("missing_or_stale_replay_anchor");
    checkState(anchor);checkCovariance(covariance);
    Filter filter;initialize(filter,iterations);auto initialState=anchor;filter.change_x(initialState);auto initialP=covariance;filter.change_P(initialP);
    Result result;
    uint64_t sequence=s.anchor->sequence;int64_t previousStamp=s.anchor->stamp;
    for(const auto& frame:s.tail){
        if(frame->epoch!=s.epoch||frame->sequence!=++sequence||frame->stamp<=previousStamp||frame->lidar_rows!=0)
            throw std::runtime_error("replay_discontinuity_or_unsupported_lidar_update");
        previousStamp=frame->stamp;
        for(const auto& prediction:frame->predictions){
            double dt=prediction.dt;auto q=prediction.noise;
            filter.predict(dt,q,prediction.input);++result.prediction_count;
        }
        const auto& visual=frame->visual;
        lvi_joint::Prepared prepared;
        if(visual.available){
            auto batch=visual.batch;if(transform)transform(batch);
            auto options=visual.options;options.enable_state_write=false;
            const auto preflight=lowRankPreflight(filter,batch.image_stamp,batch,batch.map_version,visual.camera,options);
            if(preflight.result=="shadow_ok"&&prepared.prepare(filter.get_x(),filter.get_P(),batch,visual.camera,options)){
                // Scope cleanup also covers native-kernel exceptions.
                struct Scope{Scope(lvi_joint::Prepared& p){if(active)throw std::runtime_error("nested_replay");active=&p;}~Scope(){active=nullptr;}} scope(prepared);
                const auto before=filter.get_x();
                double ignored=0;filter.update_iterated_dyn_share_modified(common_variance,ignored);
                const auto after=filter.get_x();
                if(prepared.failed||(after.pos-before.pos).norm()>.5||
                   (after.rot.toRotationMatrix()-before.rot.toRotationMatrix()).norm()>.3||
                   (after.offset_T_L_I-before.offset_T_L_I).norm()+
                   (after.offset_R_L_I.toRotationMatrix()-before.offset_R_L_I.toRotationMatrix()).norm()>1e-9)
                    throw std::runtime_error("invalid_replayed_posterior");
                ++result.visual_count;result.accepted_observations+=prepared.selected.size();
            }
        }
        checkState(filter.get_x());checkCovariance(filter.get_P());
        lvi_m2b0::Vec23 delta;filter.get_x().boxminus(delta,frame->posterior);
        result.identity_errors.emplace_back(delta.norm(),(filter.get_P()-frame->covariance).norm());
        auto updated=std::make_shared<Frame>(*frame);updated->posterior=filter.get_x();updated->covariance=filter.get_P();
        result.frames.push_back(updated);
    }
    if(sequence!=s.tip)throw std::runtime_error("replay_tail_incomplete");
    result.state=filter.get_x();result.covariance=filter.get_P();return result;
}
} // namespace lvi_replay
