#pragma once
#include "Core.hpp"
#include <condition_variable>
#include <thread>
#include <atomic>

namespace lvi_unified {

struct DepthTask {
    uint64_t id=0;
    DenseSnapshot snapshot;
    Pose worldFromCam; CameraModel camera;
    std::vector<std::pair<double,double>> features;
};
struct DepthReply{
    uint64_t id=0,worldEpoch=0,mapVersion=0;
    Stamp imageStamp=0;
    bool valid=false;
    std::vector<DepthPixel> pixels;
};

// Exclusive depth worker. Does not hold DenseScanBuffer locks during projection.
// Does not mutate Tracking, KF, MP, ESIKF or any formally committed state.
class DepthWorker {
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<DepthTask> jobs_;
    std::deque<DepthReply> replies_;
    std::thread thread_;
    bool stopped_=false;
    const size_t maxJobs_,maxReplies_;
    uint64_t accepted_=0,rejected_=0;
public:
    explicit DepthWorker(size_t jobs=2,size_t replies=4):maxJobs_(jobs),maxReplies_(replies){
        thread_=std::thread(&DepthWorker::run,this);
    }
    DepthWorker(const DepthWorker&)=delete;
    DepthWorker&operator=(const DepthWorker&)=delete;
    ~DepthWorker(){stop();}
    void stop(){
        {std::lock_guard<std::mutex> lk(mu_);if(stopped_)return;stopped_=true;jobs_.clear();}
        cv_.notify_all();if(thread_.joinable())thread_.join();
    }
    bool request(DepthTask job){
        std::lock_guard<std::mutex> lk(mu_);
        if(stopped_||!job.id||job.snapshot.scans.empty()||
           job.snapshot.imageStamp<=0||!job.camera.valid()||jobs_.size()>=maxJobs_){
            ++rejected_;return false;
        }
        jobs_.push_back(std::move(job));++accepted_;cv_.notify_one();return true;
    }
    bool tryPop(DepthReply &out){
        std::lock_guard<std::mutex> lk(mu_);
        if(replies_.empty())return false;
        out=std::move(replies_.front());replies_.pop_front();return true;
    }
    uint64_t accepted()const{std::lock_guard<std::mutex> lk(mu_);return accepted_;}
    uint64_t rejected()const{std::lock_guard<std::mutex> lk(mu_);return rejected_;}
private:
    void run(){
        while(true){
            DepthTask job;
            {std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk,[this]{return stopped_||!jobs_.empty();});
                if(stopped_)return;
                job=std::move(jobs_.front());jobs_.pop_front();
            }
            DepthReply reply;reply.id=job.id;
            reply.imageStamp=job.snapshot.imageStamp;
            reply.worldEpoch=job.snapshot.worldEpoch;
            reply.mapVersion=job.snapshot.latestMapVersion;
            reply.pixels=projectDepthCandidates(job.snapshot,job.worldFromCam,
                                                 job.camera,job.features);
            reply.valid=!reply.pixels.empty();
            {std::lock_guard<std::mutex> lk(mu_);
                if(stopped_)return;
                if(replies_.size()>=maxReplies_)replies_.pop_front();
                replies_.push_back(std::move(reply));
            }
        }
    }
};

// Dedicated, serialized map writer with explicit map transaction callback.
// It MUST be bound to a backend that owns the atlas map lock and verifies KF
// parent/child, MP lifetime, provenance and image-time posterior atomically.
// A callback returns false on any validation failure; no retry with guessed pose.
class MapCommitWorker {
public:
    struct Job{BirthCandidate birth;NavPosterior auth;uint64_t activeEpoch=0;
               bool initialMap=false,formalVisualBackendEnabled=false;};
    using Backend=std::function<bool(const Job&)>;
private:
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Job> jobs_;
    std::thread thread_;
    Backend backend_;
    size_t capacity_;
    bool stopped_=false;
    uint64_t done_=0,failed_=0;
public:
    explicit MapCommitWorker(Backend backend,size_t capacity=4)
      :backend_(std::move(backend)),capacity_(capacity){
        if(!backend_)throw std::invalid_argument("map commit backend required");
        thread_=std::thread(&MapCommitWorker::run,this);
    }
    MapCommitWorker(const MapCommitWorker&)=delete;
    MapCommitWorker&operator=(const MapCommitWorker&)=delete;
    ~MapCommitWorker(){stop();}
    bool submit(Job job){
        if(!canCommitBirth(job.birth,job.auth,job.activeEpoch,job.initialMap,
                           job.formalVisualBackendEnabled))return false;
        std::lock_guard<std::mutex> lk(mu_);
        if(stopped_||jobs_.size()>=capacity_)return false;
        jobs_.push_back(std::move(job));cv_.notify_one();return true;
    }
    void stop(){
        {std::lock_guard<std::mutex> lk(mu_);if(stopped_)return;stopped_=true;jobs_.clear();}
        cv_.notify_all();if(thread_.joinable())thread_.join();
    }
    uint64_t commits()const{std::lock_guard<std::mutex> lk(mu_);return done_;}
    uint64_t failures()const{std::lock_guard<std::mutex> lk(mu_);return failed_;}
private:
    void run(){
        while(true){Job job;
            {std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk,[this]{return stopped_||!jobs_.empty();});
                if(stopped_)return;
                job=std::move(jobs_.front());jobs_.pop_front();}
            bool ok=false;
            try{ok=backend_(job);}catch(...){ok=false;}
            std::lock_guard<std::mutex> lk(mu_);
            if(ok)++done_;else ++failed_;
        }
    }
};

// Explicit formal ESIKF boundary. The backend's operations are not implemented
// here; the existing FAST-LIO IKFoM kf is the only permitted state writer.
struct FormalBackend{
    // The backend must propagate *both* state and covariance to stamp.
    std::function<bool(Stamp)> propagateImuTo;
    // True only after the complete original LiDAR measurement update.
    std::function<bool(const LidarEvent&)> updateLidar;
    // True only after relinearized real visual residual/Jacobian and covariance.
    std::function<bool(const VisualEvent&)> updateVisual;
    // Commit LiDAR map exactly once after successful LiDAR posterior.
    std::function<bool(const LidarEvent&)> commitLidarMap;
};

class FormalCoordinator{
    mutable std::mutex mu_;
    FormalBackend backend_;
    bool visualWriteEnabled_=false,failed_=false;
    Stamp last_=0;
    uint64_t visualWrites_=0,lidarWrites_=0;
public:
    explicit FormalCoordinator(FormalBackend backend):backend_(std::move(backend)){}
    bool enableVisualWrites(bool worldCertified,bool historyCorrelationsHandled,
                            bool imuSplitAndDeskewCertified){
        std::lock_guard<std::mutex> lk(mu_);
        // Explicit three-part safety permit. Defaults to disabled.
        visualWriteEnabled_=worldCertified && historyCorrelationsHandled &&
                            imuSplitAndDeskewCertified && bool(backend_.updateVisual);
        return visualWriteEnabled_;
    }
    bool applyVisual(const VisualEvent &v){
        std::lock_guard<std::mutex> lk(mu_);
        if(failed_||!visualWriteEnabled_||v.matches.empty()||
           v.worldEpoch==0||v.stamp<=last_||
           !backend_.propagateImuTo||!backend_.updateVisual)return false;
        for(const auto &m:v.matches)
            if(m.landmarkWorldEpoch!=v.worldEpoch||
               m.landmarkMapVersion>v.mapVersion||!m.independentlyCertified||
               !m.world.finite()||!(m.sigmaPx>0)||!std::isfinite(m.u)||
               !std::isfinite(m.v))return false;
        if(!backend_.propagateImuTo(v.stamp)){failed_=true;return false;}
        if(!backend_.updateVisual(v)){failed_=true;return false;}
        last_=v.stamp;++visualWrites_;return true;
    }
    bool applyLidar(const LidarEvent &l){
        std::lock_guard<std::mutex> lk(mu_);
        if(failed_||l.end<=last_||!backend_.propagateImuTo||
           !backend_.updateLidar||!backend_.commitLidarMap)return false;
        if(!backend_.propagateImuTo(l.end)||!backend_.updateLidar(l)||
           !backend_.commitLidarMap(l)){failed_=true;return false;}
        last_=l.end;++lidarWrites_;return true;
    }
    bool failed()const{std::lock_guard<std::mutex> lk(mu_);return failed_;}
    uint64_t visualWrites()const{std::lock_guard<std::mutex> lk(mu_);return visualWrites_;}
    uint64_t lidarWrites()const{std::lock_guard<std::mutex> lk(mu_);return lidarWrites_;}
};
} // namespace lvi_unified
