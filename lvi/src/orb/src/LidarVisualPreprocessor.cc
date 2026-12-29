#include "LidarVisualPreprocessor.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <cstdlib> // LVI_C2C5B_FAST_TRACK
#include <limits>
#include <memory>

namespace ORB_SLAM3
{

namespace
{
cv::Vec3d MatVec3(const cv::Mat &m)
{
    return cv::Vec3d(m.at<double>(0),m.at<double>(1),m.at<double>(2));
}

cv::Vec3d MatMulVec(const cv::Mat &R,const cv::Vec3d &v)
{
    return cv::Vec3d(
        R.at<double>(0,0)*v[0]+R.at<double>(0,1)*v[1]+R.at<double>(0,2)*v[2],
        R.at<double>(1,0)*v[0]+R.at<double>(1,1)*v[1]+R.at<double>(1,2)*v[2],
        R.at<double>(2,0)*v[0]+R.at<double>(2,1)*v[1]+R.at<double>(2,2)*v[2]);
}

cv::Mat InterpolateRotation(const cv::Mat &R0,const cv::Mat &R1,double alpha)
{
    cv::Mat Rrel=R0.t()*R1;
    cv::Mat rvec;
    cv::Rodrigues(Rrel,rvec);
    rvec*=alpha;
    cv::Mat dR;
    cv::Rodrigues(rvec,dR);
    return R0*dR;
}
}

LidarVisualPreprocessor::LidarVisualPreprocessor()
{
    const char* remote=std::getenv("LVI_C2C5C_REMOTE_DEPTH");
    mRemoteDenseEnabled=remote && remote[0]=='1' && remote[1]=='\0';
    // LVI_C2C5B_FAST_TRACK: opt-in first, no behavior change by accident.
    const char* env=std::getenv("LVI_C2C5B_FAST_TRACK");
    mC2C5BEnabled=env && env[0]=='1' && env[1]=='\0';
    if(!mC2C5BEnabled || !mRemoteDenseEnabled)
        throw std::invalid_argument("LVI fast frontend requires remote local-exposure depth; legacy 5s cache disabled");
    if(mRemoteDenseEnabled){
        const char* mode=std::getenv("LVI_SINGLE_SCAN_DEPTH");
        if(mode && std::string(mode)!="1")
            throw std::invalid_argument("LVI_SINGLE_SCAN_DEPTH must be 1; 5s world depth is disabled");
    }
    if(const char* s=std::getenv("LVI_C2C5B_DENSE_PERIOD")){
        const int n=std::atoi(s);
        if(n>=2 && n<=100)mC2C5BDensePeriod=static_cast<unsigned>(n);
    }
    std::cout<<"[C2C5B-CONFIG] enabled="<<(mC2C5BEnabled?1:0)
             <<" legacy_dense_candidate_min_frame_gap="<<mC2C5BDensePeriod
             <<" adaptive_kf_requested="<<([](){const char* p=std::getenv("LVI_ADAPTIVE_KF");return !p || std::string(p)!="0";}()?1:0)
             <<" adaptive_effective_gate=custom_lvi_esikf_delayed_commit"<<std::endl;
    const char* asyncEnv=std::getenv("LVI_C2C5B2_ASYNC_DEPTH");
    mC2C5B2AsyncDepth=mC2C5BEnabled && asyncEnv &&
        asyncEnv[0]=='1' && asyncEnv[1]=='\0';
    // C2C5B2B1: read the real startup switch; previous B2B log always said 0.
    const char* b2bEnv=std::getenv("LVI_C2C5B2B_DELAYED_COMMIT");
    const bool b2bRequested=b2bEnv && b2bEnv[0]=='1' && b2bEnv[1]=='\0';
    std::cout << "[C2C5B2-CONFIG] async_depth_audit="
              << (mC2C5B2AsyncDepth?1:0)
              << " delayed_mp_commit=" << (b2bRequested?1:0)
              << " mode=" << (!b2bRequested ? "READ_ONLY" :
                    (mC2C5B2AsyncDepth ? "DEFERRED_KF" : "INVALID_NO_ASYNC"))
              << std::endl;
    if(b2bRequested && !mC2C5B2AsyncDepth)
        std::cerr << "[C2C5B2B-CONFIG-ERROR] delayed commit requires "
                  << "LVI_C2C5B_FAST_TRACK=1 and LVI_C2C5B2_ASYNC_DEPTH=1"
                  << std::endl;
    mWorker=std::thread(&LidarVisualPreprocessor::Run,this);
    if(mC2C5B2AsyncDepth)
        mAsyncWorker=std::thread(&LidarVisualPreprocessor::RunAsyncDepth,this);
}

LidarVisualPreprocessor::~LidarVisualPreprocessor()
{
    Stop();
}

void LidarVisualPreprocessor::SetRemoteDenseQuery(lvi_depth::LviDenseQueryFn fn)
{
    std::lock_guard<std::mutex> lk(mMutex);
    mRemoteDenseQuery=std::move(fn);
}

void LidarVisualPreprocessor::Configure(const cv::Mat &K,const cv::Mat &D,
                                        const cv::Mat &Rcl,const cv::Mat &tcl,
                                        int stride,double minZ,double maxZ)
{
    std::lock_guard<std::mutex> lock(mMutex);
    K.convertTo(mK,CV_64F);
    D.convertTo(mD,CV_64F);
    Rcl.convertTo(mRcl,CV_64F);
    tcl.convertTo(mtcl,CV_64F);
    mStride=std::max(1,stride);
    mMinZ=minZ;
    mMaxZ=maxZ;
    mbConfigured=!mK.empty()&&!mRcl.empty()&&!mtcl.empty();
    std::cout << "[LiDAR-CONFIG] stride=" << mStride
              << " minZ=" << mMinZ << " maxZ=" << mMaxZ << std::endl;
    std::cout << "[LiDAR-CONFIG] K=" << mK << std::endl;
    std::cout << "[LiDAR-CONFIG] D=" << mD << std::endl;
    std::cout << "[LiDAR-CONFIG] Rcl=" << mRcl << std::endl;
    std::cout << "[LiDAR-CONFIG] tcl=" << mtcl.t() << std::endl;
}

void LidarVisualPreprocessor::ConfigureMapFusion(
    bool enabled,double voxelSize,double mapRadius,size_t maxMapPoints,
    int frustumMarginPx,double maxPoseExtrapolationMs)
{
    std::lock_guard<std::mutex> lock(mMutex);
    mbMapFusionEnabled=enabled;
    mMapVoxel=std::max(0.02,voxelSize);
    mMapRadius=std::max(1.0,mapRadius);
    mMapMaxPoints=std::max<size_t>(1000,maxMapPoints);
    mFrustumMarginPx=std::max(0,frustumMarginPx);
    mMaxPoseExtrapolationMs=std::max(0.0,maxPoseExtrapolationMs);

    if(!mbMapFusionEnabled)
    {
        mPendingRegisteredClouds.clear();
        mPoseBuffer.clear();
        mLocalMap.clear();
    }

    std::cout << "[LIO-MAP-CONFIG] enabled=" << (mbMapFusionEnabled?1:0)
              << " voxel=" << mMapVoxel
              << " radius=" << mMapRadius
              << " max_points=" << mMapMaxPoints
              << " frustum_margin_px=" << mFrustumMarginPx
              << " pose_extrap_ms=" << mMaxPoseExtrapolationMs
              << std::endl;
}

void LidarVisualPreprocessor::Submit(const cv::Mat &image,const cv::Mat &personMask,
                                     const std::vector<cv::Point3f> &lidarPoints,
                                     double timestamp)
{
    InputPacket p;
    p.image=image.clone();
    p.personMask=personMask.clone();
    p.lidarPoints=lidarPoints;
    p.timestamp=timestamp;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if(mbStop) return;
        p.sequence=++mnSubmitted;
        if(mbHasInput) ++mnDroppedInput;
        mLatestInput=std::move(p);
        mbHasInput=true;
    }
    mCvInput.notify_one();
}

void LidarVisualPreprocessor::SubmitRegisteredCloud(
    std::vector<cv::Point3f> worldPoints,double cloudStamp) // SWMAP_V1
{
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if(mbStop||!mbMapFusionEnabled||worldPoints.empty()||!std::isfinite(cloudStamp)) return;
        if(mPendingRegisteredClouds.size()>=mMaxPendingClouds)
        {
            mPendingRegisteredClouds.pop_front();
            ++mnDroppedMapClouds;
        }
        RegisteredScan scan;
        scan.timestamp=cloudStamp;
        scan.points=std::make_shared<const std::vector<cv::Point3f>>(
            std::move(worldPoints));
        mPendingRegisteredClouds.emplace_back(std::move(scan));
    }
    mCvInput.notify_one();
}

void LidarVisualPreprocessor::SubmitCameraPose(
    const cv::Mat &RwcIn,const cv::Mat &twcIn,double timestamp)
{
    if(RwcIn.empty()||twcIn.empty()||!std::isfinite(timestamp)) return;

    CameraPose p;
    p.timestamp=timestamp;
    RwcIn.convertTo(p.Rwc,CV_64F);
    twcIn.convertTo(p.twc,CV_64F);
    if(p.Rwc.rows!=3||p.Rwc.cols!=3||p.twc.total()!=3) return;
    p.twc=p.twc.reshape(1,3).clone();

    std::lock_guard<std::mutex> lock(mMutex);
    if(mbStop||!mbMapFusionEnabled) return;

    // A feedback publication intentionally replaces the same exposure's
    // provisional posterior. Never leave two competing poses at that stamp.
    if(std::getenv("LVI_BA_FEEDBACK_DIR"))
        mPoseBuffer.erase(std::remove_if(mPoseBuffer.begin(),mPoseBuffer.end(),
          [timestamp](const CameraPose& x){return std::abs(x.timestamp-timestamp)<1e-6;}),mPoseBuffer.end());
    if(mPoseBuffer.empty()||timestamp>=mPoseBuffer.back().timestamp)
        mPoseBuffer.emplace_back(std::move(p));
    else
    {
        auto it=std::lower_bound(
            mPoseBuffer.begin(),mPoseBuffer.end(),timestamp,
            [](const CameraPose &a,double t){return a.timestamp<t;});
        mPoseBuffer.insert(it,std::move(p));
    }

    while(mPoseBuffer.size()>500)
        mPoseBuffer.pop_front();

    // TIME_SYNC_P1_FUTURE_POSE_WAIT: an image worker may be waiting until
    // the pose buffer brackets its exposure timestamp. It is safe to notify
    // while holding mMutex; the waiter reacquires the mutex after this scope.
    mCvPose.notify_all();
}

bool LidarVisualPreprocessor::GetExactCameraPose(double stamp,cv::Mat &Rwc,cv::Mat &twc) const
{
    std::lock_guard<std::mutex> lock(mMutex);
    if(mbStop || mbC2C5BWorldInvalid)return false;
    const auto pose=std::upper_bound(mPoseBuffer.begin(),mPoseBuffer.end(),stamp+1e-6,
        [](double time,const CameraPose& sample){return time<sample.timestamp;});
    if(pose==mPoseBuffer.begin() || std::abs(std::prev(pose)->timestamp-stamp)>1e-6)return false;
    Rwc=std::prev(pose)->Rwc;
    twc=std::prev(pose)->twc;
    return true;
}

// LVI_C2C5B_LIO_READY: this is not the IMU prediction topic and must never
// be synthesized from a camera prediction or ordinary LIO odometry callback.
void LidarVisualPreprocessor::SetLioReadyStamp(double stamp)
{
    if(!std::isfinite(stamp) || stamp<=0) return;
    std::lock_guard<std::mutex> lk(mMutex);
    if(mbStop || !mC2C5BEnabled) return;
    if(mbC2C5BLioReady){
        if(std::abs(stamp-mC2C5BReadyStamp)<1e-6)return;
        // An unexpected new FAST-LIO epoch invalidates all Atlas MP world
        // coordinates. Until full re-bootstrap, refuse visual processing.
        mbC2C5BWorldInvalid=true;
        mbC2C5BTracking=false;
        std::cerr<<"[C2C5B-WORLD-INVALID] previous_ready="<<mC2C5BReadyStamp
                 <<" new_ready="<<stamp<<" RESTART_GUIDE_REQUIRED"<<std::endl;
        return;
    }
    mbC2C5BLioReady=true;
    mC2C5BReadyStamp=stamp;
    ++mC2C5BReadyEpoch;
    mbC2C5BTracking=false;
    mbC2C5BRequestDense=false;
    std::cout<<"[C2C5B-READY] stamp="<<stamp<<" epoch="<<mC2C5BReadyEpoch<<std::endl;
}

void LidarVisualPreprocessor::SetTrackingActive(bool active)
{
    if(!mC2C5BEnabled)return;
    std::lock_guard<std::mutex> lk(mMutex);
    mbC2C5BTracking=active && mbC2C5BLioReady;
}

void LidarVisualPreprocessor::RequestDenseCandidate()
{
    if(!mC2C5BEnabled)return;
    std::lock_guard<std::mutex> lk(mMutex);
    if(mbC2C5BTracking)mbC2C5BRequestDense=true;
}

bool LidarVisualPreprocessor::RequestAsyncDepthAudit(
    uint64_t seq,double stamp,int width,int height)
{
    if(!mC2C5B2AsyncDepth || !std::isfinite(stamp) ||
       width<=0 || height<=0) return false;
    {
        std::lock_guard<std::mutex> lk(mMutex);
        if(mbStop || !mbC2C5BLioReady || mbC2C5BWorldInvalid ||
           !mbC2C5BTracking || mC2C5B2HasRequest) return false;
        mC2C5B2Request.seq=seq; mC2C5B2Request.stamp=stamp; mC2C5B2Request.width=width; mC2C5B2Request.height=height;
        mC2C5B2HasRequest=true;
    }
    mCvInput.notify_one();
    return true;
}

void LidarVisualPreprocessor::PublishC2C5B2BResult(AsyncDepthResult result)
{
    {
        std::lock_guard<std::mutex> lock(mAsyncMutex);
        if(mAsyncStop) return;
        result.readySystemNs=std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        mAsyncAudit=result.audit;mHasAsyncAudit=true;
        mB2BResult=std::move(result);mHasB2BResult=true;
    }
    // Never acquire mMutex while holding mAsyncMutex. Payload publication and
    // the wake predicate are separate; a stale wake after a polling take is OK.
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if(mbStop) return;
        mbDepthResultWake=true;
    }
    mCvOutput.notify_one();
}

bool LidarVisualPreprocessor::TakeC2C5B2BResult(AsyncDepthResult &result)
{
    std::lock_guard<std::mutex> lk(mAsyncMutex);
    if(!mHasB2BResult)return false;
    result=std::move(mB2BResult);
    mHasB2BResult=false;
    return true;
}

bool LidarVisualPreprocessor::IsC2C5B2BEpochValid(uint64_t epoch) const
{
    std::lock_guard<std::mutex> lk(mMutex);
    return !mbStop && mbC2C5BLioReady && !mbC2C5BWorldInvalid &&
           epoch==mC2C5BReadyEpoch;
}

bool LidarVisualPreprocessor::TakeAsyncDepthAudit(AsyncDepthAudit &result)
{
    if(!mC2C5B2AsyncDepth) return false;
    std::lock_guard<std::mutex> lk(mAsyncMutex);
    if(!mHasAsyncAudit) return false;
    result=mAsyncAudit;
    mHasAsyncAudit=false;
    return true;
}

void LidarVisualPreprocessor::RunAsyncDepth()
{
    while(true){
        AsyncDepthJob job;
        {
            std::unique_lock<std::mutex> lk(mAsyncMutex);
            mAsyncCv.wait(lk,[this]{return mAsyncStop||mHasAsyncJob;});
            if(mAsyncStop)break;
            job=std::move(mAsyncJob);mHasAsyncJob=false;
        }
        const auto t0=std::chrono::steady_clock::now();
        // C2C5C: remote source. No local scan list, point copy, or waiting
        // on LiDAR in the tracking thread. Only this background worker waits.
        if(mRemoteDenseEnabled){
            AsyncDepthAudit audit;
            audit.sequence=job.request.seq;
            audit.imageStamp=job.request.stamp;
            audit.readyEpoch=job.epoch;
            AsyncDepthResult result;
            cv::Mat Rwc,twc;
            int mode=0;double beforeMs=-1,afterMs=-1;
            bool valid=false;
            lvi_depth::LviDenseQueryFn callback;
            double readyStamp=0;
            {
                std::unique_lock<std::mutex> lk(mMutex);
                valid=PoseAtLocked(job.request.stamp,Rwc,twc,mode,beforeMs,afterMs);
                if(!valid||mode==3){
                    mCvPose.wait_for(lk,std::chrono::milliseconds(400),[this,&job]{
                        return mbStop||mbC2C5BWorldInvalid||
                          (!mPoseBuffer.empty()&&mPoseBuffer.back().timestamp>=job.request.stamp);
                    });
                    valid=PoseAtLocked(job.request.stamp,Rwc,twc,mode,beforeMs,afterMs);
                }
                callback=mRemoteDenseQuery;
                readyStamp=mC2C5BReadyStamp;
                valid=valid && (mode==1||mode==2) &&
                  job.epoch==mC2C5BReadyEpoch && !mbC2C5BWorldInvalid;
            }
            audit.poseMode=mode;
            audit.poseLookupWaitMs=std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-t0).count();
            if(valid&&callback){
                lvi_depth::LviDenseQuery q;
                q.id=job.request.seq;q.stamp=job.request.stamp;
                q.readyStamp=readyStamp;q.width=job.request.width;
                q.height=job.request.height;q.margin=job.marginPx;
                q.K=job.K;q.D=job.D;q.Rwc=Rwc;q.twc=twc;
                q.minZ=job.minZ;q.maxZ=job.maxZ;
                lvi_depth::LviDenseReply reply;
                if(callback(q,reply)){
                    result.depth=std::move(reply.depth);
                    result.sourceWorld=std::move(reply.sourceWorld);
                    result.Rwc=Rwc.clone();result.twc=twc.clone();
                    result.beforeMs=beforeMs;result.afterMs=afterMs;
                    audit.scanCount=reply.scans;
                    audit.points=reply.points;
                    audit.validPixels=reply.pixels;
                    audit.good=reply.pixels>0;
                }
            }
            audit.projectionMs=std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-t0).count()-audit.poseLookupWaitMs;
            audit.elapsedMs=std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-t0).count();
            result.audit=audit;
            PublishC2C5B2BResult(std::move(result));
            continue;
        }
        AsyncDepthAudit audit;
        audit.sequence=job.request.seq;
        audit.imageStamp=job.request.stamp;
        audit.readyEpoch=job.epoch;
        audit.scanCount=job.scanData.size();
        std::vector<cv::Point3f> worldPoints;
        size_t budget=0;
        for(const auto &scan:job.scanData) budget+=scan->size();
        worldPoints.reserve(std::min(budget,job.maxPoints));
        // Most recent scans were put first by the producer.
        for(const auto &scan:job.scanData){
            for(const auto &p:*scan){
                if(worldPoints.size()>=job.maxPoints)break;
                if(std::isfinite(p.x)&&std::isfinite(p.y)&&std::isfinite(p.z))
                    worldPoints.push_back(p);
            }
            if(worldPoints.size()>=job.maxPoints)break;
        }
        audit.points=worldPoints.size();
        const auto tAfterCloudCopy=std::chrono::steady_clock::now();
        audit.cloudCopyMs=std::chrono::duration<double,std::milli>(
            tAfterCloudCopy-t0).count();
        const char* b2Env=std::getenv("LVI_C2C5B2B_DELAYED_COMMIT");
        const bool b2Commit=b2Env && b2Env[0]=='1' && b2Env[1]=='\0';
        AsyncDepthResult result;
        cv::Mat Rwc,twc;
        int mode=0;double beforeMs=-1.0,afterMs=-1.0;
        bool poseValid=false;
        {
            std::unique_lock<std::mutex> lk(mMutex);
            poseValid=PoseAtLocked(job.request.stamp,Rwc,twc,mode,beforeMs,afterMs);
            if(!poseValid || mode==3){
                mCvPose.wait_for(lk,std::chrono::milliseconds(400),[this,&job]{
                    return mbStop||mbC2C5BWorldInvalid||
                        (!mPoseBuffer.empty() &&
                         mPoseBuffer.back().timestamp>=job.request.stamp);
                });
                if(!mbStop && !mbC2C5BWorldInvalid){
                    Rwc.release();twc.release();mode=0;
                    poseValid=PoseAtLocked(job.request.stamp,Rwc,twc,
                                           mode,beforeMs,afterMs);
                }else poseValid=false;
            }
            if(job.epoch!=mC2C5BReadyEpoch || mbC2C5BWorldInvalid)
                poseValid=false;
        }
        audit.poseMode=mode;
        audit.poseLookupWaitMs=std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-tAfterCloudCopy).count();
        if(poseValid && (mode==1 || mode==2) &&
           audit.scanCount>=42 && !worldPoints.empty()){
            cv::Mat source;
            const auto tProjectionBegin=std::chrono::steady_clock::now();
            auto depth=MakeMapSparseDepth(worldPoints,job.request.width,
                job.request.height,job.K,job.D,Rwc,twc,job.minZ,
                job.maxZ,job.marginPx,mode,beforeMs,afterMs,false,
                b2Commit?&source:nullptr);
            if(b2Commit){
                result.depth=std::move(depth);
                result.sourceWorld=std::move(source);
                result.Rwc=Rwc.clone();result.twc=twc.clone();
                result.beforeMs=beforeMs;result.afterMs=afterMs;
            }
            audit.projectionMs=std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-tProjectionBegin).count();
            const cv::Mat &depthForAudit=b2Commit?result.depth:depth;
            for(int r=0;r<depthForAudit.rows;++r){
                const float *row=depthForAudit.ptr<float>(r);
                for(int i=0;i<depthForAudit.cols;++i)
                    if(std::isfinite(row[i])&&row[i]>0.0f)++audit.validPixels;
            }
            audit.good=audit.validPixels>0;
        }
        audit.elapsedMs=std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-t0).count();
        if(b2Commit){
            result.audit=audit;
            // The original request sequence and stamp must survive unchanged.
            PublishC2C5B2BResult(std::move(result));
        }else{
            std::lock_guard<std::mutex> lk(mAsyncMutex);
            if(!mAsyncStop){mAsyncAudit=audit;mHasAsyncAudit=true;}
        }
    }
}

LidarVisualPreprocessor::TrackingWork
LidarVisualPreprocessor::WaitForTrackingWork(LidarVisualFrame &frame)
{
    std::unique_lock<std::mutex> lock(mMutex);
    if(std::getenv("LVI_BA_FEEDBACK_DIR")){
        if(!mCvOutput.wait_for(lock,std::chrono::milliseconds(10),[this]{return mbStop||mbHasOutput||mbDepthResultWake;}))return TrackingWork::Idle;
    }else mCvOutput.wait(lock,[this]{return mbStop||mbHasOutput||mbDepthResultWake;});
    if(mbStop) return TrackingWork::Stopped;
    // Depth is processed before an already available image. Do not consume or
    // replace that image when delivering the independent result-ready event.
    if(mbDepthResultWake){
        mbDepthResultWake=false;
        return TrackingWork::DepthReady;
    }
    frame=std::move(mLatestOutput);
    mbHasOutput=false;
    return TrackingWork::Frame;
}

bool LidarVisualPreprocessor::WaitForFrame(LidarVisualFrame &frame)
{
    std::unique_lock<std::mutex> lock(mMutex);
    mCvOutput.wait(lock,[this]{return mbStop||mbHasOutput;});
    if(mbStop&&!mbHasOutput) return false;
    frame=std::move(mLatestOutput);
    mbHasOutput=false;
    return true;
}

void LidarVisualPreprocessor::Stop()
{
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if(mbStop) return;
        mbStop=true;
    }
    mCvInput.notify_all();
    mCvOutput.notify_all();
    mCvPose.notify_all();
    { std::lock_guard<std::mutex> lk(mAsyncMutex); mAsyncStop=true; }
    mAsyncCv.notify_all();
    if(mWorker.joinable()) mWorker.join();
    if(mAsyncWorker.joinable()) mAsyncWorker.join();
}

uint64_t LidarVisualPreprocessor::Submitted() const {std::lock_guard<std::mutex> l(mMutex);return mnSubmitted;}
uint64_t LidarVisualPreprocessor::Processed() const {std::lock_guard<std::mutex> l(mMutex);return mnProcessed;}
uint64_t LidarVisualPreprocessor::DroppedInput() const {std::lock_guard<std::mutex> l(mMutex);return mnDroppedInput;}
uint64_t LidarVisualPreprocessor::DroppedOutput() const {std::lock_guard<std::mutex> l(mMutex);return mnDroppedOutput;}
uint64_t LidarVisualPreprocessor::DroppedMapClouds() const {std::lock_guard<std::mutex> l(mMutex);return mnDroppedMapClouds;}

void LidarVisualPreprocessor::IngestRegisteredCloud(
    const std::vector<cv::Point3f> &points,double voxelSize)
{
    const double inv=1.0/std::max(0.02,voxelSize);

    for(const auto &p:points)
    {
        if(!std::isfinite(p.x)||!std::isfinite(p.y)||!std::isfinite(p.z))
            continue;

        VoxelKey k{
            (int)std::floor((double)p.x*inv),
            (int)std::floor((double)p.y*inv),
            (int)std::floor((double)p.z*inv)};

        mLocalMap[k]=p;
    }

    ++mnMapCloudsIngested;


}

void LidarVisualPreprocessor::PruneLocalMap(
    const cv::Mat &cameraCenter,double radius,size_t maxPoints)
{
    if(cameraCenter.empty()) return;
    const double x=cameraCenter.at<double>(0);
    const double y=cameraCenter.at<double>(1);
    const double z=cameraCenter.at<double>(2);
    const double r2=radius*radius;

    for(auto it=mLocalMap.begin();it!=mLocalMap.end();)
    {
        const auto &p=it->second;
        const double dx=(double)p.x-x;
        const double dy=(double)p.y-y;
        const double dz=(double)p.z-z;
        if(dx*dx+dy*dy+dz*dz>r2)
            it=mLocalMap.erase(it);
        else
            ++it;
    }

    while(mLocalMap.size()>maxPoints)
        mLocalMap.erase(mLocalMap.begin());
}

bool LidarVisualPreprocessor::PoseAtLocked(
    double timestamp,cv::Mat &Rwc,cv::Mat &twc,
    int &mode,double &beforeMs,double &afterMs) const
{
    mode=0;
    beforeMs=afterMs=-1.0;
    if(mPoseBuffer.empty()) return false;

    auto it=std::lower_bound(
        mPoseBuffer.begin(),mPoseBuffer.end(),timestamp,
        [](const CameraPose &a,double t){return a.timestamp<t;});

    if(it!=mPoseBuffer.end()&&std::abs(it->timestamp-timestamp)<=0.001)
    {
        Rwc=it->Rwc.clone();
        twc=it->twc.clone();
        beforeMs=afterMs=0.0;
        mode=1;
        return true;
    }

    if(it!=mPoseBuffer.begin()&&it!=mPoseBuffer.end())
    {
        const auto &b=*std::prev(it);
        const auto &a=*it;
        const double dt=a.timestamp-b.timestamp;
        if(dt<=1e-9) return false;
        const double alpha=(timestamp-b.timestamp)/dt;
        Rwc=InterpolateRotation(b.Rwc,a.Rwc,alpha);
        twc=b.twc*(1.0-alpha)+a.twc*alpha;
        beforeMs=(timestamp-b.timestamp)*1000.0;
        afterMs=(a.timestamp-timestamp)*1000.0;
        mode=2;
        return true;
    }

    if(it==mPoseBuffer.end()&&mPoseBuffer.size()>=2)
    {
        const auto &a=mPoseBuffer[mPoseBuffer.size()-2];
        const auto &b=mPoseBuffer.back();
        const double gapMs=(timestamp-b.timestamp)*1000.0;
        const double dt=b.timestamp-a.timestamp;
        if(gapMs>=0.0&&gapMs<=mMaxPoseExtrapolationMs&&dt>1e-9)
        {
            const double alpha=(timestamp-a.timestamp)/dt;
            Rwc=InterpolateRotation(a.Rwc,b.Rwc,alpha);
            twc=a.twc*(1.0-alpha)+b.twc*alpha;
            beforeMs=gapMs;
            afterMs=-1.0;
            mode=3;
            return true;
        }
    }

    static uint64_t poseFailCount=0;
    ++poseFailCount;
    if((poseFailCount%30)==0)
    {
        const double oldest=mPoseBuffer.empty() ?
            std::numeric_limits<double>::quiet_NaN() :
            mPoseBuffer.front().timestamp;
        const double latest=mPoseBuffer.empty() ?
            std::numeric_limits<double>::quiet_NaN() :
            mPoseBuffer.back().timestamp;
        std::cout
            << "[LIO-POSE-DIAG] target=" << timestamp
            << " pose_buf=" << mPoseBuffer.size()
            << " oldest=" << oldest
            << " latest=" << latest
            << " target_minus_latest_ms="
            << (std::isfinite(latest) ? (timestamp-latest)*1000.0 :
                                        std::numeric_limits<double>::quiet_NaN())
            << " oldest_to_target_ms="
            << (std::isfinite(oldest) ? (timestamp-oldest)*1000.0 :
                                        std::numeric_limits<double>::quiet_NaN())
            << " extrap_limit_ms=" << mMaxPoseExtrapolationMs
            << std::endl;
    }

    return false;
}

cv::Mat LidarVisualPreprocessor::MakeSparseDepth(
    const std::vector<cv::Point3f> &points,int width,int height,
    const cv::Mat &K,const cv::Mat &D,const cv::Mat &Rcl,const cv::Mat &tcl,
    int stride,double minZ,double maxZ,bool printDiag) const
{
    cv::Mat depth(height,width,CV_32FC1,
        cv::Scalar(std::numeric_limits<float>::quiet_NaN()));

    std::vector<cv::Point3f> pc;
    std::vector<float> zs;
    const int st=std::max(1,stride);
    pc.reserve(points.size()/st+1);
    zs.reserve(pc.capacity());

    size_t sampled=0,finite_xyz=0,z_pass=0;

    for(size_t i=0;i<points.size();i+=(size_t)st)
    {
        ++sampled;
        const auto &p=points[i];
        if(!std::isfinite(p.x)||!std::isfinite(p.y)||!std::isfinite(p.z))
            continue;
        ++finite_xyz;

        const double x=Rcl.at<double>(0,0)*p.x+Rcl.at<double>(0,1)*p.y+
                       Rcl.at<double>(0,2)*p.z+tcl.at<double>(0);
        const double y=Rcl.at<double>(1,0)*p.x+Rcl.at<double>(1,1)*p.y+
                       Rcl.at<double>(1,2)*p.z+tcl.at<double>(1);
        const double z=Rcl.at<double>(2,0)*p.x+Rcl.at<double>(2,1)*p.y+
                       Rcl.at<double>(2,2)*p.z+tcl.at<double>(2);

        if(!std::isfinite(z)||z<minZ||z>maxZ)
            continue;

        ++z_pass;
        pc.emplace_back((float)x,(float)y,(float)z);
        zs.push_back((float)z);
    }

    size_t inside=0,valid_pixels=0,zbuffer_replaced=0;

    if(!pc.empty())
    {
        std::vector<cv::Point2f> uv;
        cv::Mat zero=cv::Mat::zeros(3,1,CV_64F);
        cv::projectPoints(pc,zero,zero,K,D,uv);

        for(size_t i=0;i<uv.size();++i)
        {
            int u=(int)std::lround(uv[i].x);
            int v=(int)std::lround(uv[i].y);
            if(u<0||u>=width||v<0||v>=height)
                continue;

            ++inside;
            float &d=depth.at<float>(v,u);
            if(!std::isfinite(d))
            {
                d=zs[i];
                ++valid_pixels;
            }
            else if(zs[i]<d)
            {
                d=zs[i];
                ++zbuffer_replaced;
            }
        }
    }

    return depth;
}

// SWMAP_V3_NO_VOXEL: world points have no voxel prefiltering.
cv::Mat LidarVisualPreprocessor::MakeMapSparseDepth(
    const std::vector<cv::Point3f> &windowWorldPoints,
    int width,int height,const cv::Mat &K,const cv::Mat &D,
    const cv::Mat &Rwc,const cv::Mat &twc,double minZ,double maxZ,
    int frustumMarginPx,int poseMode,double beforeMs,double afterMs,
    bool printDiag,cv::Mat *sourceWorld) const
{
    cv::Mat depth(height,width,CV_32FC1,
        cv::Scalar(std::numeric_limits<float>::quiet_NaN()));

    // LIDAR_DEPTH_GEOM_DIAG_V1
    if(sourceWorld)
    {
        const float qnan=std::numeric_limits<float>::quiet_NaN();
        *sourceWorld=cv::Mat(height,width,CV_32FC3,cv::Scalar(qnan,qnan,qnan));
    }

    const double fx=K.at<double>(0,0);
    const double fy=K.at<double>(1,1);
    const double cx=K.at<double>(0,2);
    const double cy=K.at<double>(1,2);
    if(fx<=0.0||fy<=0.0) return depth;

    const double u0=-frustumMarginPx;
    const double u1=(double)(width-1+frustumMarginPx);
    const double v0=-frustumMarginPx;
    const double v1=(double)(height-1+frustumMarginPx);
    const double xmin=(u0-cx)/fx;
    const double xmax=(u1-cx)/fx;
    const double ymin=(v0-cy)/fy;
    const double ymax=(v1-cy)/fy;

    const std::array<cv::Vec3d,6> nc={
        cv::Vec3d( 1.0, 0.0,-xmin),
        cv::Vec3d(-1.0, 0.0, xmax),
        cv::Vec3d( 0.0, 1.0,-ymin),
        cv::Vec3d( 0.0,-1.0, ymax),
        cv::Vec3d( 0.0, 0.0, 1.0),
        cv::Vec3d( 0.0, 0.0,-1.0)};
    const std::array<double,6> dc={0.0,0.0,0.0,0.0,-minZ,maxZ};

    std::array<cv::Vec3d,6> nw;
    std::array<double,6> dw;
    const cv::Vec3d t=MatVec3(twc);
    for(size_t i=0;i<nw.size();++i)
    {
        nw[i]=MatMulVec(Rwc,nc[i]);
        dw[i]=dc[i]-nw[i].dot(t);
    }

    cv::Vec3d bmin(
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity());
    cv::Vec3d bmax(
        -std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity());

    for(double z:{minZ,maxZ})
        for(double xn:{xmin,xmax})
            for(double yn:{ymin,ymax})
            {
                cv::Vec3d pc(xn*z,yn*z,z);
                cv::Vec3d pw=MatMulVec(Rwc,pc)+t;
                for(int k=0;k<3;++k)
                {
                    bmin[k]=std::min(bmin[k],pw[k]);
                    bmax[k]=std::max(bmax[k],pw[k]);
                }
            }

    std::vector<cv::Point3f> pc;
    std::vector<cv::Point3f> pwSource; // LIDAR_DEPTH_GEOM_DIAG_V1
    pc.reserve(std::min<size_t>(windowWorldPoints.size(),20000));
    pwSource.reserve(std::min<size_t>(windowWorldPoints.size(),20000));

    size_t aabbPass=0,frustumPass=0;
    const cv::Mat Rcw=Rwc.t();

    for(const auto &p:windowWorldPoints)
    {
        const cv::Vec3d pw(p.x,p.y,p.z);
        if(pw[0]<bmin[0]||pw[0]>bmax[0]||
           pw[1]<bmin[1]||pw[1]>bmax[1]||
           pw[2]<bmin[2]||pw[2]>bmax[2])
            continue;
        ++aabbPass;

        bool insideFrustum=true;
        for(size_t i=0;i<nw.size();++i)
        {
            if(nw[i].dot(pw)+dw[i]<0.0)
            {
                insideFrustum=false;
                break;
            }
        }
        if(!insideFrustum) continue;
        ++frustumPass;

        cv::Mat d=(cv::Mat_<double>(3,1)<<pw[0]-t[0],pw[1]-t[1],pw[2]-t[2]);
        cv::Mat q=Rcw*d;
        const double z=q.at<double>(2);
        if(!std::isfinite(z)||z<minZ||z>maxZ) continue;
        pc.emplace_back((float)q.at<double>(0),(float)q.at<double>(1),(float)z);
        pwSource.push_back(p); // LIDAR_DEPTH_GEOM_DIAG_V1
    }

    size_t inside=0,validPixels=0,zbufReplace=0;
    if(!pc.empty())
    {
        std::vector<cv::Point2f> uv;
        cv::Mat zero=cv::Mat::zeros(3,1,CV_64F);
        cv::projectPoints(pc,zero,zero,K,D,uv);

        for(size_t i=0;i<uv.size();++i)
        {
            const int u=(int)std::lround(uv[i].x);
            const int v=(int)std::lround(uv[i].y);
            if(u<0||u>=width||v<0||v>=height) continue;
            ++inside;

            const float z=pc[i].z;
            float &dst=depth.at<float>(v,u);
            if(!std::isfinite(dst))
            {
                dst=z;
                if(sourceWorld && i<pwSource.size())
                {
                    const auto &sp=pwSource[i];
                    sourceWorld->at<cv::Vec3f>(v,u)=cv::Vec3f(sp.x,sp.y,sp.z);
                }
                ++validPixels;
            }
            else if(z<dst)
            {
                dst=z;
                if(sourceWorld && i<pwSource.size())
                {
                    const auto &sp=pwSource[i];
                    sourceWorld->at<cv::Vec3f>(v,u)=cv::Vec3f(sp.x,sp.y,sp.z);
                }
                ++zbufReplace;
            }
        }
    }

    if(printDiag)
    {
        std::cout << "[LIO-MAP] mode=no_voxel window_points=" << windowWorldPoints.size()
                  << " aabb_pass=" << aabbPass
                  << " frustum_pass=" << frustumPass
                  << " projected_inside=" << inside
                  << " valid_pixels=" << validPixels
                  << " collisions=" << (inside>=validPixels ? inside-validPixels : 0)
                  << " zbuf_replace=" << zbufReplace
                  << " pose_mode=" << poseMode
                  << " before_ms=" << beforeMs
                  << " after_ms=" << afterMs
                  << " margin_px=" << frustumMarginPx
                  << std::endl;
    }

    return depth;
}

void LidarVisualPreprocessor::Run()
{
    // LVI_C2C5B_LIO_READY: warmup starts only after the formal map commit.
    double firstRegisteredScanStamp=std::numeric_limits<double>::quiet_NaN();
    uint64_t observedReadyEpoch=0;
    while(true)
    {
        InputPacket in;
        std::deque<RegisteredScan> clouds; // SWMAP_V1
        cv::Mat K,D,Rcl,tcl;
        int stride=2;
        double minZ=.3,maxZ=30.;
        bool configured=false,hasInput=false,mapEnabled=false;
        size_t mapMaxPoints=120000;
        int frustumMargin=30;
        bool c2c5bEnabled=false,c2c5bTracking=false,c2c5bReady=false;
        bool c2c5bDenseRequested=false,c2c5bWorldInvalid=false;
        double c2c5bReadyStamp=0.0;
        uint64_t c2c5bEpoch=0;
        AsyncDepthRequest asyncRequest;
        bool asyncRequested=false;

        // C1.1: wait for a real multi-frame FAST-LIO local map.
        // SWMAP_V1: one-second image-time window, at least 5 stamped scans.
        constexpr double kWindowSec=5.0;
        constexpr double kRetentionSec=7.0; // tolerate delayed images
        constexpr size_t kMaxBufferedScans=100;
        // INIT6_ORB1000_OBS1_V1: >=6s elapsed; full ~5s history.
        constexpr uint64_t kInitMinMapClouds = 45;
        constexpr double kInitWaitSec=6.0;
        constexpr double kInitMinWindowSpanSec=4.7;
        {
            std::unique_lock<std::mutex> lock(mMutex);
            mCvInput.wait(lock,[this]{
                return mbStop||mbHasInput||!mPendingRegisteredClouds.empty()||mC2C5B2HasRequest;
            });
            if(mbStop&&!mbHasInput&&mPendingRegisteredClouds.empty()&&!mC2C5B2HasRequest) break;

            clouds.swap(mPendingRegisteredClouds);
            if(mbHasInput)
            {
                in=std::move(mLatestInput);
                mbHasInput=false;
                hasInput=true;
            }

            configured=mbConfigured;
            K=mK.clone();
            D=mD.clone();
            Rcl=mRcl.clone();
            tcl=mtcl.clone();
            stride=mStride;
            minZ=mMinZ;
            maxZ=mMaxZ;
            mapEnabled=mbMapFusionEnabled;
            mapMaxPoints=mMapMaxPoints;
            frustumMargin=mFrustumMarginPx;
            c2c5bEnabled=mC2C5BEnabled;
            c2c5bTracking=mbC2C5BTracking;
            c2c5bReady=mbC2C5BLioReady;
            c2c5bWorldInvalid=mbC2C5BWorldInvalid;
            c2c5bReadyStamp=mC2C5BReadyStamp;
            c2c5bEpoch=mC2C5BReadyEpoch;
            if(mC2C5B2HasRequest){
                asyncRequest=mC2C5B2Request;
                asyncRequested=true;
                mC2C5B2HasRequest=false;
            }
            if(hasInput && mbC2C5BRequestDense){
                c2c5bDenseRequested=true;
                mbC2C5BRequestDense=false;
            }
        }
        if(c2c5bEnabled && c2c5bEpoch!=observedReadyEpoch){
            // Worker-owned scan window is never touched by the ROS callback.
            mScanWindow.clear();
            firstRegisteredScanStamp=std::numeric_limits<double>::quiet_NaN();
            observedReadyEpoch=c2c5bEpoch;
            std::cout<<"[C2C5B-WARMUP-RESET] epoch="<<observedReadyEpoch<<std::endl;
        }

        // Safety: a new LiDAR world cannot share old Atlas MapPoints.
        if(c2c5bEnabled && c2c5bWorldInvalid)continue;

        // C2C5C unified-buffer remote mode. The LiDAR node alone owns the
        // local exposure scans. Tracking-OK ordinary frames carry no depth;
        // recovery can still query depth but does not create ordinary-frame MPs.
        if(mRemoteDenseEnabled){
            constexpr double depthWarmup=0.0; // No accumulated-depth warmup.
            if(asyncRequested && c2c5bTracking && c2c5bReady && mapEnabled){
                AsyncDepthJob job;
                job.request=asyncRequest;job.K=K;job.D=D;
                job.marginPx=frustumMargin;job.minZ=minZ;
                job.maxZ=maxZ;job.epoch=c2c5bEpoch;
                if(asyncRequest.stamp>=c2c5bReadyStamp+depthWarmup){
                    std::lock_guard<std::mutex> lk(mAsyncMutex);
                    if(!mHasAsyncJob){mAsyncJob=std::move(job);
                        mHasAsyncJob=true;mAsyncCv.notify_one();}
                    else ++mAsyncRejected;
                }
            }
            if(!hasInput || !configured || in.image.empty())continue;
            if(!c2c5bReady||c2c5bWorldInvalid)continue;
            if(!c2c5bTracking && in.timestamp<c2c5bReadyStamp+depthWarmup)continue;
            LidarVisualFrame out;
            out.image=std::move(in.image);out.timestamp=in.timestamp;
            out.sequence=in.sequence;
            if(!in.personMask.empty()){
                cv::Mat person;
                if(in.personMask.type()==CV_8UC1)person=in.personMask;
                else in.personMask.convertTo(person,CV_8UC1);
                cv::threshold(person,person,127,255,cv::THRESH_BINARY);
                cv::bitwise_not(person,out.allowedMask);
            }
            if(!c2c5bTracking){
                cv::Mat Rwc,twc;int mode=0;
                double before=-1,after=-1;
                bool valid=false; lvi_depth::LviDenseQueryFn callback;
                {
                    std::unique_lock<std::mutex> lk(mMutex);
                    valid=PoseAtLocked(in.timestamp,Rwc,twc,mode,before,after);
                    if(!valid||mode==3){
                        mCvPose.wait_for(lk,std::chrono::milliseconds(400),[this,&in]{
                            return mbStop||mbC2C5BWorldInvalid||
                              (!mPoseBuffer.empty()&&mPoseBuffer.back().timestamp>=in.timestamp);
                        });
                        valid=PoseAtLocked(in.timestamp,Rwc,twc,mode,before,after);
                    }
                    callback=mRemoteDenseQuery;
                    valid=valid && (mode==1||mode==2) && !mbC2C5BWorldInvalid;
                }
                if(!valid||!callback)continue;
                lvi_depth::LviDenseQuery q;
                q.id=in.sequence;q.stamp=in.timestamp;q.readyStamp=c2c5bReadyStamp;
                q.width=out.image.cols;q.height=out.image.rows;
                q.margin=frustumMargin;q.minZ=minZ;q.maxZ=maxZ;
                q.K=K;q.D=D;q.Rwc=Rwc;q.twc=twc;
                lvi_depth::LviDenseReply reply;
                if(!callback(q,reply)||reply.pixels==0)continue;
                out.sparseDepth=std::move(reply.depth);
                out.sparseSourceWorld=std::move(reply.sourceWorld);
                out.lioRwc=Rwc.clone();out.lioTwc=twc.clone();
                out.hasLioPose=true;out.lioPoseMode=mode;
                out.lioBeforeMs=before;out.lioAfterMs=after;
                std::cout<<"[C2C5C-REMOTE-INIT] seq="<<in.sequence
                         <<" scans="<<reply.scans<<" pixels="<<reply.pixels
                         <<" world_epoch="<<reply.epoch<<std::endl;
            }else if((in.sequence%100)==0){
                std::cout<<"[C2C5C-REMOTE-TRACK] seq="<<in.sequence
                         <<" depth=0 local_clouds=0 pose_wait=0"<<std::endl;
            }
            {
                std::lock_guard<std::mutex> lk(mMutex);
                if(mbHasOutput)++mnDroppedOutput;
                mLatestOutput=std::move(out);mbHasOutput=true;++mnProcessed;
            }
            mCvOutput.notify_one();
            continue;
        }

        // SWMAP_V1: keep a bounded ordered buffer of stamped registered scans.
        // All points are already in the FAST-LIO world frame (camera_init).
        if(mapEnabled)
        {
            for(auto &c:clouds)
            {
                if(!std::isfinite(c.timestamp) || !c.points || c.points->empty()) continue;
                if(c2c5bEnabled && (!c2c5bReady ||
                   c.timestamp+1e-6<c2c5bReadyStamp)) continue;
                if(!std::isfinite(firstRegisteredScanStamp))
                    firstRegisteredScanStamp=c.timestamp;
                auto pos=std::upper_bound(
                    mScanWindow.begin(),mScanWindow.end(),c.timestamp,
                    [](double t,const RegisteredScan &s){return t<s.timestamp;});
                mScanWindow.insert(pos,std::move(c));
                ++mnMapCloudsIngested; // count actual scans, not repeated map rebuilds
            }
            if(!mScanWindow.empty())
            {
                const double newest=mScanWindow.back().timestamp;
                while(!mScanWindow.empty() &&
                      mScanWindow.front().timestamp<newest-kRetentionSec)
                    mScanWindow.pop_front();
            }
            while(mScanWindow.size()>kMaxBufferedScans)
                mScanWindow.pop_front();
        }

        // C2C5B2 shadow: snapshot pointers in the ingestion thread, then
        // perform all 600k-point copying, pose waiting and projection in a
        // separate worker. This NEVER produces a second Tracking frame.
        if(asyncRequested && c2c5bEnabled && c2c5bTracking &&
           c2c5bReady && !c2c5bWorldInvalid && mapEnabled){
            AsyncDepthJob job;
            job.request=asyncRequest;job.K=K;job.D=D;
            job.maxPoints=mapMaxPoints;job.marginPx=frustumMargin;
            job.minZ=minZ;job.maxZ=maxZ;job.epoch=c2c5bEpoch;
            job.snapshotStart=std::chrono::duration<double>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            size_t scans=0;double oldest=0,newest=0;
            for(auto it=mScanWindow.rbegin();it!=mScanWindow.rend();++it){
                if(it->timestamp>asyncRequest.stamp+1e-6)continue;
                if(it->timestamp<asyncRequest.stamp-kWindowSec)break;
                if(scans++==0)newest=it->timestamp;
                oldest=it->timestamp;
                job.scanData.push_back(it->points);
            }
            const bool enough=scans>=42 && newest-oldest>=4.60 &&
                asyncRequest.stamp-c2c5bReadyStamp>=5.0;
            if(enough){
                std::lock_guard<std::mutex> lk(mAsyncMutex);
                if(!mHasAsyncJob){
                    mAsyncJob=std::move(job);mHasAsyncJob=true;
                    mAsyncCv.notify_one();
                }else ++mAsyncRejected;
            }else if((asyncRequest.seq%20)==0){
                std::cout<<"[C2C5B2-ASYNC-SKIP] seq="<<asyncRequest.seq
                         <<" scans="<<scans<<" span_s="<<(newest-oldest)
                         <<" since_ready_s="
                         <<(asyncRequest.stamp-c2c5bReadyStamp)<<std::endl;
            }
        }

        if(!hasInput) continue;
        if(!configured||in.image.empty()) continue;

        // LVI_C2C5B_FAST_TRACK: during warmup, do NOT run ORB or rebuild
        // hundreds of thousands of points for every image. Only a 5s
        // acquired-time window of certified post-ready scans may unlock birth.
        if(c2c5bEnabled && mapEnabled && !c2c5bTracking){
            size_t eligible=0;double oldest=0,newest=0;
            for(auto it=mScanWindow.rbegin();it!=mScanWindow.rend();++it){
                if(it->timestamp>in.timestamp+1e-6)continue;
                if(it->timestamp<in.timestamp-kWindowSec)break;
                if(eligible==0)newest=it->timestamp;
                oldest=it->timestamp;++eligible;
            }
            const double elapsed=std::isfinite(firstRegisteredScanStamp)?
                newest-firstRegisteredScanStamp:0.0;
            const bool ready=c2c5bReady && eligible>=kInitMinMapClouds &&
                elapsed>=5.0 && newest-oldest>=kInitMinWindowSpanSec;
            if(!ready){
                if(in.sequence%50==0)
                    std::cout<<"[C2C5B-WARMUP] ready=0 epoch="<<c2c5bEpoch
                             <<" eligible_scans="<<eligible
                             <<" elapsed_s="<<elapsed<<std::endl;
                continue;
            }
        }

        // LVI_C2C5B_FAST_TRACK: ordinary frames do not need a registered
        // cloud, depth map, source-world image, or formal LiDAR pose.
        // One in N frames remains an authorized dense KF candidate, so the
        // existing KF/MP birth paths are preserved during this first pass.
        if(c2c5bEnabled && mapEnabled && c2c5bTracking &&
           !c2c5bDenseRequested){
            LidarVisualFrame fast;
            fast.image=std::move(in.image);
            fast.timestamp=in.timestamp;fast.sequence=in.sequence;
            if(!in.personMask.empty()){
                cv::Mat person;
                if(in.personMask.type()==CV_8UC1)person=in.personMask;
                else in.personMask.convertTo(person,CV_8UC1);
                cv::threshold(person,person,127,255,cv::THRESH_BINARY);
                cv::bitwise_not(person,fast.allowedMask);
            }
            // Empty sparseDepth deliberately triggers zero LiDAR association
            // without even visiting the ORB per-feature depth loop.
            {
                std::lock_guard<std::mutex> lock(mMutex);
                if(mbHasOutput)++mnDroppedOutput;
                mLatestOutput=std::move(fast);
                mbHasOutput=true;++mnProcessed;
            }
            mCvOutput.notify_one();
            if((in.sequence%50)==0)
                std::cout<<"[C2C5B-FAST] seq="<<in.sequence
                         <<" depth=0 pose_wait_ms=0 dense_copy=0"<<std::endl;
            continue;
        }

        if(c2c5bEnabled && c2c5bTracking && c2c5bDenseRequested)
            std::cout<<"[C2C5B-DENSE-CAND] seq="<<in.sequence
                     <<" reason=tracking_kf_candidate"<<std::endl;

        // SWMAP_V3_NO_VOXEL: copy valid points from stamped FAST-LIO scans
        // in [image_t - 5s, image_t]. Newest scans win only if the hard
        // point-count safety cap is reached. No 3D voxel hashing or merging.
        size_t mapCloudsSnapshot=0;
        size_t windowRawPoints=0;
        double newestEligibleStamp=std::numeric_limits<double>::quiet_NaN();
        double oldestEligibleStamp=std::numeric_limits<double>::quiet_NaN();
        bool capHit=false;
        size_t usedScans=0;
        size_t invalidPoints=0;
        std::vector<cv::Point3f> windowWorldPoints;
        if(mapEnabled)
        {
            for(auto it=mScanWindow.rbegin();it!=mScanWindow.rend();++it)
            {
                if(it->timestamp>in.timestamp+1e-6) continue;
                if(it->timestamp<in.timestamp-kWindowSec) break;
                if(mapCloudsSnapshot==0) newestEligibleStamp=it->timestamp;
                ++mapCloudsSnapshot;
                oldestEligibleStamp=it->timestamp;
                windowRawPoints+=it->points->size();
            }
            windowWorldPoints.reserve(std::min(windowRawPoints,mapMaxPoints));
            for(auto it=mScanWindow.rbegin();it!=mScanWindow.rend();++it)
            {
                if(it->timestamp>in.timestamp+1e-6) continue;
                if(it->timestamp<in.timestamp-kWindowSec) break;
                if(windowWorldPoints.size()>=mapMaxPoints)
                {
                    capHit=true;
                    break;
                }
                ++usedScans;
                for(const auto &p:*it->points)
                {
                    if(!std::isfinite(p.x)||!std::isfinite(p.y)||!std::isfinite(p.z))
                    {
                        ++invalidPoints;
                        continue;
                    }
                    if(windowWorldPoints.size()>=mapMaxPoints)
                    {
                        capHit=true;
                        break;
                    }
                    windowWorldPoints.push_back(p);
                }
                if(capHit) break;
            }
        }
        const size_t windowPointsSnapshot=windowWorldPoints.size();
        const double warmupSec=std::isfinite(firstRegisteredScanStamp)
            ? in.timestamp-firstRegisteredScanStamp : -1.0;
        const double windowSpanSec=std::isfinite(oldestEligibleStamp) &&
            std::isfinite(newestEligibleStamp)
            ? newestEligibleStamp-oldestEligibleStamp : 0.0;
        const bool mapHistoryReady=
            (mapCloudsSnapshot>=(c2c5bEnabled && c2c5bTracking ?
                                 42u : kInitMinMapClouds) &&
             windowPointsSnapshot>0 &&
             warmupSec>=(c2c5bEnabled?5.0:kInitWaitSec) &&
             windowSpanSec>=(c2c5bEnabled && c2c5bTracking ?
                           4.60 : kInitMinWindowSpanSec) &&
             (!c2c5bEnabled || c2c5bReady));
        if(mapEnabled && ((in.sequence%20)==0 || !mapHistoryReady))
        {
            const double ageMs=std::isfinite(newestEligibleStamp) ?
                1000.0*(in.timestamp-newestEligibleStamp) : -1.0;
            std::cout << "[LIO-SW] seq=" << in.sequence
                      << " mode=no_voxel voxel_disabled=1"
                      << " window_s=" << kWindowSec
                      << " buffered_scans=" << mScanWindow.size()
                      << " eligible_scans=" << mapCloudsSnapshot
                      << " used_scans=" << usedScans
                      << " input_points=" << windowRawPoints
                      << " window_points=" << windowPointsSnapshot
                      << " invalid_points=" << invalidPoints
                      << " point_cap=" << mapMaxPoints
                      << " newest_age_ms=" << ageMs
                      << " cap_hit=" << (capHit?1:0)
                      << " ready=" << (mapHistoryReady?1:0)
                      << std::endl;
        }

        LidarVisualFrame out;
        out.image=std::move(in.image);
        out.timestamp=in.timestamp;
        out.sequence=in.sequence;

        if(!in.personMask.empty())
        {
            cv::Mat person;
            if(in.personMask.type()==CV_8UC1) person=in.personMask;
            else in.personMask.convertTo(person,CV_8UC1);
            cv::threshold(person,person,127,255,cv::THRESH_BINARY);
            cv::bitwise_not(person,out.allowedMask);
        }

        const bool printDiag=((out.sequence%30)==0);
        bool usedMap=false;
        int poseMode=0;
        double beforeMs=-1.0,afterMs=-1.0;
        cv::Mat Rwc,twc;
        bool havePose=false;

        // TIME_SYNC_P1_FUTURE_POSE_WAIT
        // Resolve the FAST-LIO camera pose at the image exposure timestamp.
        // If the image is newer than the latest received pose, do not
        // immediately commit to a long extrapolation. Wait briefly for the
        // next FAST-LIO pose so that PoseAtLocked() can interpolate between
        // the poses before/after the image timestamp (mode=2). Extrapolation
        // remains only a bounded fallback when the future pose does not arrive.
        if(mapEnabled)
        {
            // TIME_SYNC_P1_1_WAIT80: runtime logs showed the next FAST-LIO pose
            // usually arrives about 55-65 ms after the image callback. 80 ms is
            // only a maximum wait; mCvPose wakes this thread immediately when
            // a pose with timestamp >= image timestamp is received.
            // During birth (bootstrap / periodic dense KF candidate), we
            // may wait for the *formal* bracket; never accept preview as birth.
            // Ordinary tracking bypasses this entire block above.
            constexpr double kLegacyPoseWaitMs=80.0;
            const double kFuturePoseWaitMs = c2c5bEnabled?400.0:kLegacyPoseWaitMs;
            bool poseWaitAttempted=false;
            bool poseBracketedAfterWait=false;
            double gapBeforeWaitMs=-1.0;
            double poseWaitWallMs=0.0;

            {
                std::unique_lock<std::mutex> lock(mMutex);

                havePose=PoseAtLocked(
                    in.timestamp,Rwc,twc,poseMode,beforeMs,afterMs);

                const bool poseBufferEmpty=mPoseBuffer.empty();
                const bool imageAheadOfLatest =
                    !poseBufferEmpty &&
                    in.timestamp > mPoseBuffer.back().timestamp + 1e-6;

                // mode=3 means PoseAtLocked() had to extrapolate because no
                // future pose had arrived yet. Prefer a short wait + interpolation.
                const bool shouldWaitForFuturePose =
                    poseBufferEmpty || imageAheadOfLatest || poseMode==3;

                if(shouldWaitForFuturePose && !mbStop)
                {
                    poseWaitAttempted=true;
                    if(!mPoseBuffer.empty())
                        gapBeforeWaitMs=(in.timestamp-mPoseBuffer.back().timestamp)*1000.0;

                    const auto waitStart=std::chrono::steady_clock::now();
                    mCvPose.wait_for(
                        lock,
                        std::chrono::duration<double,std::milli>(kFuturePoseWaitMs),
                        [this,&in]{
                            return mbStop ||
                                (!mPoseBuffer.empty() &&
                                 mPoseBuffer.back().timestamp >= in.timestamp);
                        });
                    const auto waitEnd=std::chrono::steady_clock::now();
                    poseWaitWallMs=std::chrono::duration<double,std::milli>(
                        waitEnd-waitStart).count();

                    if(!mbStop)
                    {
                        poseBracketedAfterWait =
                            !mPoseBuffer.empty() &&
                            mPoseBuffer.back().timestamp >= in.timestamp;

                        Rwc.release();
                        twc.release();
                        poseMode=0;
                        beforeMs=afterMs=-1.0;
                        havePose=PoseAtLocked(
                            in.timestamp,Rwc,twc,poseMode,beforeMs,afterMs);
                    }
                    else
                    {
                        havePose=false;
                    }
                }
            }

            if(poseWaitAttempted)
            {
                std::cout << "[LIO-POSE-WAIT]"
                          << " seq=" << out.sequence
                          << " target=" << in.timestamp
                          << " gap_before_wait_ms=" << gapBeforeWaitMs
                          << " wait_wall_ms=" << poseWaitWallMs
                          << " bracketed=" << (poseBracketedAfterWait?1:0)
                          << " have_pose=" << (havePose?1:0)
                          << " final_mode=" << poseMode
                          << " before_ms=" << beforeMs
                          << " after_ms=" << afterMs
                          << std::endl;
            }

            if(havePose)
            {
                out.lioRwc=Rwc.clone();
                out.lioTwc=twc.clone();
                out.hasLioPose=true;
                out.lioPoseMode=poseMode;
                out.lioBeforeMs=beforeMs;
                out.lioAfterMs=afterMs;
            }
        }

        if(mapEnabled && mapHistoryReady && !windowWorldPoints.empty() && havePose)
        {
            out.sparseDepth=MakeMapSparseDepth(
                windowWorldPoints,out.image.cols,out.image.rows,K,D,Rwc,twc,
                minZ,maxZ,frustumMargin,
                poseMode,beforeMs,afterMs,printDiag,&out.sparseSourceWorld);
            usedMap=true;
        }

        if(!usedMap)
        {
            if(mapEnabled)
            {
                // Strict C1.1 policy: while local-map mode is enabled,
                // never seed initialization from only the current raw scan.
                out.sparseDepth = cv::Mat(
                    out.image.rows, out.image.cols, CV_32FC1,
                    cv::Scalar(std::numeric_limits<float>::quiet_NaN()));
            }
            else
            {
                out.sparseDepth=MakeSparseDepth(
                    in.lidarPoints,out.image.cols,out.image.rows,
                    K,D,Rcl,tcl,stride,minZ,maxZ,printDiag);
            }
        }

        static bool sInitMapReadyReported=false;
        const bool reportInitMap =
            mapEnabled &&
            (!mapHistoryReady || !sInitMapReadyReported || printDiag);

        size_t projectedPixels=0;
        if(reportInitMap && usedMap && !out.sparseDepth.empty())
        {
            for(int r=0;r<out.sparseDepth.rows;++r)
            {
                const float* row=out.sparseDepth.ptr<float>(r);
                for(int col=0;col<out.sparseDepth.cols;++col)
                {
                    if(std::isfinite(row[col]) && row[col]>0.0f)
                        ++projectedPixels;
                }
            }
        }

        if(reportInitMap)
        {
            const char* reason =
                !mapHistoryReady ? "warming_up" :
                (!havePose ? "pose_unavailable" :
                 (usedMap ? "ready" : "map_unavailable"));

            std::cout << "[LIO-INIT-MAP]"
                      << " seq=" << out.sequence
                      << " clouds_ingested=" << mapCloudsSnapshot
                      << " min_clouds=" << (c2c5bEnabled && c2c5bTracking ? 42u : kInitMinMapClouds)
                      << " warmup_s=" << warmupSec
                      << " min_warmup_s=" << kInitWaitSec
                      << " window_span_s=" << windowSpanSec
                      << " min_window_span_s=" << (c2c5bEnabled && c2c5bTracking ? 4.60 : kInitMinWindowSpanSec)
                      << " window_points=" << windowPointsSnapshot
                      << " ready=" << (mapHistoryReady?1:0)
                      << " have_pose=" << (havePose?1:0)
                      << " used_map=" << (usedMap?1:0)
                      << " projected_pixels=" << projectedPixels
                      << " pose_mode=" << poseMode
                      << " reason=" << reason
                      << std::endl;
        }

        if(mapHistoryReady && usedMap)
            sInitMapReadyReported=true;

        {
            std::lock_guard<std::mutex> lock(mMutex);
            if(mbHasOutput) ++mnDroppedOutput;
            mLatestOutput=std::move(out);
            mbHasOutput=true;
            ++mnProcessed;
        }
        mCvOutput.notify_one();
    }
}

} // namespace ORB_SLAM3
