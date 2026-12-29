#include "ORBmatcher.h"
#include "JointMap.h"
#include "Tracking.h"
#include "C2C5B2BDeferred.h"
#include "LviBaExport.h"
#include "LviGuidedDepth.h"
#include "LviStereoDepth.h"
#include "LidarVisualPreprocessor.h"
#include "GeometricCamera.h"
#include <set>
#include <thread>
namespace ORB_SLAM3 {
namespace {
const LviAdaptiveKfParameters& AdaptiveKfParameters()
{
    static const LviAdaptiveKfParameters parameters=[](){
        LviAdaptiveKfParameters p;
        const auto read=[](const char* name,double fallback,double low,double high){
            const char* text=std::getenv(name);
            if(!text || !*text)return fallback;
            char* end=nullptr;
            const double value=std::strtod(text,&end);
            return end && *end=='\0' && std::isfinite(value) && value>=low && value<=high
                ? value:fallback;
        };
        p.regularSeconds=read("LVI_KF_REGULAR_S",0.5,0.1,5.0);
        p.bootstrapSeconds=read("LVI_KF_BOOTSTRAP_S",0.25,0.1,5.0);
        p.earlySeconds=read("LVI_KF_EARLY_MIN_S",0.2,0.1,5.0);
        p.retrySeconds=read("LVI_KF_RETRY_S",0.1,0.01,2.0);
        p.closeDepthMeters=read("LVI_KF_CLOSE_DEPTH_M",5.0,0.3,30.0);
        p.referenceRatio=read("LVI_KF_REF_RATIO",0.75,0.1,1.0);
        return p;
    }();
    return parameters;
}
}
bool Tracking::C2C5BDenseCandidateDue(unsigned minFrameGap)
{
    if(!AdaptiveLviKeyframesEnabled())
        return mState==OK && mpLastKeyFrame &&
               mCurrentFrame.mnId>=mnLastKeyFrameId+minFrameGap;
    const auto& parameters=AdaptiveKfParameters();
    static bool reported=false;
    if(!reported){
        std::cout<<"[LVI-ADAPTIVE-KF-CONFIG] enabled=1 clock=exposure"
                 <<" regular_s="<<parameters.regularSeconds
                 <<" bootstrap_s="<<parameters.bootstrapSeconds
                 <<" early_min_s="<<parameters.earlySeconds
                 <<" retry_s="<<parameters.retrySeconds
                 <<" close_m="<<parameters.closeDepthMeters
                 <<" reference_ratio="<<parameters.referenceRatio
                 <<" legacy_frame_gate=ignored"<<std::endl;
        reported=true;
    }
    AdaptiveKfDecision d;
    d.frame=mCurrentFrame.mnId;d.stamp=mCurrentFrame.mTimeStamp;
    auto* map=mpAtlas->GetCurrentMap();
    std::unique_lock<std::mutex> mapLock;
    if(map)mapLock=std::unique_lock<std::mutex>(map->mMutexMapUpdate);
    if(mpAdaptiveKfAttemptMap!=map){
        mpAdaptiveKfAttemptMap=map;mAdaptiveKfLastAttemptStamp=-1.0;
    }
    auto& in=d.input;
    in.trackingOk=mState==OK && !mbOnlyTracking;
    const auto lineQuality=map?joint::support(map->GetId(),std::llround(d.stamp*1e9)):joint::LineSupport{};
    in.frameReady=map && mpLastKeyFrame && mpLastKeyFrame->GetMap()==map &&
                  !mpLastKeyFrame->isBad() && mCurrentFrame.isSet() &&
                  (mCurrentFrame.N>=50 || (lineQuality.matches>=8 && lineQuality.cells>=3 && lineQuality.directions>=2)) && HasLioProjectionPreview();
    in.pending=mbC2C5B2BPending;
    in.mapperReady=!mpLocalMapper->isStopped() && !mpLocalMapper->stopRequested() &&
                   !mpLocalMapper->IsInitializing() &&
                   (mpLocalMapper->AcceptKeyFrames() || mpLocalMapper->KeyframesInQueue()<3);
    in.haveAttempt=mAdaptiveKfLastAttemptStamp>=0.0;
    in.attemptElapsedSeconds=in.haveAttempt?d.stamp-mAdaptiveKfLastAttemptStamp:0.0;
    if(map)d.mapId=map->GetId();
    if(mpLastKeyFrame){
        d.lastKfId=mpLastKeyFrame->mnId;d.lastKfFrame=mnLastKeyFrameId;
        d.lastKfStamp=mpLastKeyFrame->mTimeStamp;
        in.elapsedSeconds=d.stamp-d.lastKfStamp;
        in.frameForward=mCurrentFrame.mnId>mnLastKeyFrameId;
        // Custom MONOCULAR does not run ORB's native IMU initialization. The
        // first seed KF alone is the bootstrap phase; the second ends it.
        in.bootstrap=mpLastKeyFrame->mPrevKF==nullptr;
        KeyFrame* reference=mpReferenceKF;
        if(!reference || reference->isBad() || reference->GetMap()!=map)
            reference=mpLastKeyFrame;
        if(reference && !reference->isBad() && reference->GetMap()==map){
            // Native NeedNewKeyFrame uses mature reference MPs: newborn obs1
            // seeds must not inflate the weak-tracking denominator. The current
            // frame numerator below still counts any historical MP with obs>0.
            const int referenceMinObs=mpAtlas->KeyFramesInMap()<=2?2:3;
            in.referenceHistory=reference->TrackedMapPoints(referenceMinObs);
        }
    }
    std::set<unsigned long> historical;
    if(in.frameReady){
        const auto Tcw=mCurrentFrame.GetPose();
        for(size_t i=0;i<mCurrentFrame.mvpMapPoints.size();++i){
            MapPoint* point=mCurrentFrame.mvpMapPoints[i];
            const bool outlier=i<mCurrentFrame.mvbOutlier.size() && mCurrentFrame.mvbOutlier[i];
            const bool associated=point && !outlier && !point->isBad() &&
                                  point->GetMap()==map && point->Observations()>=1;
            if(!associated){
                if(!outlier)++in.unassociatedOrb;
                continue;
            }
            if(!historical.insert(point->mnId).second)continue;
            ++in.matchedHistory;
            const Eigen::Vector3f local=Tcw*point->GetWorldPos();
            if(local.allFinite() && local.z()>=0.30f && local.z()<parameters.closeDepthMeters)
                ++in.trackedClose;
        }
    }
    d.result=DecideLviAdaptiveKeyframe(in,parameters);
    const auto decisionStamp=std::llround(d.stamp*1e9);
    int matchedLines=map?joint::completedLineMatches(map->GetId(),decisionStamp):-1;
    if(map && matchedLines<0 &&
       std::string(ApplyPointFirstEarlyGate(d.result,in.matchedHistory,-1).reason)=="line_result_pending") {
        const auto mapId=map->GetId();
        mapLock.unlock();
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::milliseconds(100);
        do {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            matchedLines=joint::completedLineMatches(mapId,decisionStamp);
        } while(matchedLines<0 && std::chrono::steady_clock::now()<deadline);
        mapLock.lock();
    }
    d.result=ApplyPointFirstEarlyGate(d.result,in.matchedHistory,matchedLines);
    if(!mpLastKeyFrame)d.result.reason="no_seed_keyframe";
    if(mbOnlyTracking)d.result.reason="only_tracking";
    mAdaptiveKfDecision=d;
    if(matchedLines>=0)joint::count(decisionStamp,true,"kf_decision_support",matchedLines);
    LogAdaptiveKf("decision",d,0,d.result.reason,d.result.due);
    return d.result.due;
}
}
