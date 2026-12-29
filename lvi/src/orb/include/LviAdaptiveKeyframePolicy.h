#ifndef LVI_ADAPTIVE_KEYFRAME_POLICY_H
#define LVI_ADAPTIVE_KEYFRAME_POLICY_H
#include <cmath>

// Pure exposure-time policy. It never authorizes map writes or supplies a pose.
namespace ORB_SLAM3 {
struct LviAdaptiveKfParameters {
    double regularSeconds=0.5;
    double bootstrapSeconds=0.25;
    double earlySeconds=0.2;
    double retrySeconds=0.1;
    double closeDepthMeters=5.0;
    double referenceRatio=0.75;
};

struct LviAdaptiveKfInput {
    bool trackingOk=false;
    bool frameReady=false;
    bool frameForward=false;
    bool mapperReady=false;
    bool pending=false;
    bool bootstrap=false;
    bool haveAttempt=false;
    double elapsedSeconds=0.0;
    double attemptElapsedSeconds=0.0;
    int matchedHistory=0;
    int referenceHistory=0;
    int trackedClose=0;
    int unassociatedOrb=0;
};

struct LviAdaptiveKfResult {
    bool due=false;
    bool weak=false;
    bool closeProbe=false;
    bool regular=false;
    bool bootstrap=false;
    const char* reason="not_evaluated";
};

inline LviAdaptiveKfResult DecideLviAdaptiveKeyframe(
    const LviAdaptiveKfInput& in,const LviAdaptiveKfParameters& p)
{
    LviAdaptiveKfResult r;
    const double tolerance=1e-6;
    if(!std::isfinite(in.elapsedSeconds) ||
       (in.haveAttempt && (!std::isfinite(in.attemptElapsedSeconds) ||
                           in.attemptElapsedSeconds<0.0))){
        r.reason="invalid_exposure_interval";return r;
    }
    r.weak=in.referenceHistory>0 && in.matchedHistory>15 &&
           in.matchedHistory<p.referenceRatio*in.referenceHistory;
    // This is ONLY a depth-request hint. Unassociated ORBs have no known depth
    // on ordinary frames; a pure close-point request must pass a second check.
    r.closeProbe=in.trackedClose<100 && in.unassociatedOrb>70;
    r.bootstrap=in.bootstrap && in.elapsedSeconds+tolerance>=p.bootstrapSeconds;
    r.regular=!in.bootstrap && in.elapsedSeconds+tolerance>=p.regularSeconds;
    if(!in.trackingOk){r.reason="tracking_not_ok";return r;}
    if(!in.frameReady){r.reason="frame_or_pose_unavailable";return r;}
    if(!in.frameForward || in.elapsedSeconds<=0){r.reason="not_after_last_kf";return r;}
    if(in.pending){r.reason="pending_depth_request";return r;}
    if(!in.mapperReady){r.reason="mapper_unavailable";return r;}
    if(in.haveAttempt && in.attemptElapsedSeconds+tolerance<p.retrySeconds){
        r.reason="retry_interval";return r;
    }
    if(in.bootstrap){
        r.due=r.bootstrap;r.reason=r.due?"bootstrap_time":"bootstrap_interval";
        return r;
    }
    if(r.regular){r.due=true;r.reason="regular_time";return r;}
    if(in.elapsedSeconds+tolerance<p.earlySeconds){r.reason="early_interval";return r;}
    if(r.weak){r.due=true;r.reason=r.closeProbe?"weak_and_close_probe":"weak_history";return r;}
    if(r.closeProbe){r.due=true;r.reason="close_probe";return r;}
    r.reason="tracking_healthy_wait_time";
    return r;
}

inline bool LviAdaptiveKfCommitSupport(int uniquePosteriorHistory,int safeSeeds)
{
    return uniquePosteriorHistory>=15 || safeSeeds>=15;
}
inline bool LviAdaptiveKfCloseSupport(int posteriorTrackedClose,int safeUntrackedClose)
{
    return posteriorTrackedClose<100 && safeUntrackedClose>70;
}
} // namespace ORB_SLAM3
#endif
