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
namespace ORB_SLAM3 {
enum LidarDepthAssocMode
{
    LIDAR_ASSOC_NONE = 0,
    LIDAR_ASSOC_EXACT = 1,
    LIDAR_ASSOC_IDW_TWO = 2,
    LIDAR_ASSOC_IDW_MULTI = 3,
    LIDAR_ASSOC_NEAREST_ONE = 4,
    LIDAR_ASSOC_REJECT_SPAN = 5,
    LIDAR_ASSOC_REJECT_SINGLE_FAR = 6
};;
static bool LidarDepthHierarchical(
    const cv::Mat &d,
    const cv::Point2f &p,
    float &z,
    int radius=2,
    float maxSpan=0.35f,
    float singleMaxDistPx=2.0f,
    int *modeOut=nullptr,
    int *neighborsOut=nullptr,
    float *nearestDistOut=nullptr,
    float *spanOut=nullptr,
    const cv::Mat *sourceWorld=nullptr,
    cv::Point3f *sourcePwOut=nullptr)
{
    if(modeOut) *modeOut=LIDAR_ASSOC_NONE;
    if(neighborsOut) *neighborsOut=0;
    if(nearestDistOut)
        *nearestDistOut=std::numeric_limits<float>::infinity();
    if(spanOut) *spanOut=0.0f;

    // LIDAR_DEPTH_GEOM_DIAG_V1
    const float diagNaN=std::numeric_limits<float>::quiet_NaN();
    if(sourcePwOut) *sourcePwOut=cv::Point3f(diagNaN,diagNaN,diagNaN);
    const bool sourceOk =
        sourceWorld && !sourceWorld->empty() &&
        sourceWorld->type()==CV_32FC3 &&
        sourceWorld->size()==d.size();

    if(d.empty() || d.type()!=CV_32FC1)
        return false;

    const int cx=(int)std::lround(p.x);
    const int cy=(int)std::lround(p.y);

    int n=0;
    double sw=0.0;
    double sz=0.0;

    // LIDAR_DEPTH_GEOM_DIAG_V1: same weights as the depth association.
    double sourceSw=0.0,sourceSx=0.0,sourceSy=0.0,sourceSz=0.0;
    bool nearestSourceValid=false;
    cv::Point3f nearestSourcePw(diagNaN,diagNaN,diagNaN);

    float zmin=std::numeric_limits<float>::infinity();
    float zmax=-std::numeric_limits<float>::infinity();

    float nearestZ=std::numeric_limits<float>::quiet_NaN();
    float nearestD2=std::numeric_limits<float>::infinity();

    for(int dy=-radius;dy<=radius;++dy)
    {
        for(int dx=-radius;dx<=radius;++dx)
        {
            const int u=cx+dx;
            const int v=cy+dy;

            if(u<0 || u>=d.cols || v<0 || v>=d.rows)
                continue;

            const float q=d.at<float>(v,u);
            if(!std::isfinite(q) || q<=0.0f)
                continue;

            bool sourceValid=false;
            cv::Point3f sourcePw(diagNaN,diagNaN,diagNaN);
            if(sourceOk)
            {
                const cv::Vec3f swp=sourceWorld->at<cv::Vec3f>(v,u);
                sourceValid=std::isfinite(swp[0])&&
                            std::isfinite(swp[1])&&
                            std::isfinite(swp[2]);
                if(sourceValid)
                    sourcePw=cv::Point3f(swp[0],swp[1],swp[2]);
            }

            const float d2=(float)(dx*dx+dy*dy);

            // Level 1: exact LiDAR pixel hit.
            if(d2<1e-6f)
            {
                z=q;
                if(modeOut) *modeOut=LIDAR_ASSOC_EXACT;
                if(neighborsOut) *neighborsOut=1;
                if(nearestDistOut) *nearestDistOut=0.0f;
                if(spanOut) *spanOut=0.0f;
                if(sourcePwOut && sourceValid) *sourcePwOut=sourcePw;
                return true;
            }

            if(d2<nearestD2)
            {
                nearestD2=d2;
                nearestZ=q;
                nearestSourceValid=sourceValid;
                if(sourceValid) nearestSourcePw=sourcePw;
            }

            const double w=1.0/(d2+1e-3);
            sw+=w;
            sz+=w*q;
            if(sourceValid)
            {
                sourceSw+=w;
                sourceSx+=w*sourcePw.x;
                sourceSy+=w*sourcePw.y;
                sourceSz+=w*sourcePw.z;
            }

            zmin=std::min(zmin,q);
            zmax=std::max(zmax,q);
            ++n;
        }
    }

    if(neighborsOut) *neighborsOut=n;

    if(n==0)
        return false;

    const float nearestDist=std::sqrt(nearestD2);
    if(nearestDistOut) *nearestDistOut=nearestDist;

    const float span=zmax-zmin;
    if(spanOut) *spanOut=span;

    // Level 2/3: at least two points.
    // Only interpolate when neighboring depths are consistent enough
    // to plausibly belong to the same local surface.
    if(n>=2)
    {
        if(span>maxSpan || sw<=0.0)
        {
            if(modeOut) *modeOut=LIDAR_ASSOC_REJECT_SPAN;
            return false;
        }

        z=(float)(sz/sw);
        if(!std::isfinite(z) || z<=0.0f)
            return false;

        if(modeOut)
            *modeOut=(n==2) ?
                LIDAR_ASSOC_IDW_TWO :
                LIDAR_ASSOC_IDW_MULTI;
        if(sourcePwOut && sourceSw>0.0)
            *sourcePwOut=cv::Point3f(
                (float)(sourceSx/sourceSw),
                (float)(sourceSy/sourceSw),
                (float)(sourceSz/sourceSw));
        return true;
    }

    // Level 4: only one sparse LiDAR point.
    // Keep a conservative nearest-neighbor fallback, but unlike the
    // legacy square r=5 rule require Euclidean distance <= 2 px.
    if(nearestDist<=singleMaxDistPx &&
       std::isfinite(nearestZ) && nearestZ>0.0f)
    {
        z=nearestZ;
        if(modeOut) *modeOut=LIDAR_ASSOC_NEAREST_ONE;
        if(sourcePwOut && nearestSourceValid) *sourcePwOut=nearestSourcePw;
        return true;
    }

    if(modeOut) *modeOut=LIDAR_ASSOC_REJECT_SINGLE_FAR;
    return false;
}
static bool LviEsikfOwnsPose()
{
    static const bool enabled=[]{
        const char* mode=std::getenv("LVI_ESIKF_ONLY_VISUAL_POSE");
        const char* world=std::getenv("LVI_UNIFIED_STRICT_WORLD");
        return mode && mode[0]=='1' && mode[1]=='\0' &&
               world && world[0]=='1' && world[1]=='\0';
    }();
    return enabled;
}
static bool LviV9BirthFromAuthoritativePose()
{
    static const bool enabled=[](){
        const char* v=std::getenv("LVI_V9_BIRTH_FROM_AUTH_POSE");
        return v && v[0]=='1' && v[1]=='\0';
    }();
    return enabled;
}
static bool LviV9FlagIsOne(const char* k)
{
    const char* v=std::getenv(k);
    return v && v[0]=='1' && v[1]=='\0';
}
static bool LviPosteriorInlier(GeometricCamera* camera,const Sophus::SE3f& Tcw,
                               const Eigen::Vector3f& world,const cv::KeyPoint& key,float variance)
{
    const Eigen::Vector3f local=Tcw*world;
    if(!local.allFinite() || local.z()<=0.f)return false;
    const Eigen::Vector2f error=camera->project(local)-Eigen::Vector2f(key.pt.x,key.pt.y);
    return error.squaredNorm()<=5.991f*variance;
}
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
    const int matchedLines=map?joint::completedLineMatches(map->GetId(),decisionStamp):-1;
    d.result=ApplyPointFirstEarlyGate(d.result,in.matchedHistory,matchedLines);
    if(!mpLastKeyFrame)d.result.reason="no_seed_keyframe";
    if(mbOnlyTracking)d.result.reason="only_tracking";
    mAdaptiveKfDecision=d;
    if(matchedLines>=0)joint::count(decisionStamp,true,"kf_decision_support",matchedLines);
    LogAdaptiveKf("decision",d,0,d.result.reason,d.result.due);
    return d.result.due;
}
bool Tracking::CommitC2C5B2B(uint64_t seq,double stamp,
    const cv::Mat &depth,const cv::Mat &sourceWorld,
    const cv::Mat &Rwc,const cv::Mat &twc,int poseMode)
{
    const bool adaptive=mbC2C5B2BAdaptive;
    const auto& parameters=AdaptiveKfParameters();
    // This method is called ONLY by System::LidarTrackingLoop, not the
    // background LiDAR depth thread. It never replaces the live mCurrentFrame.
    if(!mbC2C5B2BPending || (adaptive && !AdaptiveLviKeyframesEnabled()) ||
       seq!=mC2C5B2BSeq ||
       std::abs(stamp-mC2C5B2BStamp)>0.000001 || mState!=OK ||
       !LviV9BirthFromAuthoritativePose() ||
       !LviV9FlagIsOne("LVI_M0_HOLD_KF") ||
       !LviV9FlagIsOne("LVI_M0_USE_LIO") ||
       (poseMode!=1 && poseMode!=2) ||
       mpC2C5B2BMap!=mpAtlas->GetCurrentMap() ||
       mC2C5B2BFrame.mnId<=mnLastKeyFrameId ||
       depth.empty() || depth.type()!=CV_32FC1 ||
       sourceWorld.empty() || sourceWorld.type()!=CV_32FC3 ||
       sourceWorld.size()!=depth.size() ||
       Rwc.rows!=3 || Rwc.cols!=3 || twc.total()!=3){
        DropC2C5B2B("commit_auth_or_payload_rejected");return false;
    }
    cv::Mat R,t;Rwc.convertTo(R,CV_64F);
    twc.reshape(1,3).convertTo(t,CV_64F);
    Eigen::Matrix3f Er;
    for(int i=0;i<3;++i)for(int j=0;j<3;++j)
        Er(i,j)=(float)R.at<double>(i,j);
    Eigen::Vector3f Et((float)t.at<double>(0,0),
                        (float)t.at<double>(1,0),
                        (float)t.at<double>(2,0));
    if(!Et.allFinite() || (adaptive && !Er.allFinite())) {
        DropC2C5B2B("nonfinite_authoritative_pose");return false;
    }
    const Sophus::SE3f Twc(Er,Et);
    Frame snap=mC2C5B2BFrame;
    snap.SetPose(Twc.inverse());
    int posteriorHistory=0,posteriorTrackedClose=0;
    std::set<unsigned long> uniquePosteriorHistory;
    // Remove stale/outlier/unowned temporary MP references before KF copy.
    for(size_t i=0;i<snap.mvpMapPoints.size();++i){
        MapPoint* p=snap.mvpMapPoints[i];
        const bool out=(i<snap.mvbOutlier.size() && snap.mvbOutlier[i]);
        bool failedPosterior=false;
        if(LviEsikfOwnsPose() && p && !p->isBad() && i<snap.mvKeysUn.size()){
            const auto& key=snap.mvKeysUn[i];
            failedPosterior=!LviPosteriorInlier(snap.mpCamera,snap.GetPose(),p->GetWorldPos(),
                                               key,snap.mvLevelSigma2[key.octave]);
        }
        const bool wrongMap=adaptive && p && p->GetMap()!=mpAtlas->GetCurrentMap();
        if(out || failedPosterior || wrongMap ||
           (p && (p->isBad() || p->Observations()<1)))
            snap.mvpMapPoints[i]=static_cast<MapPoint*>(nullptr);
        if(adaptive && snap.mvpMapPoints[i]){
            // A historical-observation KF is safe only with distinct owned MP
            // IDs that pass the authenticated exposure-posterior reprojection.
            const bool validIndex=i<snap.mvKeysUn.size() &&
                snap.mvKeysUn[i].octave>=0 &&
                size_t(snap.mvKeysUn[i].octave)<snap.mvLevelSigma2.size();
            const bool verified=validIndex && LviEsikfOwnsPose() &&
                LviPosteriorInlier(snap.mpCamera,snap.GetPose(),p->GetWorldPos(),
                    snap.mvKeysUn[i],snap.mvLevelSigma2[snap.mvKeysUn[i].octave]);
            if(!verified || !uniquePosteriorHistory.insert(p->mnId).second){
                snap.mvpMapPoints[i]=static_cast<MapPoint*>(nullptr);
                if(i<snap.mvbOutlier.size())snap.mvbOutlier[i]=true;
                continue;
            }
            ++posteriorHistory;
            const Eigen::Vector3f local=snap.GetPose()*p->GetWorldPos();
            if(local.allFinite() && local.z()>=0.30f && local.z()<parameters.closeDepthMeters)
                ++posteriorTrackedClose;
        }
    }
    cv::Mat Kd;mK.convertTo(Kd,CV_64F);
    const double fx=Kd.at<double>(0,0),fy=Kd.at<double>(1,1);
    const double cx=Kd.at<double>(0,2),cy=Kd.at<double>(1,2);
    if(!(fx>0&&fy>0)) { DropC2C5B2B("invalid_intrinsics");return false; }
    std::unique_ptr<LviStereoDepth::Frame> stereo;
    if(LviStereoDepth::enabled())stereo.reset(new LviStereoDepth::Frame(std::llround(stamp*1e9),"keyframe"));
    std::unique_ptr<LviGuidedDepth::Completion> guided;
    if(!stereo && LviGuidedDepth::enabled())guided.reset(new LviGuidedDepth::Completion(mC2C5B2BFrame.imgLeft,depth,std::llround(stamp*1e9),"keyframe"));
    std::vector<C2C5B2BSeed> seeds;
    int trueUntrackedClose=0;
    const size_t n=std::min(snap.mvKeys.size(),snap.mvpMapPoints.size());
    std::vector<std::pair<float,float>> depthQuality;
    for(size_t i=0;i<n;++i){
        MapPoint *old=snap.mvpMapPoints[i];
        if(old)continue;
        if(i<snap.mvbOutlier.size() && snap.mvbOutlier[i])continue;
        float z=0.0f;int mode=0,neighbors=0;
        float nearest=0,span=0;
        const float nan=std::numeric_limits<float>::quiet_NaN();cv::Point3f source(nan,nan,nan);float stereoSigma=nan;
        const bool depthOk=stereo ? stereo->sample(snap.mvKeysUn[i].pt,z,stereoSigma) : guided ? guided->sample(snap.mvKeys[i].pt,z,&mode,&neighbors,&nearest,&span,&sourceWorld,&source) :
            LidarDepthHierarchical(depth,snap.mvKeys[i].pt,z,2,0.35f,2.0f,&mode,&neighbors,&nearest,&span,&sourceWorld,&source);
        if(!depthOk)continue;
        if(!std::isfinite(z)||z<0.30f||z>30.0f)continue;
        const cv::Point2f q=(i<snap.mvKeysUn.size()) ?
                             snap.mvKeysUn[i].pt:snap.mvKeys[i].pt;
        Eigen::Vector3f pc((float)((q.x-cx)/fx*z),
                           (float)((q.y-cy)/fy*z),z);
        Eigen::Vector3f pw=Twc*pc;
        if(!pw.allFinite())continue;
        // Fail closed if projected world geometry and backprojected ORB ray
        // disagree. This also prevents arbitrary image/depth substitutions.
        if(std::isfinite(source.x)&&std::isfinite(source.y)&&
           std::isfinite(source.z) &&
           (pw-Eigen::Vector3f(source.x,source.y,source.z)).norm()>0.20f)
            continue;
        // Count all safe close candidates, not just the first 180 births.
        if(adaptive && z<parameters.closeDepthMeters)++trueUntrackedClose;
        depthQuality.emplace_back(span,nearest);
        C2C5B2BSeed s;s.featureIndex=i;s.world=pw;s.baSpan=span;
        if(LviBaExport::requested()){
            s.baDepthValid=true;s.baZ=z;s.baMode=stereo?80:mode;s.baNeighbors=neighbors;s.baSigmaZ=stereoSigma;
            s.baNearest=nearest;s.baSpan=span;
        }
        seeds.push_back(s);
    }
    const auto limit=joint::budgets().points;
    if(seeds.size()>limit){
        std::array<std::vector<size_t>,12> bins;
        for(size_t i=0;i<seeds.size();++i){
            const auto& key=snap.mvKeys[seeds[i].featureIndex];
            int x=std::max(0,std::min(3,int(4*key.pt.x/std::max(1,snap.imgLeft.cols))));
            int y=std::max(0,std::min(2,int(3*key.pt.y/std::max(1,snap.imgLeft.rows))));
            bins[4*y+x].push_back(i);
        }
        auto order=joint::coverageOrder(bins,[&](size_t a,size_t b){
            const auto& ka=snap.mvKeys[seeds[a].featureIndex];const auto& kb=snap.mvKeys[seeds[b].featureIndex];
            if(ka.response!=kb.response)return ka.response>kb.response;
            return depthQuality[a]<depthQuality[b];
        });
        std::vector<C2C5B2BSeed> chosen;chosen.reserve(limit);
        for(size_t rank=0;rank<limit;++rank)chosen.push_back(seeds[order[rank]]);
        seeds.swap(chosen);
    }
    const auto lineQuality=joint::support(mpC2C5B2BMap->GetId(),std::llround(stamp*1e9));
    joint::count(std::llround(stamp*1e9),true,"kf_commit_support",std::max(0,lineQuality.confirmed));
    if(adaptive){
        const auto& trigger=mC2C5B2BDecision.result;
        const bool pureCloseProbe=trigger.closeProbe && !trigger.regular &&
                                  !trigger.bootstrap && !trigger.weak;
        if(pureCloseProbe && !lineQuality.strong() && !LviAdaptiveKfCloseSupport(posteriorTrackedClose,trueUntrackedClose)){
            LogAdaptiveKf("depth_check",mC2C5B2BDecision,seq,"close_replenishment_not_confirmed",false,
                          seeds.size(),posteriorHistory,trueUntrackedClose,posteriorTrackedClose);
            DropC2C5B2B("close_replenishment_not_confirmed");return false;
        }
        if(!joint::commitSupport(LviAdaptiveKfCommitSupport(posteriorHistory,seeds.size()),lineQuality)){
            LogAdaptiveKf("depth_check",mC2C5B2BDecision,seq,"insufficient_safe_support",false,
                          seeds.size(),posteriorHistory,trueUntrackedClose,posteriorTrackedClose);
            DropC2C5B2B("insufficient_safe_support");return false;
        }
    }else if(seeds.size()<15){
        DropC2C5B2B("insufficient_new_seeds");return false;
    }
    if(!mpLocalMapper->SetNotStop(true)){
        DropC2C5B2B("local_mapper_cannot_commit");return false;
    }
    const size_t safeSeedCount=seeds.size();
    // Historical Frame timestamp and feature descriptors are preserved;
    // the ONLY pose used for KF / MP birth is the authenticated image-time LIO pose.
    KeyFrame* pKF=new KeyFrame(snap,mpAtlas->GetCurrentMap(),mpKeyFrameDB);
    pKF->SetNewBias(snap.mImuBias);
    if(mpAtlas->isImuInitialized())pKF->bImu=true;
    // Zero-seed adaptive KFs still add posterior-checked historical MP
    // observations in LocalMapping. Never register an empty deferred sidecar.
    if(!seeds.empty() && !C2C5B2BRegister(pKF,std::move(seeds))){
        mpLocalMapper->SetNotStop(false);delete pKF;
        DropC2C5B2B("deferred_seed_queue_rejected");return false;
    }
    if(mpLastKeyFrame){
        pKF->mPrevKF=mpLastKeyFrame;
        mpLastKeyFrame->mNextKF=pKF;
    }
    mpReferenceKF=pKF;
    mCurrentFrame.mpReferenceKF=pKF;
    mpLastKeyFrame=pKF;
    mnLastKeyFrameId=snap.mnId;
    mpLocalMapper->InsertKeyFrame(pKF);
    mpLocalMapper->SetNotStop(false);
    std::cout<<"[C2C5B2B-DEFERRED-KF] frame="<<snap.mnId
             <<" seq="<<seq<<" stamp="<<stamp
             <<" mode="<<poseMode<<" submitted=1"<<std::endl;
    if(adaptive){
        LogAdaptiveKf("commit",mC2C5B2BDecision,seq,"created",true,
                      safeSeedCount,posteriorHistory,trueUntrackedClose,
                      posteriorTrackedClose,pKF->mnId);
        mbC2C5B2BAdaptive=false; // Success is not a cancellation event.
    }
    DropC2C5B2B();return true;
}

void Tracking::UpdateLocalMap(){
    auto* map=mpAtlas->GetCurrentMap();
    if(LviEsikfOwnsPose() && map){
        auto view=joint::read(map->GetId(),std::llround(mCurrentFrame.mTimeStamp*1e9));
        if(view && view->epoch==map->LocalMappingLineRevision()){
            joint::count(std::llround(mCurrentFrame.mTimeStamp*1e9),false,"commit_sequence",view->sequence);
            mvpLocalKeyFrames.clear();mvpLocalMapPoints.clear();
            for(auto* k:view->keyframes)if(!k->isBad())mvpLocalKeyFrames.push_back(k);
            for(auto* p:view->points)if(!p->isBad())mvpLocalMapPoints.push_back(p);
            if(!mvpLocalKeyFrames.empty())mpReferenceKF=mvpLocalKeyFrames.front();
            mCurrentFrame.mpReferenceKF=mpReferenceKF;
            mpAtlas->SetReferenceMapPoints(mvpLocalMapPoints);
            return;
        }
    }
    mpAtlas->SetReferenceMapPoints(mvpLocalMapPoints);UpdateLocalKeyFrames();UpdateLocalPoints();
}
void Tracking::ReviewLioProjectionMatches(const LidarVisualPreprocessor& preprocessor,double currentStamp)
{
    if(pendingProjections_.empty())return;
    auto* map=mpAtlas->GetCurrentMap();
    if(!map){pendingProjections_.clear();return;}
    std::unique_lock<std::mutex> lock(map->mMutexMapUpdate);
    for(auto it=pendingProjections_.begin();it!=pendingProjections_.end();){
        if(it->map!=map || it->mapChange!=map->GetMapChangeIndex() || currentStamp-it->stamp>2.0){
            it=pendingProjections_.erase(it);
            continue;
        }
        cv::Mat Rwc,twc;
        if(!preprocessor.GetExactCameraPose(it->stamp,Rwc,twc)){++it;continue;}
        Eigen::Matrix3f rotation;
        Eigen::Vector3f translation;
        for(int r=0;r<3;++r){
            translation(r)=twc.at<double>(r);
            for(int c=0;c<3;++c)rotation(r,c)=Rwc.at<double>(r,c);
        }
        const Sophus::SE3f Tcw=Sophus::SE3f(rotation,translation).inverse();
        for(auto* point:it->visible)
            if(!point->isBad())point->IncreaseVisible();
        size_t found=0;
        for(const auto& match:it->matches){
            const char* reason=match.point->isBad()?"INVALID_LANDMARK":
                LviPosteriorInlier(it->camera,Tcw,match.point->GetWorldPos(),match.key,match.variance)?"INLIER":"POINT_REPROJECTION";
            joint::review(std::llround(it->stamp*1e9),false,match.point->mnId,reason,[&]{match.point->IncreaseFound();++found;});
        }
        joint::endReview(std::llround(it->stamp*1e9),false,found);
        joint::count(std::llround(it->stamp*1e9),false,"visible",it->visible.size());
        joint::count(std::llround(it->stamp*1e9),false,"matched",it->matches.size());
        if(std::getenv("LVI_POINT_FUNNEL_AUDIT"))
            std::cout<<"[ORB-POSTERIOR-CHECK] frame="<<it->frame<<" matched="<<it->matches.size()
                     <<" confirmed="<<found<<std::endl;
        it=pendingProjections_.erase(it);
    }
}
    int ORBmatcher::SearchByProjection(Frame &F, const vector<MapPoint*> &vpMapPoints, const float th, const bool bFarPoints, const float thFarPoints)
    {
        int nmatches=0, left = 0, right = 0;

        size_t withCandidate=0;
        const bool bFactor = th!=1.0;

        // D2A9_LAYERED_LIDAR_PROJECTION
        // D2A5_LIDAR_LOCAL_SEARCH_E is superseded here by a two-stage policy.
        for(size_t iMP=0; iMP<vpMapPoints.size(); iMP++)
        {
            MapPoint* pMP = vpMapPoints[iMP];
            if(!pMP->mbTrackInView && !pMP->mbTrackInViewR)
                continue;

            if(bFarPoints && pMP->mTrackDepth>thFarPoints)
            {continue;}

            if(pMP->isBad())
            {continue;}

            if(pMP->mbTrackInView)
            {
                const int &nPredictedLevel = pMP->mnTrackScaleLevel;

                const bool d2a9UseLayered =
                    (F.Nleft == -1 &&
                     pMP->mbFromLidar &&
                     !bFactor &&
                     nPredictedLevel >= 0 &&
                     nPredictedLevel < (int)F.mvScaleFactors.size());

                if(d2a9UseLayered)
                {




                    const float baseR = 10.0f;
                    const float coreRadius =
                        baseR * F.mvScaleFactors[nPredictedLevel];

                    const int maxLevel =
                        std::max(0, (int)F.mvScaleFactors.size()-1);

                    const int coreMinLevel =
                        std::max(0, nPredictedLevel-1);
                    const int coreMaxLevel =
                        std::min(maxLevel, nPredictedLevel);

                    const int expMinLevel =
                        std::max(0, nPredictedLevel-2);
                    const int expMaxLevel =
                        std::min(maxLevel, nPredictedLevel+1);

                    const cv::Mat MPdescriptor = pMP->GetDescriptor();

                    auto collectBest =
                        [&](const vector<size_t> &indices,
                            int &bestIdx,
                            int &bestDist,
                            int &bestDist2,
                            float &bestPixDist)
                    {
                        bestIdx = -1;
                        bestDist = 256;
                        bestDist2 = 256;
                        bestPixDist = -1.0f;

                        for(size_t k=0; k<indices.size(); ++k)
                        {
                            const size_t idx = indices[k];

                            if(F.mvpMapPoints[idx])
                            {
                                if(F.mvpMapPoints[idx]->Observations()>0)
                                    continue;
                            }

                            const cv::Mat &d = F.mDescriptors.row(idx);
                            const int dist =
                                DescriptorDistance(MPdescriptor,d);

                            const float dx =
                                F.mvKeysUn[idx].pt.x - pMP->mTrackProjX;
                            const float dy =
                                F.mvKeysUn[idx].pt.y - pMP->mTrackProjY;
                            const float pix =
                                std::sqrt(dx*dx + dy*dy);

                            if(dist < bestDist)
                            {
                                bestDist2 = bestDist;
                                bestDist = dist;
                                bestIdx = (int)idx;
                                bestPixDist = pix;
                            }
                            else if(dist < bestDist2)
                            {
                                bestDist2 = dist;
                            }
                        }
                    };

                    bool hadCandidate=false;
                    bool accepted = false;

                    {
                        const vector<size_t> vCore =
                            F.GetFeaturesInArea(
                                pMP->mTrackProjX,
                                pMP->mTrackProjY,
                                coreRadius,
                                coreMinLevel,
                                coreMaxLevel);

                        int bestIdx=-1, bestDist=256, bestDist2=256;
                        float bestPix=-1.0f;
                        hadCandidate=!vCore.empty();withCandidate+=hadCandidate;
                        collectBest(vCore,bestIdx,bestDist,bestDist2,bestPix);


                        if(bestIdx>=0)
                        {


                            const bool descPass = bestDist<=70;
                            const bool ratioPass =
                                (bestDist2>=256) ||
                                (bestDist <= mfNNratio*bestDist2);

                            if(descPass && ratioPass)
                            {

                                F.mvpMapPoints[bestIdx]=pMP;
                                ++nmatches;
                                ++left;

                                accepted = true;
                            }
                        }
                    }

                    if(!accepted)
                    {
                        const float expandedRadius = 1.5f*coreRadius;

                        const vector<size_t> vExpanded =
                            F.GetFeaturesInArea(
                                pMP->mTrackProjX,
                                pMP->mTrackProjY,
                                expandedRadius,
                                expMinLevel,
                                expMaxLevel);

                        int bestIdx=-1, bestDist=256, bestDist2=256;
                        float bestPix=-1.0f;
                        withCandidate+=!hadCandidate && !vExpanded.empty();
                        collectBest(vExpanded,bestIdx,bestDist,bestDist2,bestPix);



                        if(bestIdx>=0)
                        {


                            const bool descPass = bestDist<=60;
                            const bool ratioPass =
                                (bestDist2>=256) ||
                                (bestDist <= 0.75f*bestDist2);

                            const bool geomPass =
                                (bestPix <= 1.125f*coreRadius) ||
                                (bestDist <= TH_LOW);

                            if(descPass && ratioPass && geomPass)
                            {

                                F.mvpMapPoints[bestIdx]=pMP;
                                ++nmatches;
                                ++left;

                                accepted = true;
                            }
                        }
                    }

                    continue;
                }



                float r = RadiusByViewingCos(pMP->mTrackViewCos);

                if(bFactor)
                    r*=th;

                const vector<size_t> vIndices =
                        F.GetFeaturesInArea(pMP->mTrackProjX,pMP->mTrackProjY,r*F.mvScaleFactors[nPredictedLevel],nPredictedLevel-1,nPredictedLevel);


                if(!vIndices.empty()){
                    const cv::Mat MPdescriptor = pMP->GetDescriptor();

                    int bestDist=256;
                    int bestLevel= -1;
                    int bestDist2=256;
                    int bestLevel2 = -1;
                    int bestIdx =-1 ;

                    for(vector<size_t>::const_iterator vit=vIndices.begin(), vend=vIndices.end(); vit!=vend; vit++)
                    {
                        const size_t idx = *vit;

                        if(F.mvpMapPoints[idx])
                            if(F.mvpMapPoints[idx]->Observations()>0)
                                continue;

                        if(F.Nleft == -1 && F.mvuRight[idx]>0)
                        {
                            const float er = fabs(pMP->mTrackProjXR-F.mvuRight[idx]);
                            if(er>r*F.mvScaleFactors[nPredictedLevel])
                                continue;
                        }

                        const cv::Mat &d = F.mDescriptors.row(idx);
                        const int dist = DescriptorDistance(MPdescriptor,d);

                        if(dist<bestDist)
                        {
                            bestDist2=bestDist;
                            bestDist=dist;
                            bestLevel2 = bestLevel;
                            bestLevel = (F.Nleft == -1) ? F.mvKeysUn[idx].octave
                                                        : (idx < F.Nleft) ? F.mvKeys[idx].octave
                                                                          : F.mvKeysRight[idx - F.Nleft].octave;
                            bestIdx=idx;
                        }
                        else if(dist<bestDist2)
                        {
                            bestLevel2 = (F.Nleft == -1) ? F.mvKeysUn[idx].octave
                                                         : (idx < F.Nleft) ? F.mvKeys[idx].octave
                                                                           : F.mvKeysRight[idx - F.Nleft].octave;
                            bestDist2=dist;
                        }
                    }




                    if(bestDist<=TH_HIGH)
                    {
                        if(bestLevel==bestLevel2 && bestDist>mfNNratio*bestDist2)
                        {continue;}

                        if(bestLevel!=bestLevel2 || bestDist<=mfNNratio*bestDist2){

                            F.mvpMapPoints[bestIdx]=pMP;

                            if(F.Nleft != -1 && F.mvLeftToRightMatch[bestIdx] != -1){
                                F.mvpMapPoints[F.mvLeftToRightMatch[bestIdx] + F.Nleft] = pMP;
                                nmatches++;
                                right++;
                            }

                            nmatches++;
                            left++;
                        }
                    }
                }
            }

            if(F.Nleft != -1 && pMP->mbTrackInViewR){
                const int &nPredictedLevel = pMP->mnTrackScaleLevelR;
                if(nPredictedLevel != -1){
                    float r = RadiusByViewingCos(pMP->mTrackViewCosR);

                    if(bFactor)
                        r*=th;

                    const vector<size_t> vIndices =
                            F.GetFeaturesInArea(pMP->mTrackProjXR,pMP->mTrackProjYR,r*F.mvScaleFactors[nPredictedLevel],nPredictedLevel-1,nPredictedLevel,true);

                    if(vIndices.empty())
                        continue;

                    const cv::Mat MPdescriptor = pMP->GetDescriptor();

                    int bestDist=256;
                    int bestLevel= -1;
                    int bestDist2=256;
                    int bestLevel2 = -1;
                    int bestIdx =-1 ;

                    for(vector<size_t>::const_iterator vit=vIndices.begin(), vend=vIndices.end(); vit!=vend; vit++)
                    {
                        const size_t idx = *vit;

                        if(F.mvpMapPoints[idx + F.Nleft])
                            if(F.mvpMapPoints[idx + F.Nleft]->Observations()>0)
                                continue;

                        const cv::Mat &d = F.mDescriptors.row(idx + F.Nleft);
                        const int dist = DescriptorDistance(MPdescriptor,d);

                        if(dist<bestDist)
                        {
                            bestDist2=bestDist;
                            bestDist=dist;
                            bestLevel2 = bestLevel;
                            bestLevel = F.mvKeysRight[idx].octave;
                            bestIdx=idx;
                        }
                        else if(dist<bestDist2)
                        {
                            bestLevel2 = F.mvKeysRight[idx].octave;
                            bestDist2=dist;
                        }
                    }

                    if(bestDist<=TH_HIGH)
                    {
                        if(bestLevel==bestLevel2 && bestDist>mfNNratio*bestDist2)
                            continue;

                        if(F.Nleft != -1 && F.mvRightToLeftMatch[bestIdx] != -1){
                            F.mvpMapPoints[F.mvRightToLeftMatch[bestIdx]] = pMP;
                            nmatches++;
                            left++;
                        }

                        F.mvpMapPoints[bestIdx + F.Nleft]=pMP;
                        nmatches++;
                        right++;
                    }
                }
            }
        }

        joint::count(std::llround(F.mTimeStamp*1e9),false,"with_window_candidate",withCandidate);
        return nmatches;
    }


}
