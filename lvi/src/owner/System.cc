// Modified for LVI localization, 2026-12-20. See docs/changes.md.
#include <functional>
#include "LviBaFeedback.h"
namespace { thread_local bool lviFastTransaction=false; thread_local std::function<void()> lviAfterOrb; }
/**
* This file is part of ORB-SLAM3
*
* Copyright (C) 2017-2021 Carlos Campos, Richard Elvira, Juan J. Gómez Rodríguez, José M.M. Montiel and Juan D. Tardós, University of Zaragoza.
* Copyright (C) 2014-2016 Raúl Mur-Artal, José M.M. Montiel and Juan D. Tardós, University of Zaragoza.
*
* ORB-SLAM3 is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
* License as published by the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* ORB-SLAM3 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even
* the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License along with ORB-SLAM3.
* If not, see <http://www.gnu.org/licenses/>.
*/



#include "System.h"
#include <stdexcept>
#include "Converter.h"
#include <thread>
#include <utility>
#include <algorithm> // LVI_C2C5A_PRED_REL_MATCH
#include <iterator>
#include <unordered_set>
#include <cmath>
#include <cstdlib> // LVI_C2C5B dense candidate cadence
#include <chrono> // C2C5B2B1: publish-before-commit timing
#include <fstream> // C2C7: per-stage real-time CSV
#include <pangolin/pangolin.h>
#include <iomanip>
#include <openssl/md5.h>
#include <boost/serialization/base_object.hpp>
#include <boost/serialization/string.hpp>
#include <boost/archive/text_iarchive.hpp>
#include <boost/archive/text_oarchive.hpp>
#include <boost/archive/binary_iarchive.hpp>
#include <boost/archive/binary_oarchive.hpp>
#include <boost/archive/xml_iarchive.hpp>
#include <boost/archive/xml_oarchive.hpp>

namespace ORB_SLAM3
{

void Frame::ExtractORB(int flag,const cv::Mat& im,const int x0,const int x1,const cv::Mat& allowedMask)
{
    std::vector<int> overlap={x0,x1};
    if(flag==0)monoLeft=(*mpORBextractorLeft)(im,allowedMask,mvKeys,mDescriptors,overlap);
    else monoRight=(*mpORBextractorRight)(im,allowedMask,mvKeysRight,mDescriptorsRight,overlap);
    if(lviAfterOrb)lviAfterOrb();
}

Verbose::eLevel Verbose::th = Verbose::VERBOSITY_NORMAL;

System::System(const string &strVocFile, const string &strSettingsFile, const eSensor sensor,
               const bool bUseViewer, const int initFr, const string &strSequence):
    mSensor(sensor), mpViewer(static_cast<Viewer*>(NULL)), mbReset(false), mbResetActiveMap(false),
    mbActivateLocalizationMode(false), mbDeactivateLocalizationMode(false), mbShutDown(false)
{
    // Output welcome message
    cout << endl <<
    "ORB-SLAM3 Copyright (C) 2017-2020 Carlos Campos, Richard Elvira, Juan J. Gómez, José M.M. Montiel and Juan D. Tardós, University of Zaragoza." << endl <<
    "ORB-SLAM2 Copyright (C) 2014-2016 Raúl Mur-Artal, José M.M. Montiel and Juan D. Tardós, University of Zaragoza." << endl <<
    "This program comes with ABSOLUTELY NO WARRANTY;" << endl  <<
    "This is free software, and you are welcome to redistribute it" << endl <<
    "under certain conditions. See LICENSE.txt." << endl << endl;

    cout << "Input sensor was set to: ";

    if(mSensor==MONOCULAR)
        cout << "Monocular" << endl;
    else if(mSensor==STEREO)
        cout << "Stereo" << endl;
    else if(mSensor==RGBD)
        cout << "RGB-D" << endl;
    else if(mSensor==IMU_MONOCULAR)
        cout << "Monocular-Inertial" << endl;
    else if(mSensor==IMU_STEREO)
        cout << "Stereo-Inertial" << endl;
    else if(mSensor==IMU_RGBD)
        cout << "RGB-D-Inertial" << endl;

    //Check settings file
    cv::FileStorage fsSettings(strSettingsFile.c_str(), cv::FileStorage::READ);
    if(!fsSettings.isOpened())
    {
       cerr << "Failed to open settings file at: " << strSettingsFile << endl;
       exit(-1);
    }

    cv::FileNode node = fsSettings["File.version"];
    if(!node.empty() && node.isString() && node.string() == "1.0"){
        settings_ = new Settings(strSettingsFile,mSensor);

        mStrLoadAtlasFromFile = settings_->atlasLoadFile();
        mStrSaveAtlasToFile = settings_->atlasSaveFile();

        cout << (*settings_) << endl;
    }
    else{
        settings_ = nullptr;
        cv::FileNode node = fsSettings["System.LoadAtlasFromFile"];
        if(!node.empty() && node.isString())
        {
            mStrLoadAtlasFromFile = (string)node;
        }

        node = fsSettings["System.SaveAtlasToFile"];
        if(!node.empty() && node.isString())
        {
            mStrSaveAtlasToFile = (string)node;
        }
    }

    // DA-LVI UNIFIED: a second optimizer must not mutate formally anchored
    // KF/MP world coordinates while the single-ESIKF path owns authority.
    // Keep vocabulary, tracking, and LocalMapping's KF/MP bookkeeping alive.
    const char* strictWorldEnv = std::getenv("LVI_UNIFIED_STRICT_WORLD");
    if(strictWorldEnv && strictWorldEnv[0]=='1' && !strictWorldEnv[1]) {
        const char* holdEnv=std::getenv("LVI_M0_HOLD_KF");
        if(!holdEnv || holdEnv[0]!='1' || holdEnv[1])
            throw std::runtime_error("LVI_UNIFIED_STRICT_WORLD requires LVI_M0_HOLD_KF=1 to gate independent BA");
        std::cout << "[LVI-UNIFIED-WORLD] loop_closing=OFF hold_kf=1 formal_visual_writes=0" << std::endl;
    }

    mStrVocabularyFilePath = strVocFile;

    bool loadedAtlas = false;

    if(mStrLoadAtlasFromFile.empty())
    {
        //Load ORB Vocabulary
        cout << endl << "Loading ORB Vocabulary. This could take a while..." << endl;

        mpVocabulary = new ORBVocabulary();
        bool bVocLoad = mpVocabulary->loadFromTextFile(strVocFile);
        if(!bVocLoad)
        {
            cerr << "Wrong path to vocabulary. " << endl;
            cerr << "Falied to open at: " << strVocFile << endl;
            exit(-1);
        }
        cout << "Vocabulary loaded!" << endl << endl;

        //Create KeyFrame Database
        mpKeyFrameDatabase = new KeyFrameDatabase(*mpVocabulary);

        //Create the Atlas
        cout << "Initialization of Atlas from scratch " << endl;
        mpAtlas = new Atlas(0);
    }
    else
    {
        //Load ORB Vocabulary
        cout << endl << "Loading ORB Vocabulary. This could take a while..." << endl;

        mpVocabulary = new ORBVocabulary();
        bool bVocLoad = mpVocabulary->loadFromTextFile(strVocFile);
        if(!bVocLoad)
        {
            cerr << "Wrong path to vocabulary. " << endl;
            cerr << "Falied to open at: " << strVocFile << endl;
            exit(-1);
        }
        cout << "Vocabulary loaded!" << endl << endl;

        //Create KeyFrame Database
        mpKeyFrameDatabase = new KeyFrameDatabase(*mpVocabulary);

        cout << "Load File" << endl;

        // Load the file with an earlier session
        //clock_t start = clock();
        cout << "Initialization of Atlas from file: " << mStrLoadAtlasFromFile << endl;
        bool isRead = LoadAtlas(FileType::BINARY_FILE);

        if(!isRead)
        {
            cout << "Error to load the file, please try with other session file or vocabulary file" << endl;
            exit(-1);
        }
        //mpKeyFrameDatabase = new KeyFrameDatabase(*mpVocabulary);


        //cout << "KF in DB: " << mpKeyFrameDatabase->mnNumKFs << "; words: " << mpKeyFrameDatabase->mnNumWords << endl;

        loadedAtlas = true;

        mpAtlas->CreateNewMap();

        //clock_t timeElapsed = clock() - start;
        //unsigned msElapsed = timeElapsed / (CLOCKS_PER_SEC / 1000);
        //cout << "Binary file read in " << msElapsed << " ms" << endl;

        //usleep(10*1000*1000);
    }


    if (mSensor==IMU_STEREO || mSensor==IMU_MONOCULAR || mSensor==IMU_RGBD)
        mpAtlas->SetInertialSensor();

    //Create Drawers. These are used by the Viewer
    mpFrameDrawer = new FrameDrawer(mpAtlas);
    mpMapDrawer = new MapDrawer(mpAtlas, strSettingsFile, settings_);

    //Initialize the Tracking thread
    //(it will live in the main thread of execution, the one that called this constructor)
    cout << "Seq. Name: " << strSequence << endl;
    mpTracker = new Tracking(this, mpVocabulary, mpFrameDrawer, mpMapDrawer,
                             mpAtlas, mpKeyFrameDatabase, strSettingsFile, mSensor, settings_, strSequence);

    //Initialize the Local Mapping thread and launch
    mpLocalMapper = new LocalMapping(this, mpAtlas, mSensor==MONOCULAR || mSensor==IMU_MONOCULAR,
                                     mSensor==IMU_MONOCULAR || mSensor==IMU_STEREO || mSensor==IMU_RGBD, strSequence);
    mptLocalMapping = new thread(&ORB_SLAM3::LocalMapping::Run,mpLocalMapper);
    mpLocalMapper->mInitFr = initFr;
    if(settings_)
        mpLocalMapper->mThFarPoints = settings_->thFarPoints();
    else
        mpLocalMapper->mThFarPoints = fsSettings["thFarPoints"];
    if(mpLocalMapper->mThFarPoints!=0)
    {
        cout << "Discard points further than " << mpLocalMapper->mThFarPoints << " m from current camera" << endl;
        mpLocalMapper->mbFarPoints = true;
    }
    else
        mpLocalMapper->mbFarPoints = false;

    // Keep the asynchronous keyframe database writer. Loop closure runs in a separate process.
    mpLoopCloser = new LoopClosing(mpKeyFrameDatabase);
    mptLoopClosing = new thread(&ORB_SLAM3::LoopClosing::Run, mpLoopCloser);

    //Set pointers between threads
    mpTracker->SetLocalMapper(mpLocalMapper);
    mpTracker->SetLoopClosing(mpLoopCloser);

    mpLocalMapper->SetTracker(mpTracker);
    mpLocalMapper->SetLoopCloser(mpLoopCloser);


    //usleep(10*1000*1000);

    //Initialize the Viewer thread and launch
    if(bUseViewer)
    //if(false) // TODO
    {
        mpViewer = new Viewer(this, mpFrameDrawer,mpMapDrawer,mpTracker,strSettingsFile,settings_);
        mptViewer = new thread(&Viewer::Run, mpViewer);
        mpTracker->SetViewer(mpViewer);
        mpViewer->both = mpFrameDrawer->both;
    }

    mpLidarVisualPreprocessor.reset(new LidarVisualPreprocessor());
    mbStopLidarAsync.store(false);
    mptLidarTracking = new thread(&System::LidarTrackingLoop, this);
    cout << "LiDAR-Visual preprocessing thread started" << endl;

    // Fix verbosity
    Verbose::SetTh(Verbose::VERBOSITY_QUIET);

}

void System::SetLviAllowedMaskProvider(std::function<cv::Mat(double)> provider)
{
    mpTracker->SetLviAllowedMaskProvider(std::move(provider));
}

void System::ConfigureLidarVisualPreprocessor(
    const cv::Mat &K,const cv::Mat &D,const cv::Mat &Rcl,const cv::Mat &tcl,
    int stride,double minZ,double maxZ)
{
    if(mpLidarVisualPreprocessor)
        mpLidarVisualPreprocessor->Configure(K,D,Rcl,tcl,stride,minZ,maxZ);
}

void System::SubmitMonocularLidarAsync(
    const cv::Mat &im,const cv::Mat &personMask,
    const std::vector<cv::Point3f> &lidarPoints,const double &timestamp)
{
    if(mbShutDown||!mpLidarVisualPreprocessor) return;
    const auto rt_begin=std::chrono::system_clock::now();
    mpLidarVisualPreprocessor->Submit(im,personMask,lidarPoints,timestamp);
    const auto rt_end=std::chrono::system_clock::now();
    const char *rt_flag=std::getenv("LVI_RT_TRACE");
    if(rt_flag && rt_flag[0]=='1' && rt_flag[1]=='\0'){
        static std::ofstream csv("/tmp/lvi_rt_orb_submit.csv",std::ios::out|std::ios::trunc);
        static uint64_t count=0;
        if(csv){
            if(count==0)csv<<"stamp_ns,submit_begin_sys_ns,submit_end_sys_ns,submit_copy_ms\n";
            const auto ns=[](const std::chrono::system_clock::time_point &t){
                return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
            };
            csv<<std::llround(timestamp*1e9)<<','<<ns(rt_begin)<<','<<ns(rt_end)<<','
               <<std::chrono::duration<double,std::milli>(rt_end-rt_begin).count()<<'\n';
            if(++count%25==0)csv.flush();
        }
    }
}

void System::ConfigureLidarMapFusion(
    bool enabled,double voxelSize,double mapRadius,size_t maxMapPoints,
    int frustumMarginPx,double maxPoseExtrapolationMs)
{
    if(mpLidarVisualPreprocessor)
        mpLidarVisualPreprocessor->ConfigureMapFusion(
            enabled,voxelSize,mapRadius,maxMapPoints,
            frustumMarginPx,maxPoseExtrapolationMs);
}

LviLineMapSnapshot System::ReadLviLineMap()
{
    return mpAtlas->ReadLineMap();
}

void System::SubmitLviLineFrame(const LviLineMapSnapshot& snapshot,LviLineFrame frame)
{
    mpAtlas->SubmitLineFrame(snapshot,std::move(frame));
}

void System::SetRemoteDenseDepthQuery(lvi_depth::LviDenseQueryFn fn)
{
    if(mpLidarVisualPreprocessor)
        mpLidarVisualPreprocessor->SetRemoteDenseQuery(std::move(fn));
}

void System::SubmitLioRegisteredCloudAsync(
    std::vector<cv::Point3f> worldPoints,double cloudStamp) // SWMAP_V1
{
    if(mbShutDown||!mpLidarVisualPreprocessor) return;
    mpLidarVisualPreprocessor->SubmitRegisteredCloud(std::move(worldPoints),cloudStamp);
}

void System::SubmitLioCameraPoseAsync(
    const cv::Mat &Rwc,const cv::Mat &twc,const double &timestamp)
{
    if(mbShutDown||!mpLidarVisualPreprocessor) return;
    mpLidarVisualPreprocessor->SubmitCameraPose(Rwc,twc,timestamp);
}

// LVI_C2C5A_PRED_REL_MATCH: preview trajectory is independent of formal LIO.
// LVI_C2C5B_LIO_READY
void System::SubmitLioReadyAsync(double stamp)
{
    if(!mbShutDown && mpLidarVisualPreprocessor)
        mpLidarVisualPreprocessor->SetLioReadyStamp(stamp);
}

void System::SubmitPreviewCameraPoseAsync(const cv::Mat &Rwc,const cv::Mat &twc,
                                          const double &stamp)
{
    if(!std::isfinite(stamp) || Rwc.rows!=3 || Rwc.cols!=3 ||
       twc.total()!=3 || !cv::checkRange(Rwc) || !cv::checkRange(twc))return;
    cv::Mat R,t; Rwc.convertTo(R,CV_64F);twc.reshape(1,3).convertTo(t,CV_64F);
    Eigen::Matrix3f Re;Eigen::Vector3f te;
    for(int r=0;r<3;++r){
        for(int c=0;c<3;++c)Re(r,c)=static_cast<float>(R.at<double>(r,c));
        te(r)=static_cast<float>(t.at<double>(r,0));
    }
    if(std::abs(Re.determinant()-1.0f)>0.02f)return;
    Eigen::Quaternionf q(Re);q.normalize();
    std::lock_guard<std::mutex> lk(mPreviewMutex);
    if(!mPreviewQueue.empty() && stamp<=mPreviewQueue.back().stamp)return;
    mPreviewQueue.emplace_back(stamp,Sophus::SE3f(q,te));
    while(mPreviewQueue.size()>600)mPreviewQueue.pop_front();
    // Acknowledge actual ingestion before the publisher releases this image.
    if(const char* dir=std::getenv("LVI_BA_BARRIER_DIR")){
        const std::string path=std::string(dir)+"/exposure_preview_received",tmp=path+".tmp";
        {std::ofstream f(tmp);f<<std::llround(stamp*1e9)<<'\n';}
        if(std::rename(tmp.c_str(),path.c_str()))throw std::runtime_error("preview_ingestion_ack_failed");
    }
}

bool System::InterpolatePreview(double stamp,Sophus::SE3f &Twc)
{
    std::lock_guard<std::mutex> lk(mPreviewMutex);
    if(mPreviewQueue.empty())return false;
    const char* strictWorld=std::getenv("LVI_UNIFIED_STRICT_WORLD");
    if(strictWorld && strictWorld[0]=='1' && strictWorld[1]=='\0'){
        // Epoch-scale double timestamps can differ by a few hundred ns.
        // Prefer the exact exposure prediction before falling back to older samples.
        auto exact=std::lower_bound(mPreviewQueue.begin(),mPreviewQueue.end(),stamp-0.000002,
            [](const PreviewSample& p,double t){return p.stamp<t;});
        if(exact!=mPreviewQueue.end() && std::abs(exact->stamp-stamp)<=0.000002){Twc=exact->Twc;return true;}
        // A later preview can already be anchored to this exposure's posterior.
        auto after=std::upper_bound(mPreviewQueue.begin(),mPreviewQueue.end(),stamp,
            [](double s,const PreviewSample &p){return s<p.stamp;});
        if(after==mPreviewQueue.begin())return false;
        const auto& sample=*std::prev(after);
        if(stamp-sample.stamp>0.020)return false;
        Twc=sample.Twc;
        return true;
    }
    auto it=std::lower_bound(mPreviewQueue.begin(),mPreviewQueue.end(),stamp,
        [](const PreviewSample &p,double s){return p.stamp<s;});
    if(it!=mPreviewQueue.end() && std::abs(it->stamp-stamp)<=0.002){Twc=it->Twc;return true;}
    if(it==mPreviewQueue.begin() || it==mPreviewQueue.end()){
        const auto &nearest=it==mPreviewQueue.begin()?mPreviewQueue.front():mPreviewQueue.back();
        if(std::abs(nearest.stamp-stamp)>0.012)return false;
        Twc=nearest.Twc;return true;
    }
    const auto &a=*std::prev(it),&b=*it;
    const double da=stamp-a.stamp,db=b.stamp-stamp,dt=b.stamp-a.stamp;
    if(da<0||db<0||da>0.025||db>0.025||dt<=0||dt>0.04)return false;
    const float alpha=static_cast<float>(da/dt);
    Eigen::Quaternionf qa(a.Twc.rotationMatrix()),qb(b.Twc.rotationMatrix());
    const Eigen::Quaternionf qi=qa.slerp(alpha,qb).normalized();
    const Eigen::Vector3f pi=(1.f-alpha)*a.Twc.translation()+alpha*b.Twc.translation();
    Twc=Sophus::SE3f(qi,pi);return true;
}

void System::LidarTrackingLoop()
{
    LidarVisualFrame frame;
    std::ofstream previewAudit;
    if(const char* dir=std::getenv("LVI_BA_EXPORT_DIR")){previewAudit.open(std::string(dir)+"/preview_coverage.csv");previewAudit<<"stamp_ns,seq,valid,samples,first_ns,last_ns\n";}
    std::ofstream mapPointAudit, keyframeAudit;
    if (const char* path=std::getenv("LVI_STATIC_MP_CSV")) {
        mapPointAudit.open(path,std::ios::trunc);
        keyframeAudit.open(std::string(path)+".keyframes.csv",std::ios::trunc);
        if (keyframeAudit) keyframeAudit << "kf,frame,stamp_ns\n";
        if (mapPointAudit)
            mapPointAudit << "frame,stamp_ns,map_id,local_tracking,historical_mp,historical_obs1,matched_mp,matched_obs1,inlier_mp,inlier_obs1\n";
    }
    uint64_t lastDenseRequestFrame=0;
    uint64_t lastSyncBirthRequestFrame=0;

    const bool b2bCommit=[](){
        const char* p=std::getenv("LVI_C2C5B2B_DELAYED_COMMIT");
        return p && p[0]=='1' && p[1]=='\0';
    }();
    bool b2bWaiting=false;
    double b2bRequestedStamp=0.0;
    uint64_t b2bRequestedSeq=0;
    uint64_t b2bRequestedEpoch=0;
    // C2C5B2 shadow prefetch is read-only; real KF birth remains on the
    // proven B1 synchronous path at a configurable safety cadence.
    const bool b2Async=mpLidarVisualPreprocessor &&
                        mpLidarVisualPreprocessor->AsyncDepthEnabled();
    const unsigned b2SyncBirthPeriod=[](){
        const char* p=std::getenv("LVI_C2C5B2_SYNC_BIRTH_PERIOD");
        int n=p?std::atoi(p):60;
        return static_cast<unsigned>(n>=10 && n<=300?n:60);
    }();
    const unsigned densePeriod=[](){
        const char* p=std::getenv("LVI_C2C5B_DENSE_PERIOD");
        if(!p)return 10u;
        int n=std::atoi(p);
        return static_cast<unsigned>(n>=2 && n<=100?n:10);
    }();
    // Opt-in scheduling change; the legacy image-only wait remains available
    // for an identical-binary A/B replay.
    const bool eventCommit=b2bCommit && [](){
        const char* p=std::getenv("LVI_KF_EVENT_COMMIT");
        return p && p[0]=='1' && p[1]=='\0';
    }();
    std::ofstream commitTrace;
    if(const char* path=std::getenv("LVI_KF_COMMIT_TRACE")){
        commitTrace.open(path,std::ios::trunc);
        if(commitTrace) commitTrace << "seq,stamp_ns,stage,current_frame,current_stamp_ns,result_ready_sys_ns,take_sys_ns,commit_end_sys_ns,callback_end_sys_ns,worker_ms,matched,valid,committed,pose_mode,request_epoch,result_epoch\n";
    }
    const auto wallNs=[](){
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    };
    auto* previousKeyframe=mpTracker->GetLastKeyFrame();
    const auto logKeyframe=[&] {
        auto* kf=mpTracker->GetLastKeyFrame();
        if (!kf) { previousKeyframe=nullptr; return; }
        if (kf==previousKeyframe) return;
        if(keyframeAudit){
            keyframeAudit << kf->mnId << ',' << kf->mnFrameId << ','
                          << std::llround(kf->mTimeStamp*1e9) << '\n';
            keyframeAudit.flush();
        }
        {
            std::lock_guard<std::mutex> lock(mLviKeyFrameCallbackMutex);
            if(mLviKeyFrameCallback && kf->GetMap())
                mLviKeyFrameCallback(kf->mTimeStamp,kf->mnId,kf->GetMap()->GetId());
        }
        previousKeyframe=mpTracker->GetLastKeyFrame();
    };
    const auto consumeDepthResult=[&](const char* stage,bool allowTimeout){
        if(!b2bCommit) return;
        LidarVisualPreprocessor::AsyncDepthResult r;
        if(mpLidarVisualPreprocessor->TakeC2C5B2BResult(r)){
            const auto takeNs=wallNs();
            const bool matched=b2bWaiting && r.audit.sequence==b2bRequestedSeq &&
                std::abs(r.audit.imageStamp-b2bRequestedStamp)<1e-6;
            if(!matched){
                // A timed-out job can finish after a newer request was captured.
                // Drain its payload, but never cancel the newer pending snapshot.
                // With no request pending, draining also prevents the next request
                // from consuming this orphan result. Both scheduling modes use this.
                if(commitTrace){
                    commitTrace << r.audit.sequence << ',' << std::llround(r.audit.imageStamp*1e9)
                        << ',' << stage << ',' << mpTracker->mCurrentFrame.mnId
                        << ',' << std::llround(mpTracker->mCurrentFrame.mTimeStamp*1e9)
                        << ',' << r.readySystemNs << ',' << takeNs << ',' << takeNs
                        << ',' << takeNs << ',' << r.audit.elapsedMs
                        << ",0,0,0," << r.audit.poseMode << ','
                        << (b2bWaiting?b2bRequestedEpoch:0) << ',' << r.audit.readyEpoch << '\n';
                    commitTrace.flush();
                }
                return;
            }
            bool resetPending=false;
            {
                std::lock_guard<std::mutex> lock(mMutexReset);
                resetPending=mbReset || mbResetActiveMap || mbShutDown;
            }
            const bool valid=matched && !resetPending && r.audit.good &&
                (r.audit.poseMode==1||r.audit.poseMode==2) &&
                r.audit.readyEpoch==b2bRequestedEpoch &&
                mpLidarVisualPreprocessor->IsC2C5B2BEpochValid(r.audit.readyEpoch);
            bool committed=false;
            if(valid){
                if(auto* map=mpAtlas->GetCurrentMap()){
                    // Normal Track owns this lock for KF creation. This entry
                    // runs between Track calls, so explicitly take the same lock.
                    std::unique_lock<std::mutex> mapLock(map->mMutexMapUpdate);
                    committed=mpTracker->CommitC2C5B2B(
                        r.audit.sequence,r.audit.imageStamp,r.depth,r.sourceWorld,
                        r.Rwc,r.twc,r.audit.poseMode);
                }
            }
            const auto commitEndNs=wallNs();
            // Release Map's update lock before calling the line task notifier.
            if(committed) logKeyframe();
            else mpTracker->DropC2C5B2B("depth_result_invalid_or_epoch_stale");
            const auto callbackEndNs=wallNs();
            if(commitTrace){
                commitTrace << r.audit.sequence << ',' << std::llround(r.audit.imageStamp*1e9)
                    << ',' << stage << ',' << mpTracker->mCurrentFrame.mnId
                    << ',' << std::llround(mpTracker->mCurrentFrame.mTimeStamp*1e9)
                    << ',' << r.readySystemNs << ',' << takeNs << ',' << commitEndNs
                    << ',' << callbackEndNs << ',' << r.audit.elapsedMs
                    << ',' << matched << ',' << valid << ',' << committed
                    << ',' << r.audit.poseMode << ',' << b2bRequestedEpoch
                    << ',' << r.audit.readyEpoch << '\n';
                commitTrace.flush();
            }
            b2bWaiting=false;
        }else if(b2bWaiting && allowTimeout && frame.timestamp>b2bRequestedStamp+2.0){
            cout<<"[C2C5B2B-TIMEOUT] seq="<<b2bRequestedSeq<<endl;
            mpTracker->DropC2C5B2B("async_depth_timeout");b2bWaiting=false;
        }
    };
    lvi_ba_feedback::Packet baPacket;
    uint64_t baApplied=0,baRun=0;
    bool baPrepared=false,baStoppedMapper=false;
    std::map<uint64_t,Eigen::Vector3f> baProposedPoints;
    std::map<uint64_t,Sophus::SE3f> baLaterPoses;
    int baProposedRevision=-1;
    std::map<uint64_t,Eigen::Matrix3d> baPointCovariances;std::set<uint64_t> baBadPoints;
    const auto baCamera=[](const lvi_ba_feedback::State& x){
        return Sophus::SE3f(lvi_ba_feedback::rotation(x).cast<float>(),
                           lvi_ba_feedback::position(x).cast<float>());
    };
    const auto pollBa=[&](){
        if(lvi_ba_feedback::directory().empty())return;
        try{
            if(!baPrepared){
                if(baPacket.seq<=baApplied){lvi_ba_feedback::Packet next;if(!lvi_ba_feedback::read(next,baApplied)||next.seq<=baApplied)return;baPacket=std::move(next);}
                lviFastTransaction=true;
                if(!eventCommit || (baRun && baRun!=baPacket.run) || baPacket.seq!=baApplied+1)
                    throw std::runtime_error("invalid_feedback_run_or_sequence");
                auto* map=mpAtlas->GetCurrentMap();auto* last=mpTracker->GetLastKeyFrame();
                const char* lineMode=std::getenv("LVI_LIVE_BA_LINE_FRONTEND");
                const bool noLineFrontend=lineMode && std::string(lineMode)=="0";
                if(noLineFrontend && !baPacket.lines.empty())
                    throw std::runtime_error("line_geometry_in_point_only_feedback");
                if(!map||map->GetId()!=baPacket.map||!last||(!baPacket.delayed && last->mnId!=baPacket.kf) ||
                   std::llabs(std::llround(mpTracker->mCurrentFrame.mTimeStamp*1e9)-baPacket.stamp)>2000 ||
                   (!baPacket.delayed && std::llabs(std::llround(last->mTimeStamp*1e9)-baPacket.stamp)>2000) || b2bWaiting ||
                   (!noLineFrontend && std::llabs(map->ReadLineMap().lidarReadyNs-baPacket.readyStamp)>2000))
                    throw std::runtime_error("stale_or_unready_visual_owner");
                if(!baStoppedMapper){
                    if(mpLocalMapper->KeyframesInQueue()!=0)return;
                    mpLocalMapper->RequestStop();baStoppedMapper=true;return;
                }
                if(!mpLocalMapper->isStopped())return;
                if(mpLocalMapper->KeyframesInQueue()!=0)throw std::runtime_error("mapper_not_drained");
                if(baPacket.delayed){
                    if(!noLineFrontend||baPacket.hasPointMeta)throw std::runtime_error("async_requires_point_only_plain_geometry");
                    std::unique_lock<std::mutex> lock(map->mMutexMapUpdate);
                    std::map<uint64_t,KeyFrame*> frames;for(auto* k:map->GetAllKeyFrames())if(k&&!k->isBad())frames[k->mnId]=k;
                    auto anchor=frames.find(baPacket.kf);if(anchor==frames.end())throw std::runtime_error("async_anchor_culled");
                    std::map<uint64_t,Sophus::SE3f> corrections;std::map<uint64_t,Eigen::Vector3f> direct;
                    for(const auto& item:baPacket.keyframes){auto k=frames.find(item.id);if(k!=frames.end())corrections[item.id]=baCamera(item.camera)*k->second->GetPose();}
                    if(!corrections.count(baPacket.kf))throw std::runtime_error("async_missing_anchor_correction");
                    baLaterPoses.clear();const auto C=corrections.at(baPacket.kf);
                    for(auto& item:frames)if(item.second->mTimeStamp*1e9>baPacket.anchorStamp+2000){baLaterPoses.emplace(item.first,C*item.second->GetPoseInverse());corrections.emplace(item.first,C);}
                    for(const auto& point:baPacket.points)direct[point.id]=Eigen::Vector3f(point.p[0],point.p[1],point.p[2]);
                    baProposedPoints.clear();
                    for(auto* point:map->GetAllMapPoints())if(point&&!point->isBad()){
                        auto it=direct.find(point->mnId);Eigen::Vector3f value=point->GetWorldPos();
                        if(it!=direct.end())value=it->second;
                        else if(auto* ref=point->GetReferenceKeyFrame()){auto c=corrections.find(ref->mnId);if(c!=corrections.end())value=c->second*value;}
                        baProposedPoints[point->mnId]=value;
                    }
                    baProposedRevision=map->GetMapChangeIndex();const auto path=lvi_ba_feedback::directory()+"/proposed_geometry";
                    {std::ofstream f(path+".tmp");f<<std::setprecision(17)<<baPacket.run<<' '<<baPacket.seq<<' '<<baPacket.stamp<<' '<<baPacket.map<<' '<<baProposedRevision<<' '<<baProposedPoints.size()<<'\n';for(auto& kv:baProposedPoints)f<<kv.first<<' '<<kv.second.transpose()<<'\n';}
                    if(std::rename((path+".tmp").c_str(),path.c_str()))throw std::runtime_error("geometry_publish_failed");
                }
                baRun=baPacket.run;baPrepared=true;
                lvi_ba_feedback::ack("visual",baPacket,"prepared");
            }
            if(!lvi_ba_feedback::committed(baPacket))return;
            auto* map=mpAtlas->GetCurrentMap();
            std::unique_lock<std::mutex> lock(map->mMutexMapUpdate);
            std::map<uint64_t,KeyFrame*> frames;
            for(auto* k:map->GetAllKeyFrames())if(k&&!k->isBad())frames[k->mnId]=k;
            if(!frames.count(baPacket.kf))throw std::runtime_error("target_keyframe_disappeared");
            const auto oldCurrent=baPacket.delayed?mpTracker->mCurrentFrame.GetPose().inverse():frames.at(baPacket.kf)->GetPoseInverse();
            if(baPacket.delayed){
                if(map->GetMapChangeIndex()!=baProposedRevision)throw std::runtime_error("prepared_map_changed");
                lvi_ba_feedback::replayed(baPacket,baPacket.after,baPacket.gravity,baPacket.extrinsic,baPacket.covariance);
            }
            std::map<uint64_t,Sophus::SE3f> corrections;
            for(const auto& item:baPacket.keyframes){
                auto f=frames.find(item.id);if(f==frames.end())continue;
                if(std::llabs(std::llround(f->second->mTimeStamp*1e9)-item.stamp)>2000)
                    throw std::runtime_error("keyframe_stamp_mismatch");
                corrections[item.id]=baCamera(item.camera)*f->second->GetPose();
            }
            size_t erasedAssociations=0,missingAssociations=0;
            std::map<uint64_t,MapPoint*> livePoints;for(auto* point:map->GetAllMapPoints())if(point&&!point->isBad())livePoints[point->mnId]=point;
            if(baPacket.hasPointMeta){
                for(const auto& r:baPacket.rejections){auto k=frames.find(r.kf);auto p=livePoints.find(r.id);
                    if(k==frames.end()||p==livePoints.end()||p->second->isBad()||!p->second->IsInKeyFrame(k->second)){++missingAssociations;continue;}
                    k->second->EraseMapPointMatch(p->second);p->second->EraseObservation(k->second);++erasedAssociations;
                    if(p->second->isBad())baBadPoints.insert(r.id);else p->second->ComputeDistinctiveDescriptors();
                    if(r.kf==baPacket.kf){for(auto* f:{&mpTracker->mCurrentFrame,&mpTracker->mLastFrame})
                        if(std::llabs(std::llround(f->mTimeStamp*1e9)-baPacket.stamp)<=2000)
                            for(size_t i=0;i<f->mvpMapPoints.size();++i)if(f->mvpMapPoints[i]&&f->mvpMapPoints[i]->mnId==r.id){f->mvpMapPoints[i]=nullptr;if(i<f->mvbOutlier.size())f->mvbOutlier[i]=true;}}
                }
            }
            std::map<uint64_t,std::array<double,3>> points;
            for(const auto& point:baPacket.points)points[point.id]=point.p;
            for(auto* point:map->GetAllMapPoints()){
                if(!point||point->isBad())continue;
                if(baPacket.delayed){auto p=baProposedPoints.find(point->mnId);if(p==baProposedPoints.end())throw std::runtime_error("prepared_point_set_changed");point->SetWorldPos(p->second);continue;}
                auto it=points.find(point->mnId);
                if(it!=points.end())point->SetWorldPos(Eigen::Vector3f(it->second[0],it->second[1],it->second[2]));
                else if(auto* reference=point->GetReferenceKeyFrame()){
                    auto c=corrections.find(reference->mnId);
                    if(c!=corrections.end()){point->SetWorldPos(c->second*point->GetWorldPos());
                        auto cov=baPointCovariances.find(point->mnId);if(cov!=baPointCovariances.end()){const Eigen::Matrix3d R=c->second.rotationMatrix().cast<double>();cov->second=(R*cov->second*R.transpose()).eval();}}

                }
            }
            for(const auto& item:baPacket.keyframes){
                auto f=frames.find(item.id);if(f==frames.end())continue;
                f->second->SetPose(baCamera(item.camera).inverse());
                f->second->SetVelocity(Eigen::Vector3f(item.camera[7],item.camera[8],item.camera[9]));
                f->second->SetNewBias(IMU::Bias(item.camera[13],item.camera[14],item.camera[15],
                                              item.camera[10],item.camera[11],item.camera[12]));
            }
            for(const auto& kv:baLaterPoses)if(baPacket.delayed){auto k=frames.find(kv.first);if(k!=frames.end())k->second->SetPose(kv.second.inverse());}
            // State array layout: p(0:3), q(3:7), v(7:10), bg(10:13), ba(13:16).
            for(auto* point:map->GetAllMapPoints())if(point&&!point->isBad())point->UpdateNormalAndDepth();
            std::map<uint64_t,std::array<double,6>> geometry;
            for(const auto& line:baPacket.lines)geometry[line.id]=line.nd;
            const auto previousMapRevision=map->GetMapChangeIndex();
            map->ApplyBaLines(geometry,corrections);map->IncreaseChangeIndex();
            const auto nextMapRevision=map->GetMapChangeIndex();
            auto newCurrent=frames.at(baPacket.kf)->GetPoseInverse();
            if(baPacket.delayed){
                std::ifstream f(lvi_ba_feedback::directory()+"/tip_camera");uint64_t run=0,seq=0;int64_t stamp=0;lvi_ba_feedback::State camera;
                if(!(f>>run>>seq>>stamp)||run!=baPacket.run||seq!=baPacket.seq||stamp!=baPacket.stamp)throw std::runtime_error("stale_tip_camera");lvi_ba_feedback::state(f,camera);newCurrent=baCamera(camera);
            }
            const auto correction=newCurrent*oldCurrent.inverse();
            if(mpTracker->mLastFrame.isSet())
                mpTracker->mLastFrame.SetPose(mpTracker->mLastFrame.GetPose()*correction.inverse());
            mpTracker->mCurrentFrame.SetPose(newCurrent.inverse());
            const auto& currentState=baPacket.after;
            const Eigen::Vector3f currentVelocity(currentState[7],currentState[8],currentState[9]);
            const IMU::Bias currentBias(currentState[13],currentState[14],currentState[15],currentState[10],currentState[11],currentState[12]);
            mpTracker->mCurrentFrame.SetVelocity(currentVelocity);mpTracker->mCurrentFrame.SetNewBias(currentBias);
            if(std::abs(mpTracker->mLastFrame.mTimeStamp-mpTracker->mCurrentFrame.mTimeStamp)<1e-6){
                mpTracker->mLastFrame.SetVelocity(currentVelocity);mpTracker->mLastFrame.SetNewBias(currentBias);
            }
            // UpdateLastFrame() reconstructs the latest pose from this relative
            // cache on the next Track call; keep it consistent with BA as well.
            if(!mpTracker->mlRelativeFramePoses.empty() && !mpTracker->mlpReferences.empty()){
                auto* reference=mpTracker->mlpReferences.back();
                if(reference && !reference->isBad())
                    mpTracker->mlRelativeFramePoses.back()=mpTracker->mCurrentFrame.GetPose()*reference->GetPoseInverse();
            }
            mpTracker->mLioRwcCurrent=cv::Mat(3,3,CV_64F);
            mpTracker->mLioTwcCurrent=cv::Mat(3,1,CV_64F);
            for(int i=0;i<3;++i){
                mpTracker->mLioTwcCurrent.at<double>(i)=newCurrent.translation()[i];
                for(int j=0;j<3;++j)mpTracker->mLioRwcCurrent.at<double>(i,j)=newCurrent.rotationMatrix()(i,j);
            }
            mpTracker->mbLioPoseCurrent=true;mpTracker->mLioPoseModeCurrent=1;
            mpTracker->mLioTimestampCurrent=baPacket.stamp*1e-9;
            mpTracker->mbLioPoseLast=false;
            mpTracker->SetC2C5APreview(newCurrent,false,baPacket.stamp*1e-9);
            {std::lock_guard<std::mutex> preview(mPreviewMutex);mPreviewQueue.clear();}
            if(baPacket.hasPointMeta){
                std::set<uint64_t> valid;for(auto* p:map->GetAllMapPoints())if(p&&!p->isBad())valid.insert(p->mnId);
                for(auto it=baPointCovariances.begin();it!=baPointCovariances.end();)if(!valid.count(it->first)){baBadPoints.insert(it->first);it=baPointCovariances.erase(it);}else ++it;
                for(const auto& p:livePoints)if(p.second->isBad())baBadPoints.insert(p.first);
                for(const auto& c:baPacket.pointCovariances)if(valid.count(c.id))baPointCovariances[c.id]=Eigen::Map<const Eigen::Matrix<double,3,3,Eigen::RowMajor>>(c.c.data());
                lvi_ba_feedback::writePointState(baPacket,baPointCovariances,baBadPoints);
                std::ofstream audit(lvi_ba_feedback::directory()+"/visual_point_sync.csv",std::ios::app);audit<<baPacket.seq<<','<<baPacket.stamp<<','<<baPacket.rejections.size()<<','<<erasedAssociations<<','<<missingAssociations<<','<<baPointCovariances.size()<<','<<baBadPoints.size()<<'\n';
            }
            lock.unlock();
            baApplied=baPacket.seq;baPrepared=false;lviFastTransaction=false;
            mpLocalMapper->Release();baStoppedMapper=false;
            lvi_ba_feedback::ack("visual",baPacket,"applied",
                "map_revision "+std::to_string(baPacket.map)+" "+std::to_string(previousMapRevision)+" "+std::to_string(nextMapRevision));
            std::cout<<"[LVI-BA-FEEDBACK-VISUAL] seq="<<baApplied<<" stamp="<<baPacket.stamp
                     <<" kf="<<baPacket.kf<<" points="<<baPacket.points.size()<<" lines="<<baPacket.lines.size()<<std::endl;
        }catch(const std::exception& error){
            lvi_ba_feedback::ack("visual",baPacket,"rejected",error.what());
            // Fail closed: the controller must stop the replay. Never resume
            // input with partially committed state/map geometry.
            throw;
        }
    };
    while(!mbStopLidarAsync.load())
    {
        if(!mpLidarVisualPreprocessor) break;
        pollBa();
        if(eventCommit){
            const auto work=mpLidarVisualPreprocessor->WaitForTrackingWork(frame);
            if(mbStopLidarAsync.load() ||
               work==LidarVisualPreprocessor::TrackingWork::Stopped) break;
            if(work==LidarVisualPreprocessor::TrackingWork::Idle)continue;
            if(work==LidarVisualPreprocessor::TrackingWork::DepthReady){
                consumeDepthResult("depth_event",false);
                continue;
            }
            // A result can arrive just after the wait selected an image.
            consumeDepthResult("before_frame",true);
        }else if(!mpLidarVisualPreprocessor->WaitForFrame(frame)) break;
        if(mbStopLidarAsync.load()) break;
        mpTracker->ReviewLioProjectionMatches(*mpLidarVisualPreprocessor,frame.timestamp);

        // Phase 1: preprocessing is asynchronous; Tracking still uses the existing monocular path.
        // LIDAR_DEPTH_GEOM_DIAG_V1
        mpTracker->SetLidarSourceWorldDiag(frame.sparseSourceWorld);
        // Feature extraction may start before the exact exposure prediction.
        // The Frame::ExtractORB hook runs only on this tracking thread and gates
        // projection matching after extraction, never image ingress.
        Sophus::SE3f previewTwc;
        lviAfterOrb=[&,this]{
            const auto begin=std::chrono::system_clock::now();
            bool valid=false;
            const auto deadline=std::chrono::steady_clock::now()+std::chrono::milliseconds(40);
            do {
                {std::lock_guard<std::mutex> l(mPreviewMutex);
                 auto it=std::lower_bound(mPreviewQueue.begin(),mPreviewQueue.end(),frame.timestamp-0.000002,
                    [](const PreviewSample& p,double t){return p.stamp<t;});
                 if(it!=mPreviewQueue.end() && std::abs(it->stamp-frame.timestamp)<=0.000002){previewTwc=it->Twc;valid=true;}}
                if(valid || !mpTracker->GetLastKeyFrame() || mbStopLidarAsync.load())break;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }while(std::chrono::steady_clock::now()<deadline);
            mpTracker->SetC2C5APreview(previewTwc,valid,frame.timestamp);
            if(previewAudit){std::lock_guard<std::mutex> l(mPreviewMutex);previewAudit<<std::llround(frame.timestamp*1e9)<<','<<frame.sequence<<','<<valid<<','<<mPreviewQueue.size()<<','<<(mPreviewQueue.empty()?0:std::llround(mPreviewQueue.front().stamp*1e9))<<','<<(mPreviewQueue.empty()?0:std::llround(mPreviewQueue.back().stamp*1e9))<<'\n';previewAudit.flush();}
            static std::ofstream gate(std::string(std::getenv("LVI_BA_BARRIER_DIR"))+"/orb_prediction_gate.csv");
            static bool header=false;if(!header){gate<<"stamp_ns,orb_done_ns,match_gate_ns,valid\n";header=true;}
            gate<<std::llround(frame.timestamp*1e9)<<','<<std::chrono::duration_cast<std::chrono::nanoseconds>(begin.time_since_epoch()).count()<<','<<std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count()<<','<<valid<<'\n'<<std::flush;
        };
        struct ClearOrbGate {~ClearOrbGate(){lviAfterOrb={};}} clearOrbGate;

        std::unordered_set<uint64_t> history;
        std::unordered_set<uint64_t> historyObs1;
        if (mapPointAudit.is_open()) {
            if (auto* map=mpAtlas->GetCurrentMap()) {
                for (auto* mp:map->GetAllMapPoints()) {
                    if (!mp || mp->isBad()) continue;
                    const auto observations=mp->Observations();
                    if (observations<=0) continue;
                    history.insert(mp->mnId);
                    if (observations==1) historyObs1.insert(mp->mnId);
                }
            }
        }
        if(const char* auditPath=std::getenv("LVI_DEPTH_FRAME_AUDIT")){
            static std::ofstream audit(auditPath,std::ios::trunc);
            static bool header=false;
            if(!header){audit<<"stamp_ns,sequence,state_before,has_existing_kf,depth_pixels\n";header=true;}
            size_t depthPixels=0;
            for(int y=0;y<frame.sparseDepth.rows;++y){
                const float* row=frame.sparseDepth.ptr<float>(y);
                for(int x=0;x<frame.sparseDepth.cols;++x)
                    depthPixels+=std::isfinite(row[x]) && row[x]>0;
            }
            audit<<std::llround(frame.timestamp*1e9)<<','<<frame.sequence<<','
                 <<int(mpTracker->mState)<<','<<(mpTracker->GetLastKeyFrame()!=nullptr)<<','<<depthPixels<<'\n';
            audit.flush();
        }
        const auto rt_track_begin=std::chrono::system_clock::now();
        try {
            TrackMonocularLidar(frame.image,frame.sparseDepth,frame.timestamp,
                               vector<IMU::Point>(),"",frame.allowedMask,
                               frame.lioRwc,frame.lioTwc,
                               frame.hasLioPose,frame.lioPoseMode);
        } catch(const LviMaskUnavailable&) {
            continue;
        }
        const auto rt_track_end=std::chrono::system_clock::now();
        logKeyframe();
        // C2C5B2B1: publish observations BEFORE any delayed KF / MP work.
        // This packet contains only existing historical MP matches, never
        // features that will be born from the current image later.
        if(mLviTrackCallback)
        {

            LviVisualTrackPacket packet=mpTracker->TakeLviVisualTracks();
            // Camera acquisition timestamp, NOT completion or publish time.
            packet.image_timestamp=frame.timestamp;
            packet.tracking_frame_id=static_cast<uint64_t>(mpTracker->mCurrentFrame.mnId);
            mLviTrackCallback(packet);
            if (mapPointAudit.is_open()) {
                size_t matched=0,matchedObs1=0,inliers=0,inlierObs1=0;
                for (const auto& track:packet.tracks) {
                    if (!history.count(track.map_point_id)) continue;
                    const bool obs1=historyObs1.count(track.map_point_id);
                    ++matched;
                    matchedObs1+=obs1;
                    if (track.orb_opt_inlier) {
                        ++inliers;
                        inlierObs1+=obs1;
                    }
                }
                mapPointAudit << packet.tracking_frame_id << ',' << std::llround(frame.timestamp*1e9)
                    << ',' << packet.map_id << ',' << packet.has_local_tracking
                    << ',' << history.size() << ',' << historyObs1.size()
                    << ',' << matched << ',' << matchedObs1 << ',' << inliers << ',' << inlierObs1 << '\n';
                if (frame.sequence%20==0) mapPointAudit.flush();
            }
        }

        const auto rt_publish_end=std::chrono::system_clock::now();
        const char* rt_trace=std::getenv("LVI_RT_TRACE");
        if(rt_trace && rt_trace[0]=='1' && rt_trace[1]=='\0'){
            static std::ofstream csv("/tmp/lvi_rt_orb_track.csv",std::ios::out|std::ios::trunc);
            static uint64_t count=0;
            if(csv){
                if(count==0)csv<<"stamp_ns,seq,track_begin_sys_ns,track_end_sys_ns,publish_end_sys_ns,track_ms,publish_callback_ms\n";
                const auto ns=[](const std::chrono::system_clock::time_point &t){
                    return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
                };
                csv<<std::llround(frame.timestamp*1e9)<<','<<frame.sequence<<','
                   <<ns(rt_track_begin)<<','<<ns(rt_track_end)<<','<<ns(rt_publish_end)<<','
                   <<std::chrono::duration<double,std::milli>(rt_track_end-rt_track_begin).count()<<','
                   <<std::chrono::duration<double,std::milli>(rt_publish_end-rt_track_end).count()<<'\n';
                if(++count%25==0)csv.flush();
            }
        }
        // LVI_C2C5B_FAST_TRACK: empty depth is safe after ORB has a map.
        // The preprocessor will periodically admit a dense KF candidate frame;
        // never allow a preview-only pose to seed permanent MapPoints.
        mpLidarVisualPreprocessor->SetTrackingActive(mpTracker->mState==Tracking::OK);
        // This is a future-frame hint, not a synchronous depth query in
        // TrackMonocularLidar, and not a second camera pose estimator.
        const uint64_t currentId=mpTracker->mCurrentFrame.mnId;
        // Catch completion during Track, but publish this image's observations
        // before any delayed KF work. The async worker never mutates the Atlas.
        consumeDepthResult("after_frame",true);
        // Exposure-time adaptive scheduling owns the request cadence. Keeping
        // the legacy second frame-count gate here would silently force 10 frames.
        const bool adaptiveKeyframes=mpTracker->AdaptiveLviKeyframesEnabled();
        if(mpTracker->C2C5BDenseCandidateDue(densePeriod) &&
           (adaptiveKeyframes || currentId>=lastDenseRequestFrame+densePeriod)){
            if(b2bCommit){
                if(!b2bWaiting && b2Async &&
                   mpTracker->CaptureC2C5B2B(frame.sequence,frame.timestamp)){
                    if(mpLidarVisualPreprocessor->RequestAsyncDepthAudit(
                           frame.sequence,frame.timestamp,
                           frame.image.cols,frame.image.rows)){
                        b2bWaiting=true;
                        b2bRequestedSeq=frame.sequence;
                        b2bRequestedStamp=frame.timestamp;
                        b2bRequestedEpoch=mpLidarVisualPreprocessor->GetC2C5B2BReadyEpoch();
                        lastDenseRequestFrame=currentId;
                    }else mpTracker->DropC2C5B2B("async_depth_request_rejected");
                }
            }else if(b2Async && currentId<lastSyncBirthRequestFrame+b2SyncBirthPeriod){
                if(mpLidarVisualPreprocessor->RequestAsyncDepthAudit(
                       frame.sequence,frame.timestamp,frame.image.cols,frame.image.rows))
                    lastDenseRequestFrame=currentId;
            }else{
                // Preserve a periodic B1 authoritative keyframe path.
                // B2 shadow results never seed MP or replace LiDAR posterior.
                mpLidarVisualPreprocessor->RequestDenseCandidate();
                lastDenseRequestFrame=currentId;
                if(b2Async)lastSyncBirthRequestFrame=currentId;
            }
        }

        if(const char* barrier=std::getenv("LVI_BA_BARRIER_DIR")){
            const std::string path=std::string(barrier)+"/frame_done",tmp=path+".tmp";
            {std::ofstream f(tmp);auto* last=mpTracker->GetLastKeyFrame();
             f<<std::llround(frame.timestamp*1e9)<<' '<<b2bWaiting<<' '
              <<(last?static_cast<long long>(last->mnId):-1)<<'\n';}
            if(std::rename(tmp.c_str(),path.c_str()))throw std::runtime_error("frame_barrier_write_failed");
        }


    }
}

void System::StopLidarAsync()
{
    if(mbStopLidarAsync.exchange(true)) return;
    if(mpLidarVisualPreprocessor) mpLidarVisualPreprocessor->Stop();
    if(mptLidarTracking)
    {
        if(mptLidarTracking->joinable()) mptLidarTracking->join();
        delete mptLidarTracking;
        mptLidarTracking=nullptr;
    }
}

Sophus::SE3f System::TrackStereo(const cv::Mat &imLeft, const cv::Mat &imRight, const double &timestamp, const vector<IMU::Point>& vImuMeas, string filename)
{
    if(mSensor!=STEREO && mSensor!=IMU_STEREO)
    {
        cerr << "ERROR: you called TrackStereo but input sensor was not set to Stereo nor Stereo-Inertial." << endl;
        exit(-1);
    }

    cv::Mat imLeftToFeed, imRightToFeed;
    if(settings_ && settings_->needToRectify()){
        cv::Mat M1l = settings_->M1l();
        cv::Mat M2l = settings_->M2l();
        cv::Mat M1r = settings_->M1r();
        cv::Mat M2r = settings_->M2r();

        cv::remap(imLeft, imLeftToFeed, M1l, M2l, cv::INTER_LINEAR);
        cv::remap(imRight, imRightToFeed, M1r, M2r, cv::INTER_LINEAR);
    }
    else if(settings_ && settings_->needToResize()){
        cv::resize(imLeft,imLeftToFeed,settings_->newImSize());
        cv::resize(imRight,imRightToFeed,settings_->newImSize());
    }
    else{
        imLeftToFeed = imLeft.clone();
        imRightToFeed = imRight.clone();
    }

    // Check mode change
    {
        unique_lock<mutex> lock(mMutexMode);
        if(mbActivateLocalizationMode)
        {
            mpLocalMapper->RequestStop();

            // Wait until Local Mapping has effectively stopped
            while(!mpLocalMapper->isStopped())
            {
                usleep(1000);
            }

            mpTracker->InformOnlyTracking(true);
            mbActivateLocalizationMode = false;
        }
        if(mbDeactivateLocalizationMode)
        {
            mpTracker->InformOnlyTracking(false);
            mpLocalMapper->Release();
            mbDeactivateLocalizationMode = false;
        }
    }

    // Check reset
    {
        unique_lock<mutex> lock(mMutexReset);
        if(mbReset)
        {
            mpTracker->Reset();
            mbReset = false;
            mbResetActiveMap = false;
        }
        else if(mbResetActiveMap)
        {
            mpTracker->ResetActiveMap();
            mbResetActiveMap = false;
        }
    }

    if (mSensor == System::IMU_STEREO)
        for(size_t i_imu = 0; i_imu < vImuMeas.size(); i_imu++)
            mpTracker->GrabImuData(vImuMeas[i_imu]);

    // std::cout << "start GrabImageStereo" << std::endl;
    Sophus::SE3f Tcw = mpTracker->GrabImageStereo(imLeftToFeed,imRightToFeed,timestamp,filename);

    // std::cout << "out grabber" << std::endl;

    unique_lock<mutex> lock2(mMutexState);
    mTrackingState = mpTracker->mState;
    mTrackedMapPoints = mpTracker->mCurrentFrame.mvpMapPoints;
    mTrackedKeyPointsUn = mpTracker->mCurrentFrame.mvKeysUn;

    return Tcw;
}

Sophus::SE3f System::TrackRGBD(const cv::Mat &im, const cv::Mat &depthmap, const double &timestamp, const vector<IMU::Point>& vImuMeas, string filename, const cv::Mat &allowedMask)
{
    if(mSensor!=RGBD  && mSensor!=IMU_RGBD)
    {
        cerr << "ERROR: you called TrackRGBD but input sensor was not set to RGBD." << endl;
        exit(-1);
    }

    cv::Mat imToFeed = im.clone();
    cv::Mat imDepthToFeed = depthmap.clone();
    cv::Mat allowedMaskToFeed;

    if(!allowedMask.empty())
    {
        if(allowedMask.type() != CV_8UC1)
            throw std::invalid_argument("TrackRGBD allowedMask must be CV_8UC1");

        if(allowedMask.size() != im.size())
            throw std::invalid_argument("TrackRGBD allowedMask size must match RGB image");

        allowedMaskToFeed = allowedMask.clone();
    }

    if(settings_ && settings_->needToResize()){
        cv::Mat resizedIm;
        cv::resize(im,resizedIm,settings_->newImSize());
        imToFeed = resizedIm;

        cv::resize(depthmap,imDepthToFeed,settings_->newImSize());

        if(!allowedMask.empty())
            cv::resize(allowedMask,allowedMaskToFeed,settings_->newImSize(),0,0,cv::INTER_NEAREST);
    }

    // Check mode change
    {
        unique_lock<mutex> lock(mMutexMode);
        if(mbActivateLocalizationMode)
        {
            mpLocalMapper->RequestStop();

            // Wait until Local Mapping has effectively stopped
            while(!mpLocalMapper->isStopped())
            {
                usleep(1000);
            }

            mpTracker->InformOnlyTracking(true);
            mbActivateLocalizationMode = false;
        }
        if(mbDeactivateLocalizationMode)
        {
            mpTracker->InformOnlyTracking(false);
            mpLocalMapper->Release();
            mbDeactivateLocalizationMode = false;
        }
    }

    // Check reset
    {
        unique_lock<mutex> lock(mMutexReset);
        if(mbReset)
        {
            mpTracker->Reset();
            mbReset = false;
            mbResetActiveMap = false;
        }
        else if(mbResetActiveMap)
        {
            mpTracker->ResetActiveMap();
            mbResetActiveMap = false;
        }
    }

    if (mSensor == System::IMU_RGBD)
        for(size_t i_imu = 0; i_imu < vImuMeas.size(); i_imu++)
            mpTracker->GrabImuData(vImuMeas[i_imu]);

    Sophus::SE3f Tcw = mpTracker->GrabImageRGBD(imToFeed,imDepthToFeed,timestamp,filename,allowedMaskToFeed);

    unique_lock<mutex> lock2(mMutexState);
    mTrackingState = mpTracker->mState;
    mTrackedMapPoints = mpTracker->mCurrentFrame.mvpMapPoints;
    mTrackedKeyPointsUn = mpTracker->mCurrentFrame.mvKeysUn;
    return Tcw;
}

Sophus::SE3f System::TrackMonocularLidar(
    const cv::Mat &im,
    const cv::Mat &lidarDepth,
    const double &timestamp,
    const vector<IMU::Point>& vImuMeas,
    string filename,
    const cv::Mat &allowedMask,
    const cv::Mat &lioRwc,
    const cv::Mat &lioTwc,
    bool hasLioPose,
    int lioPoseMode)
{

    {
        unique_lock<mutex> lock(mMutexReset);
        if(mbShutDown)
            return Sophus::SE3f();
    }

    if(mSensor!=MONOCULAR && mSensor!=IMU_MONOCULAR)
    {
        cerr << "ERROR: you called TrackMonocular but input sensor was not set to Monocular nor Monocular-Inertial." << endl;
        exit(-1);
    }

    cv::Mat imToFeed = im.clone();
    if(settings_ && settings_->needToResize()){
        cv::Mat resizedIm;
        cv::resize(im,resizedIm,settings_->newImSize());
        imToFeed = resizedIm;
    }

    // Check mode change
    {
        unique_lock<mutex> lock(mMutexMode);
        if(mbActivateLocalizationMode)
        {
            mpLocalMapper->RequestStop();

            // Wait until Local Mapping has effectively stopped
            while(!mpLocalMapper->isStopped())
            {
                usleep(1000);
            }

            mpTracker->InformOnlyTracking(true);
            mbActivateLocalizationMode = false;
        }
        if(mbDeactivateLocalizationMode)
        {
            mpTracker->InformOnlyTracking(false);
            mpLocalMapper->Release();
            mbDeactivateLocalizationMode = false;
        }
    }

    // Check reset
    {
        unique_lock<mutex> lock(mMutexReset);
        if(mbReset)
        {
            mpTracker->Reset();
            mbReset = false;
            mbResetActiveMap = false;
        }
        else if(mbResetActiveMap)
        {
            cout << "SYSTEM-> Reseting active map in monocular case" << endl;
            mpTracker->ResetActiveMap();
            mbResetActiveMap = false;
        }
    }

    if (mSensor == System::IMU_MONOCULAR)
        for(size_t i_imu = 0; i_imu < vImuMeas.size(); i_imu++)
            mpTracker->GrabImuData(vImuMeas[i_imu]);

    cv::Mat depthToFeed = lidarDepth;
    if(!depthToFeed.empty() && depthToFeed.size()!=imToFeed.size())
        cv::resize(lidarDepth,depthToFeed,imToFeed.size(),0,0,cv::INTER_NEAREST);

    Sophus::SE3f Tcw = mpTracker->GrabImageMonocularLidar(
        imToFeed,depthToFeed,timestamp,filename,allowedMask,
        lioRwc,lioTwc,hasLioPose,lioPoseMode);

    unique_lock<mutex> lock2(mMutexState);
    mTrackingState = mpTracker->mState;
    mTrackedMapPoints = mpTracker->mCurrentFrame.mvpMapPoints;
    mTrackedKeyPointsUn = mpTracker->mCurrentFrame.mvKeysUn;

    return Tcw;
}

Sophus::SE3f System::TrackMonocular(const cv::Mat &im, const double &timestamp, const vector<IMU::Point>& vImuMeas, string filename, const cv::Mat &allowedMask)
{

    {
        unique_lock<mutex> lock(mMutexReset);
        if(mbShutDown)
            return Sophus::SE3f();
    }

    if(mSensor!=MONOCULAR && mSensor!=IMU_MONOCULAR)
    {
        cerr << "ERROR: you called TrackMonocular but input sensor was not set to Monocular nor Monocular-Inertial." << endl;
        exit(-1);
    }

    cv::Mat imToFeed = im.clone();
    if(settings_ && settings_->needToResize()){
        cv::Mat resizedIm;
        cv::resize(im,resizedIm,settings_->newImSize());
        imToFeed = resizedIm;
    }

    // Check mode change
    {
        unique_lock<mutex> lock(mMutexMode);
        if(mbActivateLocalizationMode)
        {
            mpLocalMapper->RequestStop();

            // Wait until Local Mapping has effectively stopped
            while(!mpLocalMapper->isStopped())
            {
                usleep(1000);
            }

            mpTracker->InformOnlyTracking(true);
            mbActivateLocalizationMode = false;
        }
        if(mbDeactivateLocalizationMode)
        {
            mpTracker->InformOnlyTracking(false);
            mpLocalMapper->Release();
            mbDeactivateLocalizationMode = false;
        }
    }

    // Check reset
    {
        unique_lock<mutex> lock(mMutexReset);
        if(mbReset)
        {
            mpTracker->Reset();
            mbReset = false;
            mbResetActiveMap = false;
        }
        else if(mbResetActiveMap)
        {
            cout << "SYSTEM-> Reseting active map in monocular case" << endl;
            mpTracker->ResetActiveMap();
            mbResetActiveMap = false;
        }
    }

    if (mSensor == System::IMU_MONOCULAR)
        for(size_t i_imu = 0; i_imu < vImuMeas.size(); i_imu++)
            mpTracker->GrabImuData(vImuMeas[i_imu]);

    Sophus::SE3f Tcw = mpTracker->GrabImageMonocular(imToFeed,timestamp,filename,allowedMask);

    unique_lock<mutex> lock2(mMutexState);
    mTrackingState = mpTracker->mState;
    mTrackedMapPoints = mpTracker->mCurrentFrame.mvpMapPoints;
    mTrackedKeyPointsUn = mpTracker->mCurrentFrame.mvKeysUn;

    return Tcw;
}



void System::ActivateLocalizationMode()
{
    unique_lock<mutex> lock(mMutexMode);
    mbActivateLocalizationMode = true;
}

void System::DeactivateLocalizationMode()
{
    unique_lock<mutex> lock(mMutexMode);
    mbDeactivateLocalizationMode = true;
}

bool System::MapChanged()
{
    static int n=0;
    int curn = mpAtlas->GetLastBigChangeIdx();
    if(n<curn)
    {
        n=curn;
        return true;
    }
    else
        return false;
}

void System::Reset()
{
    unique_lock<mutex> lock(mMutexReset);
    mbReset = true;
}

void System::ResetActiveMap()
{
    unique_lock<mutex> lock(mMutexReset);
    mbResetActiveMap = true;
}

void System::Shutdown()
{
    StopLidarAsync();
    {
        unique_lock<mutex> lock(mMutexReset);
        mbShutDown = true;
    }

    cout << "Shutdown" << endl;

    mpLocalMapper->RequestFinish();
    mpLoopCloser->RequestFinish();
    /*if(mpViewer)
    {
        mpViewer->RequestFinish();
        while(!mpViewer->isFinished())
            usleep(5000);
    }*/

    // Wait until all thread have effectively stopped
    /*while(!mpLocalMapper->isFinished() || !mpLoopCloser->isFinished() || mpLoopCloser->isRunningGBA())
    {
        if(!mpLocalMapper->isFinished())
            cout << "mpLocalMapper is not finished" << endl;*/
        /*if(!mpLoopCloser->isFinished())
            cout << "mpLoopCloser is not finished" << endl;
        if(mpLoopCloser->isRunningGBA()){
            cout << "mpLoopCloser is running GBA" << endl;
            cout << "break anyway..." << endl;
            break;
        }*/
        /*usleep(5000);
    }*/

    if(!mStrSaveAtlasToFile.empty())
    {
        Verbose::PrintMess("Atlas saving to file " + mStrSaveAtlasToFile, Verbose::VERBOSITY_NORMAL);
        SaveAtlas(FileType::BINARY_FILE);
    }

    /*if(mpViewer)
        pangolin::BindToContext("ORB-SLAM2: Map Viewer");*/

#ifdef REGISTER_TIMES
    mpTracker->PrintTimeStats();
#endif


}

bool System::isShutDown() {
    unique_lock<mutex> lock(mMutexReset);
    return mbShutDown;
}

void System::SaveTrajectoryTUM(const string &filename)
{
    cout << endl << "Saving camera trajectory to " << filename << " ..." << endl;
    if(mSensor==MONOCULAR)
    {
        cerr << "ERROR: SaveTrajectoryTUM cannot be used for monocular." << endl;
        return;
    }

    vector<KeyFrame*> vpKFs = mpAtlas->GetAllKeyFrames();
    sort(vpKFs.begin(),vpKFs.end(),KeyFrame::lId);

    // Transform all keyframes so that the first keyframe is at the origin.
    // After a loop closure the first keyframe might not be at the origin.
    Sophus::SE3f Two = vpKFs[0]->GetPoseInverse();

    ofstream f;
    f.open(filename.c_str());
    f << fixed;

    // Frame pose is stored relative to its reference keyframe (which is optimized by BA and pose graph).
    // We need to get first the keyframe pose and then concatenate the relative transformation.
    // Frames not localized (tracking failure) are not saved.

    // For each frame we have a reference keyframe (lRit), the timestamp (lT) and a flag
    // which is true when tracking failed (lbL).
    list<ORB_SLAM3::KeyFrame*>::iterator lRit = mpTracker->mlpReferences.begin();
    list<double>::iterator lT = mpTracker->mlFrameTimes.begin();
    list<bool>::iterator lbL = mpTracker->mlbLost.begin();
    for(list<Sophus::SE3f>::iterator lit=mpTracker->mlRelativeFramePoses.begin(),
        lend=mpTracker->mlRelativeFramePoses.end();lit!=lend;lit++, lRit++, lT++, lbL++)
    {
        if(*lbL)
            continue;

        KeyFrame* pKF = *lRit;

        Sophus::SE3f Trw;

        // If the reference keyframe was culled, traverse the spanning tree to get a suitable keyframe.
        while(pKF->isBad())
        {
            Trw = Trw * pKF->mTcp;
            pKF = pKF->GetParent();
        }

        Trw = Trw * pKF->GetPose() * Two;

        Sophus::SE3f Tcw = (*lit) * Trw;
        Sophus::SE3f Twc = Tcw.inverse();

        Eigen::Vector3f twc = Twc.translation();
        Eigen::Quaternionf q = Twc.unit_quaternion();

        f << setprecision(6) << *lT << " " <<  setprecision(9) << twc(0) << " " << twc(1) << " " << twc(2) << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << endl;
    }
    f.close();
    // cout << endl << "trajectory saved!" << endl;
}

void System::SaveKeyFrameTrajectoryTUM(const string &filename)
{
    cout << endl << "Saving keyframe trajectory to " << filename << " ..." << endl;

    vector<KeyFrame*> vpKFs = mpAtlas->GetAllKeyFrames();
    sort(vpKFs.begin(),vpKFs.end(),KeyFrame::lId);

    // Transform all keyframes so that the first keyframe is at the origin.
    // After a loop closure the first keyframe might not be at the origin.
    ofstream f;
    f.open(filename.c_str());
    f << fixed;

    for(size_t i=0; i<vpKFs.size(); i++)
    {
        KeyFrame* pKF = vpKFs[i];

       // pKF->SetPose(pKF->GetPose()*Two);

        if(pKF->isBad())
            continue;

        Sophus::SE3f Twc = pKF->GetPoseInverse();
        Eigen::Quaternionf q = Twc.unit_quaternion();
        Eigen::Vector3f t = Twc.translation();
        f << setprecision(6) << pKF->mTimeStamp << setprecision(7) << " " << t(0) << " " << t(1) << " " << t(2)
          << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << endl;

    }

    f.close();
}

void System::SaveKeyFrameTrajectoryTUMLargestMap(const string &filename)
{
    cout << endl << "Saving keyframe trajectory to " << filename << " ..." << endl;

    // Atlas may contain multiple maps after tracking loss.
    // Each map has its own coordinate frame, so do not concatenate maps.
    // Save the largest non-empty map, matching the strategy already used
    // by the EuRoC trajectory export code.
    vector<Map*> vpMaps = mpAtlas->GetAllMaps();
    Map* pBiggerMap = nullptr;
    size_t maxKFs = 0;

    cout << "Atlas contains " << vpMaps.size() << " map(s):" << endl;

    for(Map* pMap : vpMaps)
    {
        if(!pMap || pMap->IsBad())
            continue;

        const size_t nKFs = pMap->GetAllKeyFrames().size();

        cout << "  Map " << pMap->GetId()
             << " has " << nKFs << " KF(s)" << endl;

        if(nKFs > maxKFs)
        {
            maxKFs = nKFs;
            pBiggerMap = pMap;
        }
    }

    if(!pBiggerMap || maxKFs == 0)
    {
        cerr << "ERROR: no non-empty map is available for TUM keyframe trajectory export." << endl;
        return;
    }

    vector<KeyFrame*> vpKFs = pBiggerMap->GetAllKeyFrames();
    sort(vpKFs.begin(),vpKFs.end(),KeyFrame::lId);

    ofstream f;
    f.open(filename.c_str());

    if(!f.is_open())
    {
        cerr << "ERROR: cannot open trajectory file: " << filename << endl;
        return;
    }

    f << fixed;

    size_t savedKFs = 0;

    for(size_t i=0; i<vpKFs.size(); i++)
    {
        KeyFrame* pKF = vpKFs[i];

        if(!pKF || pKF->isBad())
            continue;

        Sophus::SE3f Twc = pKF->GetPoseInverse();
        Eigen::Quaternionf q = Twc.unit_quaternion();
        Eigen::Vector3f t = Twc.translation();

        f << setprecision(6) << pKF->mTimeStamp
          << setprecision(7) << " "
          << t(0) << " " << t(1) << " " << t(2) << " "
          << q.x() << " " << q.y() << " " << q.z() << " " << q.w()
          << endl;

        ++savedKFs;
    }

    f.close();

    cout << "Saved " << savedKFs
         << " keyframe(s) from map "
         << pBiggerMap->GetId()
         << " to " << filename << endl;
}

void System::SaveTrajectoryEuRoC(const string &filename)
{

    cout << endl << "Saving trajectory to " << filename << " ..." << endl;
    /*if(mSensor==MONOCULAR)
    {
        cerr << "ERROR: SaveTrajectoryEuRoC cannot be used for monocular." << endl;
        return;
    }*/

    vector<Map*> vpMaps = mpAtlas->GetAllMaps();
    int numMaxKFs = 0;
    Map* pBiggerMap;
    std::cout << "There are " << std::to_string(vpMaps.size()) << " maps in the atlas" << std::endl;
    for(Map* pMap :vpMaps)
    {
        std::cout << "  Map " << std::to_string(pMap->GetId()) << " has " << std::to_string(pMap->GetAllKeyFrames().size()) << " KFs" << std::endl;
        if(pMap->GetAllKeyFrames().size() > numMaxKFs)
        {
            numMaxKFs = pMap->GetAllKeyFrames().size();
            pBiggerMap = pMap;
        }
    }

    vector<KeyFrame*> vpKFs = pBiggerMap->GetAllKeyFrames();
    sort(vpKFs.begin(),vpKFs.end(),KeyFrame::lId);

    // Transform all keyframes so that the first keyframe is at the origin.
    // After a loop closure the first keyframe might not be at the origin.
    Sophus::SE3f Twb; // Can be word to cam0 or world to b depending on IMU or not.
    if (mSensor==IMU_MONOCULAR || mSensor==IMU_STEREO || mSensor==IMU_RGBD)
        Twb = vpKFs[0]->GetImuPose();
    else
        Twb = vpKFs[0]->GetPoseInverse();

    ofstream f;
    f.open(filename.c_str());
    // cout << "file open" << endl;
    f << fixed;

    // Frame pose is stored relative to its reference keyframe (which is optimized by BA and pose graph).
    // We need to get first the keyframe pose and then concatenate the relative transformation.
    // Frames not localized (tracking failure) are not saved.

    // For each frame we have a reference keyframe (lRit), the timestamp (lT) and a flag
    // which is true when tracking failed (lbL).
    list<ORB_SLAM3::KeyFrame*>::iterator lRit = mpTracker->mlpReferences.begin();
    list<double>::iterator lT = mpTracker->mlFrameTimes.begin();
    list<bool>::iterator lbL = mpTracker->mlbLost.begin();

    //cout << "size mlpReferences: " << mpTracker->mlpReferences.size() << endl;
    //cout << "size mlRelativeFramePoses: " << mpTracker->mlRelativeFramePoses.size() << endl;
    //cout << "size mpTracker->mlFrameTimes: " << mpTracker->mlFrameTimes.size() << endl;
    //cout << "size mpTracker->mlbLost: " << mpTracker->mlbLost.size() << endl;


    for(auto lit=mpTracker->mlRelativeFramePoses.begin(),
        lend=mpTracker->mlRelativeFramePoses.end();lit!=lend;lit++, lRit++, lT++, lbL++)
    {
        //cout << "1" << endl;
        if(*lbL)
            continue;


        KeyFrame* pKF = *lRit;
        //cout << "KF: " << pKF->mnId << endl;

        Sophus::SE3f Trw;

        // If the reference keyframe was culled, traverse the spanning tree to get a suitable keyframe.
        if (!pKF)
            continue;

        //cout << "2.5" << endl;

        while(pKF->isBad())
        {
            //cout << " 2.bad" << endl;
            Trw = Trw * pKF->mTcp;
            pKF = pKF->GetParent();
            //cout << "--Parent KF: " << pKF->mnId << endl;
        }

        if(!pKF || pKF->GetMap() != pBiggerMap)
        {
            //cout << "--Parent KF is from another map" << endl;
            continue;
        }

        //cout << "3" << endl;

        Trw = Trw * pKF->GetPose()*Twb; // Tcp*Tpw*Twb0=Tcb0 where b0 is the new world reference

        // cout << "4" << endl;

        if (mSensor == IMU_MONOCULAR || mSensor == IMU_STEREO || mSensor==IMU_RGBD)
        {
            Sophus::SE3f Twb = (pKF->mImuCalib.mTbc * (*lit) * Trw).inverse();
            Eigen::Quaternionf q = Twb.unit_quaternion();
            Eigen::Vector3f twb = Twb.translation();
            f << setprecision(6) << 1e9*(*lT) << " " <<  setprecision(9) << twb(0) << " " << twb(1) << " " << twb(2) << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << endl;
        }
        else
        {
            Sophus::SE3f Twc = ((*lit)*Trw).inverse();
            Eigen::Quaternionf q = Twc.unit_quaternion();
            Eigen::Vector3f twc = Twc.translation();
            f << setprecision(6) << 1e9*(*lT) << " " <<  setprecision(9) << twc(0) << " " << twc(1) << " " << twc(2) << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << endl;
        }

        // cout << "5" << endl;
    }
    //cout << "end saving trajectory" << endl;
    f.close();
    cout << endl << "End of saving trajectory to " << filename << " ..." << endl;
}

void System::SaveTrajectoryEuRoC(const string &filename, Map* pMap)
{

    cout << endl << "Saving trajectory of map " << pMap->GetId() << " to " << filename << " ..." << endl;
    /*if(mSensor==MONOCULAR)
    {
        cerr << "ERROR: SaveTrajectoryEuRoC cannot be used for monocular." << endl;
        return;
    }*/

    int numMaxKFs = 0;

    vector<KeyFrame*> vpKFs = pMap->GetAllKeyFrames();
    sort(vpKFs.begin(),vpKFs.end(),KeyFrame::lId);

    // Transform all keyframes so that the first keyframe is at the origin.
    // After a loop closure the first keyframe might not be at the origin.
    Sophus::SE3f Twb; // Can be word to cam0 or world to b dependingo on IMU or not.
    if (mSensor==IMU_MONOCULAR || mSensor==IMU_STEREO || mSensor==IMU_RGBD)
        Twb = vpKFs[0]->GetImuPose();
    else
        Twb = vpKFs[0]->GetPoseInverse();

    ofstream f;
    f.open(filename.c_str());
    // cout << "file open" << endl;
    f << fixed;

    // Frame pose is stored relative to its reference keyframe (which is optimized by BA and pose graph).
    // We need to get first the keyframe pose and then concatenate the relative transformation.
    // Frames not localized (tracking failure) are not saved.

    // For each frame we have a reference keyframe (lRit), the timestamp (lT) and a flag
    // which is true when tracking failed (lbL).
    list<ORB_SLAM3::KeyFrame*>::iterator lRit = mpTracker->mlpReferences.begin();
    list<double>::iterator lT = mpTracker->mlFrameTimes.begin();
    list<bool>::iterator lbL = mpTracker->mlbLost.begin();

    //cout << "size mlpReferences: " << mpTracker->mlpReferences.size() << endl;
    //cout << "size mlRelativeFramePoses: " << mpTracker->mlRelativeFramePoses.size() << endl;
    //cout << "size mpTracker->mlFrameTimes: " << mpTracker->mlFrameTimes.size() << endl;
    //cout << "size mpTracker->mlbLost: " << mpTracker->mlbLost.size() << endl;


    for(auto lit=mpTracker->mlRelativeFramePoses.begin(),
        lend=mpTracker->mlRelativeFramePoses.end();lit!=lend;lit++, lRit++, lT++, lbL++)
    {
        //cout << "1" << endl;
        if(*lbL)
            continue;


        KeyFrame* pKF = *lRit;
        //cout << "KF: " << pKF->mnId << endl;

        Sophus::SE3f Trw;

        // If the reference keyframe was culled, traverse the spanning tree to get a suitable keyframe.
        if (!pKF)
            continue;

        //cout << "2.5" << endl;

        while(pKF->isBad())
        {
            //cout << " 2.bad" << endl;
            Trw = Trw * pKF->mTcp;
            pKF = pKF->GetParent();
            //cout << "--Parent KF: " << pKF->mnId << endl;
        }

        if(!pKF || pKF->GetMap() != pMap)
        {
            //cout << "--Parent KF is from another map" << endl;
            continue;
        }

        //cout << "3" << endl;

        Trw = Trw * pKF->GetPose()*Twb; // Tcp*Tpw*Twb0=Tcb0 where b0 is the new world reference

        // cout << "4" << endl;

        if (mSensor == IMU_MONOCULAR || mSensor == IMU_STEREO || mSensor==IMU_RGBD)
        {
            Sophus::SE3f Twb = (pKF->mImuCalib.mTbc * (*lit) * Trw).inverse();
            Eigen::Quaternionf q = Twb.unit_quaternion();
            Eigen::Vector3f twb = Twb.translation();
            f << setprecision(6) << 1e9*(*lT) << " " <<  setprecision(9) << twb(0) << " " << twb(1) << " " << twb(2) << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << endl;
        }
        else
        {
            Sophus::SE3f Twc = ((*lit)*Trw).inverse();
            Eigen::Quaternionf q = Twc.unit_quaternion();
            Eigen::Vector3f twc = Twc.translation();
            f << setprecision(6) << 1e9*(*lT) << " " <<  setprecision(9) << twc(0) << " " << twc(1) << " " << twc(2) << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << endl;
        }

        // cout << "5" << endl;
    }
    //cout << "end saving trajectory" << endl;
    f.close();
    cout << endl << "End of saving trajectory to " << filename << " ..." << endl;
}

/*void System::SaveTrajectoryEuRoC(const string &filename)
{

    cout << endl << "Saving trajectory to " << filename << " ..." << endl;
    if(mSensor==MONOCULAR)
    {
        cerr << "ERROR: SaveTrajectoryEuRoC cannot be used for monocular." << endl;
        return;
    }

    vector<Map*> vpMaps = mpAtlas->GetAllMaps();
    Map* pBiggerMap;
    int numMaxKFs = 0;
    for(Map* pMap :vpMaps)
    {
        if(pMap->GetAllKeyFrames().size() > numMaxKFs)
        {
            numMaxKFs = pMap->GetAllKeyFrames().size();
            pBiggerMap = pMap;
        }
    }

    vector<KeyFrame*> vpKFs = pBiggerMap->GetAllKeyFrames();
    sort(vpKFs.begin(),vpKFs.end(),KeyFrame::lId);

    // Transform all keyframes so that the first keyframe is at the origin.
    // After a loop closure the first keyframe might not be at the origin.
    Sophus::SE3f Twb; // Can be word to cam0 or world to b dependingo on IMU or not.
    if (mSensor==IMU_MONOCULAR || mSensor==IMU_STEREO || mSensor==IMU_RGBD)
        Twb = vpKFs[0]->GetImuPose_();
    else
        Twb = vpKFs[0]->GetPoseInverse_();

    ofstream f;
    f.open(filename.c_str());
    // cout << "file open" << endl;
    f << fixed;

    // Frame pose is stored relative to its reference keyframe (which is optimized by BA and pose graph).
    // We need to get first the keyframe pose and then concatenate the relative transformation.
    // Frames not localized (tracking failure) are not saved.

    // For each frame we have a reference keyframe (lRit), the timestamp (lT) and a flag
    // which is true when tracking failed (lbL).
    list<ORB_SLAM3::KeyFrame*>::iterator lRit = mpTracker->mlpReferences.begin();
    list<double>::iterator lT = mpTracker->mlFrameTimes.begin();
    list<bool>::iterator lbL = mpTracker->mlbLost.begin();

    //cout << "size mlpReferences: " << mpTracker->mlpReferences.size() << endl;
    //cout << "size mlRelativeFramePoses: " << mpTracker->mlRelativeFramePoses.size() << endl;
    //cout << "size mpTracker->mlFrameTimes: " << mpTracker->mlFrameTimes.size() << endl;
    //cout << "size mpTracker->mlbLost: " << mpTracker->mlbLost.size() << endl;


    for(list<Sophus::SE3f>::iterator lit=mpTracker->mlRelativeFramePoses.begin(),
        lend=mpTracker->mlRelativeFramePoses.end();lit!=lend;lit++, lRit++, lT++, lbL++)
    {
        //cout << "1" << endl;
        if(*lbL)
            continue;


        KeyFrame* pKF = *lRit;
        //cout << "KF: " << pKF->mnId << endl;

        Sophus::SE3f Trw;

        // If the reference keyframe was culled, traverse the spanning tree to get a suitable keyframe.
        if (!pKF)
            continue;

        //cout << "2.5" << endl;

        while(pKF->isBad())
        {
            //cout << " 2.bad" << endl;
            Trw = Trw * pKF->mTcp;
            pKF = pKF->GetParent();
            //cout << "--Parent KF: " << pKF->mnId << endl;
        }

        if(!pKF || pKF->GetMap() != pBiggerMap)
        {
            //cout << "--Parent KF is from another map" << endl;
            continue;
        }

        //cout << "3" << endl;

        Trw = Trw * pKF->GetPose()*Twb; // Tcp*Tpw*Twb0=Tcb0 where b0 is the new world reference

        // cout << "4" << endl;


        if (mSensor == IMU_MONOCULAR || mSensor == IMU_STEREO || mSensor==IMU_RGBD)
        {
            Sophus::SE3f Tbw = pKF->mImuCalib.Tbc_ * (*lit) * Trw;
            Sophus::SE3f Twb = Tbw.inverse();

            Eigen::Vector3f twb = Twb.translation();
            Eigen::Quaternionf q = Twb.unit_quaternion();
            f << setprecision(6) << 1e9*(*lT) << " " <<  setprecision(9) << twb(0) << " " << twb(1) << " " << twb(2) << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << endl;
        }
        else
        {
            Sophus::SE3f Tcw = (*lit) * Trw;
            Sophus::SE3f Twc = Tcw.inverse();

            Eigen::Vector3f twc = Twc.translation();
            Eigen::Quaternionf q = Twc.unit_quaternion();
            f << setprecision(6) << 1e9*(*lT) << " " <<  setprecision(9) << twc(0) << " " << twc(1) << " " << twc(2) << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << endl;
        }

        // cout << "5" << endl;
    }
    //cout << "end saving trajectory" << endl;
    f.close();
    cout << endl << "End of saving trajectory to " << filename << " ..." << endl;
}*/


/*void System::SaveKeyFrameTrajectoryEuRoC_old(const string &filename)
{
    cout << endl << "Saving keyframe trajectory to " << filename << " ..." << endl;

    vector<Map*> vpMaps = mpAtlas->GetAllMaps();
    Map* pBiggerMap;
    int numMaxKFs = 0;
    for(Map* pMap :vpMaps)
    {
        if(pMap->GetAllKeyFrames().size() > numMaxKFs)
        {
            numMaxKFs = pMap->GetAllKeyFrames().size();
            pBiggerMap = pMap;
        }
    }

    vector<KeyFrame*> vpKFs = pBiggerMap->GetAllKeyFrames();
    sort(vpKFs.begin(),vpKFs.end(),KeyFrame::lId);

    // Transform all keyframes so that the first keyframe is at the origin.
    // After a loop closure the first keyframe might not be at the origin.
    ofstream f;
    f.open(filename.c_str());
    f << fixed;

    for(size_t i=0; i<vpKFs.size(); i++)
    {
        KeyFrame* pKF = vpKFs[i];

       // pKF->SetPose(pKF->GetPose()*Two);

        if(pKF->isBad())
            continue;
        if (mSensor == IMU_MONOCULAR || mSensor == IMU_STEREO || mSensor==IMU_RGBD)
        {
            cv::Mat R = pKF->GetImuRotation().t();
            vector<float> q = Converter::toQuaternion(R);
            cv::Mat twb = pKF->GetImuPosition();
            f << setprecision(6) << 1e9*pKF->mTimeStamp  << " " <<  setprecision(9) << twb.at<float>(0) << " " << twb.at<float>(1) << " " << twb.at<float>(2) << " " << q[0] << " " << q[1] << " " << q[2] << " " << q[3] << endl;

        }
        else
        {
            cv::Mat R = pKF->GetRotation();
            vector<float> q = Converter::toQuaternion(R);
            cv::Mat t = pKF->GetCameraCenter();
            f << setprecision(6) << 1e9*pKF->mTimeStamp << " " <<  setprecision(9) << t.at<float>(0) << " " << t.at<float>(1) << " " << t.at<float>(2) << " " << q[0] << " " << q[1] << " " << q[2] << " " << q[3] << endl;
        }
    }
    f.close();
}*/

void System::SaveKeyFrameTrajectoryEuRoC(const string &filename)
{
    cout << endl << "Saving keyframe trajectory to " << filename << " ..." << endl;

    vector<Map*> vpMaps = mpAtlas->GetAllMaps();
    Map* pBiggerMap;
    int numMaxKFs = 0;
    for(Map* pMap :vpMaps)
    {
        if(pMap && pMap->GetAllKeyFrames().size() > numMaxKFs)
        {
            numMaxKFs = pMap->GetAllKeyFrames().size();
            pBiggerMap = pMap;
        }
    }

    if(!pBiggerMap)
    {
        std::cout << "There is not a map!!" << std::endl;
        return;
    }

    vector<KeyFrame*> vpKFs = pBiggerMap->GetAllKeyFrames();
    sort(vpKFs.begin(),vpKFs.end(),KeyFrame::lId);

    // Transform all keyframes so that the first keyframe is at the origin.
    // After a loop closure the first keyframe might not be at the origin.
    ofstream f;
    f.open(filename.c_str());
    f << fixed;

    for(size_t i=0; i<vpKFs.size(); i++)
    {
        KeyFrame* pKF = vpKFs[i];

       // pKF->SetPose(pKF->GetPose()*Two);

        if(!pKF || pKF->isBad())
            continue;
        if (mSensor == IMU_MONOCULAR || mSensor == IMU_STEREO || mSensor==IMU_RGBD)
        {
            Sophus::SE3f Twb = pKF->GetImuPose();
            Eigen::Quaternionf q = Twb.unit_quaternion();
            Eigen::Vector3f twb = Twb.translation();
            f << setprecision(6) << 1e9*pKF->mTimeStamp  << " " <<  setprecision(9) << twb(0) << " " << twb(1) << " " << twb(2) << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << endl;

        }
        else
        {
            Sophus::SE3f Twc = pKF->GetPoseInverse();
            Eigen::Quaternionf q = Twc.unit_quaternion();
            Eigen::Vector3f t = Twc.translation();
            f << setprecision(6) << 1e9*pKF->mTimeStamp << " " <<  setprecision(9) << t(0) << " " << t(1) << " " << t(2) << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << endl;
        }
    }
    f.close();
}

void System::SaveKeyFrameTrajectoryEuRoC(const string &filename, Map* pMap)
{
    cout << endl << "Saving keyframe trajectory of map " << pMap->GetId() << " to " << filename << " ..." << endl;

    vector<KeyFrame*> vpKFs = pMap->GetAllKeyFrames();
    sort(vpKFs.begin(),vpKFs.end(),KeyFrame::lId);

    // Transform all keyframes so that the first keyframe is at the origin.
    // After a loop closure the first keyframe might not be at the origin.
    ofstream f;
    f.open(filename.c_str());
    f << fixed;

    for(size_t i=0; i<vpKFs.size(); i++)
    {
        KeyFrame* pKF = vpKFs[i];

        if(!pKF || pKF->isBad())
            continue;
        if (mSensor == IMU_MONOCULAR || mSensor == IMU_STEREO || mSensor==IMU_RGBD)
        {
            Sophus::SE3f Twb = pKF->GetImuPose();
            Eigen::Quaternionf q = Twb.unit_quaternion();
            Eigen::Vector3f twb = Twb.translation();
            f << setprecision(6) << 1e9*pKF->mTimeStamp  << " " <<  setprecision(9) << twb(0) << " " << twb(1) << " " << twb(2) << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << endl;

        }
        else
        {
            Sophus::SE3f Twc = pKF->GetPoseInverse();
            Eigen::Quaternionf q = Twc.unit_quaternion();
            Eigen::Vector3f t = Twc.translation();
            f << setprecision(6) << 1e9*pKF->mTimeStamp << " " <<  setprecision(9) << t(0) << " " << t(1) << " " << t(2) << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << endl;
        }
    }
    f.close();
}

/*void System::SaveTrajectoryKITTI(const string &filename)
{
    cout << endl << "Saving camera trajectory to " << filename << " ..." << endl;
    if(mSensor==MONOCULAR)
    {
        cerr << "ERROR: SaveTrajectoryKITTI cannot be used for monocular." << endl;
        return;
    }

    vector<KeyFrame*> vpKFs = mpAtlas->GetAllKeyFrames();
    sort(vpKFs.begin(),vpKFs.end(),KeyFrame::lId);

    // Transform all keyframes so that the first keyframe is at the origin.
    // After a loop closure the first keyframe might not be at the origin.
    cv::Mat Two = vpKFs[0]->GetPoseInverse();

    ofstream f;
    f.open(filename.c_str());
    f << fixed;

    // Frame pose is stored relative to its reference keyframe (which is optimized by BA and pose graph).
    // We need to get first the keyframe pose and then concatenate the relative transformation.
    // Frames not localized (tracking failure) are not saved.

    // For each frame we have a reference keyframe (lRit), the timestamp (lT) and a flag
    // which is true when tracking failed (lbL).
    list<ORB_SLAM3::KeyFrame*>::iterator lRit = mpTracker->mlpReferences.begin();
    list<double>::iterator lT = mpTracker->mlFrameTimes.begin();
    for(list<cv::Mat>::iterator lit=mpTracker->mlRelativeFramePoses.begin(), lend=mpTracker->mlRelativeFramePoses.end();lit!=lend;lit++, lRit++, lT++)
    {
        ORB_SLAM3::KeyFrame* pKF = *lRit;

        cv::Mat Trw = cv::Mat::eye(4,4,CV_32F);

        while(pKF->isBad())
        {
            Trw = Trw * Converter::toCvMat(pKF->mTcp.matrix());
            pKF = pKF->GetParent();
        }

        Trw = Trw * pKF->GetPoseCv() * Two;

        cv::Mat Tcw = (*lit)*Trw;
        cv::Mat Rwc = Tcw.rowRange(0,3).colRange(0,3).t();
        cv::Mat twc = -Rwc*Tcw.rowRange(0,3).col(3);

        f << setprecision(9) << Rwc.at<float>(0,0) << " " << Rwc.at<float>(0,1)  << " " << Rwc.at<float>(0,2) << " "  << twc.at<float>(0) << " " <<
             Rwc.at<float>(1,0) << " " << Rwc.at<float>(1,1)  << " " << Rwc.at<float>(1,2) << " "  << twc.at<float>(1) << " " <<
             Rwc.at<float>(2,0) << " " << Rwc.at<float>(2,1)  << " " << Rwc.at<float>(2,2) << " "  << twc.at<float>(2) << endl;
    }
    f.close();
}*/

void System::SaveTrajectoryKITTI(const string &filename)
{
    cout << endl << "Saving camera trajectory to " << filename << " ..." << endl;
    if(mSensor==MONOCULAR)
    {
        cerr << "ERROR: SaveTrajectoryKITTI cannot be used for monocular." << endl;
        return;
    }

    vector<KeyFrame*> vpKFs = mpAtlas->GetAllKeyFrames();
    sort(vpKFs.begin(),vpKFs.end(),KeyFrame::lId);

    // Transform all keyframes so that the first keyframe is at the origin.
    // After a loop closure the first keyframe might not be at the origin.
    Sophus::SE3f Tow = vpKFs[0]->GetPoseInverse();

    ofstream f;
    f.open(filename.c_str());
    f << fixed;

    // Frame pose is stored relative to its reference keyframe (which is optimized by BA and pose graph).
    // We need to get first the keyframe pose and then concatenate the relative transformation.
    // Frames not localized (tracking failure) are not saved.

    // For each frame we have a reference keyframe (lRit), the timestamp (lT) and a flag
    // which is true when tracking failed (lbL).
    list<ORB_SLAM3::KeyFrame*>::iterator lRit = mpTracker->mlpReferences.begin();
    list<double>::iterator lT = mpTracker->mlFrameTimes.begin();
    for(list<Sophus::SE3f>::iterator lit=mpTracker->mlRelativeFramePoses.begin(),
        lend=mpTracker->mlRelativeFramePoses.end();lit!=lend;lit++, lRit++, lT++)
    {
        ORB_SLAM3::KeyFrame* pKF = *lRit;

        Sophus::SE3f Trw;

        if(!pKF)
            continue;

        while(pKF->isBad())
        {
            Trw = Trw * pKF->mTcp;
            pKF = pKF->GetParent();
        }

        Trw = Trw * pKF->GetPose() * Tow;

        Sophus::SE3f Tcw = (*lit) * Trw;
        Sophus::SE3f Twc = Tcw.inverse();
        Eigen::Matrix3f Rwc = Twc.rotationMatrix();
        Eigen::Vector3f twc = Twc.translation();

        f << setprecision(9) << Rwc(0,0) << " " << Rwc(0,1)  << " " << Rwc(0,2) << " "  << twc(0) << " " <<
             Rwc(1,0) << " " << Rwc(1,1)  << " " << Rwc(1,2) << " "  << twc(1) << " " <<
             Rwc(2,0) << " " << Rwc(2,1)  << " " << Rwc(2,2) << " "  << twc(2) << endl;
    }
    f.close();
}


void System::SaveDebugData(const int &initIdx)
{
    // 0. Save initialization trajectory
    SaveTrajectoryEuRoC("init_FrameTrajectoy_" +to_string(mpLocalMapper->mInitSect)+ "_" + to_string(initIdx)+".txt");

    // 1. Save scale
    ofstream f;
    f.open("init_Scale_" + to_string(mpLocalMapper->mInitSect) + ".txt", ios_base::app);
    f << fixed;
    f << mpLocalMapper->mScale << endl;
    f.close();

    // 2. Save gravity direction
    f.open("init_GDir_" +to_string(mpLocalMapper->mInitSect)+ ".txt", ios_base::app);
    f << fixed;
    f << mpLocalMapper->mRwg(0,0) << "," << mpLocalMapper->mRwg(0,1) << "," << mpLocalMapper->mRwg(0,2) << endl;
    f << mpLocalMapper->mRwg(1,0) << "," << mpLocalMapper->mRwg(1,1) << "," << mpLocalMapper->mRwg(1,2) << endl;
    f << mpLocalMapper->mRwg(2,0) << "," << mpLocalMapper->mRwg(2,1) << "," << mpLocalMapper->mRwg(2,2) << endl;
    f.close();

    // 3. Save computational cost
    f.open("init_CompCost_" +to_string(mpLocalMapper->mInitSect)+ ".txt", ios_base::app);
    f << fixed;
    f << mpLocalMapper->mCostTime << endl;
    f.close();

    // 4. Save biases
    f.open("init_Biases_" +to_string(mpLocalMapper->mInitSect)+ ".txt", ios_base::app);
    f << fixed;
    f << mpLocalMapper->mbg(0) << "," << mpLocalMapper->mbg(1) << "," << mpLocalMapper->mbg(2) << endl;
    f << mpLocalMapper->mba(0) << "," << mpLocalMapper->mba(1) << "," << mpLocalMapper->mba(2) << endl;
    f.close();

    // 5. Save covariance matrix
    f.open("init_CovMatrix_" +to_string(mpLocalMapper->mInitSect)+ "_" +to_string(initIdx)+".txt", ios_base::app);
    f << fixed;
    for(int i=0; i<mpLocalMapper->mcovInertial.rows(); i++)
    {
        for(int j=0; j<mpLocalMapper->mcovInertial.cols(); j++)
        {
            if(j!=0)
                f << ",";
            f << setprecision(15) << mpLocalMapper->mcovInertial(i,j);
        }
        f << endl;
    }
    f.close();

    // 6. Save initialization time
    f.open("init_Time_" +to_string(mpLocalMapper->mInitSect)+ ".txt", ios_base::app);
    f << fixed;
    f << mpLocalMapper->mInitTime << endl;
    f.close();
}


int System::GetTrackingState()
{
    unique_lock<mutex> lock(mMutexState);
    return mTrackingState;
}

vector<MapPoint*> System::GetTrackedMapPoints()
{
    unique_lock<mutex> lock(mMutexState);
    return mTrackedMapPoints;
}

vector<cv::KeyPoint> System::GetTrackedKeyPointsUn()
{
    unique_lock<mutex> lock(mMutexState);
    return mTrackedKeyPointsUn;
}

double System::GetTimeFromIMUInit()
{
    double aux = mpLocalMapper->GetCurrKFTime()-mpLocalMapper->mFirstTs;
    if ((aux>0.) && mpAtlas->isImuInitialized())
        return mpLocalMapper->GetCurrKFTime()-mpLocalMapper->mFirstTs;
    else
        return 0.f;
}

bool System::isLost()
{
    if (!mpAtlas->isImuInitialized())
        return false;
    else
    {
        if ((mpTracker->mState==Tracking::LOST)) //||(mpTracker->mState==Tracking::RECENTLY_LOST))
            return true;
        else
            return false;
    }
}


bool System::isFinished()
{
    return (GetTimeFromIMUInit()>0.1);
}

void System::ChangeDataset()
{
    if(mpAtlas->GetCurrentMap()->KeyFramesInMap() < 12)
    {
        mpTracker->ResetActiveMap();
    }
    else
    {
        mpTracker->CreateMapInAtlas();
    }

    mpTracker->NewDataset();
}

float System::GetImageScale()
{
    return mpTracker->GetImageScale();
}

#ifdef REGISTER_TIMES
void System::InsertRectTime(double& time)
{
    mpTracker->vdRectStereo_ms.push_back(time);
}

void System::InsertResizeTime(double& time)
{
    mpTracker->vdResizeImage_ms.push_back(time);
}

void System::InsertTrackTime(double& time)
{
    mpTracker->vdTrackTotal_ms.push_back(time);
}
#endif

void System::SaveAtlas(int type){
    if(!mStrSaveAtlasToFile.empty())
    {
        //clock_t start = clock();

        // Save the current session
        mpAtlas->PreSave();

        string pathSaveFileName = "./";
        pathSaveFileName = pathSaveFileName.append(mStrSaveAtlasToFile);
        pathSaveFileName = pathSaveFileName.append(".osa");

        string strVocabularyChecksum = CalculateCheckSum(mStrVocabularyFilePath,TEXT_FILE);
        std::size_t found = mStrVocabularyFilePath.find_last_of("/\\");
        string strVocabularyName = mStrVocabularyFilePath.substr(found+1);

        if(type == TEXT_FILE) // File text
        {
            cout << "Starting to write the save text file " << endl;
            std::remove(pathSaveFileName.c_str());
            std::ofstream ofs(pathSaveFileName, std::ios::binary);
            boost::archive::text_oarchive oa(ofs);

            oa << strVocabularyName;
            oa << strVocabularyChecksum;
            oa << mpAtlas;
            cout << "End to write the save text file" << endl;
        }
        else if(type == BINARY_FILE) // File binary
        {
            cout << "Starting to write the save binary file" << endl;
            std::remove(pathSaveFileName.c_str());
            std::ofstream ofs(pathSaveFileName, std::ios::binary);
            boost::archive::binary_oarchive oa(ofs);
            oa << strVocabularyName;
            oa << strVocabularyChecksum;
            oa << mpAtlas;
            cout << "End to write save binary file" << endl;
        }
    }
}

bool System::LoadAtlas(int type)
{
    string strFileVoc, strVocChecksum;
    bool isRead = false;

    string pathLoadFileName = "./";
    pathLoadFileName = pathLoadFileName.append(mStrLoadAtlasFromFile);
    pathLoadFileName = pathLoadFileName.append(".osa");

    if(type == TEXT_FILE) // File text
    {
        cout << "Starting to read the save text file " << endl;
        std::ifstream ifs(pathLoadFileName, std::ios::binary);
        if(!ifs.good())
        {
            cout << "Load file not found" << endl;
            return false;
        }
        boost::archive::text_iarchive ia(ifs);
        ia >> strFileVoc;
        ia >> strVocChecksum;
        ia >> mpAtlas;
        cout << "End to load the save text file " << endl;
        isRead = true;
    }
    else if(type == BINARY_FILE) // File binary
    {
        cout << "Starting to read the save binary file"  << endl;
        std::ifstream ifs(pathLoadFileName, std::ios::binary);
        if(!ifs.good())
        {
            cout << "Load file not found" << endl;
            return false;
        }
        boost::archive::binary_iarchive ia(ifs);
        ia >> strFileVoc;
        ia >> strVocChecksum;
        ia >> mpAtlas;
        cout << "End to load the save binary file" << endl;
        isRead = true;
    }

    if(isRead)
    {
        //Check if the vocabulary is the same
        string strInputVocabularyChecksum = CalculateCheckSum(mStrVocabularyFilePath,TEXT_FILE);

        if(strInputVocabularyChecksum.compare(strVocChecksum) != 0)
        {
            cout << "The vocabulary load isn't the same which the load session was created " << endl;
            cout << "-Vocabulary name: " << strFileVoc << endl;
            return false; // Both are differents
        }

        mpAtlas->SetKeyFrameDababase(mpKeyFrameDatabase);
        mpAtlas->SetORBVocabulary(mpVocabulary);
        mpAtlas->PostLoad();

        return true;
    }
    return false;
}

string System::CalculateCheckSum(string filename, int type)
{
    string checksum = "";

    unsigned char c[MD5_DIGEST_LENGTH];

    std::ios_base::openmode flags = std::ios::in;
    if(type == BINARY_FILE) // Binary file
        flags = std::ios::in | std::ios::binary;

    ifstream f(filename.c_str(), flags);
    if ( !f.is_open() )
    {
        cout << "[E] Unable to open the in file " << filename << " for Md5 hash." << endl;
        return checksum;
    }

    MD5_CTX md5Context;
    char buffer[1024];

    MD5_Init (&md5Context);
    while ( int count = f.readsome(buffer, sizeof(buffer)))
    {
        MD5_Update(&md5Context, buffer, count);
    }

    f.close();

    MD5_Final(c, &md5Context );

    for(int i = 0; i < MD5_DIGEST_LENGTH; i++)
    {
        char aux[10];
        sprintf(aux,"%02x", c[i]);
        checksum = checksum + aux;
    }

    return checksum;
}

} //namespace ORB_SLAM


// Short waits only while a transaction is pending; ordinary output waits remain unchanged.
namespace ORB_SLAM3 {
LidarVisualPreprocessor::TrackingWork LidarVisualPreprocessor::WaitForTrackingWork(LidarVisualFrame &frame) {
 std::unique_lock<std::mutex> lock(mMutex);
 if(std::getenv("LVI_BA_FEEDBACK_DIR")){
  if(!mCvOutput.wait_for(lock,std::chrono::milliseconds(lviFastTransaction?1:10),[this]{return mbStop||mbHasOutput||mbDepthResultWake;}))return TrackingWork::Idle;
 }else mCvOutput.wait(lock,[this]{return mbStop||mbHasOutput||mbDepthResultWake;});
 if(mbStop)return TrackingWork::Stopped;
 if(mbDepthResultWake){mbDepthResultWake=false;return TrackingWork::DepthReady;}
 frame=std::move(mLatestOutput);mbHasOutput=false;return TrackingWork::Frame;
}
}
