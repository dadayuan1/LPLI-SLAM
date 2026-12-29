// Modified for LVI localization, 2026-12-20. See docs/changes.md.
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


#ifndef TRACKING_H
#define TRACKING_H

#include <opencv2/core/core.hpp>
#include <opencv2/features2d/features2d.hpp>

#include "Viewer.h"
#include "FrameDrawer.h"
#include "Atlas.h"
#include "LocalMapping.h"
#include "LoopClosing.h"
#include "Frame.h"
#include "ORBVocabulary.h"
#include "KeyFrameDatabase.h"
#include "LviAdaptiveKeyframePolicy.h"
#include "ORBextractor.h"
#include "MapDrawer.h"
#include "System.h"
#include "ImuTypes.h"
#include "Settings.h"

#include "GeometricCamera.h"
#include <utility>
#include "LviVisualTracks.h" // LVI_M1B_OBS_BRIDGE_V1

#include <mutex>
#include <deque>
#include <unordered_set>

namespace ORB_SLAM3
{

class Viewer;
class FrameDrawer;
class Atlas;
class LocalMapping;
class LoopClosing;
class System;
class Settings;
class LidarVisualPreprocessor;

class Tracking
{  

public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Tracking(System* pSys, ORBVocabulary* pVoc, FrameDrawer* pFrameDrawer, MapDrawer* pMapDrawer, Atlas* pAtlas,
             KeyFrameDatabase* pKFDB, const string &strSettingPath, const int sensor, Settings* settings, const string &_nameSeq=std::string());

    ~Tracking();

    // Parse the config file
    bool ParseCamParamFile(cv::FileStorage &fSettings);
    bool ParseORBParamFile(cv::FileStorage &fSettings);
    bool ParseIMUParamFile(cv::FileStorage &fSettings);

    // Preprocess the input and call Track(). Extract features and performs stereo matching.
    Sophus::SE3f GrabImageStereo(const cv::Mat &imRectLeft,const cv::Mat &imRectRight, const double &timestamp, string filename);
    void SetLviAllowedMaskProvider(std::function<cv::Mat(double)> provider){
        std::lock_guard<std::mutex> lock(mLviMaskMutex);
        mLviMaskProvider=std::move(provider);
    }
    std::mutex mLviMaskMutex;
    std::function<cv::Mat(double)> mLviMaskProvider;
    Sophus::SE3f GrabImageRGBD(const cv::Mat &imRGB,const cv::Mat &imD, const double &timestamp, string filename, const cv::Mat &allowedMask = cv::Mat());
    Sophus::SE3f GrabImageMonocularLidar(
        const cv::Mat &im,
        const cv::Mat &lidarDepth,
        const double &timestamp,
        string filename,
        const cv::Mat &allowedMask = cv::Mat(),
        const cv::Mat &lioRwc = cv::Mat(),
        const cv::Mat &lioTwc = cv::Mat(),
        bool hasLioPose = false,
        int lioPoseMode = 0);
    // C2C5B2B: save the already-tracked historical Frame without rerunning ORB.
    bool CaptureC2C5B2B(uint64_t sequence,double stamp);
    void DropC2C5B2B(const char* reason="cancelled_or_depth_unavailable");
    bool CommitC2C5B2B(uint64_t sequence,double stamp,
        const cv::Mat &depth,const cv::Mat &sourceWorld,
        const cv::Mat &Rwc,const cv::Mat &twc,int poseMode);
    // LVI_C2C5B_FAST_TRACK: request a dense candidate only near a needed KF;
    // true never implies permission to create a permanent map point.
    bool AdaptiveLviKeyframesEnabled() const;
    bool C2C5BDenseCandidateDue(unsigned minFrameGap);
    struct AdaptiveKfDecision {
        LviAdaptiveKfInput input;
        LviAdaptiveKfResult result;
        uint64_t frame=0;
        double stamp=0.0,lastKfStamp=0.0;
        long long mapId=-1,lastKfId=-1,lastKfFrame=-1;
    };
    AdaptiveKfDecision mAdaptiveKfDecision,mC2C5B2BDecision;
    Map* mpAdaptiveKfAttemptMap=nullptr;
    double mAdaptiveKfLastAttemptStamp=-1.0;
    bool mbC2C5B2BAdaptive=false;
    void LogAdaptiveKf(const char* event,const AdaptiveKfDecision& decision,
        uint64_t seq,const char* reason,bool accepted,
        int newSeeds=-1,int posteriorHistory=-1,int untrackedClose=-1,
        int trackedClose=-1,long long keyframeId=-1) const;

    // LIDAR_DEPTH_GEOM_DIAG_V1: diagnostic-only source world-point image.
    // The IMU preview is a projection prior.
    void SetC2C5APreview(const Sophus::SE3f &Twc,bool valid,double stamp){
        mC2C5APrevTwc=mC2C5ACurTwc;mC2C5APrevValid=mC2C5ACurValid;
        mC2C5APrevStamp=mC2C5ACurStamp;
        mC2C5ACurTwc=Twc;mC2C5ACurValid=valid;mC2C5ACurStamp=stamp;
    }
    void SetLidarSourceWorldDiag(const cv::Mat &m)
    {
        mLidarSourceWorldDiag = m.clone();
    }


    Sophus::SE3f GrabImageMonocular(const cv::Mat &im, const double &timestamp, string filename, const cv::Mat &allowedMask = cv::Mat());

    void GrabImuData(const IMU::Point &imuMeasurement);

    // C2C5B2B stores exactly one historical frame; Atlas/Map identity is
    // rechecked when the delayed result returns. No worker sees Frame/MP pointers.
    Frame mC2C5B2BFrame;
    Map* mpC2C5B2BMap=nullptr;
    uint64_t mC2C5B2BSeq=0;
    double mC2C5B2BStamp=0.0;
    bool mbC2C5B2BPending=false;
    // LVI_M1B_OBS_BRIDGE_V1: only the asynchronous Tracking thread accesses this packet.
    LviVisualTrackPacket TakeLviVisualTracks() { return std::move(mLviVisualTracks); }
    LviVisualTrackPacket mLviVisualTracks;
    void ReviewLioProjectionMatches(const LidarVisualPreprocessor& preprocessor,double currentStamp);

    void SetLocalMapper(LocalMapping* pLocalMapper);
    void SetLoopClosing(LoopClosing* pLoopClosing);
    void SetViewer(Viewer* pViewer);
    void SetStepByStep(bool bSet);
    bool GetStepByStep();

    // Load new settings
    // The focal lenght should be similar or scale prediction will fail when projecting points
    void ChangeCalibration(const string &strSettingPath);

    // Use this function if you have deactivated local mapping and you only want to localize the camera.
    void InformOnlyTracking(const bool &flag);

    void UpdateFrameIMU(const float s, const IMU::Bias &b, KeyFrame* pCurrentKeyFrame);
    KeyFrame* GetLastKeyFrame()
    {
        return mpLastKeyFrame;
    }

    void CreateMapInAtlas();
    //std::mutex mMutexTracks;

    //--
    void NewDataset();
    int GetNumberDataset();
    int GetMatchesInliers();

    //DEBUG
    void SaveSubTrajectory(string strNameFile_frames, string strNameFile_kf, string strFolder="");
    void SaveSubTrajectory(string strNameFile_frames, string strNameFile_kf, Map* pMap);

    float GetImageScale();

#ifdef REGISTER_LOOP
    void RequestStop();
    bool isStopped();
    void Release();
    bool stopRequested();
#endif

public:

    // Tracking states
    enum eTrackingState{
        SYSTEM_NOT_READY=-1,
        NO_IMAGES_YET=0,
        NOT_INITIALIZED=1,
        OK=2,
        RECENTLY_LOST=3,
        LOST=4,
        OK_KLT=5
    };

    eTrackingState mState;
    eTrackingState mLastProcessedState;

    // Input sensor
    int mSensor;

    // Current Frame
    Frame mCurrentFrame;
    Frame mLastFrame;

    cv::Mat mImGray;

    // Initialization Variables (Monocular)
    std::vector<int> mvIniLastMatches;
    std::vector<int> mvIniMatches;
    std::vector<cv::Point2f> mvbPrevMatched;
    std::vector<cv::Point3f> mvIniP3D;
    std::vector<cv::Point3f> mvLidarP3D;
    // LIDAR_DEPTH_GEOM_DIAG_V1
    cv::Mat mLidarSourceWorldDiag;
    std::vector<cv::Point3f> mvLidarSourcePwDiag;
    std::vector<int> mvLidarAssocModeDiag;
    std::vector<float> mvLidarAssocNearestPxDiag;
    std::vector<cv::Point3f> mvLidarPw; // FAST-LIO world coordinates
    bool mbCurrentFrameHasLidarInput = false;
    std::vector<float> mvStereoSigmaZ;
    std::vector<float> mvLidarDepth;
    std::vector<uint8_t> mvLidarValid;
    std::vector<int> mvLidarMatches;

    // Previous/current LiDAR-depth metadata for frame-to-frame guided matching.
    // These stay in Tracking rather than guide so they remain aligned with
    // mLastFrame / mCurrentFrame ORB indices.
    std::vector<cv::Point3f> mvLastLidarP3D;
    std::vector<cv::Point3f> mvLastLidarPw; // B2_TEMP_V1: previous-frame FAST-LIO world 3D, index-aligned with mLastFrame ORB
    std::vector<float> mvLastLidarDepth;
    std::vector<uint8_t> mvLastLidarValid;

    // B2_TEMP_V1: one-frame LiDAR tracking constraints.
    // These are deliberately NOT MapPoints and are never inserted into Atlas.
    // featureIdx indexes mCurrentFrame ORB; Pw is fixed in FAST-LIO/ORB world.
    std::vector<int> mvTempLidarFeatureIdx;
    std::vector<cv::Point3f> mvTempLidarPw;
    std::vector<uint8_t> mvTempLidarOutlier;

    // JOINT_LIDAR_MAP_TRACKING_V1:
    // One-frame LiDAR constraints are a NORMAL frontend measurement source,
    // parallel to persistent MapPoints. "Transient" describes lifetime only.
    // mnMatchesInliers intentionally remains persistent-MapPoint-only.
    int mnLidarTransientPostInliers = 0;
    int mnLidarTransientPostOutliers = 0;
    int mnLidarTransientClaimedByMap = 0;
    int mnJointTrackingSupport = 0;
    double mLidarTransientInlierRatio = 0.0;
    double mMapSupportRatio = 0.0;
    bool mbJointTrackingSupported = false;

    // Absolute preview is available for projection in the LIO-aligned Atlas.
    Sophus::SE3f mC2C5ACurTwc,mC2C5APrevTwc;
    bool mC2C5ACurValid=false,mC2C5APrevValid=false;
    double mC2C5ACurStamp=0.0,mC2C5APrevStamp=0.0;
    // Image-time FAST-LIO camera poses. Convention: P_w = R_wc*P_c + t_wc.
    cv::Mat mLioRwcCurrent, mLioTwcCurrent;
    cv::Mat mLioRwcLast, mLioTwcLast;
    bool mbLioPoseCurrent = false;
    bool mbLioPoseLast = false;
    int mLioPoseModeCurrent = 0;
    int mLioPoseModeLast = 0;
    double mLioTimestampCurrent = 0.0;
    double mLioTimestampLast = 0.0;
    Frame mInitialFrame;

    // Lists used to recover the full camera trajectory at the end of the execution.
    // Basically we store the reference keyframe for each frame and its relative transformation
    list<Sophus::SE3f> mlRelativeFramePoses;
    list<KeyFrame*> mlpReferences;
    list<double> mlFrameTimes;
    list<bool> mlbLost;

    // frames with estimated pose
    int mTrackedFr;
    bool mbStep;

    // True if local mapping is deactivated and we are performing only localization
    bool mbOnlyTracking;

    void Reset(bool bLocMap = false);
    void ResetActiveMap(bool bLocMap = false);

    float mMeanTrack;
    bool mbInitWith3KFs;
    double t0; // time-stamp of first read frame
    double t0vis; // time-stamp of first inserted keyframe
    double t0IMU; // time-stamp of IMU initialization
    bool mFastInit = false;


    vector<MapPoint*> GetLocalMapMPS();

    bool mbWriteStats;

#ifdef REGISTER_TIMES
    void LocalMapStats2File();
    void TrackStats2File();
    void PrintTimeStats();

    vector<double> vdRectStereo_ms;
    vector<double> vdResizeImage_ms;
    vector<double> vdORBExtract_ms;
    vector<double> vdStereoMatch_ms;
    vector<double> vdIMUInteg_ms;
    vector<double> vdPosePred_ms;
    vector<double> vdLMTrack_ms;
    vector<double> vdNewKF_ms;
    vector<double> vdTrackTotal_ms;
#endif

protected:

    // Main tracking function. It is independent of the input sensor.
    void Track();

    // Map initialization for stereo and RGB-D
    void StereoInitialization();

    // Map initialization for monocular
    void MonocularInitialization();
    void LidarInitialization();
    void CreateInitialMapLidar();
    //void CreateNewMapPoints();
    void CreateInitialMapMonocular();

    void CheckReplacedInLastFrame();
    bool TrackReferenceKeyFrame();
    void UpdateLastFrame();
    bool TrackWithMotionModel();
    bool HasLioProjectionPreview() const;
    bool RecoverWithLioMap(); // D2A3B_LIO_MAP_RECOVERY_DECL
    bool PredictStateIMU();

    bool Relocalization();

    void UpdateLocalMap();
    void UpdateLocalPoints();
    void UpdateLocalKeyFrames();

    bool TrackLocalMap();
    void SearchLocalPoints(std::vector<MapPoint*>* pendingVisible=nullptr);
    bool TrackLioProjection(Map* map);
    void ExportLviPointTracks(const std::vector<unsigned char>& sources,bool predictionOnly);
    struct ProjectionMatch {
        MapPoint* point;
        cv::KeyPoint key;
        float variance;
    };
    struct PendingProjection {
        Map* map;
        double stamp;
        int mapChange;
        uint64_t frame;
        GeometricCamera* camera;
        std::vector<MapPoint*> visible;
        std::vector<ProjectionMatch> matches;
    };
    std::deque<PendingProjection> pendingProjections_;

    bool NeedNewKeyFrame();
    void CreateNewKeyFrame();

    // Perform preintegration from last frame
    void PreintegrateIMU();

    // Reset IMU biases and compute frame velocity
    void ResetFrameIMU();

    bool mbMapUpdated;

    // Imu preintegration from last frame
    IMU::Preintegrated *mpImuPreintegratedFromLastKF;

    // Queue of IMU measurements between frames
    std::list<IMU::Point> mlQueueImuData;

    // Vector of IMU measurements from previous to current frame (to be filled by PreintegrateIMU)
    std::vector<IMU::Point> mvImuFromLastFrame;
    std::mutex mMutexImuQueue;

    // Imu calibration parameters
    IMU::Calib *mpImuCalib;

    // Last Bias Estimation (at keyframe creation)
    IMU::Bias mLastBias;

    // In case of performing only localization, this flag is true when there are no matches to
    // points in the map. Still tracking will continue if there are enough matches with temporal points.
    // In that case we are doing visual odometry. The system will try to do relocalization to recover
    // "zero-drift" localization to the map.
    bool mbVO;

    //Other Thread Pointers
    LocalMapping* mpLocalMapper;
    LoopClosing* mpLoopClosing;

    //ORB
    ORBextractor* mpORBextractorLeft, *mpORBextractorRight;
    ORBextractor* mpIniORBextractor;

    //BoW
    ORBVocabulary* mpORBVocabulary;
    KeyFrameDatabase* mpKeyFrameDB;

    // Initalization (only for monocular)
    bool mbReadyToInitializate;
    bool mbSetInit;

    //Local Map
    KeyFrame* mpReferenceKF;
    std::vector<KeyFrame*> mvpLocalKeyFrames;
    std::vector<MapPoint*> mvpLocalMapPoints;
    
    // System
    System* mpSystem;
    
    //Drawers
    Viewer* mpViewer;
    FrameDrawer* mpFrameDrawer;
    MapDrawer* mpMapDrawer;
    bool bStepByStep;

    //Atlas
    Atlas* mpAtlas;

    //Calibration matrix
    cv::Mat mK;
    Eigen::Matrix3f mK_;
    cv::Mat mDistCoef;
    float mbf;
    float mImageScale;

    float mImuFreq;
    double mImuPer;
    bool mInsertKFsLost;

    //New KeyFrame rules (according to fps)
    int mMinFrames;
    int mMaxFrames;

    int mnFirstImuFrameId;
    int mnFramesToResetIMU;

    // Threshold close/far points
    // Points seen as close by the stereo/RGBD sensor are considered reliable
    // and inserted from just one frame. Far points requiere a match in two keyframes.
    float mThDepth;

    // For RGB-D inputs only. For some datasets (e.g. TUM) the depthmap values are scaled.
    float mDepthMapFactor;

    //Current matches in frame
    int mnMatchesInliers;

    //Last Frame, KeyFrame and Relocalisation Info
    KeyFrame* mpLastKeyFrame;
    unsigned int mnLastKeyFrameId;
    unsigned int mnLastRelocFrameId;
    double mTimeStampLost;
    double time_recently_lost;

    unsigned int mnFirstFrameId;
    unsigned int mnInitialFrameId;
    unsigned int mnLastInitFrameId;

    bool mbCreatedMap;

    //Motion Model
    bool mbVelocity{false};
    Sophus::SE3f mVelocity;

    //Color order (true RGB, false BGR, ignored if grayscale)
    bool mbRGB;

    list<MapPoint*> mlpTemporalPoints;

    //int nMapChangeIndex;

    int mnNumDataset;

    ofstream f_track_stats;

    ofstream f_track_times;
    double mTime_PreIntIMU;
    double mTime_PosePred;
    double mTime_LocalMapTrack;
    double mTime_NewKF_Dec;

    GeometricCamera* mpCamera, *mpCamera2;

    int initID, lastID;

    Sophus::SE3f mTlr;

    void newParameterLoader(Settings* settings);

#ifdef REGISTER_LOOP
    bool Stop();

    bool mbStopped;
    bool mbStopRequested;
    bool mbNotStop;
    std::mutex mMutexStop;
#endif

public:
    cv::Mat mImRight;
};

} //namespace ORB_SLAM

#endif // TRACKING_H
