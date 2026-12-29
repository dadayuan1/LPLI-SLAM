#ifndef LIDAR_VISUAL_PREPROCESSOR_H
#define LIDAR_VISUAL_PREPROCESSOR_H

#include <opencv2/core.hpp>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <memory> // C2C5B2 immutable scan snapshots
#include "LviDenseDepthBridge.hpp"
#include <thread>
#include <unordered_map>
#include <vector>

namespace ORB_SLAM3
{

struct LidarVisualFrame
{
    cv::Mat image;
    cv::Mat allowedMask;
    cv::Mat sparseDepth;
    // LIDAR_DEPTH_GEOM_DIAG_V1: CV_32FC3, same grid as sparseDepth.
    // Each valid pixel stores the FAST-LIO world point that won the z-buffer.
    cv::Mat sparseSourceWorld;

    // FAST-LIO camera pose evaluated at this image timestamp.
    // Convention: P_w = R_wc * P_c + t_wc.
    cv::Mat lioRwc;
    cv::Mat lioTwc;
    bool hasLioPose = false;
    int lioPoseMode = 0;
    double lioBeforeMs = -1.0;
    double lioAfterMs = -1.0;

    double timestamp = 0.0;
    uint64_t sequence = 0;
};

class LidarVisualPreprocessor
{
public:
    LidarVisualPreprocessor();
    ~LidarVisualPreprocessor();

    void Configure(const cv::Mat &K, const cv::Mat &D,
                   const cv::Mat &Rcl, const cv::Mat &tcl,
                   int stride, double minZ, double maxZ);

    void ConfigureMapFusion(bool enabled,
                            double voxelSize,
                            double mapRadius,
                            size_t maxMapPoints,
                            int frustumMarginPx,
                            double maxPoseExtrapolationMs);

    void Submit(const cv::Mat &image, const cv::Mat &personMask,
                const std::vector<cv::Point3f> &lidarPoints,
                double timestamp);

    // Points are already registered by FAST-LIO in its world/camera_init frame.
    void SubmitRegisteredCloud(std::vector<cv::Point3f> worldPoints, double cloudStamp); // SWMAP_V1

    // Camera pose in the same FAST-LIO world frame: P_w = R_wc * P_c + t_wc.
    void SubmitCameraPose(const cv::Mat &Rwc, const cv::Mat &twc,
                          double timestamp);

    // LVI_C2C5B_LIO_READY: the first *formally committed* LiDAR map epoch.
    void SetLioReadyStamp(double stamp);
    void SetTrackingActive(bool active);
    void RequestDenseCandidate();
    // C2C5B2: read-only asynchronous depth feasibility path. It never creates
    // KFs/MPs and cannot be used as an authoritative birth result.
    struct AsyncDepthAudit {
        uint64_t sequence=0;
        double imageStamp=0.0;
        uint64_t readyEpoch=0;
        int poseMode=0;
        size_t scanCount=0;
        size_t points=0;
        size_t validPixels=0;
        double elapsedMs=0.0;
        // Separate wall time spent copying, waiting for formal pose and
        // pure projection. These durations are not interchangeable.
        double cloudCopyMs=0.0;
        double poseLookupWaitMs=0.0;
        double projectionMs=0.0;
        bool good=false;
    };
    bool AsyncDepthEnabled() const { return mC2C5B2AsyncDepth; }
    void SetRemoteDenseQuery(lvi_depth::LviDenseQueryFn fn);
    struct AsyncDepthResult {
        AsyncDepthAudit audit;
        cv::Mat depth, sourceWorld, Rwc, twc;
        double beforeMs=-1.0,afterMs=-1.0;
        // Wall-clock timestamp at publication, for result-ready -> commit latency.
        int64_t readySystemNs=0;
    };
    bool TakeC2C5B2BResult(AsyncDepthResult &result);
    // Reject stale world epochs even when the returned pose is valid.
    bool IsC2C5B2BEpochValid(uint64_t epoch) const;
    uint64_t GetC2C5B2BReadyEpoch() const {
        std::lock_guard<std::mutex> lk(mMutex);
        return (!mbStop && mbC2C5BLioReady && !mbC2C5BWorldInvalid)
            ? mC2C5BReadyEpoch : 0;
    }
    bool RequestAsyncDepthAudit(uint64_t seq, double stamp, int w, int h);
    bool TakeAsyncDepthAudit(AsyncDepthAudit &result);
    bool WaitForFrame(LidarVisualFrame &frame);
    // Only the tracking owner consumes these events. The depth worker never
    // touches Tracking, Atlas, or user callbacks.
    enum class TrackingWork { Frame, DepthReady, Idle, Stopped };
    TrackingWork WaitForTrackingWork(LidarVisualFrame &frame);
    bool GetExactCameraPose(double stamp,cv::Mat &Rwc,cv::Mat &twc) const;
    void Stop();

    uint64_t Submitted() const;
    uint64_t Processed() const;
    uint64_t DroppedInput() const;
    uint64_t DroppedOutput() const;
    uint64_t DroppedMapClouds() const;

private:
    void PublishC2C5B2BResult(AsyncDepthResult result);
    struct InputPacket
    {
        cv::Mat image;
        cv::Mat personMask;
        std::vector<cv::Point3f> lidarPoints;
        double timestamp = 0.0;
        uint64_t sequence = 0;
    };

    struct CameraPose
    {
        double timestamp = 0.0;
        cv::Mat Rwc;
        cv::Mat twc;
    };

    struct VoxelKey
    {
                VoxelKey() = default;
        VoxelKey(int x_, int y_, int z_) : x(x_), y(y_), z(z_) {}
int x=0,y=0,z=0;
        bool operator==(const VoxelKey &o) const
        { return x==o.x && y==o.y && z==o.z; }
    };

    struct VoxelHash
    {
        size_t operator()(const VoxelKey &k) const
        {
            size_t h=std::hash<int>{}(k.x);
            h^=std::hash<int>{}(k.y)+0x9e3779b9+(h<<6)+(h>>2);
            h^=std::hash<int>{}(k.z)+0x9e3779b9+(h<<6)+(h>>2);
            return h;
        }
    };

    void Run();
    void RunAsyncDepth();
    struct AsyncDepthRequest {
        uint64_t seq=0;
        double stamp=0.0;
        int width=0,height=0;
    };
    struct AsyncDepthJob {
        AsyncDepthRequest request;
        cv::Mat K,D;
        std::vector<std::shared_ptr<const std::vector<cv::Point3f>>> scanData;
        size_t maxPoints=0;
        int marginPx=0;
        double minZ=0.3,maxZ=30.0;
        uint64_t epoch=0;
        double snapshotStart=0.0;
    };

    cv::Mat MakeSparseDepth(const std::vector<cv::Point3f> &points,
                            int width, int height,
                            const cv::Mat &K, const cv::Mat &D,
                            const cv::Mat &Rcl, const cv::Mat &tcl,
                            int stride, double minZ, double maxZ,
                            bool printDiag) const;

    // SWMAP_V3_NO_VOXEL: project all selected world points directly.
    cv::Mat MakeMapSparseDepth(const std::vector<cv::Point3f> &windowWorldPoints,
                               int width, int height,
                               const cv::Mat &K, const cv::Mat &D,
                               const cv::Mat &Rwc, const cv::Mat &twc,
                               double minZ, double maxZ,
                               int frustumMarginPx,
                               int poseMode,
                               double beforeMs,
                               double afterMs,
                               bool printDiag,
                               cv::Mat *sourceWorld) const;

    bool PoseAtLocked(double timestamp,
                      cv::Mat &Rwc, cv::Mat &twc,
                      int &mode, double &beforeMs, double &afterMs) const;

    void IngestRegisteredCloud(const std::vector<cv::Point3f> &points,
                               double voxelSize);
    void PruneLocalMap(const cv::Mat &cameraCenter,
                       double radius, size_t maxPoints);

    mutable std::mutex mMutex;
    std::condition_variable mCvInput;
    std::condition_variable mCvOutput;
    // TIME_SYNC_P1_FUTURE_POSE_WAIT: wake an image waiting for a future FAST-LIO pose.
    std::condition_variable mCvPose;

    bool mbStop = false;
    bool mbConfigured = false;
    bool mbHasInput = false;
    bool mbHasOutput = false;
    // Guarded by mMutex, the same mutex as the mCvOutput wait predicate.
    bool mbDepthResultWake = false;

    cv::Mat mK, mD, mRcl, mtcl;
    int mStride = 2;
    double mMinZ = 0.3;
    double mMaxZ = 30.0;

    // LVI_C2C5B_FAST_TRACK: legacy behavior remains default unless opted in.
    bool mRemoteDenseEnabled=false;
    lvi_depth::LviDenseQueryFn mRemoteDenseQuery;
    bool mC2C5BEnabled=false;
    bool mC2C5B2AsyncDepth=false;
    bool mC2C5B2HasRequest=false;
    AsyncDepthRequest mC2C5B2Request;
    std::mutex mAsyncMutex;
    std::condition_variable mAsyncCv;
    bool mAsyncStop=false;
    bool mHasAsyncJob=false;
    AsyncDepthJob mAsyncJob;
    bool mHasAsyncAudit=false;
    AsyncDepthAudit mAsyncAudit;
    bool mHasB2BResult=false;
    AsyncDepthResult mB2BResult;
    uint64_t mAsyncRejected=0;
    std::thread mAsyncWorker;
    unsigned mC2C5BDensePeriod=10;
    bool mbC2C5BTracking=false;
    bool mbC2C5BRequestDense=false;
    bool mbC2C5BLioReady=false;
    bool mbC2C5BWorldInvalid=false;
    double mC2C5BReadyStamp=0.0;
    uint64_t mC2C5BReadyEpoch=0;
    bool mbMapFusionEnabled = false;
    double mMapVoxel = 0.10;
    double mMapRadius = 15.0;
    size_t mMapMaxPoints = 120000;
    int mFrustumMarginPx = 30;
    double mMaxPoseExtrapolationMs = 80.0;
    size_t mMaxPendingClouds = 12; // SWMAP_V1 burst headroom

    InputPacket mLatestInput;
    LidarVisualFrame mLatestOutput;
    // SWMAP_V1: stamped FAST-LIO world clouds; mScanWindow is worker-owned.
    struct RegisteredScan
    {
        double timestamp = 0.0;
        // Immutable shared block: async worker only takes pointers, not a
        // second copy of up to 600k registered-world points.
        std::shared_ptr<const std::vector<cv::Point3f>> points;
    };
    std::deque<RegisteredScan> mPendingRegisteredClouds;
    std::deque<RegisteredScan> mScanWindow;
    std::deque<CameraPose> mPoseBuffer;
    std::unordered_map<VoxelKey,cv::Point3f,VoxelHash> mLocalMap;

    std::thread mWorker;
    uint64_t mnMapCloudsIngested = 0;

    uint64_t mnSubmitted = 0;
    uint64_t mnProcessed = 0;
    uint64_t mnDroppedInput = 0;
    uint64_t mnDroppedOutput = 0;
    uint64_t mnDroppedMapClouds = 0;
};

} // namespace ORB_SLAM3
#endif
