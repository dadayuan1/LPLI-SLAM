// Modified for LVI localization, 2026-12-20. See docs/changes.md.
#include "LviStereoDepth.h"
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


#include "Tracking.h"
#include "C2C5B2BDeferred.h"
#include "LviBaExport.h"
#include "LviGuidedDepth.h"
#include "LidarVisualPreprocessor.h"
#include <Eigen/Geometry> // OBS1_OCCUPANCY_TRAJ_DIAG_V1
#include <iomanip> // OBS1_OCCUPANCY_TRAJ_DIAG_V1
#include <stdexcept>
#include <sys/stat.h>
#include <sys/types.h>
#include <cerrno>
#include <sstream>
#include <iomanip>
#include <cstdlib>
#include <fstream>

#include <unordered_map>
#include <set>
#include <array> // PERSIST_REOBS_CAUSE_DIAG_V2
#include "ORBmatcher.h"
#include "FrameDrawer.h"
#include "Converter.h"
#include "G2oTypes.h"
#include "Optimizer.h"
#include "Pinhole.h"
#include "KannalaBrandt8.h"
#include "MLPnPsolver.h"
#include "GeometricTools.h"

#include <iostream>

#include <mutex>
#include <chrono>
#include <opencv2/imgcodecs.hpp>


using namespace std;

// C2C5B2B: sidecar is registered only by Tracking, consumed only by LocalMapping.
// The mutex guards this small handoff, never the complete Atlas map update.
namespace ORB_SLAM3 {
namespace {
std::mutex gB2BSeedMutex;
std::unordered_map<KeyFrame*,std::vector<C2C5B2BSeed>> gB2BSeedJobs;
}
bool C2C5B2BRegister(KeyFrame* k,std::vector<C2C5B2BSeed>&& seeds){
    if(!k||seeds.empty())return false;
    std::lock_guard<std::mutex> lk(gB2BSeedMutex);
    if(gB2BSeedJobs.size()>=4)return false;
    return gB2BSeedJobs.emplace(k,std::move(seeds)).second;
}
std::vector<C2C5B2BSeed> C2C5B2BTake(KeyFrame* k){
    std::lock_guard<std::mutex> lk(gB2BSeedMutex);
    auto it=gB2BSeedJobs.find(k);
    if(it==gB2BSeedJobs.end())return {};
    auto out=std::move(it->second);gB2BSeedJobs.erase(it);return out;
}
}

#include <limits>
#include <cmath>
namespace ORB_SLAM3
{

static void PixelAudit(const Frame& f,const std::string& stage,const cv::Mat& image=cv::Mat(),
                       const Sophus::SE3f* preview=nullptr) {
    const char* dir=std::getenv("LVI_PIXEL_MATCH_DIR");
    if(!dir || f.mnId>40) return;
    mkdir(dir,0755);
    const std::string prefix=std::string(dir)+"/"+std::to_string(f.mnId)+"-"+stage;
    cv::FileStorage out(prefix+".yml.gz",cv::FileStorage::WRITE);
    cv::Mat keys(f.N,6,CV_32F),ids(f.N,1,CV_32S,cv::Scalar(-1));
    cv::Mat flags(f.N,3,CV_32S,cv::Scalar(0));
    cv::Mat world(f.N,3,CV_32F,cv::Scalar(std::numeric_limits<float>::quiet_NaN()));
    for(int i=0;i<f.N;++i) {
        const auto& k=f.mvKeysUn[i];float* r=keys.ptr<float>(i);
        r[0]=k.pt.x;r[1]=k.pt.y;r[2]=k.octave;r[3]=k.angle;r[4]=k.size;r[5]=k.response;
        flags.at<int>(i,0)=i<int(f.mvbOutlier.size()) && f.mvbOutlier[i];
        if(i<int(f.mvpMapPoints.size()) && f.mvpMapPoints[i]) {
            auto* mp=f.mvpMapPoints[i];ids.at<int>(i)=int(mp->mnId);
            flags.at<int>(i,1)=mp->Observations();flags.at<int>(i,2)=mp->isBad();
            auto v=mp->GetWorldPos();for(int j=0;j<3;++j)world.at<float>(i,j)=v[j];
        }
    }
    out<<"stamp"<<std::to_string(std::llround(f.mTimeStamp*1e9))<<"keys"<<keys<<"desc"<<f.mDescriptors<<"ids"<<ids<<"flags"<<flags<<"world"<<world;
    cv::Mat intr=(cv::Mat_<float>(1,4)<<f.fx,f.fy,f.cx,f.cy);out<<"intrinsics"<<intr;
    if(f.isSet()) {auto pose=f.GetPose().matrix();cv::Mat m(4,4,CV_32F);for(int i=0;i<4;++i)for(int j=0;j<4;++j)m.at<float>(i,j)=pose(i,j);out<<"Tcw"<<m;}
    if(preview) {auto pose=preview->inverse().matrix();cv::Mat m(4,4,CV_32F);for(int i=0;i<4;++i)for(int j=0;j<4;++j)m.at<float>(i,j)=pose(i,j);out<<"preview_Tcw"<<m;}
    out.release();if(!image.empty())cv::imwrite(prefix+".png",image);
}

enum LidarDepthAssocMode
{
    LIDAR_ASSOC_NONE = 0,
    LIDAR_ASSOC_EXACT = 1,
    LIDAR_ASSOC_IDW_TWO = 2,
    LIDAR_ASSOC_IDW_MULTI = 3,
    LIDAR_ASSOC_NEAREST_ONE = 4,
    LIDAR_ASSOC_REJECT_SPAN = 5,
    LIDAR_ASSOC_REJECT_SINGLE_FAR = 6
};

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




Tracking::Tracking(System *pSys, ORBVocabulary* pVoc, FrameDrawer *pFrameDrawer, MapDrawer *pMapDrawer, Atlas *pAtlas, KeyFrameDatabase* pKFDB, const string &strSettingPath, const int sensor, Settings* settings, const string &_nameSeq):
    mState(NO_IMAGES_YET), mSensor(sensor), mTrackedFr(0), mbStep(false),
    mbOnlyTracking(false), mbMapUpdated(false), mbVO(false), mpORBVocabulary(pVoc), mpKeyFrameDB(pKFDB),
    mbReadyToInitializate(false), mpSystem(pSys), mpViewer(NULL), bStepByStep(false),
    mpFrameDrawer(pFrameDrawer), mpMapDrawer(pMapDrawer), mpAtlas(pAtlas), mnLastRelocFrameId(0), time_recently_lost(5.0),
    mnInitialFrameId(0), mbCreatedMap(false), mnFirstFrameId(0), mpCamera2(nullptr), mpLastKeyFrame(static_cast<KeyFrame*>(NULL))
{
    // Load camera parameters from settings file
    if(settings){
        newParameterLoader(settings);
    }
    else{
        cv::FileStorage fSettings(strSettingPath, cv::FileStorage::READ);

        bool b_parse_cam = ParseCamParamFile(fSettings);
        if(!b_parse_cam)
        {
            std::cout << "*Error with the camera parameters in the config file*" << std::endl;
        }

        // Load ORB parameters
        bool b_parse_orb = ParseORBParamFile(fSettings);
        if(!b_parse_orb)
        {
            std::cout << "*Error with the ORB parameters in the config file*" << std::endl;
        }

        bool b_parse_imu = true;
        if(sensor==System::IMU_MONOCULAR || sensor==System::IMU_STEREO || sensor==System::IMU_RGBD)
        {
            b_parse_imu = ParseIMUParamFile(fSettings);
            if(!b_parse_imu)
            {
                std::cout << "*Error with the IMU parameters in the config file*" << std::endl;
            }

            mnFramesToResetIMU = mMaxFrames;
        }

        if(!b_parse_cam || !b_parse_orb || !b_parse_imu)
        {
            std::cerr << "**ERROR in the config file, the format is not correct**" << std::endl;
            try
            {
                throw -1;
            }
            catch(exception &e)
            {

            }
        }
    }

    initID = 0; lastID = 0;
    mbInitWith3KFs = false;
    mnNumDataset = 0;

    vector<GeometricCamera*> vpCams = mpAtlas->GetAllCameras();
    std::cout << "There are " << vpCams.size() << " cameras in the atlas" << std::endl;
    for(GeometricCamera* pCam : vpCams)
    {
        std::cout << "Camera " << pCam->GetId();
        if(pCam->GetType() == GeometricCamera::CAM_PINHOLE)
        {
            std::cout << " is pinhole" << std::endl;
        }
        else if(pCam->GetType() == GeometricCamera::CAM_FISHEYE)
        {
            std::cout << " is fisheye" << std::endl;
        }
        else
        {
            std::cout << " is unknown" << std::endl;
        }
    }

#ifdef REGISTER_TIMES
    vdRectStereo_ms.clear();
    vdResizeImage_ms.clear();
    vdORBExtract_ms.clear();
    vdStereoMatch_ms.clear();
    vdIMUInteg_ms.clear();
    vdPosePred_ms.clear();
    vdLMTrack_ms.clear();
    vdNewKF_ms.clear();
    vdTrackTotal_ms.clear();
#endif
}

#ifdef REGISTER_TIMES
double calcAverage(vector<double> v_times)
{
    double accum = 0;
    for(double value : v_times)
    {
        accum += value;
    }

    return accum / v_times.size();
}

double calcDeviation(vector<double> v_times, double average)
{
    double accum = 0;
    for(double value : v_times)
    {
        accum += pow(value - average, 2);
    }
    return sqrt(accum / v_times.size());
}

double calcAverage(vector<int> v_values)
{
    double accum = 0;
    int total = 0;
    for(double value : v_values)
    {
        if(value == 0)
            continue;
        accum += value;
        total++;
    }

    return accum / total;
}

double calcDeviation(vector<int> v_values, double average)
{
    double accum = 0;
    int total = 0;
    for(double value : v_values)
    {
        if(value == 0)
            continue;
        accum += pow(value - average, 2);
        total++;
    }
    return sqrt(accum / total);
}

void Tracking::LocalMapStats2File()
{
    ofstream f;
    f.open("LocalMapTimeStats.txt");
    f << fixed << setprecision(6);
    f << "#Stereo rect[ms], MP culling[ms], MP creation[ms], LBA[ms], KF culling[ms], Total[ms]" << endl;
    for(int i=0; i<mpLocalMapper->vdLMTotal_ms.size(); ++i)
    {
        f << mpLocalMapper->vdKFInsert_ms[i] << "," << mpLocalMapper->vdMPCulling_ms[i] << ","
          << mpLocalMapper->vdMPCreation_ms[i] << "," << mpLocalMapper->vdLBASync_ms[i] << ","
          << mpLocalMapper->vdKFCullingSync_ms[i] <<  "," << mpLocalMapper->vdLMTotal_ms[i] << endl;
    }

    f.close();

    f.open("LBA_Stats.txt");
    f << fixed << setprecision(6);
    f << "#LBA time[ms], KF opt[#], KF fixed[#], MP[#], Edges[#]" << endl;
    for(int i=0; i<mpLocalMapper->vdLBASync_ms.size(); ++i)
    {
        f << mpLocalMapper->vdLBASync_ms[i] << "," << mpLocalMapper->vnLBA_KFopt[i] << ","
          << mpLocalMapper->vnLBA_KFfixed[i] << "," << mpLocalMapper->vnLBA_MPs[i] << ","
          << mpLocalMapper->vnLBA_edges[i] << endl;
    }


    f.close();
}

void Tracking::TrackStats2File()
{
    ofstream f;
    f.open("SessionInfo.txt");
    f << fixed;
    f << "Number of KFs: " << mpAtlas->GetAllKeyFrames().size() << endl;
    f << "Number of MPs: " << mpAtlas->GetAllMapPoints().size() << endl;

    f << "OpenCV version: " << CV_VERSION << endl;

    f.close();

    f.open("TrackingTimeStats.txt");
    f << fixed << setprecision(6);

    f << "#Image Rect[ms], Image Resize[ms], ORB ext[ms], Stereo match[ms], IMU preint[ms], Pose pred[ms], LM track[ms], KF dec[ms], Total[ms]" << endl;

    for(int i=0; i<vdTrackTotal_ms.size(); ++i)
    {
        double stereo_rect = 0.0;
        if(!vdRectStereo_ms.empty())
        {
            stereo_rect = vdRectStereo_ms[i];
        }

        double resize_image = 0.0;
        if(!vdResizeImage_ms.empty())
        {
            resize_image = vdResizeImage_ms[i];
        }

        double stereo_match = 0.0;
        if(!vdStereoMatch_ms.empty())
        {
            stereo_match = vdStereoMatch_ms[i];
        }

        double imu_preint = 0.0;
        if(!vdIMUInteg_ms.empty())
        {
            imu_preint = vdIMUInteg_ms[i];
        }

        f << stereo_rect << "," << resize_image << "," << vdORBExtract_ms[i] << "," << stereo_match << "," << imu_preint << ","
          << vdPosePred_ms[i] <<  "," << vdLMTrack_ms[i] << "," << vdNewKF_ms[i] << "," << vdTrackTotal_ms[i] << endl;
    }

    f.close();
}

void Tracking::PrintTimeStats()
{
    // Save data in files
    TrackStats2File();
    LocalMapStats2File();


    ofstream f;
    f.open("ExecMean.txt");
    f << fixed;
    //Report the mean and std of each one
    std::cout << std::endl << " TIME STATS in ms (mean$\\pm$std)" << std::endl;
    f << " TIME STATS in ms (mean$\\pm$std)" << std::endl;
    cout << "OpenCV version: " << CV_VERSION << endl;
    f << "OpenCV version: " << CV_VERSION << endl;
    std::cout << "---------------------------" << std::endl;
    std::cout << "Tracking" << std::setprecision(5) << std::endl << std::endl;
    f << "---------------------------" << std::endl;
    f << "Tracking" << std::setprecision(5) << std::endl << std::endl;
    double average, deviation;
    if(!vdRectStereo_ms.empty())
    {
        average = calcAverage(vdRectStereo_ms);
        deviation = calcDeviation(vdRectStereo_ms, average);
        std::cout << "Stereo Rectification: " << average << "$\\pm$" << deviation << std::endl;
        f << "Stereo Rectification: " << average << "$\\pm$" << deviation << std::endl;
    }

    if(!vdResizeImage_ms.empty())
    {
        average = calcAverage(vdResizeImage_ms);
        deviation = calcDeviation(vdResizeImage_ms, average);
        std::cout << "Image Resize: " << average << "$\\pm$" << deviation << std::endl;
        f << "Image Resize: " << average << "$\\pm$" << deviation << std::endl;
    }

    average = calcAverage(vdORBExtract_ms);
    deviation = calcDeviation(vdORBExtract_ms, average);
    std::cout << "ORB Extraction: " << average << "$\\pm$" << deviation << std::endl;
    f << "ORB Extraction: " << average << "$\\pm$" << deviation << std::endl;

    if(!vdStereoMatch_ms.empty())
    {
        average = calcAverage(vdStereoMatch_ms);
        deviation = calcDeviation(vdStereoMatch_ms, average);
        std::cout << "Stereo Matching: " << average << "$\\pm$" << deviation << std::endl;
        f << "Stereo Matching: " << average << "$\\pm$" << deviation << std::endl;
    }

    if(!vdIMUInteg_ms.empty())
    {
        average = calcAverage(vdIMUInteg_ms);
        deviation = calcDeviation(vdIMUInteg_ms, average);
        std::cout << "IMU Preintegration: " << average << "$\\pm$" << deviation << std::endl;
        f << "IMU Preintegration: " << average << "$\\pm$" << deviation << std::endl;
    }

    average = calcAverage(vdPosePred_ms);
    deviation = calcDeviation(vdPosePred_ms, average);
    std::cout << "Pose Prediction: " << average << "$\\pm$" << deviation << std::endl;
    f << "Pose Prediction: " << average << "$\\pm$" << deviation << std::endl;

    average = calcAverage(vdLMTrack_ms);
    deviation = calcDeviation(vdLMTrack_ms, average);
    std::cout << "LM Track: " << average << "$\\pm$" << deviation << std::endl;
    f << "LM Track: " << average << "$\\pm$" << deviation << std::endl;

    average = calcAverage(vdNewKF_ms);
    deviation = calcDeviation(vdNewKF_ms, average);
    std::cout << "New KF decision: " << average << "$\\pm$" << deviation << std::endl;
    f << "New KF decision: " << average << "$\\pm$" << deviation << std::endl;

    average = calcAverage(vdTrackTotal_ms);
    deviation = calcDeviation(vdTrackTotal_ms, average);
    std::cout << "Total Tracking: " << average << "$\\pm$" << deviation << std::endl;
    f << "Total Tracking: " << average << "$\\pm$" << deviation << std::endl;

    // Local Mapping time stats
    std::cout << std::endl << std::endl << std::endl;
    std::cout << "Local Mapping" << std::endl << std::endl;
    f << std::endl << "Local Mapping" << std::endl << std::endl;

    average = calcAverage(mpLocalMapper->vdKFInsert_ms);
    deviation = calcDeviation(mpLocalMapper->vdKFInsert_ms, average);
    std::cout << "KF Insertion: " << average << "$\\pm$" << deviation << std::endl;
    f << "KF Insertion: " << average << "$\\pm$" << deviation << std::endl;

    average = calcAverage(mpLocalMapper->vdMPCulling_ms);
    deviation = calcDeviation(mpLocalMapper->vdMPCulling_ms, average);
    std::cout << "MP Culling: " << average << "$\\pm$" << deviation << std::endl;
    f << "MP Culling: " << average << "$\\pm$" << deviation << std::endl;

    average = calcAverage(mpLocalMapper->vdMPCreation_ms);
    deviation = calcDeviation(mpLocalMapper->vdMPCreation_ms, average);
    std::cout << "MP Creation: " << average << "$\\pm$" << deviation << std::endl;
    f << "MP Creation: " << average << "$\\pm$" << deviation << std::endl;

    average = calcAverage(mpLocalMapper->vdLBA_ms);
    deviation = calcDeviation(mpLocalMapper->vdLBA_ms, average);
    std::cout << "LBA: " << average << "$\\pm$" << deviation << std::endl;
    f << "LBA: " << average << "$\\pm$" << deviation << std::endl;

    average = calcAverage(mpLocalMapper->vdKFCulling_ms);
    deviation = calcDeviation(mpLocalMapper->vdKFCulling_ms, average);
    std::cout << "KF Culling: " << average << "$\\pm$" << deviation << std::endl;
    f << "KF Culling: " << average << "$\\pm$" << deviation << std::endl;

    average = calcAverage(mpLocalMapper->vdLMTotal_ms);
    deviation = calcDeviation(mpLocalMapper->vdLMTotal_ms, average);
    std::cout << "Total Local Mapping: " << average << "$\\pm$" << deviation << std::endl;
    f << "Total Local Mapping: " << average << "$\\pm$" << deviation << std::endl;

    // Local Mapping LBA complexity
    std::cout << "---------------------------" << std::endl;
    std::cout << std::endl << "LBA complexity (mean$\\pm$std)" << std::endl;
    f << "---------------------------" << std::endl;
    f << std::endl << "LBA complexity (mean$\\pm$std)" << std::endl;

    average = calcAverage(mpLocalMapper->vnLBA_edges);
    deviation = calcDeviation(mpLocalMapper->vnLBA_edges, average);
    std::cout << "LBA Edges: " << average << "$\\pm$" << deviation << std::endl;
    f << "LBA Edges: " << average << "$\\pm$" << deviation << std::endl;

    average = calcAverage(mpLocalMapper->vnLBA_KFopt);
    deviation = calcDeviation(mpLocalMapper->vnLBA_KFopt, average);
    std::cout << "LBA KF optimized: " << average << "$\\pm$" << deviation << std::endl;
    f << "LBA KF optimized: " << average << "$\\pm$" << deviation << std::endl;

    average = calcAverage(mpLocalMapper->vnLBA_KFfixed);
    deviation = calcDeviation(mpLocalMapper->vnLBA_KFfixed, average);
    std::cout << "LBA KF fixed: " << average << "$\\pm$" << deviation << std::endl;
    f << "LBA KF fixed: " << average << "$\\pm$" << deviation << std::endl;

    average = calcAverage(mpLocalMapper->vnLBA_MPs);
    deviation = calcDeviation(mpLocalMapper->vnLBA_MPs, average);
    std::cout << "LBA MP: " << average << "$\\pm$" << deviation << std::endl << std::endl;
    f << "LBA MP: " << average << "$\\pm$" << deviation << std::endl << std::endl;

    std::cout << "LBA executions: " << mpLocalMapper->nLBA_exec << std::endl;
    std::cout << "LBA aborts: " << mpLocalMapper->nLBA_abort << std::endl;
    f << "LBA executions: " << mpLocalMapper->nLBA_exec << std::endl;
    f << "LBA aborts: " << mpLocalMapper->nLBA_abort << std::endl;

    // Map complexity
    std::cout << "---------------------------" << std::endl;
    std::cout << std::endl << "Map complexity" << std::endl;
    std::cout << "KFs in map: " << mpAtlas->GetAllKeyFrames().size() << std::endl;
    std::cout << "MPs in map: " << mpAtlas->GetAllMapPoints().size() << std::endl;
    f << "---------------------------" << std::endl;
    f << std::endl << "Map complexity" << std::endl;
    vector<Map*> vpMaps = mpAtlas->GetAllMaps();
    Map* pBestMap = vpMaps[0];
    for(int i=1; i<vpMaps.size(); ++i)
    {
        if(pBestMap->GetAllKeyFrames().size() < vpMaps[i]->GetAllKeyFrames().size())
        {
            pBestMap = vpMaps[i];
        }
    }

    f << "KFs in map: " << pBestMap->GetAllKeyFrames().size() << std::endl;
    f << "MPs in map: " << pBestMap->GetAllMapPoints().size() << std::endl;

    f << "---------------------------" << std::endl;
    f << std::endl << "Place Recognition (mean$\\pm$std)" << std::endl;
    std::cout << "---------------------------" << std::endl;
    std::cout << std::endl << "Place Recognition (mean$\\pm$std)" << std::endl;
    average = calcAverage(mpLoopClosing->vdDataQuery_ms);
    deviation = calcDeviation(mpLoopClosing->vdDataQuery_ms, average);
    f << "Database Query: " << average << "$\\pm$" << deviation << std::endl;
    std::cout << "Database Query: " << average << "$\\pm$" << deviation << std::endl;
    average = calcAverage(mpLoopClosing->vdEstSim3_ms);
    deviation = calcDeviation(mpLoopClosing->vdEstSim3_ms, average);
    f << "SE3 estimation: " << average << "$\\pm$" << deviation << std::endl;
    std::cout << "SE3 estimation: " << average << "$\\pm$" << deviation << std::endl;
    average = calcAverage(mpLoopClosing->vdPRTotal_ms);
    deviation = calcDeviation(mpLoopClosing->vdPRTotal_ms, average);
    f << "Total Place Recognition: " << average << "$\\pm$" << deviation << std::endl << std::endl;
    std::cout << "Total Place Recognition: " << average << "$\\pm$" << deviation << std::endl << std::endl;

    f << std::endl << "Loop Closing (mean$\\pm$std)" << std::endl;
    std::cout << std::endl << "Loop Closing (mean$\\pm$std)" << std::endl;
    average = calcAverage(mpLoopClosing->vdLoopFusion_ms);
    deviation = calcDeviation(mpLoopClosing->vdLoopFusion_ms, average);
    f << "Loop Fusion: " << average << "$\\pm$" << deviation << std::endl;
    std::cout << "Loop Fusion: " << average << "$\\pm$" << deviation << std::endl;
    average = calcAverage(mpLoopClosing->vdLoopOptEss_ms);
    deviation = calcDeviation(mpLoopClosing->vdLoopOptEss_ms, average);
    f << "Essential Graph: " << average << "$\\pm$" << deviation << std::endl;
    std::cout << "Essential Graph: " << average << "$\\pm$" << deviation << std::endl;
    average = calcAverage(mpLoopClosing->vdLoopTotal_ms);
    deviation = calcDeviation(mpLoopClosing->vdLoopTotal_ms, average);
    f << "Total Loop Closing: " << average << "$\\pm$" << deviation << std::endl << std::endl;
    std::cout << "Total Loop Closing: " << average << "$\\pm$" << deviation << std::endl << std::endl;

    f << "Numb exec: " << mpLoopClosing->nLoop << std::endl;
    std::cout << "Num exec: " << mpLoopClosing->nLoop << std::endl;
    average = calcAverage(mpLoopClosing->vnLoopKFs);
    deviation = calcDeviation(mpLoopClosing->vnLoopKFs, average);
    f << "Number of KFs: " << average << "$\\pm$" << deviation << std::endl;
    std::cout << "Number of KFs: " << average << "$\\pm$" << deviation << std::endl;

    f << std::endl << "Map Merging (mean$\\pm$std)" << std::endl;
    std::cout << std::endl << "Map Merging (mean$\\pm$std)" << std::endl;
    average = calcAverage(mpLoopClosing->vdMergeMaps_ms);
    deviation = calcDeviation(mpLoopClosing->vdMergeMaps_ms, average);
    f << "Merge Maps: " << average << "$\\pm$" << deviation << std::endl;
    std::cout << "Merge Maps: " << average << "$\\pm$" << deviation << std::endl;
    average = calcAverage(mpLoopClosing->vdWeldingBA_ms);
    deviation = calcDeviation(mpLoopClosing->vdWeldingBA_ms, average);
    f << "Welding BA: " << average << "$\\pm$" << deviation << std::endl;
    std::cout << "Welding BA: " << average << "$\\pm$" << deviation << std::endl;
    average = calcAverage(mpLoopClosing->vdMergeOptEss_ms);
    deviation = calcDeviation(mpLoopClosing->vdMergeOptEss_ms, average);
    f << "Optimization Ess.: " << average << "$\\pm$" << deviation << std::endl;
    std::cout << "Optimization Ess.: " << average << "$\\pm$" << deviation << std::endl;
    average = calcAverage(mpLoopClosing->vdMergeTotal_ms);
    deviation = calcDeviation(mpLoopClosing->vdMergeTotal_ms, average);
    f << "Total Map Merging: " << average << "$\\pm$" << deviation << std::endl << std::endl;
    std::cout << "Total Map Merging: " << average << "$\\pm$" << deviation << std::endl << std::endl;

    f << "Numb exec: " << mpLoopClosing->nMerges << std::endl;
    std::cout << "Num exec: " << mpLoopClosing->nMerges << std::endl;
    average = calcAverage(mpLoopClosing->vnMergeKFs);
    deviation = calcDeviation(mpLoopClosing->vnMergeKFs, average);
    f << "Number of KFs: " << average << "$\\pm$" << deviation << std::endl;
    std::cout << "Number of KFs: " << average << "$\\pm$" << deviation << std::endl;
    average = calcAverage(mpLoopClosing->vnMergeMPs);
    deviation = calcDeviation(mpLoopClosing->vnMergeMPs, average);
    f << "Number of MPs: " << average << "$\\pm$" << deviation << std::endl;
    std::cout << "Number of MPs: " << average << "$\\pm$" << deviation << std::endl;

    f << std::endl << "Full GBA (mean$\\pm$std)" << std::endl;
    std::cout << std::endl << "Full GBA (mean$\\pm$std)" << std::endl;
    average = calcAverage(mpLoopClosing->vdGBA_ms);
    deviation = calcDeviation(mpLoopClosing->vdGBA_ms, average);
    f << "GBA: " << average << "$\\pm$" << deviation << std::endl;
    std::cout << "GBA: " << average << "$\\pm$" << deviation << std::endl;
    average = calcAverage(mpLoopClosing->vdUpdateMap_ms);
    deviation = calcDeviation(mpLoopClosing->vdUpdateMap_ms, average);
    f << "Map Update: " << average << "$\\pm$" << deviation << std::endl;
    std::cout << "Map Update: " << average << "$\\pm$" << deviation << std::endl;
    average = calcAverage(mpLoopClosing->vdFGBATotal_ms);
    deviation = calcDeviation(mpLoopClosing->vdFGBATotal_ms, average);
    f << "Total Full GBA: " << average << "$\\pm$" << deviation << std::endl << std::endl;
    std::cout << "Total Full GBA: " << average << "$\\pm$" << deviation << std::endl << std::endl;

    f << "Numb exec: " << mpLoopClosing->nFGBA_exec << std::endl;
    std::cout << "Num exec: " << mpLoopClosing->nFGBA_exec << std::endl;
    f << "Numb abort: " << mpLoopClosing->nFGBA_abort << std::endl;
    std::cout << "Num abort: " << mpLoopClosing->nFGBA_abort << std::endl;
    average = calcAverage(mpLoopClosing->vnGBAKFs);
    deviation = calcDeviation(mpLoopClosing->vnGBAKFs, average);
    f << "Number of KFs: " << average << "$\\pm$" << deviation << std::endl;
    std::cout << "Number of KFs: " << average << "$\\pm$" << deviation << std::endl;
    average = calcAverage(mpLoopClosing->vnGBAMPs);
    deviation = calcDeviation(mpLoopClosing->vnGBAMPs, average);
    f << "Number of MPs: " << average << "$\\pm$" << deviation << std::endl;
    std::cout << "Number of MPs: " << average << "$\\pm$" << deviation << std::endl;

    f.close();

}

#endif

Tracking::~Tracking()
{
    //f_track_stats.close();

}

void Tracking::newParameterLoader(Settings *settings) {
    mpCamera = settings->camera1();
    mpCamera = mpAtlas->AddCamera(mpCamera);

    if(settings->needToUndistort()){
        mDistCoef = settings->camera1DistortionCoef();
    }
    else{
        mDistCoef = cv::Mat::zeros(4,1,CV_32F);
    }

    //TODO: missing image scaling and rectification
    mImageScale = 1.0f;

    mK = cv::Mat::eye(3,3,CV_32F);
    mK.at<float>(0,0) = mpCamera->getParameter(0);
    mK.at<float>(1,1) = mpCamera->getParameter(1);
    mK.at<float>(0,2) = mpCamera->getParameter(2);
    mK.at<float>(1,2) = mpCamera->getParameter(3);

    mK_.setIdentity();
    mK_(0,0) = mpCamera->getParameter(0);
    mK_(1,1) = mpCamera->getParameter(1);
    mK_(0,2) = mpCamera->getParameter(2);
    mK_(1,2) = mpCamera->getParameter(3);

    if((mSensor==System::STEREO || mSensor==System::IMU_STEREO || mSensor==System::IMU_RGBD) &&
        settings->cameraType() == Settings::KannalaBrandt){
        mpCamera2 = settings->camera2();
        mpCamera2 = mpAtlas->AddCamera(mpCamera2);

        mTlr = settings->Tlr();

        mpFrameDrawer->both = true;
    }

    if(mSensor==System::STEREO || mSensor==System::RGBD || mSensor==System::IMU_STEREO || mSensor==System::IMU_RGBD ){
        mbf = settings->bf();
        mThDepth = settings->b() * settings->thDepth();
    }

    if(mSensor==System::RGBD || mSensor==System::IMU_RGBD){
        mDepthMapFactor = settings->depthMapFactor();
        if(fabs(mDepthMapFactor)<1e-5)
            mDepthMapFactor=1;
        else
            mDepthMapFactor = 1.0f/mDepthMapFactor;
    }

    mMinFrames = 0;
    mMaxFrames = settings->fps();
    mbRGB = settings->rgb();

    //ORB parameters
    int nFeatures = settings->nFeatures();
    int nLevels = settings->nLevels();
    int fIniThFAST = settings->initThFAST();
    int fMinThFAST = settings->minThFAST();
    float fScaleFactor = settings->scaleFactor();

    mpORBextractorLeft = new ORBextractor(nFeatures,fScaleFactor,nLevels,fIniThFAST,fMinThFAST);

    if(mSensor==System::STEREO || mSensor==System::IMU_STEREO)
        mpORBextractorRight = new ORBextractor(nFeatures,fScaleFactor,nLevels,fIniThFAST,fMinThFAST);

    if(mSensor==System::MONOCULAR || mSensor==System::IMU_MONOCULAR)
        mpIniORBextractor = new ORBextractor(5*nFeatures,fScaleFactor,nLevels,fIniThFAST,fMinThFAST);

    //IMU parameters
    Sophus::SE3f Tbc = settings->Tbc();
    mInsertKFsLost = settings->insertKFsWhenLost();
    mImuFreq = settings->imuFrequency();
    mImuPer = 0.001; //1.0 / (double) mImuFreq;     //TODO: ESTO ESTA BIEN?
    float Ng = settings->noiseGyro();
    float Na = settings->noiseAcc();
    float Ngw = settings->gyroWalk();
    float Naw = settings->accWalk();

    const float sf = sqrt(mImuFreq);
    mpImuCalib = new IMU::Calib(Tbc,Ng*sf,Na*sf,Ngw/sf,Naw/sf);

    mpImuPreintegratedFromLastKF = new IMU::Preintegrated(IMU::Bias(),*mpImuCalib);
}

bool Tracking::ParseCamParamFile(cv::FileStorage &fSettings)
{
    mDistCoef = cv::Mat::zeros(4,1,CV_32F);
    cout << endl << "Camera Parameters: " << endl;
    bool b_miss_params = false;

    string sCameraName = fSettings["Camera.type"];
    if(sCameraName == "PinHole")
    {
        float fx, fy, cx, cy;
        mImageScale = 1.f;

        // Camera calibration parameters
        cv::FileNode node = fSettings["Camera.fx"];
        if(!node.empty() && node.isReal())
        {
            fx = node.real();
        }
        else
        {
            std::cerr << "*Camera.fx parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

        node = fSettings["Camera.fy"];
        if(!node.empty() && node.isReal())
        {
            fy = node.real();
        }
        else
        {
            std::cerr << "*Camera.fy parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

        node = fSettings["Camera.cx"];
        if(!node.empty() && node.isReal())
        {
            cx = node.real();
        }
        else
        {
            std::cerr << "*Camera.cx parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

        node = fSettings["Camera.cy"];
        if(!node.empty() && node.isReal())
        {
            cy = node.real();
        }
        else
        {
            std::cerr << "*Camera.cy parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

        // Distortion parameters
        node = fSettings["Camera.k1"];
        if(!node.empty() && node.isReal())
        {
            mDistCoef.at<float>(0) = node.real();
        }
        else
        {
            std::cerr << "*Camera.k1 parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

        node = fSettings["Camera.k2"];
        if(!node.empty() && node.isReal())
        {
            mDistCoef.at<float>(1) = node.real();
        }
        else
        {
            std::cerr << "*Camera.k2 parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

        node = fSettings["Camera.p1"];
        if(!node.empty() && node.isReal())
        {
            mDistCoef.at<float>(2) = node.real();
        }
        else
        {
            std::cerr << "*Camera.p1 parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

        node = fSettings["Camera.p2"];
        if(!node.empty() && node.isReal())
        {
            mDistCoef.at<float>(3) = node.real();
        }
        else
        {
            std::cerr << "*Camera.p2 parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

        node = fSettings["Camera.k3"];
        if(!node.empty() && node.isReal())
        {
            mDistCoef.resize(5);
            mDistCoef.at<float>(4) = node.real();
        }

        node = fSettings["Camera.imageScale"];
        if(!node.empty() && node.isReal())
        {
            mImageScale = node.real();
        }

        if(b_miss_params)
        {
            return false;
        }

        if(mImageScale != 1.f)
        {
            // K matrix parameters must be scaled.
            fx = fx * mImageScale;
            fy = fy * mImageScale;
            cx = cx * mImageScale;
            cy = cy * mImageScale;
        }

        vector<float> vCamCalib{fx,fy,cx,cy};

        mpCamera = new Pinhole(vCamCalib);

        mpCamera = mpAtlas->AddCamera(mpCamera);

        std::cout << "- Camera: Pinhole" << std::endl;
        std::cout << "- Image scale: " << mImageScale << std::endl;
        std::cout << "- fx: " << fx << std::endl;
        std::cout << "- fy: " << fy << std::endl;
        std::cout << "- cx: " << cx << std::endl;
        std::cout << "- cy: " << cy << std::endl;
        std::cout << "- k1: " << mDistCoef.at<float>(0) << std::endl;
        std::cout << "- k2: " << mDistCoef.at<float>(1) << std::endl;


        std::cout << "- p1: " << mDistCoef.at<float>(2) << std::endl;
        std::cout << "- p2: " << mDistCoef.at<float>(3) << std::endl;

        if(mDistCoef.rows==5)
            std::cout << "- k3: " << mDistCoef.at<float>(4) << std::endl;

        mK = cv::Mat::eye(3,3,CV_32F);
        mK.at<float>(0,0) = fx;
        mK.at<float>(1,1) = fy;
        mK.at<float>(0,2) = cx;
        mK.at<float>(1,2) = cy;

        mK_.setIdentity();
        mK_(0,0) = fx;
        mK_(1,1) = fy;
        mK_(0,2) = cx;
        mK_(1,2) = cy;
    }
    else if(sCameraName == "KannalaBrandt8")
    {
        float fx, fy, cx, cy;
        float k1, k2, k3, k4;
        mImageScale = 1.f;

        // Camera calibration parameters
        cv::FileNode node = fSettings["Camera.fx"];
        if(!node.empty() && node.isReal())
        {
            fx = node.real();
        }
        else
        {
            std::cerr << "*Camera.fx parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }
        node = fSettings["Camera.fy"];
        if(!node.empty() && node.isReal())
        {
            fy = node.real();
        }
        else
        {
            std::cerr << "*Camera.fy parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

        node = fSettings["Camera.cx"];
        if(!node.empty() && node.isReal())
        {
            cx = node.real();
        }
        else
        {
            std::cerr << "*Camera.cx parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

        node = fSettings["Camera.cy"];
        if(!node.empty() && node.isReal())
        {
            cy = node.real();
        }
        else
        {
            std::cerr << "*Camera.cy parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

        // Distortion parameters
        node = fSettings["Camera.k1"];
        if(!node.empty() && node.isReal())
        {
            k1 = node.real();
        }
        else
        {
            std::cerr << "*Camera.k1 parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }
        node = fSettings["Camera.k2"];
        if(!node.empty() && node.isReal())
        {
            k2 = node.real();
        }
        else
        {
            std::cerr << "*Camera.k2 parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

        node = fSettings["Camera.k3"];
        if(!node.empty() && node.isReal())
        {
            k3 = node.real();
        }
        else
        {
            std::cerr << "*Camera.k3 parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

        node = fSettings["Camera.k4"];
        if(!node.empty() && node.isReal())
        {
            k4 = node.real();
        }
        else
        {
            std::cerr << "*Camera.k4 parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

        node = fSettings["Camera.imageScale"];
        if(!node.empty() && node.isReal())
        {
            mImageScale = node.real();
        }

        if(!b_miss_params)
        {
            if(mImageScale != 1.f)
            {
                // K matrix parameters must be scaled.
                fx = fx * mImageScale;
                fy = fy * mImageScale;
                cx = cx * mImageScale;
                cy = cy * mImageScale;
            }

            vector<float> vCamCalib{fx,fy,cx,cy,k1,k2,k3,k4};
            mpCamera = new KannalaBrandt8(vCamCalib);
            mpCamera = mpAtlas->AddCamera(mpCamera);
            std::cout << "- Camera: Fisheye" << std::endl;
            std::cout << "- Image scale: " << mImageScale << std::endl;
            std::cout << "- fx: " << fx << std::endl;
            std::cout << "- fy: " << fy << std::endl;
            std::cout << "- cx: " << cx << std::endl;
            std::cout << "- cy: " << cy << std::endl;
            std::cout << "- k1: " << k1 << std::endl;
            std::cout << "- k2: " << k2 << std::endl;
            std::cout << "- k3: " << k3 << std::endl;
            std::cout << "- k4: " << k4 << std::endl;

            mK = cv::Mat::eye(3,3,CV_32F);
            mK.at<float>(0,0) = fx;
            mK.at<float>(1,1) = fy;
            mK.at<float>(0,2) = cx;
            mK.at<float>(1,2) = cy;

            mK_.setIdentity();
            mK_(0,0) = fx;
            mK_(1,1) = fy;
            mK_(0,2) = cx;
            mK_(1,2) = cy;
        }

        if(mSensor==System::STEREO || mSensor==System::IMU_STEREO || mSensor==System::IMU_RGBD){
            // Right camera
            // Camera calibration parameters
            cv::FileNode node = fSettings["Camera2.fx"];
            if(!node.empty() && node.isReal())
            {
                fx = node.real();
            }
            else
            {
                std::cerr << "*Camera2.fx parameter doesn't exist or is not a real number*" << std::endl;
                b_miss_params = true;
            }
            node = fSettings["Camera2.fy"];
            if(!node.empty() && node.isReal())
            {
                fy = node.real();
            }
            else
            {
                std::cerr << "*Camera2.fy parameter doesn't exist or is not a real number*" << std::endl;
                b_miss_params = true;
            }

            node = fSettings["Camera2.cx"];
            if(!node.empty() && node.isReal())
            {
                cx = node.real();
            }
            else
            {
                std::cerr << "*Camera2.cx parameter doesn't exist or is not a real number*" << std::endl;
                b_miss_params = true;
            }

            node = fSettings["Camera2.cy"];
            if(!node.empty() && node.isReal())
            {
                cy = node.real();
            }
            else
            {
                std::cerr << "*Camera2.cy parameter doesn't exist or is not a real number*" << std::endl;
                b_miss_params = true;
            }

            // Distortion parameters
            node = fSettings["Camera2.k1"];
            if(!node.empty() && node.isReal())
            {
                k1 = node.real();
            }
            else
            {
                std::cerr << "*Camera2.k1 parameter doesn't exist or is not a real number*" << std::endl;
                b_miss_params = true;
            }
            node = fSettings["Camera2.k2"];
            if(!node.empty() && node.isReal())
            {
                k2 = node.real();
            }
            else
            {
                std::cerr << "*Camera2.k2 parameter doesn't exist or is not a real number*" << std::endl;
                b_miss_params = true;
            }

            node = fSettings["Camera2.k3"];
            if(!node.empty() && node.isReal())
            {
                k3 = node.real();
            }
            else
            {
                std::cerr << "*Camera2.k3 parameter doesn't exist or is not a real number*" << std::endl;
                b_miss_params = true;
            }

            node = fSettings["Camera2.k4"];
            if(!node.empty() && node.isReal())
            {
                k4 = node.real();
            }
            else
            {
                std::cerr << "*Camera2.k4 parameter doesn't exist or is not a real number*" << std::endl;
                b_miss_params = true;
            }


            int leftLappingBegin = -1;
            int leftLappingEnd = -1;

            int rightLappingBegin = -1;
            int rightLappingEnd = -1;

            node = fSettings["Camera.lappingBegin"];
            if(!node.empty() && node.isInt())
            {
                leftLappingBegin = node.operator int();
            }
            else
            {
                std::cout << "WARNING: Camera.lappingBegin not correctly defined" << std::endl;
            }
            node = fSettings["Camera.lappingEnd"];
            if(!node.empty() && node.isInt())
            {
                leftLappingEnd = node.operator int();
            }
            else
            {
                std::cout << "WARNING: Camera.lappingEnd not correctly defined" << std::endl;
            }
            node = fSettings["Camera2.lappingBegin"];
            if(!node.empty() && node.isInt())
            {
                rightLappingBegin = node.operator int();
            }
            else
            {
                std::cout << "WARNING: Camera2.lappingBegin not correctly defined" << std::endl;
            }
            node = fSettings["Camera2.lappingEnd"];
            if(!node.empty() && node.isInt())
            {
                rightLappingEnd = node.operator int();
            }
            else
            {
                std::cout << "WARNING: Camera2.lappingEnd not correctly defined" << std::endl;
            }

            node = fSettings["Tlr"];
            cv::Mat cvTlr;
            if(!node.empty())
            {
                cvTlr = node.mat();
                if(cvTlr.rows != 3 || cvTlr.cols != 4)
                {
                    std::cerr << "*Tlr matrix have to be a 3x4 transformation matrix*" << std::endl;
                    b_miss_params = true;
                }
            }
            else
            {
                std::cerr << "*Tlr matrix doesn't exist*" << std::endl;
                b_miss_params = true;
            }

            if(!b_miss_params)
            {
                if(mImageScale != 1.f)
                {
                    // K matrix parameters must be scaled.
                    fx = fx * mImageScale;
                    fy = fy * mImageScale;
                    cx = cx * mImageScale;
                    cy = cy * mImageScale;

                    leftLappingBegin = leftLappingBegin * mImageScale;
                    leftLappingEnd = leftLappingEnd * mImageScale;
                    rightLappingBegin = rightLappingBegin * mImageScale;
                    rightLappingEnd = rightLappingEnd * mImageScale;
                }

                static_cast<KannalaBrandt8*>(mpCamera)->mvLappingArea[0] = leftLappingBegin;
                static_cast<KannalaBrandt8*>(mpCamera)->mvLappingArea[1] = leftLappingEnd;

                mpFrameDrawer->both = true;

                vector<float> vCamCalib2{fx,fy,cx,cy,k1,k2,k3,k4};
                mpCamera2 = new KannalaBrandt8(vCamCalib2);
                mpCamera2 = mpAtlas->AddCamera(mpCamera2);

                mTlr = Converter::toSophus(cvTlr);

                static_cast<KannalaBrandt8*>(mpCamera2)->mvLappingArea[0] = rightLappingBegin;
                static_cast<KannalaBrandt8*>(mpCamera2)->mvLappingArea[1] = rightLappingEnd;

                std::cout << "- Camera1 Lapping: " << leftLappingBegin << ", " << leftLappingEnd << std::endl;

                std::cout << std::endl << "Camera2 Parameters:" << std::endl;
                std::cout << "- Camera: Fisheye" << std::endl;
                std::cout << "- Image scale: " << mImageScale << std::endl;
                std::cout << "- fx: " << fx << std::endl;
                std::cout << "- fy: " << fy << std::endl;
                std::cout << "- cx: " << cx << std::endl;
                std::cout << "- cy: " << cy << std::endl;
                std::cout << "- k1: " << k1 << std::endl;
                std::cout << "- k2: " << k2 << std::endl;
                std::cout << "- k3: " << k3 << std::endl;
                std::cout << "- k4: " << k4 << std::endl;

                std::cout << "- mTlr: \n" << cvTlr << std::endl;

                std::cout << "- Camera2 Lapping: " << rightLappingBegin << ", " << rightLappingEnd << std::endl;
            }
        }

        if(b_miss_params)
        {
            return false;
        }

    }
    else
    {
        std::cerr << "*Not Supported Camera Sensor*" << std::endl;
        std::cerr << "Check an example configuration file with the desired sensor" << std::endl;
    }

    if(mSensor==System::STEREO || mSensor==System::RGBD || mSensor==System::IMU_STEREO || mSensor==System::IMU_RGBD )
    {
        cv::FileNode node = fSettings["Camera.bf"];
        if(!node.empty() && node.isReal())
        {
            mbf = node.real();
            if(mImageScale != 1.f)
            {
                mbf *= mImageScale;
            }
        }
        else
        {
            std::cerr << "*Camera.bf parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

    }

    float fps = fSettings["Camera.fps"];
    if(fps==0)
        fps=30;

    // Max/Min Frames to insert keyframes and to check relocalisation
    mMinFrames = 0;
    mMaxFrames = fps;

    cout << "- fps: " << fps << endl;


    int nRGB = fSettings["Camera.RGB"];
    mbRGB = nRGB;

    if(mbRGB)
        cout << "- color order: RGB (ignored if grayscale)" << endl;
    else
        cout << "- color order: BGR (ignored if grayscale)" << endl;

    if(mSensor==System::STEREO || mSensor==System::RGBD || mSensor==System::IMU_STEREO || mSensor==System::IMU_RGBD)
    {
        float fx = mpCamera->getParameter(0);
        cv::FileNode node = fSettings["ThDepth"];
        if(!node.empty()  && node.isReal())
        {
            mThDepth = node.real();
            mThDepth = mbf*mThDepth/fx;
            cout << endl << "Depth Threshold (Close/Far Points): " << mThDepth << endl;
        }
        else
        {
            std::cerr << "*ThDepth parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }


    }

    if(mSensor==System::RGBD || mSensor==System::IMU_RGBD)
    {
        cv::FileNode node = fSettings["DepthMapFactor"];
        if(!node.empty() && node.isReal())
        {
            mDepthMapFactor = node.real();
            if(fabs(mDepthMapFactor)<1e-5)
                mDepthMapFactor=1;
            else
                mDepthMapFactor = 1.0f/mDepthMapFactor;
        }
        else
        {
            std::cerr << "*DepthMapFactor parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

    }

    if(b_miss_params)
    {
        return false;
    }

    return true;
}

bool Tracking::ParseORBParamFile(cv::FileStorage &fSettings)
{
    bool b_miss_params = false;
    int nFeatures, nLevels, fIniThFAST, fMinThFAST;
    float fScaleFactor;

    cv::FileNode node = fSettings["ORBextractor.nFeatures"];
    if(!node.empty() && node.isInt())
    {
        nFeatures = node.operator int();
    }
    else
    {
        std::cerr << "*ORBextractor.nFeatures parameter doesn't exist or is not an integer*" << std::endl;
        b_miss_params = true;
    }

    node = fSettings["ORBextractor.scaleFactor"];
    if(!node.empty() && node.isReal())
    {
        fScaleFactor = node.real();
    }
    else
    {
        std::cerr << "*ORBextractor.scaleFactor parameter doesn't exist or is not a real number*" << std::endl;
        b_miss_params = true;
    }

    node = fSettings["ORBextractor.nLevels"];
    if(!node.empty() && node.isInt())
    {
        nLevels = node.operator int();
    }
    else
    {
        std::cerr << "*ORBextractor.nLevels parameter doesn't exist or is not an integer*" << std::endl;
        b_miss_params = true;
    }

    node = fSettings["ORBextractor.iniThFAST"];
    if(!node.empty() && node.isInt())
    {
        fIniThFAST = node.operator int();
    }
    else
    {
        std::cerr << "*ORBextractor.iniThFAST parameter doesn't exist or is not an integer*" << std::endl;
        b_miss_params = true;
    }

    node = fSettings["ORBextractor.minThFAST"];
    if(!node.empty() && node.isInt())
    {
        fMinThFAST = node.operator int();
    }
    else
    {
        std::cerr << "*ORBextractor.minThFAST parameter doesn't exist or is not an integer*" << std::endl;
        b_miss_params = true;
    }

    if(b_miss_params)
    {
        return false;
    }

    mpORBextractorLeft = new ORBextractor(nFeatures,fScaleFactor,nLevels,fIniThFAST,fMinThFAST);

    if(mSensor==System::STEREO || mSensor==System::IMU_STEREO)
        mpORBextractorRight = new ORBextractor(nFeatures,fScaleFactor,nLevels,fIniThFAST,fMinThFAST);

    if(mSensor==System::MONOCULAR || mSensor==System::IMU_MONOCULAR)
        mpIniORBextractor = new ORBextractor(5*nFeatures,fScaleFactor,nLevels,fIniThFAST,fMinThFAST);

    cout << endl << "ORB Extractor Parameters: " << endl;
    cout << "- Number of Features: " << nFeatures << endl;
    cout << "- Scale Levels: " << nLevels << endl;
    cout << "- Scale Factor: " << fScaleFactor << endl;
    cout << "- Initial Fast Threshold: " << fIniThFAST << endl;
    cout << "- Minimum Fast Threshold: " << fMinThFAST << endl;

    return true;
}

bool Tracking::ParseIMUParamFile(cv::FileStorage &fSettings)
{
    bool b_miss_params = false;

    cv::Mat cvTbc;
    cv::FileNode node = fSettings["Tbc"];
    if(!node.empty())
    {
        cvTbc = node.mat();
        if(cvTbc.rows != 4 || cvTbc.cols != 4)
        {
            std::cerr << "*Tbc matrix have to be a 4x4 transformation matrix*" << std::endl;
            b_miss_params = true;
        }
    }
    else
    {
        std::cerr << "*Tbc matrix doesn't exist*" << std::endl;
        b_miss_params = true;
    }
    cout << endl;
    cout << "Left camera to Imu Transform (Tbc): " << endl << cvTbc << endl;
    Eigen::Matrix<float,4,4,Eigen::RowMajor> eigTbc(cvTbc.ptr<float>(0));
    Sophus::SE3f Tbc(eigTbc);

    node = fSettings["InsertKFsWhenLost"];
    mInsertKFsLost = true;
    if(!node.empty() && node.isInt())
    {
        mInsertKFsLost = (bool) node.operator int();
    }

    if(!mInsertKFsLost)
        cout << "Do not insert keyframes when lost visual tracking " << endl;



    float Ng, Na, Ngw, Naw;

    node = fSettings["IMU.Frequency"];
    if(!node.empty() && node.isInt())
    {
        mImuFreq = node.operator int();
        mImuPer = 0.001; //1.0 / (double) mImuFreq;
    }
    else
    {
        std::cerr << "*IMU.Frequency parameter doesn't exist or is not an integer*" << std::endl;
        b_miss_params = true;
    }

    node = fSettings["IMU.NoiseGyro"];
    if(!node.empty() && node.isReal())
    {
        Ng = node.real();
    }
    else
    {
        std::cerr << "*IMU.NoiseGyro parameter doesn't exist or is not a real number*" << std::endl;
        b_miss_params = true;
    }

    node = fSettings["IMU.NoiseAcc"];
    if(!node.empty() && node.isReal())
    {
        Na = node.real();
    }
    else
    {
        std::cerr << "*IMU.NoiseAcc parameter doesn't exist or is not a real number*" << std::endl;
        b_miss_params = true;
    }

    node = fSettings["IMU.GyroWalk"];
    if(!node.empty() && node.isReal())
    {
        Ngw = node.real();
    }
    else
    {
        std::cerr << "*IMU.GyroWalk parameter doesn't exist or is not a real number*" << std::endl;
        b_miss_params = true;
    }

    node = fSettings["IMU.AccWalk"];
    if(!node.empty() && node.isReal())
    {
        Naw = node.real();
    }
    else
    {
        std::cerr << "*IMU.AccWalk parameter doesn't exist or is not a real number*" << std::endl;
        b_miss_params = true;
    }

    node = fSettings["IMU.fastInit"];
    mFastInit = false;
    if(!node.empty())
    {
        mFastInit = static_cast<int>(fSettings["IMU.fastInit"]) != 0;
    }

    if(mFastInit)
        cout << "Fast IMU initialization. Acceleration is not checked \n";

    if(b_miss_params)
    {
        return false;
    }

    const float sf = sqrt(mImuFreq);
    cout << endl;
    cout << "IMU frequency: " << mImuFreq << " Hz" << endl;
    cout << "IMU gyro noise: " << Ng << " rad/s/sqrt(Hz)" << endl;
    cout << "IMU gyro walk: " << Ngw << " rad/s^2/sqrt(Hz)" << endl;
    cout << "IMU accelerometer noise: " << Na << " m/s^2/sqrt(Hz)" << endl;
    cout << "IMU accelerometer walk: " << Naw << " m/s^3/sqrt(Hz)" << endl;

    mpImuCalib = new IMU::Calib(Tbc,Ng*sf,Na*sf,Ngw/sf,Naw/sf);

    mpImuPreintegratedFromLastKF = new IMU::Preintegrated(IMU::Bias(),*mpImuCalib);


    return true;
}

void Tracking::SetLocalMapper(LocalMapping *pLocalMapper)
{
    mpLocalMapper=pLocalMapper;
}

void Tracking::SetLoopClosing(LoopClosing *pLoopClosing)
{
    mpLoopClosing=pLoopClosing;
}

void Tracking::SetViewer(Viewer *pViewer)
{
    mpViewer=pViewer;
}

void Tracking::SetStepByStep(bool bSet)
{
    bStepByStep = bSet;
}

bool Tracking::GetStepByStep()
{
    return bStepByStep;
}



Sophus::SE3f Tracking::GrabImageStereo(const cv::Mat &imRectLeft, const cv::Mat &imRectRight, const double &timestamp, string filename)
{
    //cout << "GrabImageStereo" << endl;

    mImGray = imRectLeft;
    cv::Mat imGrayRight = imRectRight;
    mImRight = imRectRight;

    if(mImGray.channels()==3)
    {
        //cout << "Image with 3 channels" << endl;
        if(mbRGB)
        {
            cvtColor(mImGray,mImGray,cv::COLOR_RGB2GRAY);
            cvtColor(imGrayRight,imGrayRight,cv::COLOR_RGB2GRAY);
        }
        else
        {
            cvtColor(mImGray,mImGray,cv::COLOR_BGR2GRAY);
            cvtColor(imGrayRight,imGrayRight,cv::COLOR_BGR2GRAY);
        }
    }
    else if(mImGray.channels()==4)
    {
        //cout << "Image with 4 channels" << endl;
        if(mbRGB)
        {
            cvtColor(mImGray,mImGray,cv::COLOR_RGBA2GRAY);
            cvtColor(imGrayRight,imGrayRight,cv::COLOR_RGBA2GRAY);
        }
        else
        {
            cvtColor(mImGray,mImGray,cv::COLOR_BGRA2GRAY);
            cvtColor(imGrayRight,imGrayRight,cv::COLOR_BGRA2GRAY);
        }
    }

    //cout << "Incoming frame creation" << endl;

    if (mSensor == System::STEREO && !mpCamera2)
        mCurrentFrame = Frame(mImGray,imGrayRight,timestamp,mpORBextractorLeft,mpORBextractorRight,mpORBVocabulary,mK,mDistCoef,mbf,mThDepth,mpCamera);
    else if(mSensor == System::STEREO && mpCamera2)
        mCurrentFrame = Frame(mImGray,imGrayRight,timestamp,mpORBextractorLeft,mpORBextractorRight,mpORBVocabulary,mK,mDistCoef,mbf,mThDepth,mpCamera,mpCamera2,mTlr);
    else if(mSensor == System::IMU_STEREO && !mpCamera2)
        mCurrentFrame = Frame(mImGray,imGrayRight,timestamp,mpORBextractorLeft,mpORBextractorRight,mpORBVocabulary,mK,mDistCoef,mbf,mThDepth,mpCamera,&mLastFrame,*mpImuCalib);
    else if(mSensor == System::IMU_STEREO && mpCamera2)
        mCurrentFrame = Frame(mImGray,imGrayRight,timestamp,mpORBextractorLeft,mpORBextractorRight,mpORBVocabulary,mK,mDistCoef,mbf,mThDepth,mpCamera,mpCamera2,mTlr,&mLastFrame,*mpImuCalib);

    //cout << "Incoming frame ended" << endl;

    mCurrentFrame.mNameFile = filename;
    mCurrentFrame.mnDataset = mnNumDataset;

#ifdef REGISTER_TIMES
    vdORBExtract_ms.push_back(mCurrentFrame.mTimeORB_Ext);
    vdStereoMatch_ms.push_back(mCurrentFrame.mTimeStereoMatch);
#endif

    //cout << "Tracking start" << endl;
    Track();
    //cout << "Tracking end" << endl;

    return mCurrentFrame.GetPose();
}


Sophus::SE3f Tracking::GrabImageRGBD(const cv::Mat &imRGB,const cv::Mat &imD, const double &timestamp, string filename, const cv::Mat &allowedMask)
{
    mImGray = imRGB;
    cv::Mat imDepth = imD;

    if(mImGray.channels()==3)
    {
        if(mbRGB)
            cvtColor(mImGray,mImGray,cv::COLOR_RGB2GRAY);
        else
            cvtColor(mImGray,mImGray,cv::COLOR_BGR2GRAY);
    }
    else if(mImGray.channels()==4)
    {
        if(mbRGB)
            cvtColor(mImGray,mImGray,cv::COLOR_RGBA2GRAY);
        else
            cvtColor(mImGray,mImGray,cv::COLOR_BGRA2GRAY);
    }

    if((fabs(mDepthMapFactor-1.0f)>1e-5) || imDepth.type()!=CV_32F)
        imDepth.convertTo(imDepth,CV_32F,mDepthMapFactor);

    if(!allowedMask.empty() && allowedMask.size() != mImGray.size())
        throw std::invalid_argument("GrabImageRGBD allowedMask size must match the processed RGB image");

    if (mSensor == System::RGBD)
        mCurrentFrame = Frame(mImGray,imDepth,timestamp,mpORBextractorLeft,mpORBVocabulary,mK,mDistCoef,mbf,mThDepth,mpCamera,static_cast<Frame*>(NULL),IMU::Calib(),allowedMask);
    else if(mSensor == System::IMU_RGBD)
        mCurrentFrame = Frame(mImGray,imDepth,timestamp,mpORBextractorLeft,mpORBVocabulary,mK,mDistCoef,mbf,mThDepth,mpCamera,&mLastFrame,*mpImuCalib,allowedMask);






    mCurrentFrame.mNameFile = filename;
    mCurrentFrame.mnDataset = mnNumDataset;

#ifdef REGISTER_TIMES
    vdORBExtract_ms.push_back(mCurrentFrame.mTimeORB_Ext);
#endif

    Track();

    return mCurrentFrame.GetPose();
}




// LVI_VIS_FAST_FRONTEND_V7
// Set LVI_VIS_FAST_FRONTEND=1 before launching Guide to omit GUI rendering.
// It never bypasses tracking,
// geometric matching, KF/MP creation, or visual measurement export.
static bool LviFastFrontendV7() {
    static const bool fast = []() {
        const char *p = std::getenv("LVI_VIS_FAST_FRONTEND");
        return p && p[0]=='1' && p[1]=='\0';
    }();
    return fast;
}

static bool LviFastLogV4() {
    static const bool quiet = [](){
        const char* p = std::getenv("LVI_VIS_FAST_LOG");
        return p && std::string(p)=="1";
    }();
    return quiet;
}

Sophus::SE3f Tracking::GrabImageMonocularLidar(
    const cv::Mat &im,
    const cv::Mat &lidarDepth,
    const double &timestamp,
    string filename,
    const cv::Mat &allowedMask,
    const cv::Mat &lioRwc,
    const cv::Mat &lioTwc,
    bool hasLioPose,
    int lioPoseMode)
{
    const auto __v4_t_start=std::chrono::steady_clock::now();
    // LVI_M1B_OBS_BRIDGE_V1: reset for every image including initialization/failed tracking.
    mLviVisualTracks = LviVisualTrackPacket();
    mLviVisualTracks.image_timestamp = timestamp;
    mbCurrentFrameHasLidarInput=true;

    mImGray=im;

    if(mImGray.channels()==3)
    {
        if(mbRGB)
            cvtColor(mImGray,mImGray,cv::COLOR_RGB2GRAY);
        else
            cvtColor(mImGray,mImGray,cv::COLOR_BGR2GRAY);
    }
    else if(mImGray.channels()==4)
    {
        if(mbRGB)
            cvtColor(mImGray,mImGray,cv::COLOR_RGBA2GRAY);
        else
            cvtColor(mImGray,mImGray,cv::COLOR_BGRA2GRAY);
    }

    if(!allowedMask.empty() && allowedMask.size()!=mImGray.size())
        throw std::invalid_argument(
            "GrabImageMonocularLidar allowedMask size mismatch");

    if(!lidarDepth.empty() &&
       (lidarDepth.size()!=mImGray.size() ||
        lidarDepth.type()!=CV_32FC1))
        throw std::invalid_argument(
            "GrabImageMonocularLidar depth must be CV_32FC1 and image-sized");

    std::function<cv::Mat(double)> provider;
    {
        std::lock_guard<std::mutex> lock(mLviMaskMutex);
        provider=mLviMaskProvider;
    }
    std::function<cv::Mat()> deferredMask;
    if(provider)deferredMask=[provider,timestamp]{return provider(timestamp);};
    // Build and filter a temporary frame before advancing tracking metadata.
    // Missing masks discard this frame without shifting previous-frame state.
    Frame next_frame;
    const auto __v4_t_orb_start=std::chrono::steady_clock::now();
    if(mSensor==System::MONOCULAR)
    {
        if(mState==NOT_INITIALIZED || mState==NO_IMAGES_YET ||
           (lastID-initID)<mMaxFrames)
        {
            // INIT6_ORB1000_OBS1_V1: same 1000-feature extractor as normal frames.
            next_frame=Frame(
                mImGray,timestamp,mpORBextractorLeft,mpORBVocabulary,
                mpCamera,mDistCoef,mbf,mThDepth,
                static_cast<Frame*>(NULL),IMU::Calib(),allowedMask,deferredMask);
        }
        else
        {
            next_frame=Frame(
                mImGray,timestamp,mpORBextractorLeft,mpORBVocabulary,
                mpCamera,mDistCoef,mbf,mThDepth,
                static_cast<Frame*>(NULL),IMU::Calib(),allowedMask,deferredMask);
        }
    }
    else if(mSensor==System::IMU_MONOCULAR)
    {
        if(mState==NOT_INITIALIZED || mState==NO_IMAGES_YET)
        {
            next_frame=Frame(
                mImGray,timestamp,mpIniORBextractor,mpORBVocabulary,
                mpCamera,mDistCoef,mbf,mThDepth,
                &mLastFrame,*mpImuCalib,allowedMask,deferredMask);
        }
        else
        {
            next_frame=Frame(
                mImGray,timestamp,mpORBextractorLeft,mpORBVocabulary,
                mpCamera,mDistCoef,mbf,mThDepth,
                &mLastFrame,*mpImuCalib,allowedMask,deferredMask);
        }
    }

    const auto __v4_t_orb_end=std::chrono::steady_clock::now();

    // Shift the metadata from the previously processed image so it remains
    // index-aligned with mLastFrame once Track() advances the frame state.
    mvLastLidarP3D=mvLidarP3D;
    mvLastLidarPw=mvLidarPw; // B2_TEMP_V1
    mvLastLidarDepth=mvLidarDepth;
    mvLastLidarValid=mvLidarValid;

    // B2_TEMP_V1: temporary constraints live for the current image only.
    mvTempLidarFeatureIdx.clear();
    mvTempLidarPw.clear();
    mvTempLidarOutlier.clear();
    mnLidarTransientPostInliers = 0;   // JOINT_LIDAR_MAP_TRACKING_V1
    mnLidarTransientPostOutliers = 0;  // JOINT_LIDAR_MAP_TRACKING_V1
    mnLidarTransientClaimedByMap = 0;  // JOINT_LIDAR_MAP_TRACKING_V1
    mnJointTrackingSupport = 0;         // JOINT_LIDAR_MAP_TRACKING_V1
    mLidarTransientInlierRatio = 0.0;   // JOINT_LIDAR_MAP_TRACKING_V1
    mMapSupportRatio = 0.0;             // JOINT_LIDAR_MAP_TRACKING_V1
    mbJointTrackingSupported = false;   // JOINT_LIDAR_MAP_TRACKING_V1

    mLioRwcLast=mLioRwcCurrent.clone();
    mLioTwcLast=mLioTwcCurrent.clone();
    mbLioPoseLast=mbLioPoseCurrent;
    mLioPoseModeLast=mLioPoseModeCurrent;
    mLioTimestampLast=mLioTimestampCurrent;

    mbLioPoseCurrent=false;
    mLioPoseModeCurrent=0;
    mLioTimestampCurrent=timestamp;
    mLioRwcCurrent.release();
    mLioTwcCurrent.release();

    if(hasLioPose && !lioRwc.empty() && !lioTwc.empty())
    {
        cv::Mat R64,t64;
        lioRwc.convertTo(R64,CV_64F);
        lioTwc.convertTo(t64,CV_64F);
        if(R64.rows==3 && R64.cols==3 && t64.total()==3)
        {
            mLioRwcCurrent=R64.clone();
            mLioTwcCurrent=t64.reshape(1,3).clone();
            mbLioPoseCurrent=true;
            mLioPoseModeCurrent=lioPoseMode;
        }
    }

    mCurrentFrame=std::move(next_frame);
    if(mSensor==System::MONOCULAR &&
       (mState==NOT_INITIALIZED || mState==NO_IMAGES_YET ||
        mCurrentFrame.mnId%50==0))
        std::cout << "[LIDAR-ORB-BUDGET] frame=" << mCurrentFrame.mnId
                  << " orb=" << mCurrentFrame.N
                  << " extractor=normal" << std::endl;
    if(mState==NO_IMAGES_YET)
        t0=timestamp;

    mCurrentFrame.mNameFile=filename;
    mCurrentFrame.mnDataset=mnNumDataset;

#ifdef REGISTER_TIMES
    vdORBExtract_ms.push_back(mCurrentFrame.mTimeORB_Ext);
#endif

    const size_t N=mCurrentFrame.mvKeys.size();

    mvStereoSigmaZ.assign(N,std::numeric_limits<float>::quiet_NaN());
    mvLidarDepth.assign(
        N,std::numeric_limits<float>::quiet_NaN());
    mvLidarP3D.assign(N,cv::Point3f());
    mvLidarValid.assign(N,0);

    mvLidarMatches.clear();

    if(!lidarDepth.empty() && N>0)
    {
        std::unique_ptr<LviStereoDepth::Frame> stereo;
        if(LviStereoDepth::enabled())stereo.reset(new LviStereoDepth::Frame(std::llround(timestamp*1e9),"initial"));
        std::unique_ptr<LviGuidedDepth::Completion> guided;
        if(!stereo && LviGuidedDepth::enabled())guided.reset(new LviGuidedDepth::Completion(mImGray,lidarDepth,std::llround(timestamp*1e9),"initial"));
        cv::Mat Kd;
        mK.convertTo(Kd,CV_64F);

        const double fx=Kd.at<double>(0,0);
        const double fy=Kd.at<double>(1,1);
        const double cx=Kd.at<double>(0,2);
        const double cy=Kd.at<double>(1,2);

        for(size_t i=0;i<N;++i)
        {


            float z=std::numeric_limits<float>::quiet_NaN();
            const bool ok=stereo ? stereo->sample(mCurrentFrame.mvKeysUn[i].pt,z,mvStereoSigmaZ[i]) : guided ? guided->sample(mCurrentFrame.mvKeys[i].pt,z) : LidarDepthHierarchical(
                lidarDepth,
                mCurrentFrame.mvKeys[i].pt,
                z,
                2,
                0.35f,
                2.0f);

            if(!ok)
                continue;

            

            const cv::Point2f q=
                (i<mCurrentFrame.mvKeysUn.size()) ?
                mCurrentFrame.mvKeysUn[i].pt :
                mCurrentFrame.mvKeys[i].pt;

            mvLidarDepth[i]=z;

            mvLidarP3D[i]=cv::Point3f(
                (float)((q.x-cx)/fx*z),
                (float)((q.y-cy)/fy*z),
                z);

            mvLidarValid[i]=1;
            mvLidarMatches.push_back((int)i);
        }
    }

    // Stage C1: sparse depth is historical-local-map-first in the
    // preprocessor. Convert the associated camera-frame point into the same
    // FAST-LIO world frame used by that historical map.
    const float lidarInitNaN=std::numeric_limits<float>::quiet_NaN();
    mvLidarPw.assign(mvLidarP3D.size(),cv::Point3f(lidarInitNaN,lidarInitNaN,lidarInitNaN));
    if(mbLioPoseCurrent && !mLioRwcCurrent.empty() && !mLioTwcCurrent.empty())
    {
        cv::Mat Rwc64,twc64;
        mLioRwcCurrent.convertTo(Rwc64,CV_64F);
        mLioTwcCurrent.convertTo(twc64,CV_64F);
        if(Rwc64.rows==3 && Rwc64.cols==3 && twc64.total()==3)
        {
            twc64=twc64.reshape(1,3);
            for(size_t i=0;i<mvLidarP3D.size() && i<mvLidarValid.size();++i)
            {
                if(!mvLidarValid[i]) continue;
                const cv::Point3f &p=mvLidarP3D[i];
                if(!std::isfinite(p.x)||!std::isfinite(p.y)||!std::isfinite(p.z)||p.z<=0.0f) continue;
                const double wx=Rwc64.at<double>(0,0)*p.x+Rwc64.at<double>(0,1)*p.y+Rwc64.at<double>(0,2)*p.z+twc64.at<double>(0);
                const double wy=Rwc64.at<double>(1,0)*p.x+Rwc64.at<double>(1,1)*p.y+Rwc64.at<double>(1,2)*p.z+twc64.at<double>(1);
                const double wz=Rwc64.at<double>(2,0)*p.x+Rwc64.at<double>(2,1)*p.y+Rwc64.at<double>(2,2)*p.z+twc64.at<double>(2);
                if(std::isfinite(wx)&&std::isfinite(wy)&&std::isfinite(wz))
                    mvLidarPw[i]=cv::Point3f((float)wx,(float)wy,(float)wz);
            }
        }
    }



    // LVI_V8C_REAL_SOURCE_20261021: snapshot previous KF identity (observation only).
    const auto __v8c_kf_ptr_before = mpLastKeyFrame;
    const auto __v8c_kf_id_before = mnLastKeyFrameId;
    const auto __v4_t_track_start=std::chrono::steady_clock::now();
    lastID=mCurrentFrame.mnId;
    Track();
    PixelAudit(mCurrentFrame,"final",mImGray,mC2C5ACurValid?&mC2C5ACurTwc:nullptr);
    const auto __v4_t_end=std::chrono::steady_clock::now();

    // LVI_V8C_REAL_SOURCE_20261021: full-frame timing, including KF frames.
    // ROS image timestamp is NOT a steady-clock instant; correlate by stamp_ns.
    static const bool __v8c_enabled = []() {
        const char *v = std::getenv("LVI_V8_AUDIT");
        return v && v[0]=='1' && v[1]=='\0';
    }();
    if (__v8c_enabled) {
        static std::ofstream __v8c_csv("/tmp/lvi_v8_orb_frames.csv", std::ios::out | std::ios::trunc);
        static unsigned long long __v8c_n=0;
        if (__v8c_csv.is_open()) {
            if (__v8c_n==0)
                __v8c_csv << "frame,stamp_ns,orb_start_steady_ns,orb_end_steady_ns,setup_ms,orb_ms,depth_ms,tracking_ms,total_ms,orb_n,kf_created,kf_id_before,kf_id_after,state_after\n";
            const auto ns=[](const std::chrono::steady_clock::time_point &x)->long long {
                return std::chrono::duration_cast<std::chrono::nanoseconds>(x.time_since_epoch()).count();
            };
            const auto ms=[](const std::chrono::steady_clock::time_point &a,
                             const std::chrono::steady_clock::time_point &b)->double {
                return std::chrono::duration<double,std::milli>(b-a).count();
            };
            const bool kf = (mpLastKeyFrame != __v8c_kf_ptr_before ||
                             mnLastKeyFrameId != __v8c_kf_id_before) &&
                             mnLastKeyFrameId == mCurrentFrame.mnId;
            __v8c_csv << mCurrentFrame.mnId << ','
                << static_cast<long long>(std::llround(timestamp*1.0e9)) << ','
                << ns(__v4_t_start) << ',' << ns(__v4_t_end) << ','
                << ms(__v4_t_start,__v4_t_orb_start) << ','
                << ms(__v4_t_orb_start,__v4_t_orb_end) << ','
                << ms(__v4_t_orb_end,__v4_t_track_start) << ','
                << ms(__v4_t_track_start,__v4_t_end) << ','
                << ms(__v4_t_start,__v4_t_end) << ','
                << mCurrentFrame.N << ',' << (kf?1:0) << ','
                << __v8c_kf_id_before << ',' << mnLastKeyFrameId << ','
                << static_cast<int>(mState) << '\n';
            if ((++__v8c_n % 25)==0) __v8c_csv.flush();
        }
    }



    return mCurrentFrame.GetPose();
}


Sophus::SE3f Tracking::GrabImageMonocular(const cv::Mat &im, const double &timestamp, string filename, const cv::Mat &allowedMask)
{
    mbCurrentFrameHasLidarInput=false;

    mImGray = im;
    if(mImGray.channels()==3)
    {
        if(mbRGB)
            cvtColor(mImGray,mImGray,cv::COLOR_RGB2GRAY);
        else
            cvtColor(mImGray,mImGray,cv::COLOR_BGR2GRAY);
    }
    else if(mImGray.channels()==4)
    {
        if(mbRGB)
            cvtColor(mImGray,mImGray,cv::COLOR_RGBA2GRAY);
        else
            cvtColor(mImGray,mImGray,cv::COLOR_BGRA2GRAY);
    }

    if (mSensor == System::MONOCULAR)
    {
        if(mState==NOT_INITIALIZED || mState==NO_IMAGES_YET ||(lastID - initID) < mMaxFrames)
            mCurrentFrame = Frame(mImGray,timestamp,mpIniORBextractor,mpORBVocabulary,mpCamera,mDistCoef,mbf,mThDepth,static_cast<Frame*>(NULL),IMU::Calib(),allowedMask);
        else
            mCurrentFrame = Frame(mImGray,timestamp,mpORBextractorLeft,mpORBVocabulary,mpCamera,mDistCoef,mbf,mThDepth,static_cast<Frame*>(NULL),IMU::Calib(),allowedMask);
    }
    else if(mSensor == System::IMU_MONOCULAR)
    {
        if(mState==NOT_INITIALIZED || mState==NO_IMAGES_YET)
        {
            mCurrentFrame = Frame(mImGray,timestamp,mpIniORBextractor,mpORBVocabulary,mpCamera,mDistCoef,mbf,mThDepth,&mLastFrame,*mpImuCalib,allowedMask);
        }
        else
            mCurrentFrame = Frame(mImGray,timestamp,mpORBextractorLeft,mpORBVocabulary,mpCamera,mDistCoef,mbf,mThDepth,&mLastFrame,*mpImuCalib,allowedMask);
    }

    if (mState==NO_IMAGES_YET)
        t0=timestamp;

    mCurrentFrame.mNameFile = filename;
    mCurrentFrame.mnDataset = mnNumDataset;

#ifdef REGISTER_TIMES
    vdORBExtract_ms.push_back(mCurrentFrame.mTimeORB_Ext);
#endif

    lastID = mCurrentFrame.mnId;
    Track();

    return mCurrentFrame.GetPose();
}


void Tracking::GrabImuData(const IMU::Point &imuMeasurement)
{
    unique_lock<mutex> lock(mMutexImuQueue);
    mlQueueImuData.push_back(imuMeasurement);
}

void Tracking::PreintegrateIMU()
{

    if(!mCurrentFrame.mpPrevFrame)
    {
        Verbose::PrintMess("non prev frame ", Verbose::VERBOSITY_NORMAL);
        mCurrentFrame.setIntegrated();
        return;
    }

    mvImuFromLastFrame.clear();
    mvImuFromLastFrame.reserve(mlQueueImuData.size());
    if(mlQueueImuData.size() == 0)
    {
        Verbose::PrintMess("Not IMU data in mlQueueImuData!!", Verbose::VERBOSITY_NORMAL);
        mCurrentFrame.setIntegrated();
        return;
    }

    while(true)
    {
        bool bSleep = false;
        {
            unique_lock<mutex> lock(mMutexImuQueue);
            if(!mlQueueImuData.empty())
            {
                IMU::Point* m = &mlQueueImuData.front();
                cout.precision(17);
                if(m->t<mCurrentFrame.mpPrevFrame->mTimeStamp-mImuPer)
                {
                    mlQueueImuData.pop_front();
                }
                else if(m->t<mCurrentFrame.mTimeStamp-mImuPer)
                {
                    mvImuFromLastFrame.push_back(*m);
                    mlQueueImuData.pop_front();
                }
                else
                {
                    mvImuFromLastFrame.push_back(*m);
                    break;
                }
            }
            else
            {
                break;
                bSleep = true;
            }
        }
        if(bSleep)
            usleep(500);
    }

    const int n = mvImuFromLastFrame.size()-1;
    if(n==0){
        cout << "Empty IMU measurements vector!!!\n";
        return;
    }

    IMU::Preintegrated* pImuPreintegratedFromLastFrame = new IMU::Preintegrated(mLastFrame.mImuBias,mCurrentFrame.mImuCalib);

    for(int i=0; i<n; i++)
    {
        float tstep;
        Eigen::Vector3f acc, angVel;
        if((i==0) && (i<(n-1)))
        {
            float tab = mvImuFromLastFrame[i+1].t-mvImuFromLastFrame[i].t;
            float tini = mvImuFromLastFrame[i].t-mCurrentFrame.mpPrevFrame->mTimeStamp;
            acc = (mvImuFromLastFrame[i].a+mvImuFromLastFrame[i+1].a-
                    (mvImuFromLastFrame[i+1].a-mvImuFromLastFrame[i].a)*(tini/tab))*0.5f;
            angVel = (mvImuFromLastFrame[i].w+mvImuFromLastFrame[i+1].w-
                    (mvImuFromLastFrame[i+1].w-mvImuFromLastFrame[i].w)*(tini/tab))*0.5f;
            tstep = mvImuFromLastFrame[i+1].t-mCurrentFrame.mpPrevFrame->mTimeStamp;
        }
        else if(i<(n-1))
        {
            acc = (mvImuFromLastFrame[i].a+mvImuFromLastFrame[i+1].a)*0.5f;
            angVel = (mvImuFromLastFrame[i].w+mvImuFromLastFrame[i+1].w)*0.5f;
            tstep = mvImuFromLastFrame[i+1].t-mvImuFromLastFrame[i].t;
        }
        else if((i>0) && (i==(n-1)))
        {
            float tab = mvImuFromLastFrame[i+1].t-mvImuFromLastFrame[i].t;
            float tend = mvImuFromLastFrame[i+1].t-mCurrentFrame.mTimeStamp;
            acc = (mvImuFromLastFrame[i].a+mvImuFromLastFrame[i+1].a-
                    (mvImuFromLastFrame[i+1].a-mvImuFromLastFrame[i].a)*(tend/tab))*0.5f;
            angVel = (mvImuFromLastFrame[i].w+mvImuFromLastFrame[i+1].w-
                    (mvImuFromLastFrame[i+1].w-mvImuFromLastFrame[i].w)*(tend/tab))*0.5f;
            tstep = mCurrentFrame.mTimeStamp-mvImuFromLastFrame[i].t;
        }
        else if((i==0) && (i==(n-1)))
        {
            acc = mvImuFromLastFrame[i].a;
            angVel = mvImuFromLastFrame[i].w;
            tstep = mCurrentFrame.mTimeStamp-mCurrentFrame.mpPrevFrame->mTimeStamp;
        }

        if (!mpImuPreintegratedFromLastKF)
            cout << "mpImuPreintegratedFromLastKF does not exist" << endl;
        mpImuPreintegratedFromLastKF->IntegrateNewMeasurement(acc,angVel,tstep);
        pImuPreintegratedFromLastFrame->IntegrateNewMeasurement(acc,angVel,tstep);
    }

    mCurrentFrame.mpImuPreintegratedFrame = pImuPreintegratedFromLastFrame;
    mCurrentFrame.mpImuPreintegrated = mpImuPreintegratedFromLastKF;
    mCurrentFrame.mpLastKeyFrame = mpLastKeyFrame;

    mCurrentFrame.setIntegrated();

    //Verbose::PrintMess("Preintegration is finished!! ", Verbose::VERBOSITY_DEBUG);
}


bool Tracking::PredictStateIMU()
{
    if(!mCurrentFrame.mpPrevFrame)
    {
        Verbose::PrintMess("No last frame", Verbose::VERBOSITY_NORMAL);
        return false;
    }

    if(mbMapUpdated && mpLastKeyFrame)
    {
        const Eigen::Vector3f twb1 = mpLastKeyFrame->GetImuPosition();
        const Eigen::Matrix3f Rwb1 = mpLastKeyFrame->GetImuRotation();
        const Eigen::Vector3f Vwb1 = mpLastKeyFrame->GetVelocity();

        const Eigen::Vector3f Gz(0, 0, -IMU::GRAVITY_VALUE);
        const float t12 = mpImuPreintegratedFromLastKF->dT;

        Eigen::Matrix3f Rwb2 = IMU::NormalizeRotation(Rwb1 * mpImuPreintegratedFromLastKF->GetDeltaRotation(mpLastKeyFrame->GetImuBias()));
        Eigen::Vector3f twb2 = twb1 + Vwb1*t12 + 0.5f*t12*t12*Gz+ Rwb1*mpImuPreintegratedFromLastKF->GetDeltaPosition(mpLastKeyFrame->GetImuBias());
        Eigen::Vector3f Vwb2 = Vwb1 + t12*Gz + Rwb1 * mpImuPreintegratedFromLastKF->GetDeltaVelocity(mpLastKeyFrame->GetImuBias());
        mCurrentFrame.SetImuPoseVelocity(Rwb2,twb2,Vwb2);

        mCurrentFrame.mImuBias = mpLastKeyFrame->GetImuBias();
        mCurrentFrame.mPredBias = mCurrentFrame.mImuBias;
        return true;
    }
    else if(!mbMapUpdated)
    {
        const Eigen::Vector3f twb1 = mLastFrame.GetImuPosition();
        const Eigen::Matrix3f Rwb1 = mLastFrame.GetImuRotation();
        const Eigen::Vector3f Vwb1 = mLastFrame.GetVelocity();
        const Eigen::Vector3f Gz(0, 0, -IMU::GRAVITY_VALUE);
        const float t12 = mCurrentFrame.mpImuPreintegratedFrame->dT;

        Eigen::Matrix3f Rwb2 = IMU::NormalizeRotation(Rwb1 * mCurrentFrame.mpImuPreintegratedFrame->GetDeltaRotation(mLastFrame.mImuBias));
        Eigen::Vector3f twb2 = twb1 + Vwb1*t12 + 0.5f*t12*t12*Gz+ Rwb1 * mCurrentFrame.mpImuPreintegratedFrame->GetDeltaPosition(mLastFrame.mImuBias);
        Eigen::Vector3f Vwb2 = Vwb1 + t12*Gz + Rwb1 * mCurrentFrame.mpImuPreintegratedFrame->GetDeltaVelocity(mLastFrame.mImuBias);

        mCurrentFrame.SetImuPoseVelocity(Rwb2,twb2,Vwb2);

        mCurrentFrame.mImuBias = mLastFrame.mImuBias;
        mCurrentFrame.mPredBias = mCurrentFrame.mImuBias;
        return true;
    }
    else
        cout << "not IMU prediction!!" << endl;

    return false;
}

void Tracking::ResetFrameIMU()
{
    // TODO To implement...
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

void Tracking::Track()
{
    // D2A1_TRACK_FRAME_DIAG


    // D2A1_RESET_DIAG_HELPER
    auto __d2a1_reset_diag = [this](const char* __d2a1_site, int __d2a1_line)
    {
        int __d2a1_lidar_valid = 0;

        for(size_t __d2a1_i = 0;
            __d2a1_i < mCurrentFrame.mvDepth.size();
            ++__d2a1_i)
        {
            const float __d2a1_d = mCurrentFrame.mvDepth[__d2a1_i];
            if(std::isfinite(__d2a1_d) && __d2a1_d > 0.0f)
                ++__d2a1_lidar_valid;
        }

        std::cout << "[LIDAR-RESET-DIAG]"
                  << " frame=" << mCurrentFrame.mnId
                  << " site=" << __d2a1_site
                  << " source_line=" << __d2a1_line
                  << " state=" << static_cast<int>(mState)
                  << " inliers=" << mnMatchesInliers
                  << " lidar_valid=" << __d2a1_lidar_valid
                  << " lidar_input=" << (__d2a1_lidar_valid > 0 ? 1 : 0)
                  << " atlas_kfs=" << mpAtlas->KeyFramesInMap()
                  << " atlas_mps=" << mpAtlas->MapPointsInMap()
                  << " last_reloc=" << mnLastRelocFrameId
                  << " note=check_nearby_LIO-TRACK-PRIOR_for_lio_pose"
                  << std::endl;
    };


    if (bStepByStep)
    {
        std::cout << "Tracking: Waiting to the next step" << std::endl;
        while(!mbStep && bStepByStep)
            usleep(500);
        mbStep = false;
    }

    if(mpLocalMapper->mbBadImu)
    {
        cout << "TRACK: Reset map because local mapper set the bad imu flag " << endl;
__d2a1_reset_diag("Track_ResetActiveMap_1", __LINE__);
mpSystem->ResetActiveMap();
        return;
    }

    Map* pCurrentMap = mpAtlas->GetCurrentMap();
    if(!pCurrentMap)
    {
        cout << "ERROR: There is not an active map in the atlas" << endl;
    }

    if(mState!=NO_IMAGES_YET)
    {
        if(mLastFrame.mTimeStamp>mCurrentFrame.mTimeStamp)
        {
            cerr << "ERROR: Frame with a timestamp older than previous frame detected!" << endl;
            unique_lock<mutex> lock(mMutexImuQueue);
            mlQueueImuData.clear();
            CreateMapInAtlas();
            return;
        }
        else if(mCurrentFrame.mTimeStamp>mLastFrame.mTimeStamp+1.0)
        {
            // cout << mCurrentFrame.mTimeStamp << ", " << mLastFrame.mTimeStamp << endl;
            // cout << "id last: " << mLastFrame.mnId << "    id curr: " << mCurrentFrame.mnId << endl;
            if(mpAtlas->isInertial())
            {

                if(mpAtlas->isImuInitialized())
                {
                    cout << "Timestamp jump detected. State set to LOST. Reseting IMU integration..." << endl;
                    if(!pCurrentMap->GetIniertialBA2())
                    {
__d2a1_reset_diag("Track_ResetActiveMap_2", __LINE__);
mpSystem->ResetActiveMap();
                    }
                    else
                    {
                        CreateMapInAtlas();
                    }
                }
                else
                {
                    cout << "Timestamp jump detected, before IMU initialization. Reseting..." << endl;
__d2a1_reset_diag("Track_ResetActiveMap_3", __LINE__);
mpSystem->ResetActiveMap();
                }
                return;
            }

        }
    }


    if ((mSensor == System::IMU_MONOCULAR || mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD) && mpLastKeyFrame)
        mCurrentFrame.SetNewBias(mpLastKeyFrame->GetImuBias());

    if(mState==NO_IMAGES_YET)
    {
        mState = NOT_INITIALIZED;
    }

    mLastProcessedState=mState;

    if ((mSensor == System::IMU_MONOCULAR || mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD) && !mbCreatedMap)
    {
#ifdef REGISTER_TIMES
        std::chrono::steady_clock::time_point time_StartPreIMU = std::chrono::steady_clock::now();
#endif
        PreintegrateIMU();
#ifdef REGISTER_TIMES
        std::chrono::steady_clock::time_point time_EndPreIMU = std::chrono::steady_clock::now();

        double timePreImu = std::chrono::duration_cast<std::chrono::duration<double,std::milli> >(time_EndPreIMU - time_StartPreIMU).count();
        vdIMUInteg_ms.push_back(timePreImu);
#endif

    }
    mbCreatedMap = false;

    // Get Map Mutex -> Map cannot be changed
    unique_lock<mutex> lock(pCurrentMap->mMutexMapUpdate);

    mbMapUpdated = false;

    int nCurMapChangeIndex = pCurrentMap->GetMapChangeIndex();
    int nMapChangeIndex = pCurrentMap->GetLastMapChange();
    if(nCurMapChangeIndex>nMapChangeIndex)
    {
        pCurrentMap->SetLastMapChange(nCurMapChangeIndex);
        mbMapUpdated = true;
    }


    if(mState==NOT_INITIALIZED)
    {
        if(mSensor==System::STEREO || mSensor==System::RGBD || mSensor==System::IMU_STEREO || mSensor==System::IMU_RGBD)
        {
            StereoInitialization();
        }
        else if(mSensor==System::MONOCULAR && mbCurrentFrameHasLidarInput)
        {
            LidarInitialization();
        }
        else
        {
            MonocularInitialization();
        }



        if(mState!=OK) // If rightly initialized, mState=OK
        {
            mpFrameDrawer->Update(this);
            mLastFrame = Frame(mCurrentFrame);
            return;
        }

        if(mpAtlas->GetAllMaps().size() == 1)
        {
            mnFirstFrameId = mCurrentFrame.mnId;
        }
    }
    else if(LviEsikfOwnsPose() && mSensor==System::MONOCULAR &&
            mbCurrentFrameHasLidarInput && mpLocalMapper->mbLidarDepthOnlyMapping)
    {
        if(!TrackLioProjection(pCurrentMap))return;
    }
    else
    {
        // System is initialized. Track Frame.
        bool bOK;

#ifdef REGISTER_TIMES
        std::chrono::steady_clock::time_point time_StartPosePred = std::chrono::steady_clock::now();
#endif

        // Initial camera pose estimation using motion model or relocalization (if tracking is lost)
        if(!mbOnlyTracking)
        {

            // State OK
            // Local Mapping is activated. This is the normal behaviour, unless
            // you explicitly activate the "only tracking" mode.
            if(mState==OK)
            {

                // Local Mapping might have changed some MapPoints tracked in last frame
                CheckReplacedInLastFrame();

                const bool canProjectFromPreview=HasLioProjectionPreview() && mLastFrame.isSet();
                if(!canProjectFromPreview &&
                   ((!mbVelocity && !pCurrentMap->isImuInitialized()) || mCurrentFrame.mnId<mnLastRelocFrameId+2))
                {
                    Verbose::PrintMess("TRACK: Track with respect to the reference KF ", Verbose::VERBOSITY_DEBUG);
                    bOK = TrackReferenceKeyFrame();
                }
                else
                {
                    Verbose::PrintMess("TRACK: Track with motion model", Verbose::VERBOSITY_DEBUG);
                    bOK = TrackWithMotionModel();
                    if(!bOK)
                        bOK = TrackReferenceKeyFrame();
                }


                if (!bOK)
                {
                    if ( mCurrentFrame.mnId<=(mnLastRelocFrameId+mnFramesToResetIMU) &&
                         (mSensor==System::IMU_MONOCULAR || mSensor==System::IMU_STEREO || mSensor == System::IMU_RGBD))
                    {
                        mState = LOST;
                    }
                    // D2A3_LIO_RECENTLY_LOST_RECOVERY
                    // LiDAR-depth MONOCULAR has an independent metric/LIO recovery path.
                    // A small visual map is no longer a reason to jump directly to LOST.
                    const bool lidarRecoveryMode =
                        (mSensor==System::MONOCULAR &&
                         mbCurrentFrameHasLidarInput &&
                         mpLocalMapper &&
                         mpLocalMapper->mbLidarDepthOnlyMapping);

                    if(lidarRecoveryMode || pCurrentMap->KeyFramesInMap()>10)
                    {
                        mState = RECENTLY_LOST;
                        mTimeStampLost = mCurrentFrame.mTimeStamp;

                        if(lidarRecoveryMode)
                        {
                            cout << "[LIO-RECOVERY-ARM]"
                                 << " frame=" << mCurrentFrame.mnId
                                 << " kfs=" << pCurrentMap->KeyFramesInMap()
                                 << " mps=" << pCurrentMap->MapPointsInMap()
                                 << " reason=initial_tracking_failed"
                                 << endl;
                        }
                    }
                    else
                    {
                        mState = LOST;
                    }
                }
            }
            else
            {

                if (mState == RECENTLY_LOST)
                {
                    Verbose::PrintMess("Lost for a short time", Verbose::VERBOSITY_NORMAL);

                    bOK = true;
                    if((mSensor == System::IMU_MONOCULAR || mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD))
                    {
                        if(pCurrentMap->isImuInitialized())
                            PredictStateIMU();
                        else
                            bOK = false;

                        if (mCurrentFrame.mTimeStamp-mTimeStampLost>time_recently_lost)
                        {
                            mState = LOST;
                            Verbose::PrintMess("Track Lost...", Verbose::VERBOSITY_NORMAL);
                            bOK=false;
                        }
                    }
                    else
                    {
                        const bool lidarRecoveryMode =
                            (mSensor==System::MONOCULAR &&
                             mbCurrentFrameHasLidarInput &&
                             mpLocalMapper &&
                             mpLocalMapper->mbLidarDepthOnlyMapping);

                        if(lidarRecoveryMode)
                        {
                            // TrackWithMotionModel():
                            // use the existing FAST-LIO-guided previous-frame
                            // 3D->2D tracking as the recovery seed.
                            // If this succeeds, the normal Track() flow below
                            // continues into TrackLocalMap(), which searches
                            // the historical local MapPoints.
                            const bool seedOK = TrackWithMotionModel();
                            bOK = seedOK;

                            cout << "[LIO-RECOVERY]"
                                 << " frame=" << mCurrentFrame.mnId
                                 << " stage=f2f_seed"
                                 << " seed_ok=" << (seedOK?1:0)
                                 << " current_pose_set=" << (mCurrentFrame.isSet()?1:0)
                                 << " kfs=" << pCurrentMap->KeyFramesInMap()
                                 << " mps=" << pCurrentMap->MapPointsInMap()
                                 << endl;

                            // D2A.3-B: if the previous-frame chain is broken,
                            // recover directly from the historical LiDAR MapPoint map.
                            if(!bOK)
                            {
                                const bool mapRecoveryOK = RecoverWithLioMap();
                                bOK = mapRecoveryOK;

                                cout << "[LIO-RECOVERY]"
                                     << " frame=" << mCurrentFrame.mnId
                                     << " stage=lidar_map"
                                     << " map_ok=" << (mapRecoveryOK?1:0)
                                     << endl;
                            }

                            // Keep vanilla ORB-SLAM3 visual relocalization
                            // as fallback rather than deleting it.
                            if(!bOK)
                            {
                                bOK = Relocalization();

                                cout << "[LIO-RECOVERY]"
                                     << " frame=" << mCurrentFrame.mnId
                                     << " stage=bow_fallback"
                                     << " reloc_ok=" << (bOK?1:0)
                                     << endl;
                            }
                        }
                        else
                        {
                            // Original pure-visual behavior.
                            bOK = Relocalization();
                        }

                        if(mCurrentFrame.mTimeStamp-mTimeStampLost>3.0f && !bOK)
                        {
                            mState = LOST;
                            Verbose::PrintMess("Track Lost...", Verbose::VERBOSITY_NORMAL);
                            bOK=false;
                        }
                    }
                }
                else if (mState == LOST)
                {

                    Verbose::PrintMess("A new map is started...", Verbose::VERBOSITY_NORMAL);

                    if (pCurrentMap->KeyFramesInMap()<10)
                    {
__d2a1_reset_diag("Track_ResetActiveMap_4", __LINE__);
mpSystem->ResetActiveMap();
                        Verbose::PrintMess("Reseting current map...", Verbose::VERBOSITY_NORMAL);
                    }else
                        CreateMapInAtlas();

                    if(mpLastKeyFrame)
                        mpLastKeyFrame = static_cast<KeyFrame*>(NULL);

                    Verbose::PrintMess("done", Verbose::VERBOSITY_NORMAL);

                    return;
                }
            }

        }
        else
        {
            // Localization Mode: Local Mapping is deactivated (TODO Not available in inertial mode)
            if(mState==LOST)
            {
                if(mSensor == System::IMU_MONOCULAR || mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD)
                    Verbose::PrintMess("IMU. State LOST", Verbose::VERBOSITY_NORMAL);
                bOK = Relocalization();
            }
            else
            {
                if(!mbVO)
                {
                    // In last frame we tracked enough MapPoints in the map
                    if(mbVelocity)
                    {
                        bOK = TrackWithMotionModel();
                    }
                    else
                    {
                        bOK = TrackReferenceKeyFrame();
                    }
                }
                else
                {
                    // In last frame we tracked mainly "visual odometry" points.

                    // We compute two camera poses, one from motion model and one doing relocalization.
                    // If relocalization is sucessfull we choose that solution, otherwise we retain
                    // the "visual odometry" solution.

                    bool bOKMM = false;
                    bool bOKReloc = false;
                    vector<MapPoint*> vpMPsMM;
                    vector<bool> vbOutMM;
                    Sophus::SE3f TcwMM;
                    if(mbVelocity)
                    {
                        bOKMM = TrackWithMotionModel();
                        vpMPsMM = mCurrentFrame.mvpMapPoints;
                        vbOutMM = mCurrentFrame.mvbOutlier;
                        TcwMM = mCurrentFrame.GetPose();
                    }
                    bOKReloc = Relocalization();

                    if(bOKMM && !bOKReloc)
                    {
                        mCurrentFrame.SetPose(TcwMM);
                        mCurrentFrame.mvpMapPoints = vpMPsMM;
                        mCurrentFrame.mvbOutlier = vbOutMM;

                        if(mbVO)
                        {
                            for(int i =0; i<mCurrentFrame.N; i++)
                            {
                                if(mCurrentFrame.mvpMapPoints[i] && !mCurrentFrame.mvbOutlier[i])
                                {
                                    mCurrentFrame.mvpMapPoints[i]->IncreaseFound();
                                }
                            }
                        }
                    }
                    else if(bOKReloc)
                    {
                        mbVO = false;
                    }

                    bOK = bOKReloc || bOKMM;
                }
            }
        }

        if(!mCurrentFrame.mpReferenceKF)
            mCurrentFrame.mpReferenceKF = mpReferenceKF;

#ifdef REGISTER_TIMES
        std::chrono::steady_clock::time_point time_EndPosePred = std::chrono::steady_clock::now();

        double timePosePred = std::chrono::duration_cast<std::chrono::duration<double,std::milli> >(time_EndPosePred - time_StartPosePred).count();
        vdPosePred_ms.push_back(timePosePred);
#endif


#ifdef REGISTER_TIMES
        std::chrono::steady_clock::time_point time_StartLMTrack = std::chrono::steady_clock::now();
#endif
        // If we have an initial estimation of the camera pose and matching. Track the local map.
        if(!mbOnlyTracking)
        {
            if(bOK)
            {
                bOK = TrackLocalMap();

            }
            if(!bOK)
                cout << "Fail to track local map!" << endl;
        }
        else
        {
            // mbVO true means that there are few matches to MapPoints in the map. We cannot retrieve
            // a local map and therefore we do not perform TrackLocalMap(). Once the system relocalizes
            // the camera we will use the local map again.
            if(bOK && !mbVO)
                bOK = TrackLocalMap();
        }

        if(bOK)
            mState = OK;
        else if (mState == OK)
        {
            if (mSensor == System::IMU_MONOCULAR || mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD)
            {
                Verbose::PrintMess("Track lost for less than one second...", Verbose::VERBOSITY_NORMAL);
                if(!pCurrentMap->isImuInitialized() || !pCurrentMap->GetIniertialBA2())
                {
                    cout << "IMU is not or recently initialized. Reseting active map..." << endl;
__d2a1_reset_diag("Track_ResetActiveMap_5", __LINE__);
mpSystem->ResetActiveMap();
                }

                mState=RECENTLY_LOST;
            }
            else
                mState=RECENTLY_LOST; // visual to lost

            /*if(mCurrentFrame.mnId>mnLastRelocFrameId+mMaxFrames)
            {*/
                mTimeStampLost = mCurrentFrame.mTimeStamp;
            //}
        }

        // WORLD_CONSISTENCY_DIAG_V1 ORB_LIO_WORLD_DIAG
        // Diagnostic only: compare the final current-frame ORB pose (after
        // TrackLocalMap/PoseOptimization) with the LIO pose evaluated at the
        // same image timestamp. Both are expressed as camera pose in world.
        if(mbCurrentFrameHasLidarInput && mbLioPoseCurrent &&
           mLioPoseModeCurrent>0 && !mLioRwcCurrent.empty() &&
           !mLioTwcCurrent.empty() && mCurrentFrame.isSet())
        {
            cv::Mat RwcLio64, twcLio64;
            mLioRwcCurrent.convertTo(RwcLio64,CV_64F);
            mLioTwcCurrent.convertTo(twcLio64,CV_64F);
            twcLio64=twcLio64.reshape(1,3);

            if(RwcLio64.rows==3 && RwcLio64.cols==3 && twcLio64.total()==3)
            {
                Eigen::Matrix3f RwcLio;
                Eigen::Vector3f twcLio;
                for(int r=0;r<3;++r)
                {
                    for(int c=0;c<3;++c)
                        RwcLio(r,c)=static_cast<float>(RwcLio64.at<double>(r,c));
                    twcLio(r)=static_cast<float>(twcLio64.at<double>(r,0));
                }

                const Sophus::SE3f TwcOrb=mCurrentFrame.GetPose().inverse();
                const Eigen::Matrix3f RwcOrb=TwcOrb.rotationMatrix();
                const Eigen::Vector3f twcOrb=TwcOrb.translation();
                const Eigen::Matrix3f Rerr=RwcLio.transpose()*RwcOrb;

                float c=(Rerr.trace()-1.0f)*0.5f;
                if(c>1.0f) c=1.0f;
                if(c< -1.0f) c=-1.0f;
                const double rot_delta_deg=
                    std::acos(static_cast<double>(c))*180.0/M_PI;
                const Eigen::Vector3f dt=twcOrb-twcLio;

                if (!LviFastLogV4()) std::cout << std::fixed << std::setprecision(6)
                          << "[ORB-LIO-WORLD-DIAG]"
                          << " frame=" << mCurrentFrame.mnId
                          << " ts=" << mCurrentFrame.mTimeStamp
                          << " pose_mode=" << mLioPoseModeCurrent
                          << " track_ok=" << (bOK?1:0)
                          << " state=" << static_cast<int>(mState)
                          << " trans_delta_m=" << dt.norm()
                          << " rot_delta_deg=" << rot_delta_deg
                          << " dxyz=" << dt.transpose()
                          << std::endl;
            }
        }

        // Save frame if recent relocalization, since they are used for IMU reset (as we are making copy, it shluld be once mCurrFrame is completely modified)
        if((mCurrentFrame.mnId<(mnLastRelocFrameId+mnFramesToResetIMU)) && (mCurrentFrame.mnId > mnFramesToResetIMU) &&
           (mSensor == System::IMU_MONOCULAR || mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD) && pCurrentMap->isImuInitialized())
        {
            // TODO check this situation
            Verbose::PrintMess("Saving pointer to frame. imu needs reset...", Verbose::VERBOSITY_NORMAL);
            Frame* pF = new Frame(mCurrentFrame);
            pF->mpPrevFrame = new Frame(mLastFrame);

            // Load preintegration
            pF->mpImuPreintegratedFrame = new IMU::Preintegrated(mCurrentFrame.mpImuPreintegratedFrame);
        }

        if(pCurrentMap->isImuInitialized())
        {
            if(bOK)
            {
                if(mCurrentFrame.mnId==(mnLastRelocFrameId+mnFramesToResetIMU))
                {
                    cout << "RESETING FRAME!!!" << endl;
                    ResetFrameIMU();
                }
                else if(mCurrentFrame.mnId>(mnLastRelocFrameId+30))
                    mLastBias = mCurrentFrame.mImuBias;
            }
        }

#ifdef REGISTER_TIMES
        std::chrono::steady_clock::time_point time_EndLMTrack = std::chrono::steady_clock::now();

        double timeLMTrack = std::chrono::duration_cast<std::chrono::duration<double,std::milli> >(time_EndLMTrack - time_StartLMTrack).count();
        vdLMTrack_ms.push_back(timeLMTrack);
#endif

        // LVI_M0_V1: A/B-only pose-authority experiment, NOT tight coupling.
        // Visual associations/pose optimization above still run as before;
        // only the accepted output, motion model, and new-KF geometry use LIO.
        const char* m0LioEnv = std::getenv("LVI_M0_USE_LIO");
        const char* m0HoldEnv = std::getenv("LVI_M0_HOLD_KF");
        const bool m0UseLio = m0LioEnv && m0LioEnv[0]=='1' && m0LioEnv[1]=='\0';
        const bool m0HoldKf = m0HoldEnv && m0HoldEnv[0]=='1' && m0HoldEnv[1]=='\0';
        bool m0PoseApplied = false;
        if(m0UseLio && m0HoldKf && mSensor==System::MONOCULAR &&
           mbCurrentFrameHasLidarInput && mCurrentFrame.isSet() &&
           mbLioPoseCurrent &&
           (mLioPoseModeCurrent==1 || mLioPoseModeCurrent==2) &&
           !mLioRwcCurrent.empty() && !mLioTwcCurrent.empty())
        {
            cv::Mat m0R64, m0t64;
            mLioRwcCurrent.convertTo(m0R64,CV_64F);
            mLioTwcCurrent.convertTo(m0t64,CV_64F);
            if(m0R64.rows==3 && m0R64.cols==3 && m0t64.total()==3 &&
               cv::checkRange(m0R64) && cv::checkRange(m0t64))
            {
                m0t64=m0t64.reshape(1,3);
                Eigen::Matrix3f m0Rwc;
                Eigen::Vector3f m0twc;
                for(int r=0;r<3;++r)
                {
                    for(int c=0;c<3;++c) m0Rwc(r,c)=static_cast<float>(m0R64.at<double>(r,c));
                    m0twc(r)=static_cast<float>(m0t64.at<double>(r,0));
                }
                const Eigen::Matrix3f m0Rcw=m0Rwc.transpose();
                const Sophus::SE3f m0Tcw(Sophus::SO3f(m0Rcw),-m0Rcw*m0twc);
                mCurrentFrame.SetPose(m0Tcw);
                mCurrentFrame.UpdatePoseMatrices();
                m0PoseApplied=true;
            }
        }

        // V7: ORB GUI is unnecessary for measurement-only frontend.
        // The map, pose, and frame tracking logic remain active.
        if(!LviFastFrontendV7()) {
            mpFrameDrawer->Update(this);
            if(mCurrentFrame.isSet())
                mpMapDrawer->SetCurrentCameraPose(mCurrentFrame.GetPose());
        }

        if(bOK || mState==RECENTLY_LOST)
        {
            // Update motion model
            if(mLastFrame.isSet() && mCurrentFrame.isSet())
            {
                Sophus::SE3f LastTwc = mLastFrame.GetPose().inverse();
                mVelocity = mCurrentFrame.GetPose() * LastTwc;
                mbVelocity = true;
            }
            else {
                mbVelocity = false;
            }

            if(mSensor == System::IMU_MONOCULAR || mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD)
                mpMapDrawer->SetCurrentCameraPose(mCurrentFrame.GetPose());

            // Clean VO matches
            for(int i=0; i<mCurrentFrame.N; i++)
            {
                MapPoint* pMP = mCurrentFrame.mvpMapPoints[i];
                if(pMP)
                    if(pMP->Observations()<1)
                    {
                        mCurrentFrame.mvbOutlier[i] = false;
                        mCurrentFrame.mvpMapPoints[i]=static_cast<MapPoint*>(NULL);
                    }
            }

            // Delete temporal MapPoints
            for(list<MapPoint*>::iterator lit = mlpTemporalPoints.begin(), lend =  mlpTemporalPoints.end(); lit!=lend; lit++)
            {
                MapPoint* pMP = *lit;
                delete pMP;
            }
            mlpTemporalPoints.clear();

#ifdef REGISTER_TIMES
            std::chrono::steady_clock::time_point time_StartNewKF = std::chrono::steady_clock::now();
#endif
            bool bNeedKF = NeedNewKeyFrame();
            // Never insert a KF with an ORB fallback pose in LIO-authoritative M0.
            if(m0UseLio && !m0PoseApplied)
                bNeedKF=false;

            // Check if we need to insert a new keyframe
            // if(bNeedKF && bOK)
            if(bNeedKF && (bOK || (mInsertKFsLost && mState==RECENTLY_LOST &&
                                   (mSensor == System::IMU_MONOCULAR || mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD))))
                CreateNewKeyFrame();

#ifdef REGISTER_TIMES
            std::chrono::steady_clock::time_point time_EndNewKF = std::chrono::steady_clock::now();

            double timeNewKF = std::chrono::duration_cast<std::chrono::duration<double,std::milli> >(time_EndNewKF - time_StartNewKF).count();
            vdNewKF_ms.push_back(timeNewKF);
#endif

            // We allow points with high innovation (considererd outliers by the Huber Function)
            // pass to the new keyframe, so that bundle adjustment will finally decide
            // if they are outliers or not. We don't want next frame to estimate its position
            // with those points so we discard them in the frame. Only has effect if lastframe is tracked
            for(int i=0; i<mCurrentFrame.N;i++)
            {
                if(mCurrentFrame.mvpMapPoints[i] && mCurrentFrame.mvbOutlier[i])
                    mCurrentFrame.mvpMapPoints[i]=static_cast<MapPoint*>(NULL);
            }
        }

        // Reset if the camera get lost soon after initialization
        if(mState==LOST)
        {
            if(pCurrentMap->KeyFramesInMap()<=10)
            {
__d2a1_reset_diag("Track_ResetActiveMap_6", __LINE__);
mpSystem->ResetActiveMap();
                return;
            }
            if (mSensor == System::IMU_MONOCULAR || mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD)
                if (!pCurrentMap->isImuInitialized())
                {
                    Verbose::PrintMess("Track lost before IMU initialisation, reseting...", Verbose::VERBOSITY_QUIET);
__d2a1_reset_diag("Track_ResetActiveMap_7", __LINE__);
mpSystem->ResetActiveMap();
                    return;
                }

            CreateMapInAtlas();

            return;
        }

        if(!mCurrentFrame.mpReferenceKF)
            mCurrentFrame.mpReferenceKF = mpReferenceKF;

        mLastFrame = Frame(mCurrentFrame);
    }




    if(mState==OK || mState==RECENTLY_LOST)
    {
        // Store frame pose information to retrieve the complete camera trajectory afterwards.
        if(mCurrentFrame.isSet())
        {
            Sophus::SE3f Tcr_ = mCurrentFrame.GetPose() * mCurrentFrame.mpReferenceKF->GetPoseInverse();
            mlRelativeFramePoses.push_back(Tcr_);
            mlpReferences.push_back(mCurrentFrame.mpReferenceKF);
            mlFrameTimes.push_back(mCurrentFrame.mTimeStamp);
            mlbLost.push_back(mState==LOST);
        }
        else
        {
            // This can happen if tracking is lost
            mlRelativeFramePoses.push_back(mlRelativeFramePoses.back());
            mlpReferences.push_back(mlpReferences.back());
            mlFrameTimes.push_back(mlFrameTimes.back());
            mlbLost.push_back(mState==LOST);
        }

    }

#ifdef REGISTER_LOOP
    if (Stop()) {

        // Safe area to stop
        while(isStopped())
        {
            usleep(3000);
        }
    }
#endif
}


void Tracking::StereoInitialization()
{
    if(mCurrentFrame.N>500)
    {
        if (mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD)
        {
            if (!mCurrentFrame.mpImuPreintegrated || !mLastFrame.mpImuPreintegrated)
            {
                cout << "not IMU meas" << endl;
                return;
            }

            if (!mFastInit && (mCurrentFrame.mpImuPreintegratedFrame->avgA-mLastFrame.mpImuPreintegratedFrame->avgA).norm()<0.5)
            {
                cout << "not enough acceleration" << endl;
                return;
            }

            if(mpImuPreintegratedFromLastKF)
                delete mpImuPreintegratedFromLastKF;

            mpImuPreintegratedFromLastKF = new IMU::Preintegrated(IMU::Bias(),*mpImuCalib);
            mCurrentFrame.mpImuPreintegrated = mpImuPreintegratedFromLastKF;
        }

        // Set Frame pose to the origin (In case of inertial SLAM to imu)
        if (mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD)
        {
            Eigen::Matrix3f Rwb0 = mCurrentFrame.mImuCalib.mTcb.rotationMatrix();
            Eigen::Vector3f twb0 = mCurrentFrame.mImuCalib.mTcb.translation();
            Eigen::Vector3f Vwb0;
            Vwb0.setZero();
            mCurrentFrame.SetImuPoseVelocity(Rwb0, twb0, Vwb0);
        }
        else
            mCurrentFrame.SetPose(Sophus::SE3f());

        // Create KeyFrame
        KeyFrame* pKFini = new KeyFrame(mCurrentFrame,mpAtlas->GetCurrentMap(),mpKeyFrameDB);

        // Insert KeyFrame in the map
        mpAtlas->AddKeyFrame(pKFini);

        // Create MapPoints and asscoiate to KeyFrame
        if(!mpCamera2){
            for(int i=0; i<mCurrentFrame.N;i++)
            {
                float z = mCurrentFrame.mvDepth[i];
                if(z>0)
                {
                    Eigen::Vector3f x3D;
                    mCurrentFrame.UnprojectStereo(i, x3D);
                    MapPoint* pNewMP = new MapPoint(x3D, pKFini, mpAtlas->GetCurrentMap());
                    pNewMP->AddObservation(pKFini,i);
                    pKFini->AddMapPoint(pNewMP,i);
                    pNewMP->ComputeDistinctiveDescriptors();
                    pNewMP->UpdateNormalAndDepth();
                    mpAtlas->AddMapPoint(pNewMP);

                    mCurrentFrame.mvpMapPoints[i]=pNewMP;
                }
            }
        } else{
            for(int i = 0; i < mCurrentFrame.Nleft; i++){
                int rightIndex = mCurrentFrame.mvLeftToRightMatch[i];
                if(rightIndex != -1){
                    Eigen::Vector3f x3D = mCurrentFrame.mvStereo3Dpoints[i];

                    MapPoint* pNewMP = new MapPoint(x3D, pKFini, mpAtlas->GetCurrentMap());

                    pNewMP->AddObservation(pKFini,i);
                    pNewMP->AddObservation(pKFini,rightIndex + mCurrentFrame.Nleft);

                    pKFini->AddMapPoint(pNewMP,i);
                    pKFini->AddMapPoint(pNewMP,rightIndex + mCurrentFrame.Nleft);

                    pNewMP->ComputeDistinctiveDescriptors();
                    pNewMP->UpdateNormalAndDepth();
                    mpAtlas->AddMapPoint(pNewMP);

                    mCurrentFrame.mvpMapPoints[i]=pNewMP;
                    mCurrentFrame.mvpMapPoints[rightIndex + mCurrentFrame.Nleft]=pNewMP;
                }
            }
        }

        Verbose::PrintMess("New Map created with " + to_string(mpAtlas->MapPointsInMap()) + " points", Verbose::VERBOSITY_QUIET);

        //cout << "Active map: " << mpAtlas->GetCurrentMap()->GetId() << endl;

        mpLocalMapper->InsertKeyFrame(pKFini);

        mLastFrame = Frame(mCurrentFrame);
        mnLastKeyFrameId = mCurrentFrame.mnId;
        mpLastKeyFrame = pKFini;
        //mnLastRelocFrameId = mCurrentFrame.mnId;

        mvpLocalKeyFrames.push_back(pKFini);
        mvpLocalMapPoints=mpAtlas->GetAllMapPoints();
        mpReferenceKF = pKFini;
        mCurrentFrame.mpReferenceKF = pKFini;

        mpAtlas->SetReferenceMapPoints(mvpLocalMapPoints);

        mpAtlas->GetCurrentMap()->mvpKeyFrameOrigins.push_back(pKFini);

        mpMapDrawer->SetCurrentCameraPose(mCurrentFrame.GetPose());

        mState=OK;
    }
}



void Tracking::LidarInitialization()
{
    static const int kMinLidarPoints=100;
    static const int kGridCols=4;
    static const int kGridRows=3;
    static const int kMinGridCells=6;
    static const float kMinDepth=0.30f;
    static const float kMaxDepth=30.0f;
    static uint64_t waitReport=0;
    ++waitReport;

    if(mSensor!=System::MONOCULAR || !mbCurrentFrameHasLidarInput) return;

    const bool poseOk=mbLioPoseCurrent && !mLioRwcCurrent.empty() && !mLioTwcCurrent.empty();
    size_t n=mCurrentFrame.mvKeysUn.size();
    n=std::min(n,mvLidarValid.size());
    n=std::min(n,mvLidarDepth.size());
    n=std::min(n,mvLidarPw.size());

    std::vector<uint8_t> occupied(kGridCols*kGridRows,0);
    int valid=0;
    const float minX=mCurrentFrame.mnMinX,maxX=mCurrentFrame.mnMaxX;
    const float minY=mCurrentFrame.mnMinY,maxY=mCurrentFrame.mnMaxY;
    const float spanX=maxX-minX,spanY=maxY-minY;

    for(size_t i=0;i<n;++i)
    {
        if(!mvLidarValid[i]) continue;
        const float z=mvLidarDepth[i];
        const cv::Point3f &Pw=mvLidarPw[i];
        if(!std::isfinite(z)||z<kMinDepth||z>kMaxDepth) continue;
        if(!std::isfinite(Pw.x)||!std::isfinite(Pw.y)||!std::isfinite(Pw.z)) continue;
        ++valid;
        if(spanX>1.0f && spanY>1.0f)
        {
            const cv::Point2f &pt=mCurrentFrame.mvKeysUn[i].pt;
            int gx=(int)(((pt.x-minX)/spanX)*kGridCols);
            int gy=(int)(((pt.y-minY)/spanY)*kGridRows);
            gx=std::max(0,std::min(kGridCols-1,gx));
            gy=std::max(0,std::min(kGridRows-1,gy));
            occupied[gy*kGridCols+gx]=1;
        }
    }
    int gridCells=0;
    for(uint8_t v:occupied) gridCells+=(v?1:0);

    if(!poseOk || valid<kMinLidarPoints || gridCells<kMinGridCells)
    {
        if((waitReport%10)==0)
            cout << "[LIDAR-INIT] waiting"
                 << " pose=" << (poseOk?1:0)
                 << " pose_mode=" << mLioPoseModeCurrent
                 << " orb=" << mCurrentFrame.N
                 << " lidar_valid=" << valid
                 << " grid_cells=" << gridCells
                 << " need_points=" << kMinLidarPoints
                 << " need_cells=" << kMinGridCells << endl;
        return;
    }

    cv::Mat Rwc64,twc64;
    mLioRwcCurrent.convertTo(Rwc64,CV_64F);
    mLioTwcCurrent.convertTo(twc64,CV_64F);
    if(Rwc64.rows!=3 || Rwc64.cols!=3 || twc64.total()!=3) return;
    twc64=twc64.reshape(1,3);

    Eigen::Matrix3f Rwc;
    Eigen::Vector3f twc;
    for(int r=0;r<3;++r)
    {
        for(int cc=0;cc<3;++cc) Rwc(r,cc)=(float)Rwc64.at<double>(r,cc);
        twc(r)=(float)twc64.at<double>(r);
    }
    const Eigen::Matrix3f Rcw=Rwc.transpose();
    const Eigen::Vector3f tcw=-Rcw*twc;
    mCurrentFrame.SetPose(Sophus::SE3f(Rcw,tcw));

    cout << "[LIDAR-INIT-READY]"
         << " orb=" << mCurrentFrame.N
         << " lidar_orb=" << valid
         << " grid_cells=" << gridCells
         << " pose_mode=" << mLioPoseModeCurrent
         << endl;

    CreateInitialMapLidar();
}

// KF_SAVE_PER_RUN_V1: declaration for initial KF0 image capture.
// LVI_VIS_FAST_AUDIT_V3: run-time diagnostic-only switch (set BEFORE starting Guide).


// LVI_V9_AUTH_POSE_BIRTH_20261022
// V9-A transitional authority: use image-time LIO ESIKF pose for new MP birth.
// This is NOT the future fused posterior; no ESIKF visual update is performed here.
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

// A camera-space LiDAR-depth 3D point must be transformed with the selected
// KeyFrame pose in the same, already aligned odom/camera_init world frame.
static bool LviV9BackprojectBirth(const Sophus::SE3f &Twc,
                                  const std::vector<cv::Point3f> &pc,
                                  size_t i, const Eigen::Vector3f &oldPw,
                                  Eigen::Vector3f &newPw, float &deltaM)
{
    if(i>=pc.size()) return false;
    const cv::Point3f &p=pc[i];
    if(!std::isfinite(p.x)||!std::isfinite(p.y)||!std::isfinite(p.z)||p.z<=0.0f)
        return false;
    newPw=Twc*Eigen::Vector3f(p.x,p.y,p.z);
    if(!newPw.allFinite()) return false;
    deltaM=(newPw-oldPw).norm();
    // Fail closed if the purported common world frame is inconsistent.
    return std::isfinite(deltaM) && deltaM<=0.20f;
}

void Tracking::CreateInitialMapLidar()
{
    // LVI_V9_AUTH_POSE_BIRTH_20261022: initial KF uses LiDAR-IMU ESIKF pose.
    // Future V9 will replace this PRIOR with the image-time fused POSTERIOR.
    const bool __v9_birth=LviV9BirthFromAuthoritativePose();
    if(__v9_birth && (!mbLioPoseCurrent ||
        mLioRwcCurrent.empty() || mLioTwcCurrent.empty() ||
        (mLioPoseModeCurrent!=1 && mLioPoseModeCurrent!=2) ||
        !mCurrentFrame.isSet())) {
        std::cout << "[LVI-V9-BIRTH] stage=init gate=NO_IMAGE_TIME_LIO_POSE" << std::endl;
        return;
    }
    const Sophus::SE3f __v9_Twc=__v9_birth ? mCurrentFrame.GetPose().inverse()
                                                  : Sophus::SE3f();
    int __v9_created=0,__v9_rejected=0;
    float __v9_max_delta=0.0f;

    Map* pMap=mpAtlas->GetCurrentMap();
    if(!pMap) return;

    KeyFrame* pKFini=new KeyFrame(mCurrentFrame,pMap,mpKeyFrameDB);
    pKFini->ComputeBoW();
    mpAtlas->AddKeyFrame(pKFini);

    size_t n=mCurrentFrame.mvKeysUn.size();
    n=std::min(n,mvLidarValid.size());
    n=std::min(n,mvLidarDepth.size());
    n=std::min(n,mvLidarPw.size());
    int created=0;

    for(size_t i=0;i<n;++i)
    {
        if(!mvLidarValid[i]) continue;
        const float z=mvLidarDepth[i];
        const cv::Point3f &Pw=mvLidarPw[i];
        if(!std::isfinite(z)||z<0.30f||z>30.0f) continue;
        if(!std::isfinite(Pw.x)||!std::isfinite(Pw.y)||!std::isfinite(Pw.z)) continue;

        Eigen::Vector3f worldPos(Pw.x,Pw.y,Pw.z);
        if(__v9_birth) {
            Eigen::Vector3f candidate;
            float deltaM=0.0f;
            if(!LviV9BackprojectBirth(__v9_Twc,mvLidarP3D,i,worldPos,candidate,deltaM)) {
                ++__v9_rejected;
                continue;
            }
            worldPos=candidate;
            __v9_max_delta=std::max(__v9_max_delta,deltaM);
            ++__v9_created;
        }
        MapPoint* pMP=new MapPoint(worldPos,pKFini,pMap);
        pMP->mbFromLidar=true;
        // LIDAR_MP_SOURCE_AUDIT_V2

        pMP->AddObservation(pKFini,(int)i);
        pKFini->AddMapPoint(pMP,(int)i);
        if(LviBaExport::requested())
            // z is the actual initial depth query result. Its query diagnostics
            // were not retained by this legacy path; -1/0 explicitly mean unknown.
            LviBaExport::pointDepth(pMap->GetId(),pKFini->mnId,pMP->mnId,i,z,LviStereoDepth::enabled()?80:-1,0,-1.,0.,
                LviStereoDepth::enabled()?mvStereoSigmaZ.at(i):std::numeric_limits<double>::quiet_NaN());
        pMP->ComputeDistinctiveDescriptors();
        pMP->UpdateNormalAndDepth();
        mpAtlas->AddMapPoint(pMP);
        if(i<mCurrentFrame.mvpMapPoints.size())
        {
            mCurrentFrame.mvpMapPoints[i]=pMP;
            if(i<mCurrentFrame.mvbOutlier.size()) mCurrentFrame.mvbOutlier[i]=false;
        }
        ++created;
    }

    if(__v9_birth)
        std::cout << "[LVI-V9-BIRTH] stage=init source=lio_eskf_prior"
                  << " frame=" << mCurrentFrame.mnId
                  << " accepted=" << __v9_created << " rejected=" << __v9_rejected
                  << " max_delta_m=" << __v9_max_delta << std::endl;
    mpLocalMapper->mbLidarDepthOnlyMapping=true;
    cout << "[LIDAR-MAP-MODE] enabled=1 visual_triangulation=disabled" << endl;
    mpLocalMapper->InsertKeyFrame(pKFini);
    mnLastKeyFrameId=mCurrentFrame.mnId;
    mpLastKeyFrame=pKFini;
    mvpLocalKeyFrames.clear();
    mvpLocalKeyFrames.push_back(pKFini);
    mvpLocalMapPoints=mpAtlas->GetAllMapPoints();
    mpReferenceKF=pKFini;
    mCurrentFrame.mpReferenceKF=pKFini;
    mLastFrame=Frame(mCurrentFrame);
    mpAtlas->SetReferenceMapPoints(mvpLocalMapPoints);
    pMap->mvpKeyFrameOrigins.push_back(pKFini);
    mpMapDrawer->SetCurrentCameraPose(mCurrentFrame.GetPose());
    mbVelocity=false;
    mbReadyToInitializate=false;
    mState=OK;
    initID=mCurrentFrame.mnId;

    // KF_SAVE_PER_RUN_V1: the initial KF has a distinct creation path.

    cout << "[LIDAR-INIT] success"
         << " orb=" << mCurrentFrame.N
         << " map_points=" << created
         << " pose_mode=" << mLioPoseModeCurrent
         << " world_aligned=1" << endl;
}


void Tracking::MonocularInitialization()
{

    if(!mbReadyToInitializate)
    {
        // Set Reference Frame
        if(mCurrentFrame.mvKeys.size()>100)
        {

            mInitialFrame = Frame(mCurrentFrame);
            mLastFrame = Frame(mCurrentFrame);
            mvbPrevMatched.resize(mCurrentFrame.mvKeysUn.size());
            for(size_t i=0; i<mCurrentFrame.mvKeysUn.size(); i++)
                mvbPrevMatched[i]=mCurrentFrame.mvKeysUn[i].pt;

            fill(mvIniMatches.begin(),mvIniMatches.end(),-1);

            if (mSensor == System::IMU_MONOCULAR)
            {
                if(mpImuPreintegratedFromLastKF)
                {
                    delete mpImuPreintegratedFromLastKF;
                }
                mpImuPreintegratedFromLastKF = new IMU::Preintegrated(IMU::Bias(),*mpImuCalib);
                mCurrentFrame.mpImuPreintegrated = mpImuPreintegratedFromLastKF;

            }

            mbReadyToInitializate = true;

            return;
        }
    }
    else
    {
        if (((int)mCurrentFrame.mvKeys.size()<=100)||((mSensor == System::IMU_MONOCULAR)&&(mLastFrame.mTimeStamp-mInitialFrame.mTimeStamp>1.0)))
        {
            mbReadyToInitializate = false;

            return;
        }

        // Find correspondences
        ORBmatcher matcher(0.9,true);
        int nmatches = matcher.SearchForInitialization(mInitialFrame,mCurrentFrame,mvbPrevMatched,mvIniMatches,100);

        // Check if there are enough correspondences
        if(nmatches<100)
        {
            mbReadyToInitializate = false;
            return;
        }

        Sophus::SE3f Tcw;
        vector<bool> vbTriangulated; // Triangulated Correspondences (mvIniMatches)

        if(mpCamera->ReconstructWithTwoViews(mInitialFrame.mvKeysUn,mCurrentFrame.mvKeysUn,mvIniMatches,Tcw,mvIniP3D,vbTriangulated))
        {
            for(size_t i=0, iend=mvIniMatches.size(); i<iend;i++)
            {
                if(mvIniMatches[i]>=0 && !vbTriangulated[i])
                {
                    mvIniMatches[i]=-1;
                    nmatches--;
                }
            }

            // Set Frame Poses
            mInitialFrame.SetPose(Sophus::SE3f());
            mCurrentFrame.SetPose(Tcw);

            CreateInitialMapMonocular();
        }
    }
}



void Tracking::CreateInitialMapMonocular()
{
    // Create KeyFrames
    KeyFrame* pKFini = new KeyFrame(mInitialFrame,mpAtlas->GetCurrentMap(),mpKeyFrameDB);
    KeyFrame* pKFcur = new KeyFrame(mCurrentFrame,mpAtlas->GetCurrentMap(),mpKeyFrameDB);

    if(mSensor == System::IMU_MONOCULAR)
        pKFini->mpImuPreintegrated = (IMU::Preintegrated*)(NULL);


    pKFini->ComputeBoW();
    pKFcur->ComputeBoW();

    // Insert KFs in the map
    mpAtlas->AddKeyFrame(pKFini);
    mpAtlas->AddKeyFrame(pKFcur);

    for(size_t i=0; i<mvIniMatches.size();i++)
    {
        if(mvIniMatches[i]<0)
            continue;

        //Create MapPoint.
        Eigen::Vector3f worldPos;
        worldPos << mvIniP3D[i].x, mvIniP3D[i].y, mvIniP3D[i].z;
        MapPoint* pMP = new MapPoint(worldPos,pKFcur,mpAtlas->GetCurrentMap());

        pKFini->AddMapPoint(pMP,i);
        pKFcur->AddMapPoint(pMP,mvIniMatches[i]);

        pMP->AddObservation(pKFini,i);
        pMP->AddObservation(pKFcur,mvIniMatches[i]);

        pMP->ComputeDistinctiveDescriptors();
        pMP->UpdateNormalAndDepth();

        //Fill Current Frame structure
        mCurrentFrame.mvpMapPoints[mvIniMatches[i]] = pMP;
        mCurrentFrame.mvbOutlier[mvIniMatches[i]] = false;

        //Add to Map
        mpAtlas->AddMapPoint(pMP);
    }


    // Update Connections
    pKFini->UpdateConnections();
    pKFcur->UpdateConnections();

    std::set<MapPoint*> sMPs;
    sMPs = pKFini->GetMapPoints();

    // Bundle Adjustment
    Verbose::PrintMess("New Map created with " + to_string(mpAtlas->MapPointsInMap()) + " points", Verbose::VERBOSITY_QUIET);
    Optimizer::GlobalBundleAdjustemnt(mpAtlas->GetCurrentMap(),20);

    float medianDepth = pKFini->ComputeSceneMedianDepth(2);
    float invMedianDepth;
    if(mSensor == System::IMU_MONOCULAR)
        invMedianDepth = 4.0f/medianDepth; // 4.0f
    else
        invMedianDepth = 1.0f/medianDepth;

    if(medianDepth<0 || pKFcur->TrackedMapPoints(1)<50) // TODO Check, originally 100 tracks
    {
        Verbose::PrintMess("Wrong initialization, reseting...", Verbose::VERBOSITY_QUIET);
mpSystem->ResetActiveMap();
        return;
    }

    // Scale initial baseline
    Sophus::SE3f Tc2w = pKFcur->GetPose();
    Tc2w.translation() *= invMedianDepth;
    pKFcur->SetPose(Tc2w);

    // Scale points
    vector<MapPoint*> vpAllMapPoints = pKFini->GetMapPointMatches();
    for(size_t iMP=0; iMP<vpAllMapPoints.size(); iMP++)
    {
        if(vpAllMapPoints[iMP])
        {
            MapPoint* pMP = vpAllMapPoints[iMP];
            pMP->SetWorldPos(pMP->GetWorldPos()*invMedianDepth);
            pMP->UpdateNormalAndDepth();
        }
    }

    if (mSensor == System::IMU_MONOCULAR)
    {
        pKFcur->mPrevKF = pKFini;
        pKFini->mNextKF = pKFcur;
        pKFcur->mpImuPreintegrated = mpImuPreintegratedFromLastKF;

        mpImuPreintegratedFromLastKF = new IMU::Preintegrated(pKFcur->mpImuPreintegrated->GetUpdatedBias(),pKFcur->mImuCalib);
    }


    mpLocalMapper->InsertKeyFrame(pKFini);
    mpLocalMapper->InsertKeyFrame(pKFcur);
    mpLocalMapper->mFirstTs=pKFcur->mTimeStamp;

    mCurrentFrame.SetPose(pKFcur->GetPose());
    mnLastKeyFrameId=mCurrentFrame.mnId;
    mpLastKeyFrame = pKFcur;
    //mnLastRelocFrameId = mInitialFrame.mnId;

    mvpLocalKeyFrames.push_back(pKFcur);
    mvpLocalKeyFrames.push_back(pKFini);
    mvpLocalMapPoints=mpAtlas->GetAllMapPoints();
    mpReferenceKF = pKFcur;
    mCurrentFrame.mpReferenceKF = pKFcur;

    // Compute here initial velocity
    vector<KeyFrame*> vKFs = mpAtlas->GetAllKeyFrames();

    Sophus::SE3f deltaT = vKFs.back()->GetPose() * vKFs.front()->GetPoseInverse();
    mbVelocity = false;
    Eigen::Vector3f phi = deltaT.so3().log();

    double aux = (mCurrentFrame.mTimeStamp-mLastFrame.mTimeStamp)/(mCurrentFrame.mTimeStamp-mInitialFrame.mTimeStamp);
    phi *= aux;

    mLastFrame = Frame(mCurrentFrame);

    mpAtlas->SetReferenceMapPoints(mvpLocalMapPoints);

    mpMapDrawer->SetCurrentCameraPose(pKFcur->GetPose());

    mpAtlas->GetCurrentMap()->mvpKeyFrameOrigins.push_back(pKFini);

    mState=OK;

    initID = pKFcur->mnId;
}


void Tracking::CreateMapInAtlas()
{
    pendingProjections_.clear();
    mnLastInitFrameId = mCurrentFrame.mnId;
    mpAtlas->CreateNewMap();
    if (mSensor==System::IMU_STEREO || mSensor == System::IMU_MONOCULAR || mSensor == System::IMU_RGBD)
        mpAtlas->SetInertialSensor();
    mbSetInit=false;

    mnInitialFrameId = mCurrentFrame.mnId+1;
    mState = NO_IMAGES_YET;

    // Restart the variable with information about the last KF
    mbVelocity = false;
    //mnLastRelocFrameId = mnLastInitFrameId; // The last relocation KF_id is the current id, because it is the new starting point for new map
    Verbose::PrintMess("First frame id in map: " + to_string(mnLastInitFrameId+1), Verbose::VERBOSITY_NORMAL);
    mbVO = false; // Init value for know if there are enough MapPoints in the last KF
    if(mSensor == System::MONOCULAR || mSensor == System::IMU_MONOCULAR)
    {
        mbReadyToInitializate = false;
    }

    if((mSensor == System::IMU_MONOCULAR || mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD) && mpImuPreintegratedFromLastKF)
    {
        delete mpImuPreintegratedFromLastKF;
        mpImuPreintegratedFromLastKF = new IMU::Preintegrated(IMU::Bias(),*mpImuCalib);
    }

    if(mpLastKeyFrame)
        mpLastKeyFrame = static_cast<KeyFrame*>(NULL);

    if(mpReferenceKF)
        mpReferenceKF = static_cast<KeyFrame*>(NULL);

    mLastFrame = Frame();
    mCurrentFrame = Frame();
    mvIniMatches.clear();

    mbCreatedMap = true;
}

void Tracking::CheckReplacedInLastFrame()
{
    for(int i =0; i<mLastFrame.N; i++)
    {
        MapPoint* pMP = mLastFrame.mvpMapPoints[i];

        if(pMP)
        {
            MapPoint* pRep = pMP->GetReplaced();
            if(pRep)
            {
                mLastFrame.mvpMapPoints[i] = pRep;
            }
        }
    }
}


bool Tracking::TrackReferenceKeyFrame()
{
    // Compute Bag of Words vector
    mCurrentFrame.ComputeBoW();

    // We perform first an ORB matching with the reference keyframe
    // If enough matches are found we setup a PnP solver
    ORBmatcher matcher(0.7,true);
    vector<MapPoint*> vpMapPointMatches;

    int nmatches = matcher.SearchByBoW(mpReferenceKF,mCurrentFrame,vpMapPointMatches);

    if(nmatches<15)
    {
        cout << "TRACK_REF_KF: Less than 15 matches!!\n";
        return false;
    }

    mCurrentFrame.mvpMapPoints = vpMapPointMatches;
    mCurrentFrame.SetPose(mLastFrame.GetPose());

    //mCurrentFrame.PrintPointDistribution();


    // cout << " TrackReferenceKeyFrame mLastFrame.mTcw:  " << mLastFrame.mTcw << endl;
    Optimizer::PoseOptimization(&mCurrentFrame);

    // Discard outliers
    int nmatchesMap = 0;
    for(int i =0; i<mCurrentFrame.N; i++)
    {
        //if(i >= mCurrentFrame.Nleft) break;
        if(mCurrentFrame.mvpMapPoints[i])
        {
            if(mCurrentFrame.mvbOutlier[i])
            {
                MapPoint* pMP = mCurrentFrame.mvpMapPoints[i];

                mCurrentFrame.mvpMapPoints[i]=static_cast<MapPoint*>(NULL);
                mCurrentFrame.mvbOutlier[i]=false;
                if(i < mCurrentFrame.Nleft){
                    pMP->mbTrackInView = false;
                }
                else{
                    pMP->mbTrackInViewR = false;
                }
                pMP->mbTrackInView = false;
                pMP->mnLastFrameSeen = mCurrentFrame.mnId;
                nmatches--;
            }
            else if(mCurrentFrame.mvpMapPoints[i]->Observations()>0)
                nmatchesMap++;
        }
    }

    if (mSensor == System::IMU_MONOCULAR || mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD)
        return true;
    else
        return nmatchesMap>=10;
}

void Tracking::UpdateLastFrame()
{
    // Update pose according to reference keyframe
    KeyFrame* pRef = mLastFrame.mpReferenceKF;
    Sophus::SE3f Tlr = mlRelativeFramePoses.back();
    mLastFrame.SetPose(Tlr * pRef->GetPose());

    if(mnLastKeyFrameId==mLastFrame.mnId || mSensor==System::MONOCULAR || mSensor==System::IMU_MONOCULAR || !mbOnlyTracking)
        return;

    // Create "visual odometry" MapPoints
    // We sort points according to their measured depth by the stereo/RGB-D sensor
    vector<pair<float,int> > vDepthIdx;
    const int Nfeat = mLastFrame.Nleft == -1? mLastFrame.N : mLastFrame.Nleft;
    vDepthIdx.reserve(Nfeat);
    for(int i=0; i<Nfeat;i++)
    {
        float z = mLastFrame.mvDepth[i];
        if(z>0)
        {
            vDepthIdx.push_back(make_pair(z,i));
        }
    }

    if(vDepthIdx.empty())
        return;

    sort(vDepthIdx.begin(),vDepthIdx.end());

    // We insert all close points (depth<mThDepth)
    // If less than 100 close points, we insert the 100 closest ones.
    int nPoints = 0;
    for(size_t j=0; j<vDepthIdx.size();j++)
    {
        int i = vDepthIdx[j].second;

        bool bCreateNew = false;

        MapPoint* pMP = mLastFrame.mvpMapPoints[i];

        if(!pMP)
            bCreateNew = true;
        else if(pMP->Observations()<1)
            bCreateNew = true;

        if(bCreateNew)
        {
            Eigen::Vector3f x3D;

            if(mLastFrame.Nleft == -1){
                mLastFrame.UnprojectStereo(i, x3D);
            }
            else{
                x3D = mLastFrame.UnprojectStereoFishEye(i);
            }

            MapPoint* pNewMP = new MapPoint(x3D,mpAtlas->GetCurrentMap(),&mLastFrame,i);
            mLastFrame.mvpMapPoints[i]=pNewMP;

            mlpTemporalPoints.push_back(pNewMP);
            nPoints++;
        }
        else
        {
            nPoints++;
        }

        if(vDepthIdx[j].first>mThDepth && nPoints>100)
            break;

    }
}

// D2A3C_ROBUST_LIO_MAP_RECOVERY
// Recovery-only path.
// FAST-LIO provides the absolute camera pose initializer.
// Current-frame LiDAR world points are first re-associated to historical
// LiDAR MapPoints by 3D proximity + ORB descriptor consistency.
// Remaining points are filled by a tighter local projection search.
bool Tracking::RecoverWithLioMap()
{
    const bool lioPoseOK =
        (mSensor==System::MONOCULAR) &&
        mbCurrentFrameHasLidarInput &&
        mbLioPoseCurrent &&
        mLioPoseModeCurrent>0 &&
        !mLioRwcCurrent.empty() &&
        !mLioTwcCurrent.empty() &&
        mpLocalMapper &&
        mpLocalMapper->mbLidarDepthOnlyMapping &&
        mpAtlas &&
        mpAtlas->GetCurrentMap();

    if(!lioPoseOK)
    {
        cout << "[LIO-MAP-RECOVERY]"
             << " frame=" << mCurrentFrame.mnId
             << " pose_ok=0"
             << " reason=no_lio_pose"
             << endl;
        return false;
    }

    cv::Mat Rwc64, twc64;
    mLioRwcCurrent.convertTo(Rwc64,CV_64F);
    mLioTwcCurrent.convertTo(twc64,CV_64F);

    if(Rwc64.rows!=3 || Rwc64.cols!=3 || twc64.total()!=3)
    {
        cout << "[LIO-MAP-RECOVERY]"
             << " frame=" << mCurrentFrame.mnId
             << " pose_ok=0"
             << " reason=bad_lio_pose_shape"
             << endl;
        return false;
    }

    twc64 = twc64.reshape(1,3);

    Eigen::Matrix3f Rcw;
    Eigen::Vector3f twc;
    for(int r=0;r<3;++r)
    {
        for(int c=0;c<3;++c)
            Rcw(r,c)=static_cast<float>(Rwc64.at<double>(c,r));
        twc(r)=static_cast<float>(twc64.at<double>(r,0));
    }

    const Eigen::Vector3f tcw = -Rcw*twc;
    const Sophus::SE3f TcwLio(Sophus::SO3f(Rcw),tcw);

    mCurrentFrame.SetPose(TcwLio);
    mCurrentFrame.UpdatePoseMatrices();

    fill(mCurrentFrame.mvpMapPoints.begin(),
         mCurrentFrame.mvpMapPoints.end(),
         static_cast<MapPoint*>(NULL));
    fill(mCurrentFrame.mvbOutlier.begin(),
         mCurrentFrame.mvbOutlier.end(),
         false);
    mCurrentFrame.mmProjectPoints.clear();

    const vector<MapPoint*> vpAll =
        mpAtlas->GetCurrentMap()->GetAllMapPoints();

    vector<MapPoint*> vpLidarAll;
    vpLidarAll.reserve(vpAll.size());

    int nGood=0;
    int nLidar=0;

    for(MapPoint* pMP : vpAll)
    {
        if(!pMP || pMP->isBad())
            continue;

        ++nGood;

        if(!pMP->mbFromLidar)
            continue;

        ++nLidar;
        vpLidarAll.push_back(pMP);
    }

    const float kGeomRadiusM = 0.12f;
    const float kGeomRadius2 = kGeomRadiusM*kGeomRadiusM;
    const int kHammingMax = 50;

    vector<MapPoint*> usedGeomMapPoints;
    usedGeomMapPoints.reserve(256);

    int nCurLidarValid=0;
    int nGeomRadiusPass=0;
    int nGeomDescPass=0;
    int nGeomSeeds=0;

    size_t nCur = static_cast<size_t>(mCurrentFrame.N);
    nCur = std::min(nCur, mvLidarValid.size());
    nCur = std::min(nCur, mvLidarPw.size());
    nCur = std::min(nCur, static_cast<size_t>(mCurrentFrame.mDescriptors.rows));

    for(size_t i=0;i<nCur;++i)
    {
        if(!mvLidarValid[i])
            continue;

        const cv::Point3f &PwCur = mvLidarPw[i];
        if(!std::isfinite(PwCur.x) ||
           !std::isfinite(PwCur.y) ||
           !std::isfinite(PwCur.z))
            continue;

        ++nCurLidarValid;

        const cv::Mat dCur = mCurrentFrame.mDescriptors.row(static_cast<int>(i));

        MapPoint* pBest=nullptr;
        float bestD2=kGeomRadius2;
        int bestHam=256;

        for(MapPoint* pMP : vpLidarAll)
        {
            if(!pMP || pMP->isBad())
                continue;

            if(std::find(usedGeomMapPoints.begin(),
                         usedGeomMapPoints.end(),
                         pMP) != usedGeomMapPoints.end())
                continue;

            const Eigen::Vector3f PwMap = pMP->GetWorldPos();

            const float dx = PwMap.x()-PwCur.x;
            const float dy = PwMap.y()-PwCur.y;
            const float dz = PwMap.z()-PwCur.z;
            const float d2 = dx*dx + dy*dy + dz*dz;

            if(d2>kGeomRadius2)
                continue;

            ++nGeomRadiusPass;

            const cv::Mat dMap = pMP->GetDescriptor();
            if(dMap.empty())
                continue;

            const int ham =
                static_cast<int>(cv::norm(dCur,dMap,cv::NORM_HAMMING));

            if(ham>kHammingMax)
                continue;

            ++nGeomDescPass;

            if(d2<bestD2 || (std::fabs(d2-bestD2)<1e-8f && ham<bestHam))
            {
                bestD2=d2;
                bestHam=ham;
                pBest=pMP;
            }
        }

        if(pBest)
        {
            mCurrentFrame.mvpMapPoints[i]=pBest;
            mCurrentFrame.mvbOutlier[i]=false;
            usedGeomMapPoints.push_back(pBest);
            ++nGeomSeeds;
        }
    }

    vector<MapPoint*> vpLidarVisible;
    vpLidarVisible.reserve(vpLidarAll.size());

    int nFrustum=0;

    for(MapPoint* pMP : vpLidarAll)
    {
        if(!pMP || pMP->isBad())
            continue;

        if(std::find(usedGeomMapPoints.begin(),
                     usedGeomMapPoints.end(),
                     pMP) != usedGeomMapPoints.end())
            continue;

        pMP->mbTrackInView=false;
        pMP->mbTrackInViewR=false;

        if(mCurrentFrame.isInFrustum(pMP,0.5f))
        {
            pMP->IncreaseVisible();
            vpLidarVisible.push_back(pMP);
            ++nFrustum;
        }
    }

    const float kProjectionTh = 4.0f;

    ORBmatcher matcher(0.8);

    int rawReturned=0;
    if(!vpLidarVisible.empty())
    {
        rawReturned =
            matcher.SearchByProjection(
                mCurrentFrame,
                vpLidarVisible,
                kProjectionTh,
                mpLocalMapper->mbFarPoints,
                mpLocalMapper->mThFarPoints);
    }

    int preOptAssoc=0;
    for(MapPoint* pMP : mCurrentFrame.mvpMapPoints)
        if(pMP) ++preOptAssoc;

    if(preOptAssoc<12)
    {
        cout << "[LIO-MAP-RECOVERY]"
             << " frame=" << mCurrentFrame.mnId
             << " pose_ok=1"
             << " all=" << vpAll.size()
             << " good=" << nGood
             << " lidar=" << nLidar
             << " cur_lidar=" << nCurLidarValid
             << " geom_radius_pass=" << nGeomRadiusPass
             << " geom_desc_pass=" << nGeomDescPass
             << " geom_seed=" << nGeomSeeds
             << " frustum=" << nFrustum
             << " proj_th=" << kProjectionTh
             << " raw=" << rawReturned
             << " preopt=" << preOptAssoc
             << " opt_ret=0"
             << " inliers=0 ok=0"
             << " reason=preopt_lt12"
             << endl;
        return false;
    }

    PixelAudit(mCurrentFrame,"recovery_matched");
    if(const char* auditDir=std::getenv("LVI_PIXEL_MATCH_DIR")) {
        if(mCurrentFrame.mnId<=40) {
            std::ofstream origins(std::string(auditDir)+"/"+std::to_string(mCurrentFrame.mnId)+"-recovery_origins.csv");
            origins<<"target_idx,map_id,kf,kf_frame,source_idx,x,y,octave,source_proj_x,source_proj_y,source_z,hamming,cx,cy,cz\n";
            for(int i=0;i<mCurrentFrame.N;++i) {
                MapPoint* mp=mCurrentFrame.mvpMapPoints[i];if(!mp)continue;
                for(const auto& ob:mp->GetObservations()) {
                    KeyFrame* kf=ob.first;const int j=std::get<0>(ob.second);
                    if(!kf||j<0||j>=int(kf->mvKeysUn.size()))continue;
                    const auto& key=kf->mvKeysUn[j];const auto pc=kf->GetPose()*mp->GetWorldPos();
                    const auto center=kf->GetCameraCenter();
                    origins<<i<<','<<mp->mnId<<','<<kf->mnId<<','<<kf->mnFrameId<<','<<j<<','<<key.pt.x<<','<<key.pt.y<<','<<key.octave<<','
                      <<kf->fx*pc.x()/pc.z()+kf->cx<<','<<kf->fy*pc.y()/pc.z()+kf->cy<<','<<pc.z()<<','
                      <<cv::norm(kf->mDescriptors.row(j),mCurrentFrame.mDescriptors.row(i),cv::NORM_HAMMING)<<','
                      <<center.x()<<','<<center.y()<<','<<center.z()<<'\n';
                }
            }
        }
    }
    const int optRet = Optimizer::PoseOptimization(&mCurrentFrame);
    PixelAudit(mCurrentFrame,"recovery_optimized");

    int nInliers=0;
    for(int i=0;i<mCurrentFrame.N;++i)
    {
        MapPoint* pMP=mCurrentFrame.mvpMapPoints[i];
        if(!pMP)
            continue;

        if(i<(int)mCurrentFrame.mvbOutlier.size() &&
           mCurrentFrame.mvbOutlier[i])
        {
            mCurrentFrame.mvpMapPoints[i]=static_cast<MapPoint*>(NULL);
            mCurrentFrame.mvbOutlier[i]=false;
            pMP->mbTrackInView=false;
            pMP->mbTrackInViewR=false;
            pMP->mnLastFrameSeen=mCurrentFrame.mnId;
        }
        else if(pMP->Observations()>0)
        {
            ++nInliers;
        }
    }

    const bool ok = (nInliers>=15);

    cout << "[LIO-MAP-RECOVERY]"
         << " frame=" << mCurrentFrame.mnId
         << " pose_ok=1"
         << " all=" << vpAll.size()
         << " good=" << nGood
         << " lidar=" << nLidar
         << " cur_lidar=" << nCurLidarValid
         << " geom_radius_pass=" << nGeomRadiusPass
         << " geom_desc_pass=" << nGeomDescPass
         << " geom_seed=" << nGeomSeeds
         << " frustum=" << nFrustum
         << " proj_th=" << kProjectionTh
         << " raw=" << rawReturned
         << " preopt=" << preOptAssoc
         << " opt_ret=" << optRet
         << " inliers=" << nInliers
         << " ok=" << (ok?1:0)
         << " reason=" << (ok?"recovered":"inliers_lt15")
         << endl;

    return ok;
}


bool Tracking::HasLioProjectionPreview() const
{
    static const bool strictWorld=LviV9FlagIsOne("LVI_UNIFIED_STRICT_WORLD");
    return strictWorld && mC2C5ACurValid && mSensor==System::MONOCULAR &&
           mbCurrentFrameHasLidarInput && mpLocalMapper && mpLocalMapper->mbLidarDepthOnlyMapping;
}

bool Tracking::TrackWithMotionModel()
{
    ORBmatcher matcher(0.9,true);

    UpdateLastFrame();

    if (mpAtlas->isImuInitialized() && (mCurrentFrame.mnId>mnLastRelocFrameId+mnFramesToResetIMU))
    {
        PredictStateIMU();
        return true;
    }
    else
    {
        const bool absolutePreview=HasLioProjectionPreview();
        bool previewSeed=absolutePreview;
        if(absolutePreview)
            mCurrentFrame.SetPose(mC2C5ACurTwc.inverse());

        // Relative motion also works in an Atlas with its own world frame.
        const double dt=mC2C5ACurStamp-mC2C5APrevStamp;
        if(!previewSeed && mC2C5ACurValid && mC2C5APrevValid && mLastFrame.isSet() &&
           dt>0.0 && dt<=0.5){
            const Sophus::SE3f Tcur_last=mC2C5ACurTwc.inverse()*mC2C5APrevTwc;
            const float angle=Tcur_last.so3().log().norm();
            if(Tcur_last.translation().norm()<2.0f && angle<0.7f){
                mCurrentFrame.SetPose(Tcur_last*mLastFrame.GetPose());
                previewSeed=true;
            }
        }
        if(!previewSeed)mCurrentFrame.SetPose(mVelocity * mLastFrame.GetPose());
        if(absolutePreview && std::getenv("LVI_POINT_FUNNEL_AUDIT"))
            std::cout<<"[ORB-PROJECTION-PRIOR] frame="<<mCurrentFrame.mnId
                     <<" source=FAST_LIO_IMU_PREVIEW"<<std::endl;
        static unsigned c2c5aN=0,c2c5aUsed=0;
        ++c2c5aN;if(previewSeed)++c2c5aUsed;
        if(c2c5aN%100==0)
            std::cout << "[C2C5A-ORB-SEED] calls=" << c2c5aN
                      << " preview_used=" << c2c5aUsed << std::endl;
    }

    fill(mCurrentFrame.mvpMapPoints.begin(),
         mCurrentFrame.mvpMapPoints.end(),
         static_cast<MapPoint*>(NULL));

    int th;
    if(mSensor==System::STEREO)
        th=7;
    else
        th=15;

    const bool bMono =
        (mSensor==System::MONOCULAR || mSensor==System::IMU_MONOCULAR);

    // FAST-LIO image-to-image relative pose.
    // Pw = Rwc * Pc + twc
    // P_Ccur = Rwc_cur^T * Rwc_last * P_Clast
    //        + Rwc_cur^T * (twc_last - twc_cur)
    double lidarPriorDtMs =
        (mLioTimestampCurrent-mLioTimestampLast)*1000.0;

    bool haveLidarGuidedPrior =
        (mSensor==System::MONOCULAR) &&
        mbCurrentFrameHasLidarInput &&
        mbLioPoseCurrent &&
        mbLioPoseLast &&
        mLioPoseModeCurrent>0 &&
        mLioPoseModeLast>0 &&
        !mLioRwcCurrent.empty() &&
        !mLioTwcCurrent.empty() &&
        !mLioRwcLast.empty() &&
        !mLioTwcLast.empty() &&
        !mvLastLidarP3D.empty() &&
        mvLastLidarP3D.size()==mvLastLidarValid.size() &&
        mvLastLidarPw.size()==mvLastLidarValid.size() && // B2_TEMP_V1
        lidarPriorDtMs>0.0 &&
        lidarPriorDtMs<=500.0;

    cv::Mat RcurLast, tcurLast;

    if(haveLidarGuidedPrior)
    {
        cv::Mat RwcCur64,twcCur64,RwcLast64,twcLast64;
        mLioRwcCurrent.convertTo(RwcCur64,CV_64F);
        mLioTwcCurrent.convertTo(twcCur64,CV_64F);
        mLioRwcLast.convertTo(RwcLast64,CV_64F);
        mLioTwcLast.convertTo(twcLast64,CV_64F);

        if(RwcCur64.rows!=3 || RwcCur64.cols!=3 ||
           RwcLast64.rows!=3 || RwcLast64.cols!=3 ||
           twcCur64.total()!=3 || twcLast64.total()!=3)
        {
            haveLidarGuidedPrior=false;
        }
        else
        {
            twcCur64=twcCur64.reshape(1,3);
            twcLast64=twcLast64.reshape(1,3);

            RcurLast=RwcCur64.t()*RwcLast64;
            tcurLast=RwcCur64.t()*(twcLast64-twcCur64);
        }
    }

    auto countAssigned = [&]() -> int
    {
        int n=0;
        for(MapPoint* pMP : mCurrentFrame.mvpMapPoints)
            if(pMP) ++n;
        return n;
    };

    std::vector<uint8_t> lidarSeededIndex;
    std::vector<MapPoint*> lidarSeededMapPoints;

    auto captureLidarSeeds = [&]()
    {
        lidarSeededIndex.assign(mCurrentFrame.mvpMapPoints.size(),0);
        lidarSeededMapPoints.clear();

        for(size_t i=0;i<mCurrentFrame.mvpMapPoints.size();++i)
        {
            MapPoint* pMP=mCurrentFrame.mvpMapPoints[i];
            if(!pMP) continue;
            lidarSeededIndex[i]=1;
            lidarSeededMapPoints.push_back(pMP);
        }
    };

    auto removeVisualDuplicatesOfLidarSeeds = [&]() -> int
    {
        if(lidarSeededMapPoints.empty())
            return 0;

        int removed=0;

        for(size_t i=0;i<mCurrentFrame.mvpMapPoints.size();++i)
        {
            if(i<lidarSeededIndex.size() && lidarSeededIndex[i])
                continue;

            MapPoint* pMP=mCurrentFrame.mvpMapPoints[i];
            if(!pMP)
                continue;

            bool duplicate=false;
            for(MapPoint* pSeed : lidarSeededMapPoints)
            {
                if(pSeed==pMP)
                {
                    duplicate=true;
                    break;
                }
            }

            if(duplicate)
            {
                mCurrentFrame.mvpMapPoints[i]=static_cast<MapPoint*>(NULL);
                if(i<mCurrentFrame.mvbOutlier.size())
                    mCurrentFrame.mvbOutlier[i]=false;
                ++removed;
            }
        }

        return removed;
    };

    ORBmatcher::LidarGuidedMatchStats lidarStats;

    // B2_TEMP_V1 ------------------------------------------------------------
    // Reuse previous-frame ORBs that have metric LiDAR 3D but NO persistent
    // MapPoint.  They are matched only after normal MapPoint associations, so
    // permanent-map observations always have priority.  A successful match is
    // stored as a one-frame fixed Pw <-> current 2D ORB constraint; no MapPoint
    // is created here.
    struct TempLidarMatchStats
    {
        int lidarValid=0;
        int depthOnly=0;
        int predValid=0;
        int windowHasOrb=0;
        int candidates=0;
        int octavePass=0;
        int descriptorTests=0;
        int descriptorPass=0;
        int claimed=0;
        int claimReplaced=0;
    } tempStats;

    auto searchTempLidarDepthOnly = [&]() -> int
    {
        tempStats=TempLidarMatchStats();
        mvTempLidarFeatureIdx.clear();
        mvTempLidarPw.clear();
        mvTempLidarOutlier.clear();

        if(!haveLidarGuidedPrior || mCurrentFrame.Nleft!=-1 || mLastFrame.Nleft!=-1)
            return 0;
        if(mCurrentFrame.mpCamera==nullptr ||
           mCurrentFrame.mDescriptors.empty() || mLastFrame.mDescriptors.empty())
            return 0;

        size_t n=(size_t)std::max(0,mLastFrame.N);
        n=std::min(n,mvLastLidarP3D.size());
        n=std::min(n,mvLastLidarPw.size());
        n=std::min(n,mvLastLidarValid.size());
        n=std::min(n,(size_t)mLastFrame.mDescriptors.rows);
        n=std::min(n,mLastFrame.mvpMapPoints.size());
        n=std::min(n,mLastFrame.mvKeysUn.size());

        // One current ORB may be proposed by several previous depth-only ORBs.
        // Keep the proposal with the smallest Hamming distance.
        const size_t nCur=mCurrentFrame.mvpMapPoints.size();
        std::vector<int> claimDist(nCur,256);
        std::vector<cv::Point3f> claimPw(nCur,
            cv::Point3f(std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::quiet_NaN()));
        std::vector<uint8_t> claimed(nCur,0);

        constexpr float kRadiusPx=30.0f;
        constexpr int kOctaveRadius=1;
        constexpr int kMaxHamming=60;
        constexpr float kNnRatio=0.75f;

        for(size_t i=0;i<n;++i)
        {
            if(!mvLastLidarValid[i])
                continue;
            ++tempStats.lidarValid;

            // Strictly target the information that the original B2 discards:
            // LiDAR-valid previous ORB with no persistent MapPoint identity.
            if(mLastFrame.mvpMapPoints[i]!=nullptr)
                continue;
            if(i<mLastFrame.mvbOutlier.size() && mLastFrame.mvbOutlier[i])
                continue;
            ++tempStats.depthOnly;

            const cv::Point3f &pcLast=mvLastLidarP3D[i];
            const cv::Point3f &pwLast=mvLastLidarPw[i];
            if(!std::isfinite(pcLast.x)||!std::isfinite(pcLast.y)||!std::isfinite(pcLast.z) ||
               !std::isfinite(pwLast.x)||!std::isfinite(pwLast.y)||!std::isfinite(pwLast.z))
                continue;

            const double x=
                RcurLast.at<double>(0,0)*pcLast.x+
                RcurLast.at<double>(0,1)*pcLast.y+
                RcurLast.at<double>(0,2)*pcLast.z+
                tcurLast.at<double>(0);
            const double y=
                RcurLast.at<double>(1,0)*pcLast.x+
                RcurLast.at<double>(1,1)*pcLast.y+
                RcurLast.at<double>(1,2)*pcLast.z+
                tcurLast.at<double>(1);
            const double z=
                RcurLast.at<double>(2,0)*pcLast.x+
                RcurLast.at<double>(2,1)*pcLast.y+
                RcurLast.at<double>(2,2)*pcLast.z+
                tcurLast.at<double>(2);

            if(!std::isfinite(x)||!std::isfinite(y)||!std::isfinite(z)||z<=0.0)
                continue;

            const Eigen::Vector2f uv=mCurrentFrame.mpCamera->project(
                Eigen::Vector3f((float)x,(float)y,(float)z));
            if(!std::isfinite(uv(0))||!std::isfinite(uv(1)))
                continue;
            if(uv(0)<mCurrentFrame.mnMinX || uv(0)>mCurrentFrame.mnMaxX ||
               uv(1)<mCurrentFrame.mnMinY || uv(1)>mCurrentFrame.mnMaxY)
                continue;
            ++tempStats.predValid;

            const int lastOct=mLastFrame.mvKeysUn[i].octave;
            const int minLevel=std::max(0,lastOct-kOctaveRadius);
            const int maxLevel=std::min(
                std::max(0,mCurrentFrame.mnScaleLevels-1),
                lastOct+kOctaveRadius);

            const std::vector<size_t> indices=
                mCurrentFrame.GetFeaturesInArea(uv(0),uv(1),kRadiusPx);
            if(indices.empty())
                continue;
            ++tempStats.windowHasOrb;
            tempStats.candidates+=(int)indices.size();

            const cv::Mat dLast=mLastFrame.mDescriptors.row((int)i);
            int bestDist=256,secondDist=256,bestIdx=-1;

            for(size_t idx:indices)
            {
                if(idx>=nCur || idx>=(size_t)mCurrentFrame.mDescriptors.rows ||
                   idx>=mCurrentFrame.mvKeysUn.size())
                    continue;

                // Permanent MapPoint observations already found by map-backed
                // B2 / normal projection matching always win over temp points.
                if(mCurrentFrame.mvpMapPoints[idx])
                    continue;

                const int octave=mCurrentFrame.mvKeysUn[idx].octave;
                if(octave<minLevel || octave>maxLevel)
                    continue;
                ++tempStats.octavePass;
                ++tempStats.descriptorTests;

                const int dist=ORBmatcher::DescriptorDistance(
                    dLast,mCurrentFrame.mDescriptors.row((int)idx));
                if(dist<bestDist)
                {
                    secondDist=bestDist;
                    bestDist=dist;
                    bestIdx=(int)idx;
                }
                else if(dist<secondDist)
                    secondDist=dist;
            }

            if(bestIdx<0 || bestDist>kMaxHamming)
                continue;
            if(secondDist<256 && (float)bestDist>=kNnRatio*(float)secondDist)
                continue;
            ++tempStats.descriptorPass;

            const size_t cur=(size_t)bestIdx;
            if(!claimed[cur] || bestDist<claimDist[cur])
            {
                if(claimed[cur]) ++tempStats.claimReplaced;
                claimed[cur]=1;
                claimDist[cur]=bestDist;
                claimPw[cur]=pwLast;
            }
        }

        for(size_t idx=0;idx<nCur;++idx)
        {
            if(!claimed[idx]) continue;
            // Re-check because this lambda intentionally runs after normal
            // map-backed matching and must never displace a persistent MP.
            if(mCurrentFrame.mvpMapPoints[idx]) continue;
            mvTempLidarFeatureIdx.push_back((int)idx);
            mvTempLidarPw.push_back(claimPw[idx]);
        }
        mvTempLidarOutlier.assign(mvTempLidarFeatureIdx.size(),0);
        tempStats.claimed=(int)mvTempLidarFeatureIdx.size();
        return tempStats.claimed;
    };
    // -----------------------------------------------------------------------

    int nLidarReturned=0;
    int nVisualRaw=0;
    int nVisualDuplicateRemoved=0;
    int nLidarAccepted=0;
    int nVisualAccepted=0;
    int nTempReturned=0; // B2_TEMP_V1
    int nmatches=0;
    bool usedFallback=false;

    PixelAudit(mLastFrame,"last_for_"+std::to_string(mCurrentFrame.mnId));
    PixelAudit(mCurrentFrame,"motion_before");
    // ---------------- first pass: LiDAR-guided first ----------------
    if(haveLidarGuidedPrior)
    {
        nLidarReturned=matcher.SearchByLidarProjection(
            mCurrentFrame,
            mLastFrame,
            mvLastLidarP3D,
            mvLastLidarValid,
            RcurLast,
            tcurLast,
            35.0f,
            1,
            70,
            0.78f,
            &lidarStats);
    }

    captureLidarSeeds();
    nLidarAccepted=(int)lidarSeededMapPoints.size();

    // Normal ORB projection matching now fills the still-unmatched features.
    nVisualRaw=matcher.SearchByProjection(
        mCurrentFrame,
        mLastFrame,
        th,
        bMono);

    // SearchByProjection skips occupied current keypoints, but it can still
    // reuse a LiDAR-seeded MapPoint at another current keypoint. Remove that
    // rare duplicate and keep the LiDAR-seeded association.
    nVisualDuplicateRemoved=removeVisualDuplicatesOfLidarSeeds();

    nmatches=countAssigned();
    nVisualAccepted=std::max(0,nmatches-nLidarAccepted);
    nTempReturned=searchTempLidarDepthOnly(); // B2_TEMP_V1: map associations have priority

    // Preserve the original fallback idea, but temporary metric 3D->2D
    // constraints now also count as usable pose constraints.
    // with a wider visual window. B2 ordering is kept in the retry.
    if(nmatches+nTempReturned<20) // B2_TEMP_V1
    {
        usedFallback=true;

        Verbose::PrintMess(
            "Not enough matches, wider window search!!",
            Verbose::VERBOSITY_NORMAL);

        fill(mCurrentFrame.mvpMapPoints.begin(),
             mCurrentFrame.mvpMapPoints.end(),
             static_cast<MapPoint*>(NULL));

        lidarStats=ORBmatcher::LidarGuidedMatchStats();
        nLidarReturned=0;
        nVisualRaw=0;
        nVisualDuplicateRemoved=0;
        nTempReturned=0;
        mvTempLidarFeatureIdx.clear();
        mvTempLidarPw.clear();
        mvTempLidarOutlier.clear();

        if(haveLidarGuidedPrior)
        {
            nLidarReturned=matcher.SearchByLidarProjection(
                mCurrentFrame,
                mLastFrame,
                mvLastLidarP3D,
                mvLastLidarValid,
                RcurLast,
                tcurLast,
                35.0f,
                1,
                70,
                0.78f,
                &lidarStats);
        }

        captureLidarSeeds();
        nLidarAccepted=(int)lidarSeededMapPoints.size();

        nVisualRaw=matcher.SearchByProjection(
            mCurrentFrame,
            mLastFrame,
            2*th,
            bMono);

        nVisualDuplicateRemoved=removeVisualDuplicatesOfLidarSeeds();

        nmatches=countAssigned();
        nVisualAccepted=std::max(0,nmatches-nLidarAccepted);
        nTempReturned=searchTempLidarDepthOnly(); // B2_TEMP_V1

        Verbose::PrintMess(
            "Matches with wider search: " + to_string(nmatches),
            Verbose::VERBOSITY_NORMAL);
    }

    if(nmatches+nTempReturned<20) // B2_TEMP_V1
    {
        Verbose::PrintMess("Not enough pose constraints!!", Verbose::VERBOSITY_NORMAL);
        if (mSensor == System::IMU_MONOCULAR ||
            mSensor == System::IMU_STEREO ||
            mSensor == System::IMU_RGBD)
            return true;
        else
            return false;
    }

    PixelAudit(mCurrentFrame,"motion_matched");
    // B2_TEMP_V1: FAST-LIO remains the prediction source, while both
    // persistent MapPoint observations and depth-only temporary LiDAR Pw->ORB
    // observations contribute reprojection edges to the same 6DoF pose.
    Optimizer::PoseOptimization(
        &mCurrentFrame,
        &mvTempLidarFeatureIdx,
        &mvTempLidarPw,
        &mvTempLidarOutlier);

    PixelAudit(mCurrentFrame,"motion_optimized");
    int nTempOptIn=0,nTempOptOut=0;
    if(!mvTempLidarFeatureIdx.empty())
    {
        std::vector<int> keepIdx;
        std::vector<cv::Point3f> keepPw;
        keepIdx.reserve(mvTempLidarFeatureIdx.size());
        keepPw.reserve(mvTempLidarPw.size());

        const size_t nt=std::min(mvTempLidarFeatureIdx.size(),mvTempLidarPw.size());
        for(size_t ti=0;ti<nt;++ti)
        {
            const bool bad=(ti<mvTempLidarOutlier.size() && mvTempLidarOutlier[ti]);
            if(bad)
            {
                ++nTempOptOut;
                continue;
            }
            ++nTempOptIn;
            keepIdx.push_back(mvTempLidarFeatureIdx[ti]);
            keepPw.push_back(mvTempLidarPw[ti]);
        }
        mvTempLidarFeatureIdx.swap(keepIdx);
        mvTempLidarPw.swap(keepPw);
        mvTempLidarOutlier.assign(mvTempLidarFeatureIdx.size(),0);
    }

    int nmatchesMap = 0;
    for(int i =0; i<mCurrentFrame.N; i++)
    {
        if(mCurrentFrame.mvpMapPoints[i])
        {
            if(mCurrentFrame.mvbOutlier[i])
            {
                MapPoint* pMP = mCurrentFrame.mvpMapPoints[i];

                mCurrentFrame.mvpMapPoints[i]=static_cast<MapPoint*>(NULL);
                mCurrentFrame.mvbOutlier[i]=false;
                if(i < mCurrentFrame.Nleft){
                    pMP->mbTrackInView = false;
                }
                else{
                    pMP->mbTrackInViewR = false;
                }
                pMP->mnLastFrameSeen = mCurrentFrame.mnId;
                nmatches--;
            }
            else if(mCurrentFrame.mvpMapPoints[i]->Observations()>0)
                nmatchesMap++;
        }
    }

    if(mbOnlyTracking)
    {
        mbVO = nmatchesMap<10;
        return (nmatches+nTempOptIn)>20; // B2_TEMP_V1
    }

    if (mSensor == System::IMU_MONOCULAR ||
        mSensor == System::IMU_STEREO ||
        mSensor == System::IMU_RGBD)
        return true;
    else
        return (nmatchesMap+nTempOptIn)>=10; // B2_TEMP_V1: pose support, not map observations
}


void Tracking::ExportLviPointTracks(const std::vector<unsigned char>& sources,bool predictionOnly)
{
    LviVisualTrackPacket &pkt = mLviVisualTracks;
    pkt.tracking_frame_id = static_cast<uint64_t>(mCurrentFrame.mnId);
    pkt.image_timestamp = mCurrentFrame.mTimeStamp;
    pkt.has_local_tracking = true;
    if(mpAtlas && mpAtlas->GetCurrentMap())
    {
        pkt.map_id = mpAtlas->GetCurrentMap()->GetId();
        pkt.map_change_index = mpAtlas->GetCurrentMap()->GetMapChangeIndex();
    }
    const int n = std::min(mCurrentFrame.N,
                    static_cast<int>(mCurrentFrame.mvpMapPoints.size()));
    // LVI_M1C2_TIME_POSE_V1: snapshot ONLY the optimized ORB pose at the
    // same Tracking timestamp and in the same Atlas frame as point_world.
    if(!predictionOnly && mCurrentFrame.isSet())
    {
        const Sophus::SE3f Twc = mCurrentFrame.GetPose().inverse();
        const Eigen::Vector3f p = Twc.translation();
        Eigen::Quaternionf q(Twc.rotationMatrix());
        q.normalize();
        if(p.allFinite() && q.coeffs().allFinite())
        {
            pkt.orb_camera_pose_valid=true;
            pkt.orb_cam_x=p.x(); pkt.orb_cam_y=p.y(); pkt.orb_cam_z=p.z();
            pkt.orb_cam_qx=q.x(); pkt.orb_cam_qy=q.y();
            pkt.orb_cam_qz=q.z(); pkt.orb_cam_qw=q.w();
        }
    }
    pkt.tracks.reserve(static_cast<size_t>(n));
    std::unordered_set<uint64_t> seen_ids;
    for(int i=0;i<n;++i)
    {
        MapPoint* mp=mCurrentFrame.mvpMapPoints[i];
        if(!mp || mp->isBad() || mp->Observations()<=0 ||
           i>=static_cast<int>(mCurrentFrame.mvKeysUn.size()) ||
           i>=mCurrentFrame.mDescriptors.rows) continue;
        const Eigen::Vector3f pw=mp->GetWorldPos();
        const cv::KeyPoint &kp=mCurrentFrame.mvKeysUn[i];
        if(!pw.allFinite() || !std::isfinite(kp.pt.x) ||
           !std::isfinite(kp.pt.y)) continue;
        const uint64_t mp_id=static_cast<uint64_t>(mp->mnId);
        if(!seen_ids.insert(mp_id).second) continue;
        LviVisualTrack o;
        o.map_point_id=mp_id;
        o.px=pw.x(); o.py=pw.y(); o.pz=pw.z();
        o.u=kp.pt.x; o.v=kp.pt.y;
        o.orb_feature_index=static_cast<uint32_t>(i);
        o.octave=static_cast<uint8_t>(std::max(0,std::min(255,kp.octave)));
        o.source=predictionOnly ? LviProjectionCandidate :
            (i<static_cast<int>(sources.size()) ? sources[i] : 0);
        o.orb_opt_inlier=!predictionOnly &&
            (i>=static_cast<int>(mCurrentFrame.mvbOutlier.size()) || !mCurrentFrame.mvbOutlier[i]);
        o.lidar_origin=mp->mbFromLidar;
        o.obs_count=static_cast<uint32_t>(std::max(0,mp->Observations()));
        o.sigma_px=(kp.octave>=0 &&
            kp.octave<static_cast<int>(mCurrentFrame.mvLevelSigma2.size()))
            ? std::sqrt(std::max(1e-6f,mCurrentFrame.mvLevelSigma2[kp.octave])) : 1.0f;
        o.hamming=65535;
        const cv::Mat dmp=mp->GetDescriptor();
        const cv::Mat df=mCurrentFrame.mDescriptors.row(i);
        if(!dmp.empty() && !df.empty())
            o.hamming=static_cast<uint16_t>(ORBmatcher::DescriptorDistance(dmp,df));
        pkt.tracks.push_back(o);
    }
}

static bool LviPosteriorInlier(GeometricCamera* camera,const Sophus::SE3f& Tcw,
                               const Eigen::Vector3f& world,const cv::KeyPoint& key,float variance)
{
    const Eigen::Vector3f local=Tcw*world;
    if(!local.allFinite() || local.z()<=0.f)return false;
    const Eigen::Vector2f error=camera->project(local)-Eigen::Vector2f(key.pt.x,key.pt.y);
    return error.squaredNorm()<=5.991f*variance;
}

bool Tracking::TrackLioProjection(Map* map)
{
    // The point packet also carries line observations from the parallel frontend.
    if(!HasLioProjectionPreview() || mCurrentFrame.N==0){
        ExportLviPointTracks({},true);
        return false;
    }

    mCurrentFrame.SetPose(mC2C5ACurTwc.inverse());
    CheckReplacedInLastFrame();
    UpdateLocalMap();
    PendingProjection pending{map,mCurrentFrame.mTimeStamp,map->GetMapChangeIndex(),
                              mCurrentFrame.mnId,mCurrentFrame.mpCamera,{},{}};
    SearchLocalPoints(&pending.visible);
    ExportLviPointTracks({},true);
    for(const auto& track:mLviVisualTracks.tracks){
        const auto i=track.orb_feature_index;
        pending.matches.push_back({mCurrentFrame.mvpMapPoints[i],mCurrentFrame.mvKeysUn[i],
                                   track.sigma_px*track.sigma_px});
    }
    if(std::getenv("LVI_POINT_FUNNEL_AUDIT"))
        std::cout<<"[ORB-PROJECTION-MATCHES] frame="<<mCurrentFrame.mnId
                 <<" candidates="<<pending.matches.size()<<" visible="<<pending.visible.size()<<std::endl;
    pendingProjections_.push_back(std::move(pending));
    while(pendingProjections_.size()>32)pendingProjections_.pop_front();

    // Initialized map and current projection are available. The ESIKF decides
    // whether the observations support a visual state update.
    mState=OK;
    mCurrentFrame.mpReferenceKF=mpReferenceKF;
    mLastFrame=Frame(mCurrentFrame);
    return true;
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
            if(match.point->isBad() ||
               !LviPosteriorInlier(it->camera,Tcw,match.point->GetWorldPos(),match.key,match.variance))continue;
            match.point->IncreaseFound();
            ++found;
        }
        if(std::getenv("LVI_POINT_FUNNEL_AUDIT"))
            std::cout<<"[ORB-POSTERIOR-CHECK] frame="<<it->frame<<" matched="<<it->matches.size()
                     <<" confirmed="<<found<<std::endl;
        it=pendingProjections_.erase(it);
    }
}

bool Tracking::TrackLocalMap()
{
    const bool lidarDepthMapMode =
        (mSensor==System::MONOCULAR &&
         mbCurrentFrameHasLidarInput &&
         mpLocalMapper &&
         mpLocalMapper->mbLidarDepthOnlyMapping);


    mTrackedFr++;
    UpdateLocalMap();

    PixelAudit(mCurrentFrame,"local_before");
    // D2A8_ASSOC_GEOMETRY_DIAG
    // Snapshot feature->MapPoint associations before local-map projection search.
    // Diagnostic only: this does not change any association.
    std::vector<MapPoint*> d2a8BeforeSearch;
    if(lidarDepthMapMode)
        d2a8BeforeSearch = mCurrentFrame.mvpMapPoints;

    SearchLocalPoints();
    // Source label after SearchLocalPoints:
    // 0=unknown/none, 1=pre-existing, 2=new local-search match, 3=replaced.
    std::vector<unsigned char> d2a8AssocSource;
    if(lidarDepthMapMode)
    {
        d2a8AssocSource.assign(mCurrentFrame.mvpMapPoints.size(), 0);
        const size_t d2a8N =
            std::min(d2a8BeforeSearch.size(), mCurrentFrame.mvpMapPoints.size());

        for(size_t d2a8i=0; d2a8i<d2a8N; ++d2a8i)
        {
            MapPoint* d2a8Now = mCurrentFrame.mvpMapPoints[d2a8i];
            MapPoint* d2a8Old = d2a8BeforeSearch[d2a8i];

            if(!d2a8Now)
                continue;
            if(d2a8Now == d2a8Old)
                d2a8AssocSource[d2a8i] = 1;
            else if(!d2a8Old)
                d2a8AssocSource[d2a8i] = 2;
            else
                d2a8AssocSource[d2a8i] = 3;
        }
    }

    PixelAudit(mCurrentFrame,"local_matched");
    // Optional read-only audit for rectified stereo+IMU: count visual point
    // correspondences before optimization and before any new KF points exist.
    const char* stereoOptAuditPath = std::getenv("ORB_STEREO_OPT_AUDIT");
    const bool stereoOptAudit = stereoOptAuditPath && stereoOptAuditPath[0] &&
        mSensor==System::IMU_STEREO && mCurrentFrame.Nleft==-1 && !mCurrentFrame.mpCamera2;
    std::vector<int> stereoOptInput;
    std::set<unsigned long> stereoOptUniqueInput;
    int stereoOptInputStereo=0;
    const char* stereoOptKind="PoseOptimization";
    if(stereoOptAudit) {
        for(int i=0;i<mCurrentFrame.N;++i) if(mCurrentFrame.mvpMapPoints[i]) {
            stereoOptInput.push_back(i);
            stereoOptUniqueInput.insert(mCurrentFrame.mvpMapPoints[i]->mnId);
            if(mCurrentFrame.mvuRight[i]>=0)++stereoOptInputStereo;
        }
    }
    int inliers = -1;
    if (!mpAtlas->isImuInitialized())
        Optimizer::PoseOptimization(
            &mCurrentFrame,&mvTempLidarFeatureIdx,&mvTempLidarPw,&mvTempLidarOutlier); // B2_TEMP_V1
    else
    {
        if(mCurrentFrame.mnId<=mnLastRelocFrameId+mnFramesToResetIMU)
        {
            Verbose::PrintMess("TLM: PoseOptimization ", Verbose::VERBOSITY_DEBUG);
            Optimizer::PoseOptimization(
                &mCurrentFrame,&mvTempLidarFeatureIdx,&mvTempLidarPw,&mvTempLidarOutlier); // B2_TEMP_V1
        }
        else
        {
            if(!mbMapUpdated)
            {
                Verbose::PrintMess("TLM: PoseInertialOptimizationLastFrame ", Verbose::VERBOSITY_DEBUG);
                stereoOptKind="PoseInertialOptimizationLastFrame";
                inliers = Optimizer::PoseInertialOptimizationLastFrame(&mCurrentFrame);
            }
            else
            {
                Verbose::PrintMess("TLM: PoseInertialOptimizationLastKeyFrame ", Verbose::VERBOSITY_DEBUG);
                stereoOptKind="PoseInertialOptimizationLastKeyFrame";
                inliers = Optimizer::PoseInertialOptimizationLastKeyFrame(&mCurrentFrame);
            }
        }
    }

    PixelAudit(mCurrentFrame,"local_optimized");
    if(lidarDepthMapMode)ExportLviPointTracks(d2a8AssocSource,false);

    // B2_TEMP_V2: final TEMP support must be measured AFTER the second
    // PoseOptimization, not from the first-stage [LIDAR-TEMP-B2] opt_in count.
    // If LocalMap claimed the same current ORB with a persistent MapPoint, the
    // optimizer intentionally skipped the TEMP edge and we count it separately.
    mnLidarTransientPostInliers = 0;
    mnLidarTransientPostOutliers = 0;
    mnLidarTransientClaimedByMap = 0;
    if(lidarDepthMapMode)
    {
        const size_t nt = std::min(mvTempLidarFeatureIdx.size(), mvTempLidarPw.size());
        for(size_t ti=0; ti<nt; ++ti)
        {
            const int idx = mvTempLidarFeatureIdx[ti];
            if(idx<0 || idx>=(int)mCurrentFrame.mvpMapPoints.size())
                continue;

            if(mCurrentFrame.mvpMapPoints[idx])
            {
                ++mnLidarTransientClaimedByMap;
                continue;
            }

            const bool bad =
                (ti<mvTempLidarOutlier.size() && mvTempLidarOutlier[ti]);
            if(bad) ++mnLidarTransientPostOutliers;
            else    ++mnLidarTransientPostInliers;
        }
    }

    mnMatchesInliers = 0;
    for(int i=0; i<mCurrentFrame.N; ++i)
    {
        if(mCurrentFrame.mvpMapPoints[i])
        {
            if(!mCurrentFrame.mvbOutlier[i])
            {
                mCurrentFrame.mvpMapPoints[i]->IncreaseFound();
                if(!mbOnlyTracking)
                {
                    if(mCurrentFrame.mvpMapPoints[i]->Observations()>0)
                        mnMatchesInliers++;
                }
                else
                    mnMatchesInliers++;
            }
            else if(mSensor==System::STEREO)
                mCurrentFrame.mvpMapPoints[i] = static_cast<MapPoint*>(NULL);
        }
    }

    if(stereoOptAudit) {
        int accepted=0,acceptedStereo=0;
        std::set<unsigned long> uniqueAccepted;
        for(const int i:stereoOptInput) {
            if(mCurrentFrame.mvpMapPoints[i] && !mCurrentFrame.mvbOutlier[i]) {
                ++accepted;
                if(mCurrentFrame.mvuRight[i]>=0)++acceptedStereo;
                uniqueAccepted.insert(mCurrentFrame.mvpMapPoints[i]->mnId);
            }
        }
        static std::ofstream audit;
        if(!audit.is_open()) {
            audit.open(stereoOptAuditPath,std::ios::out|std::ios::trunc);
            if(!audit)throw std::runtime_error("Cannot open ORB_STEREO_OPT_AUDIT");
            audit<<"stamp_ns,orb_frame_id,map_id,optimizer,input_points,input_unique_points,input_mono,input_stereo,final_inlier_points,final_unique_inliers,final_mono_inliers,final_stereo_inliers,rejected_points,map_inliers,optimizer_return,imu_initialized,nleft\n";
        }
        audit<<std::llround(mCurrentFrame.mTimeStamp*1e9)<<','<<mCurrentFrame.mnId<<','
             <<mpAtlas->GetCurrentMap()->GetId()<<','<<stereoOptKind<<','
             <<stereoOptInput.size()<<','<<stereoOptUniqueInput.size()<<','
             <<stereoOptInput.size()-stereoOptInputStereo<<','<<stereoOptInputStereo<<','
             <<accepted<<','<<uniqueAccepted.size()<<','<<accepted-acceptedStereo<<','<<acceptedStereo<<','
             <<stereoOptInput.size()-accepted<<','<<mnMatchesInliers<<','<<inliers<<','
             <<mpAtlas->isImuInitialized()<<','<<mCurrentFrame.Nleft<<'\n';
        if((mCurrentFrame.mnId%32)==0)audit.flush();
    }

    mpLocalMapper->mnMatchesInliers=mnMatchesInliers;

    // JOINT_LIDAR_MAP_TRACKING_V1:
    // Persistent MapPoints and one-frame LiDAR 3D->2D constraints are two
    // NORMAL, parallel frontend measurement sources. Transient does not mean
    // fallback: it participates in the support computation on every frame.
    const int nLidarTransientEval =
        mnLidarTransientPostInliers + mnLidarTransientPostOutliers;
    mLidarTransientInlierRatio =
        (nLidarTransientEval>0) ?
        (double)mnLidarTransientPostInliers/(double)nLidarTransientEval : 0.0;

    mnJointTrackingSupport =
        mnMatchesInliers + mnLidarTransientPostInliers;
    mMapSupportRatio =
        (mnJointTrackingSupport>0) ?
        (double)mnMatchesInliers/(double)mnJointTrackingSupport : 0.0;

    // JOINT_LIDAR_MAP_TRACKING_V2:
    // Final tracking support is now genuinely joint. Persistent MapPoints can
    // still carry tracking by themselves, but when transient LiDAR constraints
    // are present they contribute to the SAME support pool instead of needing
    // to independently reach 30 inliers.
    //
    // Examples:
    //   map=40, lidar=0                 -> supported by map alone
    //   map=27, lidar=19, ratio=0.90   -> joint=46 -> supported
    //   map=18, lidar=17, ratio=1.00   -> joint=35 -> insufficient
    const bool mapSupportStrong = (mnMatchesInliers>=30);
    const bool jointMixedSupportStrong =
        lidarDepthMapMode &&
        mnLidarTransientPostInliers>0 &&
        mnJointTrackingSupport>=45 &&
        mLidarTransientInlierRatio>=0.75;

    mbJointTrackingSupported =
        lidarDepthMapMode && (mapSupportStrong || jointMixedSupportStrong);

    if(!lidarDepthMapMode && mCurrentFrame.mnId<mnLastRelocFrameId+mMaxFrames && mnMatchesInliers<50)
    {

        return false;
    }

    // JOINT_LIDAR_MAP_TRACKING_V1:
    // LiDAR map mode uses ONE normal success criterion regardless of whether
    // the previous state was OK or RECENTLY_LOST. RECENTLY_LOST is no longer
    // a separate TEMP-rescue mode.
    if(lidarDepthMapMode)
    {
        if(mbJointTrackingSupported)
        {

            return true;
        }

        return false;
    }

    if((mnMatchesInliers>10)&&(mState==RECENTLY_LOST))
    {

        return true;
    }

    if (mSensor == System::IMU_MONOCULAR)
    {
        if((mnMatchesInliers<15 && mpAtlas->isImuInitialized()) ||
           (mnMatchesInliers<50 && !mpAtlas->isImuInitialized()))
        {

            return false;
        }

        return true;
    }
    else if (mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD)
    {
        if(mnMatchesInliers<15)
        {

            return false;
        }

        return true;
    }
    else
    {
        if(mnMatchesInliers<30)
        {

            return false;
        }

        return true;
    }
}

bool Tracking::NeedNewKeyFrame()
{
    if((mSensor == System::IMU_MONOCULAR || mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD) && !mpAtlas->GetCurrentMap()->isImuInitialized())
    {
        if (mSensor == System::IMU_MONOCULAR && (mCurrentFrame.mTimeStamp-mpLastKeyFrame->mTimeStamp)>=0.25)
            return true;
        else if ((mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD) && (mCurrentFrame.mTimeStamp-mpLastKeyFrame->mTimeStamp)>=0.25)
            return true;
        else
            return false;
    }

    if(mbOnlyTracking)
        return false;

    // If Local Mapping is freezed by a Loop Closure do not insert keyframes
    if(mpLocalMapper->isStopped() || mpLocalMapper->stopRequested()) {
        /*if(mSensor == System::MONOCULAR)
        {
            std::cout << "NeedNewKeyFrame: localmap stopped" << std::endl;
        }*/
        return false;
    }

    const int nKFs = mpAtlas->KeyFramesInMap();

    // Do not insert keyframes if not enough frames have passed from last relocalisation
    if(mCurrentFrame.mnId<mnLastRelocFrameId+mMaxFrames && nKFs>mMaxFrames)
    {
        return false;
    }

    // Tracked MapPoints in the reference keyframe
    int nMinObs = 3;
    if(nKFs<=2)
        nMinObs=2;
    int nRefMatches = mpReferenceKF->TrackedMapPoints(nMinObs);

    // Local Mapping accept keyframes?
    bool bLocalMappingIdle = mpLocalMapper->AcceptKeyFrames();

    // D1 bootstrap: C1 starts with one LiDAR-seeded KF. Do not require
    // monocular parallax or >=2-KF observations to create the second KF.
    if(mSensor==System::MONOCULAR &&
       mbCurrentFrameHasLidarInput &&
       mpLocalMapper->mbLidarDepthOnlyMapping &&
       nKFs==1)
    {
        int lidarValid=0;
        int lidarNewCandidates=0;

        size_t n=mCurrentFrame.mvKeysUn.size();
        n=std::min(n,mvLidarValid.size());
        n=std::min(n,mvLidarDepth.size());
        n=std::min(n,mvLidarPw.size());
        n=std::min(n,mCurrentFrame.mvpMapPoints.size());

        for(size_t i=0;i<n;++i)
        {
            if(!mvLidarValid[i]) continue;
            const float z=mvLidarDepth[i];
            const cv::Point3f &Pw=mvLidarPw[i];

            if(!std::isfinite(z)||z<0.30f||z>30.0f) continue;
            if(!std::isfinite(Pw.x)||!std::isfinite(Pw.y)||!std::isfinite(Pw.z)) continue;

            ++lidarValid;
            MapPoint* pMP=mCurrentFrame.mvpMapPoints[i];
            const bool outlier=(i<mCurrentFrame.mvbOutlier.size() && mCurrentFrame.mvbOutlier[i]);
            if(!outlier && (!pMP || pMP->isBad() || pMP->Observations()<1))
                ++lidarNewCandidates;
        }

        const unsigned long frameGap=
            (mCurrentFrame.mnId>=mnLastKeyFrameId) ?
            (mCurrentFrame.mnId-mnLastKeyFrameId) : 0UL;

        const bool mapperReady=bLocalMappingIdle && !mpLocalMapper->IsInitializing();
        const bool bootstrapReady=
            mapperReady &&
            mState==OK &&
            frameGap>=3 &&
            mnMatchesInliers>=30 &&
            lidarValid>=100;

        cout << "[LIDAR-KF-BOOTSTRAP]"
             << " frame=" << mCurrentFrame.mnId
             << " last_kf_frame=" << mnLastKeyFrameId
             << " frame_gap=" << frameGap
             << " inliers=" << mnMatchesInliers
             << " lidar_valid=" << lidarValid
             << " lidar_new=" << lidarNewCandidates
             << " mapper_ready=" << (mapperReady?1:0)
             << " create=" << (bootstrapReady?1:0)
             << endl;

        if(bootstrapReady)
            return true;

        return false;
}

    // D2B0: LiDAR map mode owns keyframe scheduling after bootstrap.
    if(mSensor==System::MONOCULAR &&
       mbCurrentFrameHasLidarInput &&
       mpLocalMapper->mbLidarDepthOnlyMapping &&
       nKFs>=2)
    {
        int lidarValid=0;
        int lidarNewCandidates=0;

        size_t n=mCurrentFrame.mvKeysUn.size();
        n=std::min(n,mvLidarValid.size());
        n=std::min(n,mvLidarDepth.size());
        n=std::min(n,mvLidarPw.size());
        n=std::min(n,mCurrentFrame.mvpMapPoints.size());

        for(size_t i=0;i<n;++i)
        {
            if(!mvLidarValid[i]) continue;
            const float z=mvLidarDepth[i];
            const cv::Point3f &Pw=mvLidarPw[i];
            if(!std::isfinite(z)||z<0.30f||z>30.0f) continue;
            if(!std::isfinite(Pw.x)||!std::isfinite(Pw.y)||!std::isfinite(Pw.z)) continue;

            ++lidarValid;
            MapPoint* pMP=mCurrentFrame.mvpMapPoints[i];
            const bool outlier=(i<mCurrentFrame.mvbOutlier.size() && mCurrentFrame.mvbOutlier[i]);
            if(!outlier && (!pMP || pMP->isBad() || pMP->Observations()<1))
                ++lidarNewCandidates;
        }

        const unsigned long frameGap=(mCurrentFrame.mnId>=mnLastKeyFrameId) ?
            (mCurrentFrame.mnId-mnLastKeyFrameId) : 0UL;

        const bool mapperReady=bLocalMappingIdle && !mpLocalMapper->IsInitializing();
        const bool jointHealthy =
            (mState==OK && mbJointTrackingSupported && lidarValid>=100);

        // Normal map maintenance. Low persistent-map support does NOT mean the
        // tracker is lost; it means the long-term map needs replenishment.
        const bool mapCoverageLow = (mnMatchesInliers<30);

        const bool regularInsert =
            mapperReady && jointHealthy && !mapCoverageLow &&
            frameGap>=5 && lidarNewCandidates>=80;

        const bool mapReplenish =
            mapperReady && jointHealthy && mapCoverageLow &&
            frameGap>=3 && lidarNewCandidates>=80;

        const bool hardRefresh =
            mapperReady && jointHealthy && frameGap>=15;
        const bool createLidarKF =
            regularInsert || mapReplenish || hardRefresh;


        return createLidarKF;
    }



    // Check how many "close" points are being tracked and how many could be potentially created.
    int nNonTrackedClose = 0;
    int nTrackedClose= 0;

    if(mSensor!=System::MONOCULAR && mSensor!=System::IMU_MONOCULAR)
    {
        int N = (mCurrentFrame.Nleft == -1) ? mCurrentFrame.N : mCurrentFrame.Nleft;
        for(int i =0; i<N; i++)
        {
            if(mCurrentFrame.mvDepth[i]>0 && mCurrentFrame.mvDepth[i]<mThDepth)
            {
                if(mCurrentFrame.mvpMapPoints[i] && !mCurrentFrame.mvbOutlier[i])
                    nTrackedClose++;
                else
                    nNonTrackedClose++;

            }
        }
        //Verbose::PrintMess("[NEEDNEWKF]-> closed points: " + to_string(nTrackedClose) + "; non tracked closed points: " + to_string(nNonTrackedClose), Verbose::VERBOSITY_NORMAL);// Verbose::VERBOSITY_DEBUG);
    }

    bool bNeedToInsertClose;
    bNeedToInsertClose = (nTrackedClose<100) && (nNonTrackedClose>70);

    // Thresholds
    float thRefRatio = 0.75f;
    if(nKFs<2)
        thRefRatio = 0.4f;

    /*int nClosedPoints = nTrackedClose + nNonTrackedClose;
    const int thStereoClosedPoints = 15;
    if(nClosedPoints < thStereoClosedPoints && (mSensor==System::STEREO || mSensor==System::IMU_STEREO))
    {
        //Pseudo-monocular, there are not enough close points to be confident about the stereo observations.
        thRefRatio = 0.9f;
    }*/

    if(mSensor==System::MONOCULAR)
        thRefRatio = 0.9f;

    if(mpCamera2) thRefRatio = 0.75f;

    if(mSensor==System::IMU_MONOCULAR)
    {
        if(mnMatchesInliers>350) // Points tracked from the local map
            thRefRatio = 0.75f;
        else
            thRefRatio = 0.90f;
    }

    // Condition 1a: More than "MaxFrames" have passed from last keyframe insertion
    const bool c1a = mCurrentFrame.mnId>=mnLastKeyFrameId+mMaxFrames;
    // Condition 1b: More than "MinFrames" have passed and Local Mapping is idle
    const bool c1b = ((mCurrentFrame.mnId>=mnLastKeyFrameId+mMinFrames) && bLocalMappingIdle); //mpLocalMapper->KeyframesInQueue() < 2);
    //Condition 1c: tracking is weak
    const bool c1c = mSensor!=System::MONOCULAR && mSensor!=System::IMU_MONOCULAR && mSensor!=System::IMU_STEREO && mSensor!=System::IMU_RGBD && (mnMatchesInliers<nRefMatches*0.25 || bNeedToInsertClose) ;
    // Condition 2: Few tracked points compared to reference keyframe. Lots of visual odometry compared to map matches.
    const bool c2 = (((mnMatchesInliers<nRefMatches*thRefRatio || bNeedToInsertClose)) && mnMatchesInliers>15);

    //std::cout << "NeedNewKF: c1a=" << c1a << "; c1b=" << c1b << "; c1c=" << c1c << "; c2=" << c2 << std::endl;
    // Temporal condition for Inertial cases
    bool c3 = false;
    if(mpLastKeyFrame)
    {
        if (mSensor==System::IMU_MONOCULAR)
        {
            if ((mCurrentFrame.mTimeStamp-mpLastKeyFrame->mTimeStamp)>=0.5)
                c3 = true;
        }
        else if (mSensor==System::IMU_STEREO || mSensor == System::IMU_RGBD)
        {
            if ((mCurrentFrame.mTimeStamp-mpLastKeyFrame->mTimeStamp)>=0.5)
                c3 = true;
        }
    }

    bool c4 = false;
    if ((((mnMatchesInliers<75) && (mnMatchesInliers>15)) || mState==RECENTLY_LOST) && (mSensor == System::IMU_MONOCULAR)) // MODIFICATION_2, originally ((((mnMatchesInliers<75) && (mnMatchesInliers>15)) || mState==RECENTLY_LOST) && ((mSensor == System::IMU_MONOCULAR)))
        c4=true;
    else
        c4=false;

    if(((c1a||c1b||c1c) && c2)||c3 ||c4)
    {
        // If the mapping accepts keyframes, insert keyframe.
        // Otherwise send a signal to interrupt BA
        if(bLocalMappingIdle || mpLocalMapper->IsInitializing())
        {
            return true;
        }
        else
        {
            mpLocalMapper->InterruptBA();
            if(mSensor!=System::MONOCULAR  && mSensor!=System::IMU_MONOCULAR)
            {
                if(mpLocalMapper->KeyframesInQueue()<3)
                    return true;
                else
                    return false;
            }
            else
            {
                //std::cout << "NeedNewKeyFrame: localmap is busy" << std::endl;
                return false;
            }
        }
    }
    else
        return false;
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

bool Tracking::AdaptiveLviKeyframesEnabled() const
{
    const char* option=std::getenv("LVI_ADAPTIVE_KF");
    const bool disabled=option && option[0]=='0' && option[1]=='\0';
    return !disabled && mSensor==System::MONOCULAR &&
           mbCurrentFrameHasLidarInput && mpLocalMapper &&
           mpLocalMapper->mbLidarDepthOnlyMapping && LviEsikfOwnsPose() &&
           LviV9FlagIsOne("LVI_C2C5B_FAST_TRACK") &&
           LviV9FlagIsOne("LVI_C2C5B2B_DELAYED_COMMIT");
}

void Tracking::LogAdaptiveKf(const char* event,const AdaptiveKfDecision& d,
    uint64_t seq,const char* reason,bool accepted,int newSeeds,int posteriorHistory,
    int untrackedClose,int trackedClose,long long keyframeId) const
{
    // Single Tracking thread writes this log, including delayed-result events.
    static std::ofstream csv=[](){
        std::ofstream f;
        if(const char* path=std::getenv("LVI_ADAPTIVE_KF_TRACE")){
            f.open(path,std::ios::trunc);
            if(f)f<<"event,frame_id,stamp_ns,seq,map_id,last_kf_id,last_kf_frame,last_kf_stamp_ns,elapsed_s,phase,matched_history,reference_history,match_ratio,tracked_close,unassociated_orb,close_depth_m,weak_trigger,close_probe,regular_trigger,bootstrap_trigger,decision,reason,trigger_reason,new_depth_seeds,posterior_history,true_untracked_close,posterior_tracked_close,kf_id\n";
        }
        return f;
    }();
    if(csv){
        const auto& p=AdaptiveKfParameters();
        const auto& in=d.input;
        csv<<std::setprecision(17)<<event<<','<<d.frame<<','<<std::llround(d.stamp*1e9)
           <<','<<seq<<','<<d.mapId<<','<<d.lastKfId<<','<<d.lastKfFrame<<','
           <<std::llround(d.lastKfStamp*1e9)<<','<<in.elapsedSeconds<<','
           <<(in.bootstrap?"bootstrap":"regular")<<','<<in.matchedHistory<<','
           <<in.referenceHistory<<','
           <<(in.referenceHistory>0?double(in.matchedHistory)/in.referenceHistory:-1.0)
           <<','<<in.trackedClose<<','<<in.unassociatedOrb<<','<<p.closeDepthMeters
           <<','<<d.result.weak<<','<<d.result.closeProbe<<','<<d.result.regular
           <<','<<d.result.bootstrap<<','<<accepted<<','<<reason<<','<<d.result.reason
           <<','<<newSeeds<<','<<posteriorHistory<<','<<untrackedClose<<','
           <<trackedClose<<','<<keyframeId<<'\n';
        csv.flush();
    }
    if(std::string(event)=="commit")
        std::cout<<"[LVI-ADAPTIVE-KF-CREATED] kf="<<keyframeId
                 <<" frame="<<d.frame<<" stamp="<<std::setprecision(17)<<d.stamp
                 <<" trigger="<<d.result.reason<<" elapsed_s="<<d.input.elapsedSeconds
                 <<" history="<<posteriorHistory<<" seeds="<<newSeeds
                 <<" true_untracked_close="<<untrackedClose<<std::endl;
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
    in.frameReady=map && mpLastKeyFrame && mpLastKeyFrame->GetMap()==map &&
                  !mpLastKeyFrame->isBad() && mCurrentFrame.isSet() &&
                  mCurrentFrame.N>=50 && HasLioProjectionPreview();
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
    if(!mpLastKeyFrame)d.result.reason="no_seed_keyframe";
    if(mbOnlyTracking)d.result.reason="only_tracking";
    mAdaptiveKfDecision=d;
    LogAdaptiveKf("decision",d,0,d.result.reason,d.result.due);
    return d.result.due;
}

bool Tracking::CaptureC2C5B2B(uint64_t seq,double stamp)
{
    const bool adaptive=AdaptiveLviKeyframesEnabled();
    if(mbC2C5B2BPending || mState!=OK || !mpLastKeyFrame ||
       !mCurrentFrame.isSet() || !mpAtlas->GetCurrentMap() ||
       std::abs(mCurrentFrame.mTimeStamp-stamp)>0.000001 ||
       mCurrentFrame.N<50 || mCurrentFrame.mnId<=mnLastKeyFrameId)
        return false;
    if(adaptive && (!mAdaptiveKfDecision.result.due ||
       mAdaptiveKfDecision.frame!=mCurrentFrame.mnId ||
       std::abs(mAdaptiveKfDecision.stamp-stamp)>0.000001))
        return false;
    mC2C5B2BFrame=mCurrentFrame;
    if(LviGuidedDepth::enabled())mC2C5B2BFrame.imgLeft=mImGray.clone();
    mC2C5B2BSeq=seq;mC2C5B2BStamp=stamp;
    mpC2C5B2BMap=mpAtlas->GetCurrentMap();
    mbC2C5B2BPending=true;
    mbC2C5B2BAdaptive=adaptive;
    if(adaptive){
        mC2C5B2BDecision=mAdaptiveKfDecision;
        mpAdaptiveKfAttemptMap=mpC2C5B2BMap;
        mAdaptiveKfLastAttemptStamp=stamp;
        LogAdaptiveKf("capture",mC2C5B2BDecision,seq,"depth_requested",true);
    }
    return true;
}

void Tracking::DropC2C5B2B(const char* reason){
    if(mbC2C5B2BPending && mbC2C5B2BAdaptive)
        LogAdaptiveKf("drop",mC2C5B2BDecision,mC2C5B2BSeq,reason,false);
    mbC2C5B2BPending=false;mpC2C5B2BMap=nullptr;mbC2C5B2BAdaptive=false;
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
    for(size_t i=0;i<n && (adaptive || seeds.size()<180);++i){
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
        if(seeds.size()>=180)continue;
        C2C5B2BSeed s;s.featureIndex=i;s.world=pw;
        if(LviBaExport::requested()){
            s.baDepthValid=true;s.baZ=z;s.baMode=stereo?80:mode;s.baNeighbors=neighbors;s.baSigmaZ=stereoSigma;
            s.baNearest=nearest;s.baSpan=span;
        }
        seeds.push_back(s);
    }
    if(adaptive){
        const auto& trigger=mC2C5B2BDecision.result;
        const bool pureCloseProbe=trigger.closeProbe && !trigger.regular &&
                                  !trigger.bootstrap && !trigger.weak;
        if(pureCloseProbe && !LviAdaptiveKfCloseSupport(posteriorTrackedClose,trueUntrackedClose)){
            LogAdaptiveKf("depth_check",mC2C5B2BDecision,seq,"close_replenishment_not_confirmed",false,
                          seeds.size(),posteriorHistory,trueUntrackedClose,posteriorTrackedClose);
            DropC2C5B2B("close_replenishment_not_confirmed");return false;
        }
        if(!LviAdaptiveKfCommitSupport(posteriorHistory,seeds.size())){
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

void Tracking::CreateNewKeyFrame()
{
    // LVI_V9_AUTH_POSE_BIRTH_20261022: no fallback to ORB-optimized pose.
    const bool __v9_birth=LviV9BirthFromAuthoritativePose();
    if(__v9_birth && (!LviV9FlagIsOne("LVI_M0_USE_LIO") ||
        !LviV9FlagIsOne("LVI_M0_HOLD_KF") ||
        !mbLioPoseCurrent ||
        mLioRwcCurrent.empty() || mLioTwcCurrent.empty() ||
        (mLioPoseModeCurrent!=1 && mLioPoseModeCurrent!=2) ||
        !mCurrentFrame.isSet())) {
        std::cout << "[LVI-V9-BIRTH] stage=kf gate=NO_AUTHORITATIVE_IMAGE_POSE"
                  << " frame=" << mCurrentFrame.mnId << std::endl;
        return;
    }
    const Sophus::SE3f __v9_Twc=__v9_birth ? mCurrentFrame.GetPose().inverse()
                                                  : Sophus::SE3f();
    int __v9_created=0,__v9_rejected=0;
    float __v9_max_delta=0.0f;

    // D2A1_KF_TIME_DIAG

    // D2A scope repair: function-scope dedup pool so every LiDAR-KF branch can use it.
    std::vector<MapPoint*> lidarDedupPool=mpAtlas->GetCurrentMap()->GetAllMapPoints();

    if(mpLocalMapper->IsInitializing() && !mpAtlas->isImuInitialized())
        return;

    if(!mpLocalMapper->SetNotStop(true))
        return;

    // D2A7_KF_OUTLIER_GUARD
    // PoseOptimization outlier flags describe a bad Frame<->MapPoint association.
    // KeyFrame(Frame&) copies mCurrentFrame.mvpMapPoints but does NOT carry
    // mvbOutlier, so remove those bad associations before the KeyFrame is built.
    // Keep mvbOutlier=true: this KF conservatively does not immediately reseed
    // the same feature as a fresh LiDAR MapPoint.
    const bool __d2a7_lidar_kf_mode =
        (mSensor==System::MONOCULAR &&
         mbCurrentFrameHasLidarInput &&
         mpLocalMapper->mbLidarDepthOnlyMapping);

    int __d2a7_outlier_flags = 0;
    int __d2a7_assoc_cleared = 0;
    int __d2a7_lidar_assoc_cleared = 0;
    int __d2a7_visual_assoc_cleared = 0;
    int __d2a7_null_outlier = 0;

    if(__d2a7_lidar_kf_mode)
    {
        const size_t __d2a7_n =
            std::min(mCurrentFrame.mvpMapPoints.size(),
                     mCurrentFrame.mvbOutlier.size());

        for(size_t __d2a7_i=0; __d2a7_i<__d2a7_n; ++__d2a7_i)
        {
            if(!mCurrentFrame.mvbOutlier[__d2a7_i])
                continue;

            ++__d2a7_outlier_flags;
            MapPoint* __d2a7_pMP = mCurrentFrame.mvpMapPoints[__d2a7_i];

            if(__d2a7_pMP)
            {
                if(__d2a7_pMP->mbFromLidar)
                    ++__d2a7_lidar_assoc_cleared;
                else
                    ++__d2a7_visual_assoc_cleared;

                mCurrentFrame.mvpMapPoints[__d2a7_i] =
                    static_cast<MapPoint*>(NULL);
                ++__d2a7_assoc_cleared;
            }
            else
            {
                ++__d2a7_null_outlier;
            }
        }

        std::cout << "[LIDAR-KF-OUTLIER-GUARD]"
                  << " frame=" << mCurrentFrame.mnId
                  << " outlier_flags=" << __d2a7_outlier_flags
                  << " assoc_cleared=" << __d2a7_assoc_cleared
                  << " lidar_assoc_cleared=" << __d2a7_lidar_assoc_cleared
                  << " visual_assoc_cleared=" << __d2a7_visual_assoc_cleared
                  << " null_outlier=" << __d2a7_null_outlier
                  << " policy=drop_before_keyframe_keep_outlier_flag"
                  << std::endl;
    }

    KeyFrame* pKF = new KeyFrame(mCurrentFrame,mpAtlas->GetCurrentMap(),mpKeyFrameDB);

    

if(mpAtlas->isImuInitialized()) //  || mpLocalMapper->IsInitializing())
        pKF->bImu = true;

    pKF->SetNewBias(mCurrentFrame.mImuBias);
    mpReferenceKF = pKF;
    mCurrentFrame.mpReferenceKF = pKF;

    if(mpLastKeyFrame)
    {
        pKF->mPrevKF = mpLastKeyFrame;
        mpLastKeyFrame->mNextKF = pKF;
    }
    else
        Verbose::PrintMess("No last KF in KF creation!!", Verbose::VERBOSITY_NORMAL);

    // Reset preintegration from last KF (Create new object)
    if (mSensor == System::IMU_MONOCULAR || mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD)
    {
        mpImuPreintegratedFromLastKF = new IMU::Preintegrated(pKF->GetImuBias(),pKF->mImuCalib);
    }

    if(mSensor!=System::MONOCULAR && mSensor != System::IMU_MONOCULAR) // TODO check if incluide imu_stereo
    {
        mCurrentFrame.UpdatePoseMatrices();
        // cout << "create new MPs" << endl;
        // We sort points by the measured depth by the stereo/RGBD sensor.
        // We create all those MapPoints whose depth < mThDepth.
        // If there are less than 100 close points we create the 100 closest.
        int maxPoint = 100;
        if(mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD)
            maxPoint = 100;

        vector<pair<float,int> > vDepthIdx;
        int N = (mCurrentFrame.Nleft != -1) ? mCurrentFrame.Nleft : mCurrentFrame.N;
        vDepthIdx.reserve(mCurrentFrame.N);
        for(int i=0; i<N; i++)
        {
            float z = mCurrentFrame.mvDepth[i];
            if(z>0)
            {
                vDepthIdx.push_back(make_pair(z,i));
            }
        }

        if(!vDepthIdx.empty())
        {
            sort(vDepthIdx.begin(),vDepthIdx.end());

            int nPoints = 0;
            for(size_t j=0; j<vDepthIdx.size();j++)
            {
                int i = vDepthIdx[j].second;

                bool bCreateNew = false;

                MapPoint* pMP = mCurrentFrame.mvpMapPoints[i];
                if(!pMP)
                    bCreateNew = true;
                else if(pMP->Observations()<1)
                {
                    bCreateNew = true;
                    mCurrentFrame.mvpMapPoints[i] = static_cast<MapPoint*>(NULL);
                }

                if(bCreateNew)
                {
                    Eigen::Vector3f x3D;

                    if(mCurrentFrame.Nleft == -1){
                        mCurrentFrame.UnprojectStereo(i, x3D);
                    }
                    else{
                        x3D = mCurrentFrame.UnprojectStereoFishEye(i);
                    }

                    MapPoint* pNewMP = new MapPoint(x3D,pKF,mpAtlas->GetCurrentMap());
                    pNewMP->AddObservation(pKF,i);

                    //Check if it is a stereo observation in order to not
                    //duplicate mappoints
                    if(mCurrentFrame.Nleft != -1 && mCurrentFrame.mvLeftToRightMatch[i] >= 0){
                        mCurrentFrame.mvpMapPoints[mCurrentFrame.Nleft + mCurrentFrame.mvLeftToRightMatch[i]]=pNewMP;
                        pNewMP->AddObservation(pKF,mCurrentFrame.Nleft + mCurrentFrame.mvLeftToRightMatch[i]);
                        pKF->AddMapPoint(pNewMP,mCurrentFrame.Nleft + mCurrentFrame.mvLeftToRightMatch[i]);
                    }

                    pKF->AddMapPoint(pNewMP,i);
                    pNewMP->ComputeDistinctiveDescriptors();
                    pNewMP->UpdateNormalAndDepth();
                    mpAtlas->AddMapPoint(pNewMP);
            lidarDedupPool.push_back(pNewMP);

                    mCurrentFrame.mvpMapPoints[i]=pNewMP;
                    nPoints++;
                }
                else
                {
                    nPoints++;
                }

                if(vDepthIdx[j].first>mThDepth && nPoints>maxPoint)
                {
                    break;
                }
            }
            //Verbose::PrintMess("new mps for stereo KF: " + to_string(nPoints), Verbose::VERBOSITY_NORMAL);
        }
    }


    if(mSensor==System::MONOCULAR &&
           mbCurrentFrameHasLidarInput &&
           mpLocalMapper->mbLidarDepthOnlyMapping)
        {
            Map* pMap=mpAtlas->GetCurrentMap();
int lidarValid=0;
            int existing=0;
            int created=0;
            int rejectedOutlier=0;
        int reusedDuplicate=0;
        int suppressedSameKF=0;

            size_t n=mCurrentFrame.mvKeysUn.size();
            n=std::min(n,mvLidarValid.size());
            n=std::min(n,mvLidarDepth.size());
            n=std::min(n,mvLidarPw.size());
            n=std::min(n,mCurrentFrame.mvpMapPoints.size());

            for(size_t i=0;i<n;++i)
            {
                if(!mvLidarValid[i]) continue;

                const float z=mvLidarDepth[i];
                const cv::Point3f &Pw=mvLidarPw[i];
                if(!std::isfinite(z)||z<0.30f||z>30.0f) continue;
                if(!std::isfinite(Pw.x)||!std::isfinite(Pw.y)||!std::isfinite(Pw.z)) continue;

                ++lidarValid;

                const bool outlier=(i<mCurrentFrame.mvbOutlier.size() && mCurrentFrame.mvbOutlier[i]);
                MapPoint* pOld=mCurrentFrame.mvpMapPoints[i];

                // D2A7: outlier must win over "existing".
                // Otherwise an optimizer-rejected association can bypass the guard.
                if(outlier)
                {
                    ++rejectedOutlier;
                    continue;
                }

                if(pOld && !pOld->isBad() && pOld->Observations()>0)
                {
                    ++existing;
                    continue;
                }

                Eigen::Vector3f worldPos(Pw.x,Pw.y,Pw.z);
                if(__v9_birth) {
                    Eigen::Vector3f candidate;
                    float deltaM=0.0f;
                    if(!LviV9BackprojectBirth(__v9_Twc,mvLidarP3D,i,worldPos,candidate,deltaM)) {
                        ++__v9_rejected;
                        continue;
                    }
                    worldPos=candidate;
                    __v9_max_delta=std::max(__v9_max_delta,deltaM);
                }

            // D2A: reuse an existing LiDAR MapPoint only when BOTH the
            // metric position and ORB descriptor agree.
            MapPoint* pDup=nullptr;
            const float maxD2=0.08f*0.08f;
            float bestDupD2=maxD2;
            int bestHam=51;
            const cv::Mat curDesc=mCurrentFrame.mDescriptors.row((int)i);

            for(MapPoint* pCand : lidarDedupPool)
            {
                if(!pCand || pCand->isBad() || !pCand->mbFromLidar)
                    continue;

                const Eigen::Vector3f q=pCand->GetWorldPos();
                const float d2=(q-worldPos).squaredNorm();
                if(d2>maxD2)
                    continue;

                const cv::Mat candDesc=pCand->GetDescriptor();
                if(candDesc.empty() || curDesc.empty())
                    continue;

                const int ham=ORBmatcher::DescriptorDistance(curDesc,candDesc);
                if(ham<=50 && (ham<bestHam || (ham==bestHam && d2<bestDupD2)))
                {
                    pDup=pCand;
                    bestHam=ham;
                    bestDupD2=d2;
                }
            }





            if(pDup)
            {
                const int oldIdx=std::get<0>(pDup->GetIndexInKeyFrame(pKF));
                if(oldIdx<0)
                {
                    pDup->AddObservation(pKF,(int)i);
                    pKF->AddMapPoint(pDup,(int)i);
                    mCurrentFrame.mvpMapPoints[i]=pDup;
                    if(i<mCurrentFrame.mvbOutlier.size())
                        mCurrentFrame.mvbOutlier[i]=false;
                    ++reusedDuplicate;
                }
                else
                {
                    ++suppressedSameKF;
                }
                continue;
            }



MapPoint* pNewMP=new MapPoint(worldPos,pKF,pMap);
            pNewMP->mbFromLidar=true;
            // LIDAR_MP_SOURCE_AUDIT_V2

            pNewMP->mnLidarCreatedFrameDiag = mCurrentFrame.mnId + 1;

                pNewMP->AddObservation(pKF,(int)i);
                pKF->AddMapPoint(pNewMP,(int)i);
                pNewMP->ComputeDistinctiveDescriptors();
                pNewMP->UpdateNormalAndDepth();
                mpAtlas->AddMapPoint(pNewMP);

                mCurrentFrame.mvpMapPoints[i]=pNewMP;
                if(i<mCurrentFrame.mvbOutlier.size())
                    mCurrentFrame.mvbOutlier[i]=false;

                ++created;
                if(__v9_birth) ++__v9_created;
            }

            cout << "[LIDAR-DEDUP] frame=" << mCurrentFrame.mnId
             << " pool=" << lidarDedupPool.size()
             << " reused=" << reusedDuplicate
             << " same_kf_suppressed=" << suppressedSameKF
             << " radius_m=0.08 hamming=50" << endl;

    if(__v9_birth)
        std::cout << "[LVI-V9-BIRTH] stage=kf source=lio_eskf_prior"
                  << " frame=" << mCurrentFrame.mnId
                  << " accepted=" << __v9_created << " rejected=" << __v9_rejected
                  << " max_delta_m=" << __v9_max_delta << std::endl;
        }

    mpLocalMapper->InsertKeyFrame(pKF);

    mpLocalMapper->SetNotStop(false);

    mnLastKeyFrameId = mCurrentFrame.mnId;
    mpLastKeyFrame = pKF;


}

void Tracking::SearchLocalPoints(std::vector<MapPoint*>* pendingVisible)
{
    for(vector<MapPoint*>::iterator vit=mCurrentFrame.mvpMapPoints.begin(), vend=mCurrentFrame.mvpMapPoints.end(); vit!=vend; vit++)
    {
        MapPoint* pMP = *vit;
        if(pMP)
        {
            if(pMP->isBad())
                *vit = static_cast<MapPoint*>(NULL);
            else
            {
                pMP->IncreaseVisible();
                pMP->mnLastFrameSeen = mCurrentFrame.mnId;
                pMP->mbTrackInView = false;
                pMP->mbTrackInViewR = false;
            }
        }
    }

    int nToMatch=0;

    // LIDAR_LIO_SEARCH_CENTER_V1
    // Use the LIO prediction for search centers while pose optimization
    // starts from the current visually refined estimate.
    bool lidarLioProjReady=false;
    Eigen::Matrix3f lidarRcw=Eigen::Matrix3f::Identity();
    Eigen::Vector3f lidarTcw=Eigen::Vector3f::Zero();
    Eigen::Vector3f lidarOw=Eigen::Vector3f::Zero();

    if(HasLioProjectionPreview())
    {
        const auto Tcw=mC2C5ACurTwc.inverse();
        lidarRcw=Tcw.rotationMatrix();
        lidarTcw=Tcw.translation();
        lidarOw=mC2C5ACurTwc.translation();
        lidarLioProjReady=true;
    }
    else if(mbLioPoseCurrent && mLioPoseModeCurrent>0 &&
       !mLioRwcCurrent.empty() && !mLioTwcCurrent.empty())
    {
        cv::Mat Rwc64,twc64;
        mLioRwcCurrent.convertTo(Rwc64,CV_64F);
        mLioTwcCurrent.convertTo(twc64,CV_64F);
        twc64=twc64.reshape(1,3);

        if(Rwc64.rows==3 && Rwc64.cols==3 && twc64.total()==3)
        {
            Eigen::Matrix3f Rwc;
            for(int r=0;r<3;++r)
            {
                for(int c=0;c<3;++c)
                    Rwc(r,c)=static_cast<float>(Rwc64.at<double>(r,c));
                lidarOw(r)=static_cast<float>(twc64.at<double>(r,0));
            }
            lidarRcw=Rwc.transpose();
            lidarTcw=-lidarRcw*lidarOw;
            lidarLioProjReady=true;
        }
    }

    int lidarLioTry=0, lidarLioIn=0, lidarLioFallback=0;

    auto projectLidarMpWithLio =
        [&](MapPoint* pMP, const float viewingCosLimit)->bool
    {
        pMP->mbTrackInView=false;
        pMP->mTrackProjX=-1.0f;
        pMP->mTrackProjY=-1.0f;

        const Eigen::Vector3f P=pMP->GetWorldPos();
        const Eigen::Vector3f Pc=lidarRcw*P+lidarTcw;
        const float PcZ=Pc(2);
        if(PcZ<=0.0f)
            return false;

        const Eigen::Vector2f uv=mCurrentFrame.mpCamera->project(Pc);
        if(uv(0)<mCurrentFrame.mnMinX || uv(0)>mCurrentFrame.mnMaxX ||
           uv(1)<mCurrentFrame.mnMinY || uv(1)>mCurrentFrame.mnMaxY)
            return false;

        const Eigen::Vector3f PO=P-lidarOw;
        const float dist=PO.norm();
        if(dist<=1e-6f)
            return false;

        const float minDistance=pMP->GetMinDistanceInvariance();
        const float maxDistance=pMP->GetMaxDistanceInvariance();
        if(dist<minDistance || dist>maxDistance)
            return false;

        const Eigen::Vector3f Pn=pMP->GetNormal();
        const float viewCos=PO.dot(Pn)/dist;
        if(viewCos<viewingCosLimit)
            return false;

        const int pred=pMP->PredictScale(dist,&mCurrentFrame);
        const float invz=1.0f/PcZ;

        pMP->mbTrackInView=true;
        pMP->mTrackProjX=uv(0);
        pMP->mTrackProjY=uv(1);
        pMP->mTrackProjXR=uv(0)-mCurrentFrame.mbf*invz;
        pMP->mTrackDepth=Pc.norm();
        pMP->mnTrackScaleLevel=pred;
        pMP->mTrackViewCos=viewCos;
        return true;
    };

    for(vector<MapPoint*>::iterator vit=mvpLocalMapPoints.begin(), vend=mvpLocalMapPoints.end(); vit!=vend; vit++)
    {
        MapPoint* pMP = *vit;

        if(pMP->mnLastFrameSeen == mCurrentFrame.mnId)
        {
            continue;
        }

        if(pMP->isBad()) continue;


        bool inFrustumNow=false;
        const bool useLioSearchCenter=
            (pMP->mbFromLidar &&
             lidarLioProjReady &&
             mCurrentFrame.Nleft==-1 &&
             mpLocalMapper &&
             mpLocalMapper->mbLidarDepthOnlyMapping);

        if(useLioSearchCenter)
        {
            ++lidarLioTry;
            inFrustumNow=projectLidarMpWithLio(pMP,0.5f);
            if(inFrustumNow)
                ++lidarLioIn;
        }
        else
        {
            if(pMP->mbFromLidar)
                ++lidarLioFallback;
            inFrustumNow=mCurrentFrame.isInFrustum(pMP,0.5);
        }

        if(inFrustumNow)
        {
            if(pendingVisible)pendingVisible->push_back(pMP);
            else pMP->IncreaseVisible();
            nToMatch++;


        }

        if(pMP->mbTrackInView)
            mCurrentFrame.mmProjectPoints[pMP->mnId] =
                cv::Point2f(pMP->mTrackProjX, pMP->mTrackProjY);
    }



    if(nToMatch>0)
    {
        ORBmatcher matcher(0.8);
        int th = 1;
        if(mSensor==System::RGBD || mSensor==System::IMU_RGBD) th=3;

        if(mpAtlas->isImuInitialized())
        {
            if(mpAtlas->GetCurrentMap()->GetIniertialBA2()) th=2;
            else th=6;
        }
        else if(!mpAtlas->isImuInitialized() &&
                (mSensor==System::IMU_MONOCULAR ||
                 mSensor==System::IMU_STEREO ||
                 mSensor==System::IMU_RGBD))
            th=10;

        if(mCurrentFrame.mnId<mnLastRelocFrameId+2) th=5;
        if(mState==LOST || mState==RECENTLY_LOST)
        {
            const bool lidarRecoverySearch =
                (mSensor==System::MONOCULAR &&
                 mbCurrentFrameHasLidarInput &&
                 mpLocalMapper &&
                 mpLocalMapper->mbLidarDepthOnlyMapping);

            th = lidarRecoverySearch ? 4 : 15;
        }

        matcher.SearchByProjection(
                mCurrentFrame, mvpLocalMapPoints, pendingVisible ? 1.f : th,
                mpLocalMapper->mbFarPoints, mpLocalMapper->mThFarPoints);
    }


}

void Tracking::UpdateLocalMap()
{
    // This is for visualization
    mpAtlas->SetReferenceMapPoints(mvpLocalMapPoints);

    // Update
    UpdateLocalKeyFrames();
    UpdateLocalPoints();
}

void Tracking::UpdateLocalPoints()
{
    mvpLocalMapPoints.clear();

    int count_pts = 0;

    for(vector<KeyFrame*>::const_reverse_iterator itKF=mvpLocalKeyFrames.rbegin(), itEndKF=mvpLocalKeyFrames.rend(); itKF!=itEndKF; ++itKF)
    {
        KeyFrame* pKF = *itKF;
        const vector<MapPoint*> vpMPs = pKF->GetMapPointMatches();

        for(vector<MapPoint*>::const_iterator itMP=vpMPs.begin(), itEndMP=vpMPs.end(); itMP!=itEndMP; itMP++)
        {

            MapPoint* pMP = *itMP;
            if(!pMP)
                continue;
            if(pMP->mnTrackReferenceForFrame==mCurrentFrame.mnId)
                continue;
            if(!pMP->isBad())
            {
                count_pts++;
                mvpLocalMapPoints.push_back(pMP);
                pMP->mnTrackReferenceForFrame=mCurrentFrame.mnId;
            }
        }
    }
}


void Tracking::UpdateLocalKeyFrames()
{
    // Each map point vote for the keyframes in which it has been observed
    map<KeyFrame*,int> keyframeCounter;
    const bool projecting=LviEsikfOwnsPose() && HasLioProjectionPreview();
    if(!projecting && (!mpAtlas->isImuInitialized() || mCurrentFrame.mnId<mnLastRelocFrameId+2))
    {
        for(int i=0; i<mCurrentFrame.N; i++)
        {
            MapPoint* pMP = mCurrentFrame.mvpMapPoints[i];
            if(pMP)
            {
                if(!pMP->isBad())
                {
                    const map<KeyFrame*,tuple<int,int>> observations = pMP->GetObservations();
                    for(map<KeyFrame*,tuple<int,int>>::const_iterator it=observations.begin(), itend=observations.end(); it!=itend; it++)
                        keyframeCounter[it->first]++;
                }
                else
                {
                    mCurrentFrame.mvpMapPoints[i]=NULL;
                }
            }
        }
    }
    else
    {
        for(int i=0; i<mLastFrame.N; i++)
        {
            // Using lastframe since current frame has not matches yet
            if(mLastFrame.mvpMapPoints[i])
            {
                MapPoint* pMP = mLastFrame.mvpMapPoints[i];
                if(!pMP)
                    continue;
                if(!pMP->isBad())
                {
                    const map<KeyFrame*,tuple<int,int>> observations = pMP->GetObservations();
                    for(map<KeyFrame*,tuple<int,int>>::const_iterator it=observations.begin(), itend=observations.end(); it!=itend; it++)
                        keyframeCounter[it->first]++;
                }
                else
                {
                    // MODIFICATION
                    mLastFrame.mvpMapPoints[i]=NULL;
                }
            }
        }
    }


    int max=0;
    KeyFrame* pKFmax= static_cast<KeyFrame*>(NULL);

    mvpLocalKeyFrames.clear();
    mvpLocalKeyFrames.reserve(3*keyframeCounter.size());

    // All keyframes that observe a map point are included in the local map. Also check which keyframe shares most points
    for(map<KeyFrame*,int>::const_iterator it=keyframeCounter.begin(), itEnd=keyframeCounter.end(); it!=itEnd; it++)
    {
        KeyFrame* pKF = it->first;

        if(pKF->isBad())
            continue;

        if(it->second>max)
        {
            max=it->second;
            pKFmax=pKF;
        }

        mvpLocalKeyFrames.push_back(pKF);
        pKF->mnTrackReferenceForFrame = mCurrentFrame.mnId;
    }

    // Include also some not-already-included keyframes that are neighbors to already-included keyframes
    for(vector<KeyFrame*>::const_iterator itKF=mvpLocalKeyFrames.begin(), itEndKF=mvpLocalKeyFrames.end(); itKF!=itEndKF; itKF++)
    {
        // Limit the number of keyframes
        if(mvpLocalKeyFrames.size()>80) // 80
            break;

        KeyFrame* pKF = *itKF;

        const vector<KeyFrame*> vNeighs = pKF->GetBestCovisibilityKeyFrames(10);


        for(vector<KeyFrame*>::const_iterator itNeighKF=vNeighs.begin(), itEndNeighKF=vNeighs.end(); itNeighKF!=itEndNeighKF; itNeighKF++)
        {
            KeyFrame* pNeighKF = *itNeighKF;
            if(!pNeighKF->isBad())
            {
                if(pNeighKF->mnTrackReferenceForFrame!=mCurrentFrame.mnId)
                {
                    mvpLocalKeyFrames.push_back(pNeighKF);
                    pNeighKF->mnTrackReferenceForFrame=mCurrentFrame.mnId;
                    break;
                }
            }
        }

        const set<KeyFrame*> spChilds = pKF->GetChilds();
        for(set<KeyFrame*>::const_iterator sit=spChilds.begin(), send=spChilds.end(); sit!=send; sit++)
        {
            KeyFrame* pChildKF = *sit;
            if(!pChildKF->isBad())
            {
                if(pChildKF->mnTrackReferenceForFrame!=mCurrentFrame.mnId)
                {
                    mvpLocalKeyFrames.push_back(pChildKF);
                    pChildKF->mnTrackReferenceForFrame=mCurrentFrame.mnId;
                    break;
                }
            }
        }

        KeyFrame* pParent = pKF->GetParent();
        if(pParent)
        {
            if(pParent->mnTrackReferenceForFrame!=mCurrentFrame.mnId)
            {
                mvpLocalKeyFrames.push_back(pParent);
                pParent->mnTrackReferenceForFrame=mCurrentFrame.mnId;
                break;
            }
        }
    }

    // D2A6_LIDAR_TEMPORAL_LOCAL_KF
    // LiDAR-depth-only monocular mapping has metric 3D points, but UpdateLocalKeyFrames()
    // originally depends mainly on current visual observation votes. When tracking weakens,
    // the voted local-KF set can collapse abruptly even though recent KFs still contain
    // useful LiDAR MapPoints. Keep a small temporal backbone of recent KFs as a fallback.
    //
    // This does NOT replace covisibility voting and does NOT add all historical KFs.
    // It only adds up to 4 recent temporal KFs that are not already in the local set.
    if(mSensor == System::MONOCULAR &&
       mpLocalMapper &&
       mpLocalMapper->mbLidarDepthOnlyMapping &&
       mvpLocalKeyFrames.size()<80)
    {
        const size_t nBeforeLidarTemporal = mvpLocalKeyFrames.size();
        int nLidarTemporalAdded = 0;

        // D2A6_1_LIDAR_TEMPORAL_SEED_FIX
        // For plain MONOCULAR, Frame::mpLastKeyFrame is not the reliable chain head.
        // Tracking::mpLastKeyFrame is updated by CreateNewKeyFrame() for this mode.
        KeyFrame* tempKeyFrame = mpLastKeyFrame;
        const long long nLidarTemporalSeedId =
            tempKeyFrame ? static_cast<long long>(tempKeyFrame->mnId) : -1LL;
        const int NdLidar = 4;
        int nLidarTemporalChainSeen = 0;

        for(int i=0; i<NdLidar && tempKeyFrame; ++i)
        {
            ++nLidarTemporalChainSeen;
            KeyFrame* pThisKF = tempKeyFrame;
            tempKeyFrame = tempKeyFrame->mPrevKF;  // always advance, even if already included

            if(pThisKF->isBad())
                continue;

            if(pThisKF->mnTrackReferenceForFrame == mCurrentFrame.mnId)
                continue;

            if(mvpLocalKeyFrames.size()>=80)
                break;

            mvpLocalKeyFrames.push_back(pThisKF);
            pThisKF->mnTrackReferenceForFrame = mCurrentFrame.mnId;
            ++nLidarTemporalAdded;
        }

        if(nLidarTemporalAdded>0 || nBeforeLidarTemporal<4)
        {
            cout << "[LIDAR-TEMP-KF]"
                 << " frame=" << mCurrentFrame.mnId
                 << " before=" << nBeforeLidarTemporal
                 << " added=" << nLidarTemporalAdded
                 << " after=" << mvpLocalKeyFrames.size()
                 << " target_recent=" << NdLidar
                 << " seed_kf=" << nLidarTemporalSeedId
                 << " chain_seen=" << nLidarTemporalChainSeen
                 << endl;
        }
    }

    // Add 10 last temporal KFs (mainly for IMU)
    if((mSensor == System::IMU_MONOCULAR || mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD) &&mvpLocalKeyFrames.size()<80)
    {
        KeyFrame* tempKeyFrame = mCurrentFrame.mpLastKeyFrame;

        const int Nd = 20;
        for(int i=0; i<Nd; i++){
            if (!tempKeyFrame)
                break;
            if(tempKeyFrame->mnTrackReferenceForFrame!=mCurrentFrame.mnId)
            {
                mvpLocalKeyFrames.push_back(tempKeyFrame);
                tempKeyFrame->mnTrackReferenceForFrame=mCurrentFrame.mnId;
                tempKeyFrame=tempKeyFrame->mPrevKF;
            }
        }
    }

    if(pKFmax)
    {
        mpReferenceKF = pKFmax;
        mCurrentFrame.mpReferenceKF = mpReferenceKF;
    }
}

bool Tracking::Relocalization()
{
    Verbose::PrintMess("Starting relocalization", Verbose::VERBOSITY_NORMAL);
    // Compute Bag of Words Vector
    mCurrentFrame.ComputeBoW();

    // Relocalization is performed when tracking is lost
    // Track Lost: Query KeyFrame Database for keyframe candidates for relocalisation
    vector<KeyFrame*> vpCandidateKFs = mpKeyFrameDB->DetectRelocalizationCandidates(&mCurrentFrame, mpAtlas->GetCurrentMap());

    if(vpCandidateKFs.empty()) {
        Verbose::PrintMess("There are not candidates", Verbose::VERBOSITY_NORMAL);
        return false;
    }

    const int nKFs = vpCandidateKFs.size();

    // We perform first an ORB matching with each candidate
    // If enough matches are found we setup a PnP solver
    ORBmatcher matcher(0.75,true);

    vector<MLPnPsolver*> vpMLPnPsolvers;
    vpMLPnPsolvers.resize(nKFs);

    vector<vector<MapPoint*> > vvpMapPointMatches;
    vvpMapPointMatches.resize(nKFs);

    vector<bool> vbDiscarded;
    vbDiscarded.resize(nKFs);

    int nCandidates=0;

    for(int i=0; i<nKFs; i++)
    {
        KeyFrame* pKF = vpCandidateKFs[i];
        if(pKF->isBad())
            vbDiscarded[i] = true;
        else
        {
            int nmatches = matcher.SearchByBoW(pKF,mCurrentFrame,vvpMapPointMatches[i]);
            if(nmatches<15)
            {
                vbDiscarded[i] = true;
                continue;
            }
            else
            {
                MLPnPsolver* pSolver = new MLPnPsolver(mCurrentFrame,vvpMapPointMatches[i]);
                pSolver->SetRansacParameters(0.99,10,300,6,0.5,5.991);  //This solver needs at least 6 points
                vpMLPnPsolvers[i] = pSolver;
                nCandidates++;
            }
        }
    }

    // Alternatively perform some iterations of P4P RANSAC
    // Until we found a camera pose supported by enough inliers
    bool bMatch = false;
    ORBmatcher matcher2(0.9,true);

    while(nCandidates>0 && !bMatch)
    {
        for(int i=0; i<nKFs; i++)
        {
            if(vbDiscarded[i])
                continue;

            // Perform 5 Ransac Iterations
            vector<bool> vbInliers;
            int nInliers;
            bool bNoMore;

            MLPnPsolver* pSolver = vpMLPnPsolvers[i];
            Eigen::Matrix4f eigTcw;
            bool bTcw = pSolver->iterate(5,bNoMore,vbInliers,nInliers, eigTcw);

            // If Ransac reachs max. iterations discard keyframe
            if(bNoMore)
            {
                vbDiscarded[i]=true;
                nCandidates--;
            }

            // If a Camera Pose is computed, optimize
            if(bTcw)
            {
                Sophus::SE3f Tcw(eigTcw);
                mCurrentFrame.SetPose(Tcw);
                // Tcw.copyTo(mCurrentFrame.mTcw);

                set<MapPoint*> sFound;

                const int np = vbInliers.size();

                for(int j=0; j<np; j++)
                {
                    if(vbInliers[j])
                    {
                        mCurrentFrame.mvpMapPoints[j]=vvpMapPointMatches[i][j];
                        sFound.insert(vvpMapPointMatches[i][j]);
                    }
                    else
                        mCurrentFrame.mvpMapPoints[j]=NULL;
                }

                int nGood = Optimizer::PoseOptimization(&mCurrentFrame);

                if(nGood<10)
                    continue;

                for(int io =0; io<mCurrentFrame.N; io++)
                    if(mCurrentFrame.mvbOutlier[io])
                        mCurrentFrame.mvpMapPoints[io]=static_cast<MapPoint*>(NULL);

                // If few inliers, search by projection in a coarse window and optimize again
                if(nGood<50)
                {
                    int nadditional =matcher2.SearchByProjection(mCurrentFrame,vpCandidateKFs[i],sFound,10,100);

                    if(nadditional+nGood>=50)
                    {
                        nGood = Optimizer::PoseOptimization(&mCurrentFrame);

                        // If many inliers but still not enough, search by projection again in a narrower window
                        // the camera has been already optimized with many points
                        if(nGood>30 && nGood<50)
                        {
                            sFound.clear();
                            for(int ip =0; ip<mCurrentFrame.N; ip++)
                                if(mCurrentFrame.mvpMapPoints[ip])
                                    sFound.insert(mCurrentFrame.mvpMapPoints[ip]);
                            nadditional =matcher2.SearchByProjection(mCurrentFrame,vpCandidateKFs[i],sFound,3,64);

                            // Final optimization
                            if(nGood+nadditional>=50)
                            {
                                nGood = Optimizer::PoseOptimization(&mCurrentFrame);

                                for(int io =0; io<mCurrentFrame.N; io++)
                                    if(mCurrentFrame.mvbOutlier[io])
                                        mCurrentFrame.mvpMapPoints[io]=NULL;
                            }
                        }
                    }
                }


                // If the pose is supported by enough inliers stop ransacs and continue
                if(nGood>=50)
                {
                    bMatch = true;
                    break;
                }
            }
        }
    }

    if(!bMatch)
    {
        return false;
    }
    else
    {
        mnLastRelocFrameId = mCurrentFrame.mnId;
        cout << "Relocalized!!" << endl;
        return true;
    }

}

void Tracking::Reset(bool bLocMap)
{
    DropC2C5B2B("tracking_reset");
    mpAdaptiveKfAttemptMap=nullptr;mAdaptiveKfLastAttemptStamp=-1.0;
    pendingProjections_.clear();
    Verbose::PrintMess("System Reseting", Verbose::VERBOSITY_NORMAL);

    if(mpViewer)
    {
        mpViewer->RequestStop();
        while(!mpViewer->isStopped())
            usleep(3000);
    }

    // Reset Local Mapping
    if (!bLocMap)
    {
        Verbose::PrintMess("Reseting Local Mapper...", Verbose::VERBOSITY_NORMAL);
        mpLocalMapper->RequestReset();
        Verbose::PrintMess("done", Verbose::VERBOSITY_NORMAL);
    }


    // Reset Loop Closing
    Verbose::PrintMess("Reseting Loop Closing...", Verbose::VERBOSITY_NORMAL);
    mpLoopClosing->RequestReset();
    Verbose::PrintMess("done", Verbose::VERBOSITY_NORMAL);

    // Clear BoW Database
    Verbose::PrintMess("Reseting Database...", Verbose::VERBOSITY_NORMAL);
    mpKeyFrameDB->clear();
    Verbose::PrintMess("done", Verbose::VERBOSITY_NORMAL);

    // Clear Map (this erase MapPoints and KeyFrames)
    mpAtlas->clearAtlas();
    mpAtlas->CreateNewMap();
    if (mSensor==System::IMU_STEREO || mSensor == System::IMU_MONOCULAR || mSensor == System::IMU_RGBD)
        mpAtlas->SetInertialSensor();
    mnInitialFrameId = 0;

    KeyFrame::nNextId = 0;
    Frame::nNextId = 0;
    mState = NO_IMAGES_YET;

    mbReadyToInitializate = false;
    mbSetInit=false;

    mlRelativeFramePoses.clear();
    mlpReferences.clear();
    mlFrameTimes.clear();
    mlbLost.clear();
    mCurrentFrame = Frame();
    mnLastRelocFrameId = 0;
    mLastFrame = Frame();
    mpReferenceKF = static_cast<KeyFrame*>(NULL);
    mpLastKeyFrame = static_cast<KeyFrame*>(NULL);
    mvIniMatches.clear();

    if(mpViewer)
        mpViewer->Release();

    Verbose::PrintMess("   End reseting! ", Verbose::VERBOSITY_NORMAL);
}

void Tracking::ResetActiveMap(bool bLocMap)
{
    DropC2C5B2B("active_map_reset");
    mpAdaptiveKfAttemptMap=nullptr;mAdaptiveKfLastAttemptStamp=-1.0;
    pendingProjections_.clear();
    Verbose::PrintMess("Active map Reseting", Verbose::VERBOSITY_NORMAL);
    if(mpViewer)
    {
        mpViewer->RequestStop();
        while(!mpViewer->isStopped())
            usleep(3000);
    }

    Map* pMap = mpAtlas->GetCurrentMap();

    if (!bLocMap)
    {
        Verbose::PrintMess("Reseting Local Mapper...", Verbose::VERBOSITY_VERY_VERBOSE);
        mpLocalMapper->RequestResetActiveMap(pMap);
        Verbose::PrintMess("done", Verbose::VERBOSITY_VERY_VERBOSE);
    }

    // Reset Loop Closing
    Verbose::PrintMess("Reseting Loop Closing...", Verbose::VERBOSITY_NORMAL);
    mpLoopClosing->RequestResetActiveMap(pMap);
    Verbose::PrintMess("done", Verbose::VERBOSITY_NORMAL);

    // Clear BoW Database
    Verbose::PrintMess("Reseting Database", Verbose::VERBOSITY_NORMAL);
    mpKeyFrameDB->clearMap(pMap); // Only clear the active map references
    Verbose::PrintMess("done", Verbose::VERBOSITY_NORMAL);

    // Clear Map (this erase MapPoints and KeyFrames)
    mpAtlas->clearMap();


    //KeyFrame::nNextId = mpAtlas->GetLastInitKFid();
    //Frame::nNextId = mnLastInitFrameId;
    mnLastInitFrameId = Frame::nNextId;
    //mnLastRelocFrameId = mnLastInitFrameId;
    mState = NO_IMAGES_YET; //NOT_INITIALIZED;

    mbReadyToInitializate = false;

    list<bool> lbLost;
    // lbLost.reserve(mlbLost.size());
    unsigned int index = mnFirstFrameId;
    cout << "mnFirstFrameId = " << mnFirstFrameId << endl;
    for(Map* pMap : mpAtlas->GetAllMaps())
    {
        if(pMap->GetAllKeyFrames().size() > 0)
        {
            if(index > pMap->GetLowerKFID())
                index = pMap->GetLowerKFID();
        }
    }

    //cout << "First Frame id: " << index << endl;
    int num_lost = 0;
    cout << "mnInitialFrameId = " << mnInitialFrameId << endl;

    for(list<bool>::iterator ilbL = mlbLost.begin(); ilbL != mlbLost.end(); ilbL++)
    {
        if(index < mnInitialFrameId)
            lbLost.push_back(*ilbL);
        else
        {
            lbLost.push_back(true);
            num_lost += 1;
        }

        index++;
    }
    cout << num_lost << " Frames set to lost" << endl;

    mlbLost = lbLost;

    mnInitialFrameId = mCurrentFrame.mnId;
    mnLastRelocFrameId = mCurrentFrame.mnId;

    mCurrentFrame = Frame();
    mLastFrame = Frame();
    mpReferenceKF = static_cast<KeyFrame*>(NULL);
    mpLastKeyFrame = static_cast<KeyFrame*>(NULL);
    mvIniMatches.clear();

    mbVelocity = false;

    if(mpViewer)
        mpViewer->Release();

    Verbose::PrintMess("   End reseting! ", Verbose::VERBOSITY_NORMAL);
}

vector<MapPoint*> Tracking::GetLocalMapMPS()
{
    return mvpLocalMapPoints;
}

void Tracking::ChangeCalibration(const string &strSettingPath)
{
    cv::FileStorage fSettings(strSettingPath, cv::FileStorage::READ);
    float fx = fSettings["Camera.fx"];
    float fy = fSettings["Camera.fy"];
    float cx = fSettings["Camera.cx"];
    float cy = fSettings["Camera.cy"];

    mK_.setIdentity();
    mK_(0,0) = fx;
    mK_(1,1) = fy;
    mK_(0,2) = cx;
    mK_(1,2) = cy;

    cv::Mat K = cv::Mat::eye(3,3,CV_32F);
    K.at<float>(0,0) = fx;
    K.at<float>(1,1) = fy;
    K.at<float>(0,2) = cx;
    K.at<float>(1,2) = cy;
    K.copyTo(mK);

    cv::Mat DistCoef(4,1,CV_32F);
    DistCoef.at<float>(0) = fSettings["Camera.k1"];
    DistCoef.at<float>(1) = fSettings["Camera.k2"];
    DistCoef.at<float>(2) = fSettings["Camera.p1"];
    DistCoef.at<float>(3) = fSettings["Camera.p2"];
    const float k3 = fSettings["Camera.k3"];
    if(k3!=0)
    {
        DistCoef.resize(5);
        DistCoef.at<float>(4) = k3;
    }
    DistCoef.copyTo(mDistCoef);

    mbf = fSettings["Camera.bf"];

    Frame::mbInitialComputations = true;
}

void Tracking::InformOnlyTracking(const bool &flag)
{
    mbOnlyTracking = flag;
}

void Tracking::UpdateFrameIMU(const float s, const IMU::Bias &b, KeyFrame* pCurrentKeyFrame)
{
    Map * pMap = pCurrentKeyFrame->GetMap();
    unsigned int index = mnFirstFrameId;
    list<ORB_SLAM3::KeyFrame*>::iterator lRit = mlpReferences.begin();
    list<bool>::iterator lbL = mlbLost.begin();
    for(auto lit=mlRelativeFramePoses.begin(),lend=mlRelativeFramePoses.end();lit!=lend;lit++, lRit++, lbL++)
    {
        if(*lbL)
            continue;

        KeyFrame* pKF = *lRit;

        while(pKF->isBad())
        {
            pKF = pKF->GetParent();
        }

        if(pKF->GetMap() == pMap)
        {
            (*lit).translation() *= s;
        }
    }

    mLastBias = b;

    mpLastKeyFrame = pCurrentKeyFrame;

    mLastFrame.SetNewBias(mLastBias);
    mCurrentFrame.SetNewBias(mLastBias);

    while(!mCurrentFrame.imuIsPreintegrated())
    {
        usleep(500);
    }


    if(mLastFrame.mnId == mLastFrame.mpLastKeyFrame->mnFrameId)
    {
        mLastFrame.SetImuPoseVelocity(mLastFrame.mpLastKeyFrame->GetImuRotation(),
                                      mLastFrame.mpLastKeyFrame->GetImuPosition(),
                                      mLastFrame.mpLastKeyFrame->GetVelocity());
    }
    else
    {
        const Eigen::Vector3f Gz(0, 0, -IMU::GRAVITY_VALUE);
        const Eigen::Vector3f twb1 = mLastFrame.mpLastKeyFrame->GetImuPosition();
        const Eigen::Matrix3f Rwb1 = mLastFrame.mpLastKeyFrame->GetImuRotation();
        const Eigen::Vector3f Vwb1 = mLastFrame.mpLastKeyFrame->GetVelocity();
        float t12 = mLastFrame.mpImuPreintegrated->dT;

        mLastFrame.SetImuPoseVelocity(IMU::NormalizeRotation(Rwb1*mLastFrame.mpImuPreintegrated->GetUpdatedDeltaRotation()),
                                      twb1 + Vwb1*t12 + 0.5f*t12*t12*Gz+ Rwb1*mLastFrame.mpImuPreintegrated->GetUpdatedDeltaPosition(),
                                      Vwb1 + Gz*t12 + Rwb1*mLastFrame.mpImuPreintegrated->GetUpdatedDeltaVelocity());
    }

    if (mCurrentFrame.mpImuPreintegrated)
    {
        const Eigen::Vector3f Gz(0, 0, -IMU::GRAVITY_VALUE);

        const Eigen::Vector3f twb1 = mCurrentFrame.mpLastKeyFrame->GetImuPosition();
        const Eigen::Matrix3f Rwb1 = mCurrentFrame.mpLastKeyFrame->GetImuRotation();
        const Eigen::Vector3f Vwb1 = mCurrentFrame.mpLastKeyFrame->GetVelocity();
        float t12 = mCurrentFrame.mpImuPreintegrated->dT;

        mCurrentFrame.SetImuPoseVelocity(IMU::NormalizeRotation(Rwb1*mCurrentFrame.mpImuPreintegrated->GetUpdatedDeltaRotation()),
                                      twb1 + Vwb1*t12 + 0.5f*t12*t12*Gz+ Rwb1*mCurrentFrame.mpImuPreintegrated->GetUpdatedDeltaPosition(),
                                      Vwb1 + Gz*t12 + Rwb1*mCurrentFrame.mpImuPreintegrated->GetUpdatedDeltaVelocity());
    }

    mnFirstImuFrameId = mCurrentFrame.mnId;
}

void Tracking::NewDataset()
{
    mnNumDataset++;
}

int Tracking::GetNumberDataset()
{
    return mnNumDataset;
}

int Tracking::GetMatchesInliers()
{
    return mnMatchesInliers;
}

void Tracking::SaveSubTrajectory(string strNameFile_frames, string strNameFile_kf, string strFolder)
{
    mpSystem->SaveTrajectoryEuRoC(strFolder + strNameFile_frames);
    //mpSystem->SaveKeyFrameTrajectoryEuRoC(strFolder + strNameFile_kf);
}

void Tracking::SaveSubTrajectory(string strNameFile_frames, string strNameFile_kf, Map* pMap)
{
    mpSystem->SaveTrajectoryEuRoC(strNameFile_frames, pMap);
    if(!strNameFile_kf.empty())
        mpSystem->SaveKeyFrameTrajectoryEuRoC(strNameFile_kf, pMap);
}

float Tracking::GetImageScale()
{
    return mImageScale;
}

#ifdef REGISTER_LOOP
void Tracking::RequestStop()
{
    unique_lock<mutex> lock(mMutexStop);
    mbStopRequested = true;
}

bool Tracking::Stop()
{
    unique_lock<mutex> lock(mMutexStop);
    if(mbStopRequested && !mbNotStop)
    {
        mbStopped = true;
        cout << "Tracking STOP" << endl;
        return true;
    }

    return false;
}

bool Tracking::stopRequested()
{
    unique_lock<mutex> lock(mMutexStop);
    return mbStopRequested;
}

bool Tracking::isStopped()
{
    unique_lock<mutex> lock(mMutexStop);
    return mbStopped;
}

void Tracking::Release()
{
    unique_lock<mutex> lock(mMutexStop);
    mbStopped = false;
    mbStopRequested = false;
}
#endif

} //namespace ORB_SLAM
