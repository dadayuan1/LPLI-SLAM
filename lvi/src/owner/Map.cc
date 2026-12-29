// Modified for LVI localization, 2026-12-20. See docs/changes.md.
// 2026-12-29: track live keyframes for the reverse line index.
#include "JointMap.h"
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


#include "Map.h"
#include "LviLocalMappingLines.h"
#include <stdexcept>
#include "LviKfTiming.h"

#include<mutex>
#include<fstream>
#include<cstdlib>
#include<iomanip>

namespace ORB_SLAM3
{

namespace {
bool lineMapAuditEnabled(){
    return std::getenv("LVI_LINE_STAGE_CSV") || std::getenv("LVI_LINE_CREATED_CSV");
}

void auditLineMap(const char* stage,uint64_t map,long long kf,double stamp,
                  const std::vector<LviMapLineView>& before,const std::vector<LviMapLineView>& after){
    if(kf<0)return;
    static std::mutex mu;std::lock_guard<std::mutex> lock(mu);
    std::map<uint64_t,size_t> old,now;size_t old1=0,now1=0,created=0,removed=0,promoted=0,observed=0;
    for(const auto& p:before){old[p.id]=p.observationCount;old1+=p.observationCount==1;}
    const auto stamp_ns=std::llround(stamp*1e9);
    if(const char* path=std::getenv("LVI_LINE_CREATED_CSV")){
        static std::ofstream lines(path,std::ios::trunc);
        static bool header=false;
        if(!header){
            lines<<"kf,stamp_ns,map,stage,line_id,ax,ay,az,bx,by,bz\n"<<std::setprecision(17);
            header=true;
        }
        for(const auto& line:after){
            if(old.count(line.id))continue;
            lines<<kf<<','<<stamp_ns<<','<<map<<','<<stage<<','<<line.id;
            for(double value:line.a)lines<<','<<value;
            for(double value:line.b)lines<<','<<value;
            lines<<'\n';
        }
        lines.flush();
    }
    const char* path=std::getenv("LVI_LINE_STAGE_CSV");if(!path)return;
    static std::ofstream out(path,std::ios::trunc);static bool header=false;
    for(const auto& p:after){now[p.id]=p.observationCount;now1+=p.observationCount==1;
        if(!old.count(p.id))++created;
        else {observed+=p.observationCount>old.at(p.id);promoted+=old.at(p.id)==1 && p.observationCount>=2;}}
    for(const auto& p:old)removed+=!now.count(p.first);
    if(!header){out<<"kf,stamp_ns,map,stage,before,before_obs1,before_obs2,observed_old,promoted_old_obs1,created,removed,after,after_obs1,after_obs2\n";header=true;}
    out<<kf<<','<<stamp_ns<<','<<map<<','<<stage<<','<<old.size()<<','<<old1<<','<<old.size()-old1<<','<<observed<<','<<promoted<<','<<created<<','<<removed<<','<<now.size()<<','<<now1<<','<<now.size()-now1<<'\n'<<std::flush;
}
}

long unsigned int Map::nNextId=0;

Map::Map():mnMaxKFid(0),mnBigChangeIdx(0), mbImuInitialized(false), mnMapChange(0), mpFirstRegionKF(static_cast<KeyFrame*>(NULL)),
mbFail(false), mIsInUse(false), mHasTumbnail(false), mbBad(false), mnMapChangeNotified(0), mbIsInertial(false), mbIMU_BA1(false), mbIMU_BA2(false)
{
    mnId=nNextId++;
    mThumbnail = static_cast<GLubyte*>(NULL);
}

Map::Map(int initKFid):mnInitKFid(initKFid), mnMaxKFid(initKFid),/*mnLastLoopKFid(initKFid),*/ mnBigChangeIdx(0), mIsInUse(false),
                       mHasTumbnail(false), mbBad(false), mbImuInitialized(false), mpFirstRegionKF(static_cast<KeyFrame*>(NULL)),
                       mnMapChange(0), mbFail(false), mnMapChangeNotified(0), mbIsInertial(false), mbIMU_BA1(false), mbIMU_BA2(false)
{
    mnId=nNextId++;
    mThumbnail = static_cast<GLubyte*>(NULL);
}

Map::~Map()
{
    joint::forgetRecent(&lineMap_);
    lvi_local_mapping::cancel(this);
    joint::reset(mnId);
    //TODO: erase all points from memory
    mspMapPoints.clear();

    //TODO: erase all keyframes from memory
    mspKeyFrames.clear();

    if(mThumbnail)
        delete mThumbnail;
    mThumbnail = static_cast<GLubyte*>(NULL);

    mvpReferenceMapPoints.clear();
    mvpKeyFrameOrigins.clear();
}

void Map::AddKeyFrame(KeyFrame *pKF)
{
    auto& profile=lvi_kf_detail::current;
    const bool timed=profile.active && profile.keyframe==pKF;
    if(timed)profile.map_begin=lvi_kf_detail::now();
    unique_lock<mutex> lock(mMutexMap);
    if(timed)profile.map_locked=lvi_kf_detail::now();
    if(mspKeyFrames.empty()){
        cout << "First KF:" << pKF->mnId << "; Map init KF:" << mnInitKFid << endl;
        mnInitKFid = pKF->mnId;
        mpKFinitial = pKF;
        mpKFlowerID = pKF;
    }
    if(mspKeyFrames.insert(pKF).second){
        const bool audit=lineMapAuditEnabled();
        const auto before=audit?lineMap_.snapshot():std::vector<LviMapLineView>{};
        if(timed)profile.line_register_begin=lvi_kf_detail::now();
        joint::lineIndex(&lineMap_).frames[pKF->mnId]=pKF;
        lineMap_.addKeyFrame(pKF->mnId,pKF->mTimeStamp);
        if(timed)profile.line_register_end=lvi_kf_detail::now();
        if(audit)auditLineMap("add_kf",mnId,pKF->mnId,pKF->mTimeStamp,before,lineMap_.snapshot());
    }
    if(pKF->mnId>mnMaxKFid)
    {
        mnMaxKFid=pKF->mnId;
    }
    if(pKF->mnId<mpKFlowerID->mnId)
    {
        mpKFlowerID = pKF;
    }
    if(timed)profile.map_end=lvi_kf_detail::now();
}

LviLineMapSnapshot Map::ReadLineMap()
{
    unique_lock<mutex> lock(mMutexMap);
    LviLineMapSnapshot result;
    result.mapId=mnId;
    result.revision=lineMap_.revision();
    result.lidarReadyNs=lineMap_.lidarReadyNs();
    result.valid=!mbBad;
    if(result.valid && std::getenv("LVI_AB_GLOBAL_LINES"))result.lines=lineMap_.snapshot();
    if(result.valid && !std::getenv("LVI_AB_GLOBAL_LINES")){auto view=joint::read(mnId);if(view && view->epoch==result.revision)result.lines=view->lines;}
    return result;
}

void Map::ClearLineMap()
{
    unique_lock<mutex> lock(mMutexMap);
    lineMap_.clear();
    lvi_local_mapping::cancel(this);
    joint::reset(mnId);
}

void Map::SubmitLineFrame(uint64_t revision,LviLineFrame frame)
{
    if(!lvi_local_mapping::enabled() || frame.trackingOnly){
        // Ordinary-frame quality counters mirror MapPoint visible/found updates;
        // only KF structural writes belong to the LocalMapping owner.
        unique_lock<mutex> lock(mMutexMap);
        if(!mbBad && revision==lineMap_.revision()){
            frame.baMapId=mnId;
            joint::redirect(mnId,frame);
            lineMap_.submit(std::move(frame));
        }
        return;
    }
    // Serialize admission with ClearLineMap. publish only enqueues under the
    // broker mutex. The consumer releases it before acquiring the map lock.
    unique_lock<mutex> lock(mMutexMap);
    if(mbBad || revision!=lineMap_.revision())return;
    frame.baMapId=mnId;
    lvi_local_mapping::publish(this,revision,std::move(frame));
}
uint64_t Map::LocalMappingLineRevision(){
    unique_lock<mutex> lock(mMutexMap);return lineMap_.revision();
}
void Map::CommitLocalMappingLineFrame(KeyFrame* kf,uint64_t revision,LviLineFrame frame){
    const auto& owner=lvi_kf_detail::current;
    if(!owner.active || owner.keyframe!=kf || frame.trackingOnly)
        throw std::runtime_error("LINE_STRUCTURAL_WRITE_OUTSIDE_LOCAL_MAPPING");
    unique_lock<mutex> lock(mMutexMap);
    if(mbBad || revision!=lineMap_.revision() || !mspKeyFrames.count(kf))
        throw std::runtime_error("LOCAL_MAPPING_LINE_STALE_MAP_OR_KF");
    if(std::abs(frame.timestamp-kf->mTimeStamp)>.000002)
        throw std::runtime_error("LOCAL_MAPPING_LINE_KF_STAMP_MISMATCH");
    const bool audit=lineMapAuditEnabled();
    const auto before=audit?lineMap_.snapshot():std::vector<LviMapLineView>{};
    joint::redirect(mnId,frame);
    lineMap_.submit(std::move(frame));
    joint::publish(this,kf,lineMap_,mspKeyFrames,mnMapChange);
    LviBaExport::complete(mnId,kf->mnId,std::llround(kf->mTimeStamp*1e9),"line");
    if(audit)auditLineMap("local_mapping",mnId,kf->mnId,kf->mTimeStamp,before,lineMap_.snapshot());
}

void Map::AddMapPoint(MapPoint *pMP)
{
    unique_lock<mutex> lock(mMutexMap);
    mspMapPoints.insert(pMP);
}

void Map::SetImuInitialized()
{
    unique_lock<mutex> lock(mMutexMap);
    mbImuInitialized = true;
}

bool Map::isImuInitialized()
{
    unique_lock<mutex> lock(mMutexMap);
    return mbImuInitialized;
}

void Map::EraseMapPoint(MapPoint *pMP)
{
    unique_lock<mutex> lock(mMutexMap);
    if(mspMapPoints.erase(pMP))joint::pointRetired(mnId,pMP);

    // TODO: This only erase the pointer.
    // Delete the MapPoint
}

void Map::EraseKeyFrame(KeyFrame *pKF)
{
    unique_lock<mutex> lock(mMutexMap);
    if(mspKeyFrames.erase(pKF)){
        lineMap_.eraseKeyFrame(pKF->mnId,pKF->mTimeStamp);
        if(!mspKeyFrames.empty())joint::publish(this,*std::max_element(mspKeyFrames.begin(),mspKeyFrames.end(), KeyFrame::lId),lineMap_,mspKeyFrames,mnMapChange,false);
        else joint::reset(mnId);
    }
    if(mspKeyFrames.size()>0)
    {
        if(pKF->mnId == mpKFlowerID->mnId)
        {
            vector<KeyFrame*> vpKFs = vector<KeyFrame*>(mspKeyFrames.begin(),mspKeyFrames.end());
            sort(vpKFs.begin(),vpKFs.end(),KeyFrame::lId);
            mpKFlowerID = vpKFs[0];
        }
    }
    else
    {
        mpKFlowerID = 0;
    }

    // TODO: This only erase the pointer.
    // Delete the MapPoint
}

void Map::SetReferenceMapPoints(const vector<MapPoint *> &vpMPs)
{
    unique_lock<mutex> lock(mMutexMap);
    mvpReferenceMapPoints = vpMPs;
}

void Map::InformNewBigChange()
{
    unique_lock<mutex> lock(mMutexMap);
    mnBigChangeIdx++;
}

int Map::GetLastBigChangeIdx()
{
    unique_lock<mutex> lock(mMutexMap);
    return mnBigChangeIdx;
}

vector<KeyFrame*> Map::GetAllKeyFrames()
{
    unique_lock<mutex> lock(mMutexMap);
    return vector<KeyFrame*>(mspKeyFrames.begin(),mspKeyFrames.end());
}

vector<MapPoint*> Map::GetAllMapPoints()
{
    auto& profile=lvi_kf_detail::current;
    const bool timed=profile.active && profile.bow_end && !profile.points_begin;
    if(timed)profile.points_begin=lvi_kf_detail::now();
    unique_lock<mutex> lock(mMutexMap);
    if(timed)profile.points_locked=lvi_kf_detail::now();
    auto result=vector<MapPoint*>(mspMapPoints.begin(),mspMapPoints.end());
    if(timed)profile.points_end=lvi_kf_detail::now();
    return result;
}

long unsigned int Map::MapPointsInMap()
{
    unique_lock<mutex> lock(mMutexMap);
    return mspMapPoints.size();
}

long unsigned int Map::KeyFramesInMap()
{
    unique_lock<mutex> lock(mMutexMap);
    return mspKeyFrames.size();
}

vector<MapPoint*> Map::GetReferenceMapPoints()
{
    unique_lock<mutex> lock(mMutexMap);
    return mvpReferenceMapPoints;
}

long unsigned int Map::GetId()
{
    return mnId;
}
long unsigned int Map::GetInitKFid()
{
    unique_lock<mutex> lock(mMutexMap);
    return mnInitKFid;
}

void Map::SetInitKFid(long unsigned int initKFif)
{
    unique_lock<mutex> lock(mMutexMap);
    mnInitKFid = initKFif;
}

long unsigned int Map::GetMaxKFid()
{
    unique_lock<mutex> lock(mMutexMap);
    return mnMaxKFid;
}

KeyFrame* Map::GetOriginKF()
{
    return mpKFinitial;
}

void Map::SetCurrentMap()
{
    mIsInUse = true;
}

void Map::SetStoredMap()
{
    mIsInUse = false;
}

void Map::clear()
{
    unique_lock<mutex> lock(mMutexMap);
    lvi_local_mapping::cancel(this);
    joint::reset(mnId);
    lineMap_.clear();
//    for(set<MapPoint*>::iterator sit=mspMapPoints.begin(), send=mspMapPoints.end(); sit!=send; sit++)
//        delete *sit;

    for(set<KeyFrame*>::iterator sit=mspKeyFrames.begin(), send=mspKeyFrames.end(); sit!=send; sit++)
    {
        KeyFrame* pKF = *sit;
        pKF->UpdateMap(static_cast<Map*>(NULL));
//        delete *sit;
    }

    mspMapPoints.clear();
    mspKeyFrames.clear();
    mnMaxKFid = mnInitKFid;
    mbImuInitialized = false;
    mvpReferenceMapPoints.clear();
    mvpKeyFrameOrigins.clear();
    mbIMU_BA1 = false;
    mbIMU_BA2 = false;
}

bool Map::IsInUse()
{
    return mIsInUse;
}

void Map::SetBad()
{
    mbBad = true;
}

bool Map::IsBad()
{
    return mbBad;
}


void Map::ApplyScaledRotation(const Sophus::SE3f &T, const float s, const bool bScaledVel)
{
    unique_lock<mutex> lock(mMutexMap);

    // Body position (IMU) of first keyframe is fixed to (0,0,0)
    Sophus::SE3f Tyw = T;
    Eigen::Matrix3f Ryw = Tyw.rotationMatrix();
    Eigen::Vector3f tyw = Tyw.translation();

    for(set<KeyFrame*>::iterator sit=mspKeyFrames.begin(); sit!=mspKeyFrames.end(); sit++)
    {
        KeyFrame* pKF = *sit;
        Sophus::SE3f Twc = pKF->GetPoseInverse();
        Twc.translation() *= s;
        Sophus::SE3f Tyc = Tyw*Twc;
        Sophus::SE3f Tcy = Tyc.inverse();
        pKF->SetPose(Tcy);
        Eigen::Vector3f Vw = pKF->GetVelocity();
        if(!bScaledVel)
            pKF->SetVelocity(Ryw*Vw);
        else
            pKF->SetVelocity(Ryw*Vw*s);

    }
    for(set<MapPoint*>::iterator sit=mspMapPoints.begin(); sit!=mspMapPoints.end(); sit++)
    {
        MapPoint* pMP = *sit;
        pMP->SetWorldPos(s * Ryw * pMP->GetWorldPos() + tyw);
        pMP->UpdateNormalAndDepth();
    }
    lineMap_.transform([&](const LinePoint& point){
        const Eigen::Vector3f transformed=s*Ryw*Eigen::Vector3f(point[0],point[1],point[2])+tyw;
        return LinePoint{{transformed.x(),transformed.y(),transformed.z()}};
    });
    mnMapChange++;
    if(!mspKeyFrames.empty())joint::publish(this,*std::max_element(mspKeyFrames.begin(),mspKeyFrames.end(),KeyFrame::lId),lineMap_,mspKeyFrames,mnMapChange,false);
}

void Map::SetInertialSensor()
{
    unique_lock<mutex> lock(mMutexMap);
    mbIsInertial = true;
}

bool Map::IsInertial()
{
    unique_lock<mutex> lock(mMutexMap);
    return mbIsInertial;
}

void Map::SetIniertialBA1()
{
    unique_lock<mutex> lock(mMutexMap);
    mbIMU_BA1 = true;
}

void Map::SetIniertialBA2()
{
    unique_lock<mutex> lock(mMutexMap);
    mbIMU_BA2 = true;
}

bool Map::GetIniertialBA1()
{
    unique_lock<mutex> lock(mMutexMap);
    return mbIMU_BA1;
}

bool Map::GetIniertialBA2()
{
    unique_lock<mutex> lock(mMutexMap);
    return mbIMU_BA2;
}

void Map::ChangeId(long unsigned int nId)
{
    mnId = nId;
}

unsigned int Map::GetLowerKFID()
{
    unique_lock<mutex> lock(mMutexMap);
    if (mpKFlowerID) {
        return mpKFlowerID->mnId;
    }
    return 0;
}

int Map::GetMapChangeIndex()
{
    unique_lock<mutex> lock(mMutexMap);
    return mnMapChange;
}

void Map::IncreaseChangeIndex()
{
    unique_lock<mutex> lock(mMutexMap);
    mnMapChange++;
}

int Map::GetLastMapChange()
{
    unique_lock<mutex> lock(mMutexMap);
    return mnMapChangeNotified;
}

void Map::SetLastMapChange(int currentChangeId)
{
    unique_lock<mutex> lock(mMutexMap);
    mnMapChangeNotified = currentChangeId;
}

void Map::PreSave(std::set<GeometricCamera*> &spCams)
{
    int nMPWithoutObs = 0;
    for(MapPoint* pMPi : mspMapPoints)
    {
        if(!pMPi || pMPi->isBad())
            continue;

        if(pMPi->GetObservations().size() == 0)
        {
            nMPWithoutObs++;
        }
        map<KeyFrame*, std::tuple<int,int>> mpObs = pMPi->GetObservations();
        for(map<KeyFrame*, std::tuple<int,int>>::iterator it= mpObs.begin(), end=mpObs.end(); it!=end; ++it)
        {
            if(it->first->GetMap() != this || it->first->isBad())
            {
                pMPi->EraseObservation(it->first);
            }

        }
    }

    // Saves the id of KF origins
    mvBackupKeyFrameOriginsId.clear();
    mvBackupKeyFrameOriginsId.reserve(mvpKeyFrameOrigins.size());
    for(int i = 0, numEl = mvpKeyFrameOrigins.size(); i < numEl; ++i)
    {
        mvBackupKeyFrameOriginsId.push_back(mvpKeyFrameOrigins[i]->mnId);
    }


    // Backup of MapPoints
    mvpBackupMapPoints.clear();
    for(MapPoint* pMPi : mspMapPoints)
    {
        if(!pMPi || pMPi->isBad())
            continue;

        mvpBackupMapPoints.push_back(pMPi);
        pMPi->PreSave(mspKeyFrames,mspMapPoints);
    }

    // Backup of KeyFrames
    mvpBackupKeyFrames.clear();
    for(KeyFrame* pKFi : mspKeyFrames)
    {
        if(!pKFi || pKFi->isBad())
            continue;

        mvpBackupKeyFrames.push_back(pKFi);
        pKFi->PreSave(mspKeyFrames,mspMapPoints, spCams);
    }

    mnBackupKFinitialID = -1;
    if(mpKFinitial)
    {
        mnBackupKFinitialID = mpKFinitial->mnId;
    }

    mnBackupKFlowerID = -1;
    if(mpKFlowerID)
    {
        mnBackupKFlowerID = mpKFlowerID->mnId;
    }

}

void Map::PostLoad(KeyFrameDatabase* pKFDB, ORBVocabulary* pORBVoc/*, map<long unsigned int, KeyFrame*>& mpKeyFrameId*/, map<unsigned int, GeometricCamera*> &mpCams)
{
    std::copy(mvpBackupMapPoints.begin(), mvpBackupMapPoints.end(), std::inserter(mspMapPoints, mspMapPoints.begin()));
    std::copy(mvpBackupKeyFrames.begin(), mvpBackupKeyFrames.end(), std::inserter(mspKeyFrames, mspKeyFrames.begin()));

    map<long unsigned int,MapPoint*> mpMapPointId;
    for(MapPoint* pMPi : mspMapPoints)
    {
        if(!pMPi || pMPi->isBad())
            continue;

        pMPi->UpdateMap(this);
        mpMapPointId[pMPi->mnId] = pMPi;
    }

    map<long unsigned int, KeyFrame*> mpKeyFrameId;
    for(KeyFrame* pKFi : mspKeyFrames)
    {
        if(!pKFi || pKFi->isBad())
            continue;

        pKFi->UpdateMap(this);
        pKFi->SetORBVocabulary(pORBVoc);
        pKFi->SetKeyFrameDatabase(pKFDB);
        mpKeyFrameId[pKFi->mnId] = pKFi;
    }

    std::map<uint64_t,double> lineKeyFrames;
    for(const auto& item:mpKeyFrameId)
        lineKeyFrames.emplace(item.first,item.second->mTimeStamp);
    lineMap_.rebuildKeyFrames(lineKeyFrames);

    // References reconstruction between different instances
    for(MapPoint* pMPi : mspMapPoints)
    {
        if(!pMPi || pMPi->isBad())
            continue;

        pMPi->PostLoad(mpKeyFrameId, mpMapPointId);
    }

    for(KeyFrame* pKFi : mspKeyFrames)
    {
        if(!pKFi || pKFi->isBad())
            continue;

        pKFi->PostLoad(mpKeyFrameId, mpMapPointId, mpCams);
        pKFDB->add(pKFi);
    }


    if(mnBackupKFinitialID != -1)
    {
        mpKFinitial = mpKeyFrameId[mnBackupKFinitialID];
    }

    if(mnBackupKFlowerID != -1)
    {
        mpKFlowerID = mpKeyFrameId[mnBackupKFlowerID];
    }

    mvpKeyFrameOrigins.clear();
    mvpKeyFrameOrigins.reserve(mvBackupKeyFrameOriginsId.size());
    for(int i = 0; i < mvBackupKeyFrameOriginsId.size(); ++i)
    {
        mvpKeyFrameOrigins.push_back(mpKeyFrameId[mvBackupKeyFrameOriginsId[i]]);
    }

    if(!mspKeyFrames.empty())joint::publish(this,*std::max_element(mspKeyFrames.begin(),mspKeyFrames.end(),KeyFrame::lId),lineMap_,mspKeyFrames,mnMapChange,false);
    mvpBackupMapPoints.clear();
}


} //namespace ORB_SLAM3

namespace ORB_SLAM3 {
void Map::ApplyBaLines(const std::map<uint64_t,std::array<double,6>>& geometry,
                       const std::map<uint64_t,Sophus::SE3f>& corrections){
    std::unique_lock<std::mutex> lock(mMutexMap);
    lineMap_.applyBa(geometry,[&](uint64_t kf,const LinePoint& p){
        const auto it=corrections.find(kf);if(it==corrections.end())return p;
        const Eigen::Vector3f v=it->second*Eigen::Vector3f(p[0],p[1],p[2]);
        return LinePoint{{v.x(),v.y(),v.z()}};
    });
    if(!mspKeyFrames.empty())joint::publish(this,*std::max_element(mspKeyFrames.begin(),mspKeyFrames.end(),KeyFrame::lId),lineMap_,mspKeyFrames,mnMapChange,false);
}
}
