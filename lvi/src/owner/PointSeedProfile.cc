// Modified for LVI, 2026-12-29. Overlap BoW with line preparation and streamline CSV output.
#include "RecentLandmarks.h"
#include "JointPolicy.h"
#include "LviLandmarkLifecycle.h"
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


#include "LocalMapping.h"
#include "LviLocalMappingLines.h"
#include "LviKfTiming.h"
#include <array>
#include <iomanip>
#include "C2C5B2BDeferred.h"
#include "LviBaExport.h"
#include "LoopClosing.h"
#include "ORBmatcher.h"
#include "Optimizer.h"
#include "Converter.h"
#include "GeometricTools.h"

#include<mutex>
#include<fstream>
#include<map>
#include<string>
#include<cstdlib>
#include <chrono>
#include "NumericRow.h"

namespace ORB_SLAM3
{

namespace {
void exportBaKeyFrame(KeyFrame* kf){
    if(!LviBaExport::requested() || !kf || kf->isBad())return;
    auto* map=kf->GetMap();if(!map)return;
    const auto mapId=map->GetId();const auto twc=kf->GetPoseInverse();
    Eigen::Quaternionf q(twc.rotationMatrix());q.normalize();
    const auto p=twc.translation();auto row=LviBaExport::row();
    row<<mapId<<','<<kf->mnId<<','<<std::llround(kf->mTimeStamp*1e9)
       <<','<<p.x()<<','<<p.y()<<','<<p.z()<<','<<q.x()<<','<<q.y()<<','<<q.z()<<','<<q.w()
       <<','<<kf->fx<<','<<kf->fy<<','<<kf->cx<<','<<kf->cy;
    LviBaExport::write("keyframes.csv",LviBaExport::key(mapId,kf->mnId),row.str());
    const auto matches=kf->GetMapPointMatches();
    for(size_t i=0;i<matches.size() && i<kf->mvKeysUn.size();++i){
        auto* point=matches[i];if(!point || point->isBad() || point->GetMap()!=map)continue;
        // A reused MP can occupy more than one old slot. Export the index that
        // its actual KF observation owns, and use the same index for depth.
        if(std::get<0>(point->GetIndexInKeyFrame(kf))!=static_cast<int>(i))continue;
        const auto& key=kf->mvKeysUn[i];const auto xyz=point->GetWorldPos();
        if(!xyz.allFinite() || !std::isfinite(key.pt.x) || !std::isfinite(key.pt.y))continue;
        const double sigma=key.octave>=0 && key.octave<static_cast<int>(kf->mvLevelSigma2.size())
            ? std::sqrt(kf->mvLevelSigma2[key.octave]):1.;
        LviBaExport::write("point_observations.csv",LviBaExport::key(mapId,kf->mnId,point->mnId),
            point_rows::observation(mapId,kf->mnId,point->mnId,key.pt.x,key.pt.y,sigma,
                                    xyz.x(),xyz.y(),xyz.z(),i));
    }
    LviBaExport::complete(mapId,kf->mnId,std::llround(kf->mTimeStamp*1e9),"point");
}
void auditPointMap(const char* stage,KeyFrame* kf){
    const char* path=std::getenv("LVI_MP_STAGE_CSV");if(!path || !kf)return;
    static std::ofstream out(path,std::ios::trunc);static bool header=false;
    static std::map<uint64_t,int> baseline,previous;
    auto* map=kf->GetMap();if(!map)return;
    std::map<uint64_t,int> now;size_t obs1=0,born=0;
    for(auto* p:map->GetAllMapPoints())if(p && !p->isBad() && p->Observations()>0){
        now[p->mnId]=p->Observations();obs1+=p->Observations()==1;
        born+=p->mnFirstKFid==static_cast<long>(kf->mnId);
    }
    const bool begin=std::string(stage)=="before";
    if(begin){baseline=now;previous=now;}
    size_t added=0,removed=0,promoted=0;
    for(const auto& p:now){added+=!previous.count(p.first);
        auto old=baseline.find(p.first);promoted+=old!=baseline.end() && old->second==1 && p.second>=2;}
    for(const auto& p:previous)removed+=!now.count(p.first);
    if(!header){out<<"kf,frame,stamp_ns,map,stage,total,obs1,obs2,new_for_kf,added,removed,promoted_old_obs1\n";header=true;}
    out<<kf->mnId<<','<<kf->mnFrameId<<','<<std::llround(kf->mTimeStamp*1e9)<<','<<map->GetId()<<','<<stage<<','<<now.size()<<','<<obs1<<','<<now.size()-obs1<<','<<born<<','<<added<<','<<removed<<','<<promoted<<'\n'<<std::flush;
    previous=std::move(now);
}
}


namespace {
struct SeedDetail {
 std::array<int64_t,15> ns{};
 uint64_t seeds=0,initial_points=0,visited=0,eligible=0,near=0,hamming_calls=0;
 int created=0,reused=0,rejected=0;
};
void writeSeedDetail(const SeedDetail& d){
 const char* dir=std::getenv("LVI_BA_EXPORT_DIR");if(!dir)return;
 static std::ofstream out(std::string(dir)+"/point_seed_detail.csv");static bool head=false;
 if(!head){out<<"kf_id,stamp_ns,span_begin_ns,span_end_ns,seeds,initial_points,visited,eligible,near,hamming_calls,created,reused,rejected,validity_ns,kf_slot_ns,seed_descriptor_ns,scan_total_ns,history_descriptor_ns,hamming_ns,reuse_observation_ns,reuse_descriptor_ns,reuse_normal_ns,new_construct_ns,new_observation_ns,new_descriptor_ns,new_normal_ns,new_register_ns,bookkeeping_ns\n";head=true;}
 const auto& p=lvi_kf_detail::current;
 out<<p.id<<','<<p.stamp<<','<<p.points_end<<','<<p.connections_begin<<','<<d.seeds<<','<<d.initial_points<<','<<d.visited<<','<<d.eligible<<','<<d.near<<','<<d.hamming_calls<<','<<d.created<<','<<d.reused<<','<<d.rejected;
 for(auto x:d.ns)out<<','<<x;out<<'\n'<<std::flush;
}
}
void LocalMapping::ProcessNewKeyFrame()
{
    SeedDetail detail;
    auto& profile=lvi_kf_detail::current;profile={};profile.active=true;
    profile.process_begin=lvi_kf_detail::now();
    try {
    {
        unique_lock<mutex> lock(mMutexNewKFs);
        mpCurrentKeyFrame = mlNewKeyFrames.front();
        mlNewKeyFrames.pop_front();
    }

    const bool withLines=lvi_local_mapping::enabled();
    auto* const owner=withLines?mpCurrentKeyFrame->GetMap():nullptr;
    const auto revision=withLines?owner->LocalMappingLineRevision():0;
    // The immutable descriptor rows are already available. Run BoW once on
    // the mapping thread while the existing line worker finishes its packet.
    // Neither observations nor new landmarks can be written before take().
    mpCurrentKeyFrame->ComputeBoW();

    const auto line_wait_begin=lvi_kf_detail::now();
    lvi_local_mapping::LinePacket line_packet;
    if(withLines)
        line_packet=lvi_local_mapping::take(owner,revision,std::llround(mpCurrentKeyFrame->mTimeStamp*1e9));
    const auto line_wait_end=lvi_kf_detail::now();

    auditPointMap("before",mpCurrentKeyFrame);

    // Associate MapPoints to the new keyframe and update normal and descriptor
    const vector<MapPoint*> vpMapPointMatches = mpCurrentKeyFrame->GetMapPointMatches();

    for(size_t i=0; i<vpMapPointMatches.size(); i++)
    {
        MapPoint* pMP = vpMapPointMatches[i];
        if(pMP && !pMP->isBad())
        {
            if(!pMP->IsInKeyFrame(mpCurrentKeyFrame))
            {
                pMP->AddObservation(mpCurrentKeyFrame, i);
                pMP->UpdateNormalAndDepth();
                pMP->ComputeDistinctiveDescriptors();
            }
            else
                mlpRecentAddedMapPoints.push_back(pMP);
        }
    }

    // RGB-D birth policy with LiDAR depth: all deferred MP writes happen in LocalMapping
    // map writer thread, never in the parallel depth worker or live Tracking.
    // b2Seeds stays unchanged until after depth export. Keep compact references.
    std::vector<std::pair<MapPoint*,const C2C5B2BSeed*>> baDepths;
    const auto b2Seeds=C2C5B2BTake(mpCurrentKeyFrame);
    detail.seeds=b2Seeds.size();
    if (LviBaExport::requested()) baDepths.reserve(b2Seeds.size());
    // No map snapshot: a zero-duration marker bounds the seed-commit span.
    profile.points_begin=profile.points_locked=profile.points_end=lvi_kf_detail::now();
    if(!b2Seeds.empty()){
        int created=0,reused=0,rejected=0;
        Map* map=mpCurrentKeyFrame->GetMap();
        if(map!=mpAtlas->GetCurrentMap() || !mbLidarDepthOnlyMapping){
            rejected=static_cast<int>(b2Seeds.size());
        }else{
            // RGB-D style: existing feature associations are handled above.
            // Depth-valid, unassociated features are born directly; no all-map dedup.
            detail.initial_points=map->MapPointsInMap();
            for(const auto &seed:b2Seeds){
                auto tick=lvi_kf_detail::now();
                const size_t idx=seed.featureIndex;
                if(idx>=static_cast<size_t>(mpCurrentKeyFrame->N) || !seed.world.allFinite()) {
                    detail.ns[0]+=lvi_kf_detail::now()-tick;++rejected;continue;
                }
                detail.ns[0]+=lvi_kf_detail::now()-tick;tick=lvi_kf_detail::now();
                MapPoint* inKf=mpCurrentKeyFrame->GetMapPoint(idx);
                if(inKf && !inKf->isBad()){
                    detail.ns[1]+=lvi_kf_detail::now()-tick;++rejected;continue;
                }
                detail.ns[1]+=lvi_kf_detail::now()-tick;
                tick=lvi_kf_detail::now();
                MapPoint* mp=new MapPoint(seed.world,mpCurrentKeyFrame,map);
                joint::rememberPoint(map->GetId(),mp->mnId,seed.baSpan);
                detail.ns[9]+=lvi_kf_detail::now()-tick;tick=lvi_kf_detail::now();
                mp->mbFromLidar=true;
                mp->mnLidarCreatedFrameDiag=mpCurrentKeyFrame->mnFrameId+1;
                mp->AddObservation(mpCurrentKeyFrame,(int)idx);
                mpCurrentKeyFrame->AddMapPoint(mp,(int)idx);
                detail.ns[10]+=lvi_kf_detail::now()-tick;tick=lvi_kf_detail::now();
                mp->ComputeDistinctiveDescriptors();
                detail.ns[11]+=lvi_kf_detail::now()-tick;tick=lvi_kf_detail::now();
                mp->UpdateNormalAndDepth();
                detail.ns[12]+=lvi_kf_detail::now()-tick;tick=lvi_kf_detail::now();
                mpAtlas->AddMapPoint(mp);
                detail.ns[13]+=lvi_kf_detail::now()-tick;tick=lvi_kf_detail::now();
                mlpRecentAddedMapPoints.push_back(mp);
                if(LviBaExport::requested() && seed.baDepthValid)baDepths.emplace_back(mp,&seed);
                ++created;
                detail.ns[14]+=lvi_kf_detail::now()-tick;
            }
        }
        detail.created=created;detail.reused=reused;detail.rejected=rejected;
        std::cout<<"[C2C5B2B-MP-COMMIT] kf="<<mpCurrentKeyFrame->mnId
                 <<" created="<<created<<" reused="<<reused
                 <<" rejected="<<rejected<<std::endl;
    }

    // Update links in the Covisibility Graph
    mpCurrentKeyFrame->UpdateConnections();

    // Insert Keyframe in Map
    mpAtlas->AddKeyFrame(mpCurrentKeyFrame);
    if(withLines){
        const auto begin=lvi_kf_detail::now();
        // Both landmark types now commit in this same LocalMapping task/thread.
        mpCurrentKeyFrame->GetMap()->CommitLocalMappingLineFrame(mpCurrentKeyFrame,
            line_packet.revision,std::move(line_packet.frame));
        lvi_local_mapping::record(mpCurrentKeyFrame->mnId,std::llround(mpCurrentKeyFrame->mTimeStamp*1e9),
            line_packet,line_wait_begin,line_wait_end,begin,lvi_kf_detail::now());
    }

    if(LviBaExport::requested()){
        for(const auto& item:baDepths){
            auto* point=item.first;const auto& seed=*item.second;
            if(point->isBad() || std::get<0>(point->GetIndexInKeyFrame(mpCurrentKeyFrame))!=static_cast<int>(seed.featureIndex))continue;
            LviBaExport::pointDepth(mpCurrentKeyFrame->GetMap()->GetId(),mpCurrentKeyFrame->mnId,
                point->mnId,seed.featureIndex,seed.baZ,seed.baMode,seed.baNeighbors,seed.baNearest,seed.baSpan,seed.baSigmaZ);
        }
        exportBaKeyFrame(mpCurrentKeyFrame);
        if(withLines){
            // Record once after both exports. The commit sequence is process-local
            // and independent of the map revision used by prediction and BA.
            static std::mutex commit_mutex;
            std::lock_guard<std::mutex> lock(commit_mutex);
            static std::ofstream commits(std::string(std::getenv("LVI_BA_EXPORT_DIR"))+
                "/point_line_commits.csv");
            static uint64_t sequence=0;
            if(sequence==0)commits<<"sequence,map_id,map_revision,kf_id,stamp_ns,ready_ns,snapshot_sequence\n";
            commits<<++sequence<<','<<mpCurrentKeyFrame->GetMap()->GetId()<<','<<line_packet.revision
                <<','<<mpCurrentKeyFrame->mnId<<','<<std::llround(mpCurrentKeyFrame->mTimeStamp*1e9)
                <<','<<lvi_kf_detail::now()<<','<<joint::latestSequence(mpCurrentKeyFrame->GetMap()->GetId())<<'\n'<<std::flush;
            if(!commits)throw std::runtime_error("POINT_LINE_COMMIT_EXPORT_FAILED");
        }
    }
    }catch(...){profile.active=false;throw;}
    profile.process_end=lvi_kf_detail::now();profile.active=false;
    lvi_kf_detail::writeProfile();writeSeedDetail(detail);

}

} // namespace ORB_SLAM3

namespace ORB_SLAM3 {
void LocalMapping::MapPointCulling()
{
    int lidarCullSeen=0;
    int lidarCullBad=0;
    int lidarCullProtected=0;
    int lidarCullMatureRelease=0;
    int lidarCullObs1=0;
    int lidarCullLowFound=0;

    // Check Recent Added MapPoints
    list<MapPoint*>::iterator lit = mlpRecentAddedMapPoints.begin();
    const unsigned long int nCurrentKFid = mpCurrentKeyFrame->mnId;

    int nThObs;
    if(mbMonocular)
        nThObs = 2;
    else
        nThObs = 3;
    const int cnThObs = nThObs;

    int borrar = mlpRecentAddedMapPoints.size();

    while(lit!=mlpRecentAddedMapPoints.end())
    {
        MapPoint* pMP = *lit;

        // INIT6_ORB1000_OBS1_V1: early cull LiDAR obs1 after grace period.
        // Keep established obs2+ points: original monocular rule <=2 is
        // too aggressive for metric LiDAR points in a near-static scene.
        if(pMP && pMP->mbFromLidar)
        {
            ++lidarCullSeen;
            if(pMP->isBad())
            {
                ++lidarCullBad;
                lit=mlpRecentAddedMapPoints.erase(lit);
                continue;
            }

            const int lidarAge=(int)nCurrentKFid-(int)pMP->mnFirstKFid;
            const int observations=pMP->GetObservations().size();
            const auto decision=LviLandmarkLifecycle::evaluate(lidarAge,observations,pMP->GetFoundRatio());
            if(decision==LviLandmarkLifecycle::KeepRecent)++lidarCullProtected;
            joint::advanceRecent(mlpRecentAddedMapPoints,lit,decision,[&]{
                if(decision==LviLandmarkLifecycle::LowFound)++lidarCullLowFound;else ++lidarCullObs1;
                pMP->SetBadFlag();
            },[&]{++lidarCullMatureRelease;});
            continue;
        }


        if(pMP->isBad())
            lit = mlpRecentAddedMapPoints.erase(lit);
        else if(pMP->GetFoundRatio()<0.25f)
        {
            pMP->SetBadFlag();
            lit = mlpRecentAddedMapPoints.erase(lit);
        }
        else if(((int)nCurrentKFid-(int)pMP->mnFirstKFid)>=2 && pMP->Observations()<=cnThObs)
        {
            pMP->SetBadFlag();
            lit = mlpRecentAddedMapPoints.erase(lit);
        }
        else if(((int)nCurrentKFid-(int)pMP->mnFirstKFid)>=3)
            lit = mlpRecentAddedMapPoints.erase(lit);
        else
        {
            lit++;
            borrar--;
        }
    }


    if(lidarCullSeen>0)
    {
        cout << "[LIDAR-CULL]"
             << " kf_id=" << nCurrentKFid
             << " seen=" << lidarCullSeen
             << " protected=" << lidarCullProtected
             << " mature_release=" << lidarCullMatureRelease
             << " culled_obs1=" << lidarCullObs1
             << " culled_low_found=" << lidarCullLowFound
             << " already_bad=" << lidarCullBad
             << endl;
    }
}
}
