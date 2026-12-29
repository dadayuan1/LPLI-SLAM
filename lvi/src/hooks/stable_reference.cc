#include "MapPoint.h"
#include "KeyFrame.h"
#include <algorithm>

namespace ORB_SLAM3 {
void MapPoint::EraseObservation(KeyFrame* pKF)
{
    bool bBad=false;
    {
        unique_lock<mutex> lock(mMutexFeatures);
        if(mObservations.count(pKF))
        {
            tuple<int,int> indexes = mObservations[pKF];
            int leftIndex = get<0>(indexes), rightIndex = get<1>(indexes);

            if(leftIndex != -1){
                if(!pKF->mpCamera2 && pKF->mvuRight[leftIndex]>=0)
                    nObs-=2;
                else
                    nObs--;
            }
            if(rightIndex != -1){
                nObs--;
            }

            mObservations.erase(pKF);

            // D2A2_LIDAR_ERASE_OBS_LIFECYCLE
            // LiDAR-origin MapPoints already own metric 3D and must not
            // be destroyed merely because visual observations fall to 1 or 2.
            // Wrong BA observations are still erased normally.
            if(mpRefKF==pKF)
            {
                if(!mObservations.empty())
                {
                    // Preserve the oldest remaining keyframe independent of allocation order.
                    auto oldest = std::min_element(mObservations.begin(), mObservations.end(),
                        [](const decltype(mObservations)::value_type& a,
                           const decltype(mObservations)::value_type& b) {
                            return a.first->mnId < b.first->mnId;
                        });
                    mpRefKF = oldest->first;
                }
                else
                    mpRefKF=static_cast<KeyFrame*>(NULL);
            }

            if(mbFromLidar)
            {
                // Keep LiDAR 3D while at least one valid KF observation exists.
                if(nObs<=0 || mObservations.empty())
                    bBad=true;
            }
            else
            {
                // Original ORB-SLAM3 lifecycle for visually-created points.
                if(nObs<=2)
                    bBad=true;
            }
        }
    }

    if(bBad)
        SetBadFlag();
}


}
