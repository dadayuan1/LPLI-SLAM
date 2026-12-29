#pragma once
#include <cstdint>
namespace ORB_SLAM3 {
// Shared by LiDAR map points and map lines. Geometry is deliberately external.
struct LviLandmarkLifecycle {
    enum Decision { KeepRecent, LowFound, SingleObservation, Mature };
    static Decision evaluate(int64_t age, int observations, double foundRatio) {
        if(foundRatio < .25) return LowFound;
        if(age >= 2 && observations <= 1) return SingleObservation;
        if(age >= 3) return Mature;
        return KeepRecent;
    }
};
}
