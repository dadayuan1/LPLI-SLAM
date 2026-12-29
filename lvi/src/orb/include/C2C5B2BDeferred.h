#ifndef LVI_C2C5B2B_DEFERRED_H
#define LVI_C2C5B2B_DEFERRED_H
// B2B: A single Tracking thread registers a detached, formally anchored KF.
// LocalMapping consumes matching depth seeds on its existing map writer thread.
#include <Eigen/Core>
#include <vector>
#include <cstddef>
#include <limits>
namespace ORB_SLAM3 {
class KeyFrame;
struct C2C5B2BSeed {
    size_t featureIndex=0;
    Eigen::Vector3f world=Eigen::Vector3f::Zero();
    // Optional immutable measurement metadata, never used by live estimation.
    bool baDepthValid=false;
    float baSigmaZ=std::numeric_limits<float>::quiet_NaN();
    float baZ=std::numeric_limits<float>::quiet_NaN();
    int baMode=-1,baNeighbors=0;
    float baNearest=-1.f,baSpan=0.f;
};
bool C2C5B2BRegister(KeyFrame*,std::vector<C2C5B2BSeed>&&);
std::vector<C2C5B2BSeed> C2C5B2BTake(KeyFrame*);
}
#endif
