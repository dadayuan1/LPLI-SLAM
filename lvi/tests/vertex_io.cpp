// Check the ORB pose stream reader with real cameras, including partial input.
#include "G2oTypes.h"
#include "CameraModels/Pinhole.h"
#include <sstream>
#include <stdexcept>

using namespace ORB_SLAM3;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("VertexPose I/O regression");
}

int main() {
    Pinhole left(std::vector<float>{320, 321, 160, 120});
    Pinhole right(std::vector<float>{310, 311, 165, 125});
    VertexPose vertex;
    std::istringstream missing("1");
    check(!vertex.read(missing));
    for (int n : {1, 2}) {
        ImuCamPose pose;
        pose.pCamera = {&left, &right};
        pose.pCamera.resize(n);
        pose.its = 0;
        pose.Rwb0.setIdentity();
        pose.DR.setIdentity();
        pose.SetParam(std::vector<Eigen::Matrix3d>(n, Eigen::Matrix3d::Identity()),
                      std::vector<Eigen::Vector3d>(n, Eigen::Vector3d(1, 2, 3)),
                      std::vector<Eigen::Matrix3d>(n, Eigen::Matrix3d::Identity()),
                      std::vector<Eigen::Vector3d>(n, Eigen::Vector3d::Zero()), 42);
        vertex.setEstimate(pose);
        std::ostringstream stream;
        check(vertex.write(stream));
        left.setParameter(1, 0);
        pose.bf = 0;
        vertex.setEstimate(pose);
        const auto record = stream.str();
        std::istringstream partial(record.substr(0, record.size()-3));
        check(!vertex.read(partial));
        check(left.getParameter(0) == 1 && vertex.estimate().bf == 0);
        std::istringstream input(record);
        check(vertex.read(input));
        check(left.getParameter(0) == 320 && vertex.estimate().bf == 42);
        std::ostringstream roundtrip;
        check(vertex.write(roundtrip) && roundtrip.str() == record);
    }
}
