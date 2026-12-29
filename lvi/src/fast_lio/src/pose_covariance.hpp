#pragma once
#include <Eigen/Core>
#include <array>

// IKFoM uses world translation and a right (body-local) rotation error.
// Odometry requires world translation followed by fixed-axis rotation error.
inline std::array<double,36> pose_covariance(
    const Eigen::Matrix<double,6,6>& p, const Eigen::Matrix3d& world_from_body) {
    using Mat6 = Eigen::Matrix<double,6,6>;
    Mat6 J = Mat6::Identity();
    J.bottomRightCorner<3,3>() = world_from_body;
    std::array<double,36> result{};
    Eigen::Map<Eigen::Matrix<double,6,6,Eigen::RowMajor>> out(result.data());
    out = J * p * J.transpose();
    return result;
}
