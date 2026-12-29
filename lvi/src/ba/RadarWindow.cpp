#include "RadarWindow.hpp"

#include <fstream>

extern "C" int plane_system(int count, const int* offsets, const double* xyz,
                            double* poses, double* stats, double voxel,
                            double* H, double* g);

namespace radar_ba {
Window::Window(std::filesystem::path directory, double voxel, double sigma)
    : directory_(std::move(directory)), voxel_(voxel), sigma_(sigma) {
  if (!(voxel > 0 && sigma > 0 && std::isfinite(voxel) && std::isfinite(sigma)))
    throw std::runtime_error("Invalid LiDAR BA voxel size or effective plane noise");
}

Linearization Window::linearize(const std::vector<Pose>& poses) {
  Linearization result;
  const auto begin = std::chrono::steady_clock::now();
  scans_.erase(scans_.begin(), scans_.lower_bound(poses.front().stamp));
  std::vector<Pose> available;
  std::vector<int> offsets{0};
  std::vector<double> points;
  std::vector<double> transforms;
  for (const auto& pose : poses) {
    auto scan = scans_.find(pose.stamp);
    if (scan == scans_.end()) {
      std::ifstream input(directory_ / (std::to_string(pose.stamp) + ".bin"),
                          std::ios::binary | std::ios::ate);
      if (!input)
        continue;
      const auto length = input.tellg();
      if (length <= 0 || length > 16 * 1024 * 1024 || length % (3 * sizeof(float)))
        throw std::runtime_error("Invalid local LiDAR scan " + std::to_string(pose.stamp));
      std::vector<float> cloud(length / sizeof(float));
      input.seekg(0);
      if (!input.read(reinterpret_cast<char*>(cloud.data()), length))
        throw std::runtime_error("Incomplete local LiDAR scan " + std::to_string(pose.stamp));
      scan = scans_.emplace(pose.stamp, std::move(cloud)).first;
    }
    available.push_back(pose);
    points.insert(points.end(), scan->second.begin(), scan->second.end());
    offsets.push_back(points.size() / 3);
    const auto* q = pose.rotation;
    Eigen::Matrix<double, 4, 4, Eigen::RowMajor> transform =
        Eigen::Matrix4d::Identity();
    transform.topLeftCorner<3, 3>() =
        Eigen::Quaterniond(q[0], q[1], q[2], q[3]).normalized().toRotationMatrix();
    transform.topRightCorner<3, 1>() = Eigen::Map<const Eigen::Vector3d>(pose.position);
    transforms.insert(transforms.end(), transform.data(), transform.data() + 16);
  }
  result.scans = available.size();
  // The scan Hessian omits its oldest pose. Only use it when that pose
  // is also the fixed boundary of the visual–inertial window.
  if (available.size() >= 3 && available.front().stamp == poses.front().stamp) {
    const int size = 6 * (available.size() - 1);
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> h(size, size);
    Eigen::VectorXd g(size);
    double stats[3]{};
    result.planes = plane_system(available.size(), offsets.data(), points.data(),
                                 transforms.data(), stats, voxel_, h.data(), g.data());
    if (result.planes >= 12 && h.allFinite() && g.allFinite()) {
      const Eigen::MatrixXd symmetric = (h + h.transpose()) * .5;
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(symmetric);
      if (eig.info() == Eigen::Success) {
        const double limit = std::max(1e-8, eig.eigenvalues().maxCoeff() * 1e-6);
        const int rank = (eig.eigenvalues().array() > limit).count();
        if (rank > 0) {
          const auto roots = eig.eigenvalues().tail(rank).array().sqrt();
          const Eigen::MatrixXd directions = eig.eigenvectors().rightCols(rank).transpose();
          auto& prior = result.factor;
          prior.A = roots.matrix().asDiagonal() * directions / sigma_;
          prior.b = ((directions * g).array() / (sigma_ * roots)).matrix();
          for (size_t i = 1; i < available.size(); ++i) {
            const auto& pose = available[i];
            prior.blocks.push_back({"radar_q", 1, 4, {pose.rotation, pose.rotation + 4}});
            prior.blocks.push_back({"radar_p", 0, 3, {pose.position, pose.position + 3}});
            result.blocks.insert(result.blocks.end(), {pose.rotation, pose.position});
            // Ceres' QuaternionManifold Minus uses half the rotation angle.
            prior.A.middleCols(6 * (i - 1), 3) *= 2.;
          }
          result.rank = rank;
        }
      }
    }
  }
  result.ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - begin).count();
  return result;
}
}
