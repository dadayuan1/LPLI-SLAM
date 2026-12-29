#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <vector>

using namespace Eigen;
using Pose = Matrix4d;
using Rows = Matrix<double, 6, 4>;
using Points = Map<const Matrix<double, Dynamic, 3, RowMajor>>;
struct Cluster {
  Matrix4d moment = Matrix4d::Zero();
};
using Plane = std::map<int, Cluster>;
using Window = std::vector<Pose>;

// Eliminate the common plane by refitting it to all transformed point moments.
static double evaluate(const Window &poses, const std::vector<Plane> &planes,
                       MatrixXd *H = nullptr, VectorXd *g = nullptr) {
  double cost = 0;
  for (const auto &plane : planes) {
    Matrix4d sum = Matrix4d::Zero();
    for (auto &[i, c] : plane)
      sum.noalias() += poses[i] * c.moment * poses[i].transpose();
    Vector3d center = sum.topRightCorner<3, 1>() / sum(3, 3);
    Matrix3d scatter =
        sum.topLeftCorner<3, 3>() - sum(3, 3) * center * center.transpose();
    SelfAdjointEigenSolver<Matrix3d> eig(scatter);
    Vector3d n = eig.eigenvectors().col(0);
    cost += std::max(0., eig.eigenvalues()[0]);
    if (!H)
      continue;
    // Centering diagonalizes the plane normal/offset block of the normal
    // equations.
    Matrix<double, 3, 4> planeJ = Matrix<double, 3, 4>::Zero();
    planeJ.topLeftCorner<2, 3>() =
        eig.eigenvectors().rightCols<2>().transpose();
    planeJ.topRightCorner<2, 1>() = -planeJ.topLeftCorner<2, 3>() * center;
    planeJ(2, 3) = 1;
    Vector3d inv(1. / std::max(1e-8, eig.eigenvalues()[1]),
                 1. / std::max(1e-8, eig.eigenvalues()[2]), 1. / sum(3, 3));
    Vector4d r;
    r << n, -n.dot(center);
    std::vector<std::pair<int, Matrix<double, 6, 3>>> cross;
    for (auto &[i, c] : plane) {
      if (i == 0)
        continue; // Anchor the oldest pose.
      Matrix4d world = poses[i] * c.moment * poses[i].transpose();
      Rows J = Rows::Zero();
      J.topLeftCorner<3, 3>() << 0, n.z(), -n.y(), -n.z(), 0, n.x(), n.y(),
          -n.x(), 0;
      J.topRightCorner<3, 1>() =
          -J.topLeftCorner<3, 3>() * poses[i].topRightCorner<3, 1>();
      J.bottomRightCorner<3, 1>() = n;
      Rows weighted = J * world;
      int k = (i - 1) * 6;
      H->block<6, 6>(k, k).noalias() += weighted * J.transpose();
      g->segment<6>(k).noalias() += weighted * r;
      cross.emplace_back(k, weighted * planeJ.transpose());
    }
    for (auto &[i, a] : cross)
      for (auto &[j, b] : cross)
        H->block<6, 6>(i, j).noalias() -= a * inv.asDiagonal() * b.transpose();
  }
  return cost;
}
static int solve_window(int count, const int *offsets, const double *xyz,
                            double *matrices, double *stats, double voxel,
                            double cutoff, double regularization, int validate,
                            int fixed, double max_scan_points, double thickness_scale, double *information, double *gradient,
                            const double *probe = nullptr) {
  using RowPose = Matrix<double, 4, 4, RowMajor>;
  Window poses(count);
  std::map<std::array<int, 3>, Plane> voxels;
  Points points(xyz, offsets[count], 3);
  for (int i = 0; i < count; i++) {
    poses[i] = Map<RowPose>(matrices + 16 * i);
    for (int j = offsets[i]; j < offsets[i + 1]; j++) {
      Vector4d local = points.row(j).transpose().homogeneous(),
               p = poses[i] * local;
      std::array<int, 3> k;
      for (int a = 0; a < 3; a++)
        k[a] = std::floor(p[a] / voxel);
      voxels[k][i].moment.noalias() += local * local.transpose();
    }
  }
  std::vector<Plane> planes, held;
  const Window prior = poses;
  for (auto &[key, members] : voxels) {
    for (auto it = members.begin(); it != members.end();) {
      if (it->second.moment(3, 3) < 4)
        it = members.erase(it);
      else
        ++it;
    }
    if (members.size() < 3)
      continue;
    Matrix4d s = Matrix4d::Zero();
    for (auto &[i, c] : members)
      s.noalias() += poses[i] * c.moment * poses[i].transpose();
    Vector3d mean = s.topRightCorner<3, 1>() / s(3, 3);
    Vector3d eig =
        SelfAdjointEigenSolver<Matrix3d>(s.topLeftCorner<3, 3>() / s(3, 3) -
                                             mean * mean.transpose(),
                                         EigenvaluesOnly)
            .eigenvalues();
    if (eig[1] > .004 && eig[0] < .0016 && eig[0] < .08 * eig[1]) {
      // Freeze reliability weights during the solve so the cost and its
      // linearization use the same weighted point moments.
      const double reliability = thickness_scale > 0
          ? 1. / (1. + std::max(0., eig[0]) / (thickness_scale * thickness_scale))
          : 1.;
      for (auto &[index, cluster] : members) {
        const double points = cluster.moment(3, 3);
        const double density = max_scan_points > 0
            ? std::min(1., max_scan_points / points) : 1.;
        cluster.moment *= reliability * density;
      }
      unsigned hash = unsigned(key[0]) * 73856093u ^
                      unsigned(key[1]) * 19349663u ^
                      unsigned(key[2]) * 83492791u;
      (validate && hash % 5 == 0 ? held : planes).push_back(std::move(members));
    }
  }
  stats[0] = planes.size();
  if (planes.size() < 12)
    return 0;
  if (probe) {
    Window test(count);
    for (int i = 0; i < count; ++i)
      test[i] = Map<const RowPose>(probe + 16 * i);
    stats[1] = evaluate(poses, planes);
    stats[2] = evaluate(test, planes);
    return planes.size();
  }
  if (information) {
    const int dim = 6 * (count - 1);
    MatrixXd H = MatrixXd::Zero(dim, dim);
    VectorXd g = VectorXd::Zero(dim);
    stats[1] = evaluate(poses, planes, &H, &g);
    Map<Matrix<double, Dynamic, Dynamic, RowMajor>>(information, dim, dim) = H;
    Map<VectorXd>(gradient, dim) = g;
    return planes.size();
  }
  auto penalty = [&](const Window &w, MatrixXd *H, VectorXd *g) {
    double total = 0;
    if (regularization == 0)
      return total;
    for (int i = 1; i < count; i++) {
      Matrix<double, 6, 1> d;
      AngleAxisd aa(w[i].topLeftCorner<3, 3>() *
                    prior[i].topLeftCorner<3, 3>().transpose());
      d.head<3>() = aa.axis() * aa.angle();
      d.tail<3>() =
          w[i].topRightCorner<3, 1>() - prior[i].topRightCorner<3, 1>();
      Matrix<double, 6, 1> weights;
      weights << 16, 16, 16, 1, 1, 1;
      weights *= regularization;
      total += d.dot(weights.cwiseProduct(d));
      if (H) {
        H->diagonal().segment<6>((i - 1) * 6) += weights;
        g->segment<6>((i - 1) * 6) += weights.cwiseProduct(d);
      }
    }
    return total;
  };
  int dim = 6 * (count - 1), accepted = 0;
  for (int iter = 0; iter < 4; iter++) {
    MatrixXd H = MatrixXd::Zero(dim, dim);
    VectorXd g = VectorXd::Zero(dim);
    double cost = evaluate(poses, planes, &H, &g) + penalty(poses, &H, &g);
    if (iter == 0)
      stats[1] = stats[2] = cost;
    if (fixed) {
      for (int at = (fixed == 1 ? 0 : 3); at < dim; at += 6) {
        H.middleRows(at, 3).setZero();
        H.middleCols(at, 3).setZero();
        g.segment<3>(at).setZero();
      }
    }
    VectorXd scale = H.diagonal().cwiseMax(1.).cwiseSqrt().cwiseInverse();
    SelfAdjointEigenSolver<MatrixXd> eig(scale.asDiagonal() * H *
                                         scale.asDiagonal());
    if (eig.info() != Success)
      return -1;
    VectorXd inv = eig.eigenvalues().unaryExpr([&](double v) {
      return v > eig.eigenvalues().maxCoeff() * cutoff ? 1. / (v + .001) : 0.;
    });
    VectorXd dx = -(scale.asDiagonal() *
                    (eig.eigenvectors() *
                     (inv.asDiagonal() * (eig.eigenvectors().transpose() *
                                          (scale.asDiagonal() * g)))));
    if (!dx.allFinite())
      return -1;
    bool improved = false;
    for (double alpha : {1., .5, .25, .125}) {
      Window candidate = poses;
      for (int i = 1; i < count; i++) {
        Vector3d w = alpha * dx.segment<3>(6 * (i - 1));
        double a = w.norm();
        if (a > 1e-12)
          candidate[i].topLeftCorner<3, 3>() =
              AngleAxisd(a, w / a) * poses[i].topLeftCorner<3, 3>();
        candidate[i].topRightCorner<3, 1>() +=
            alpha * dx.segment<3>(6 * (i - 1) + 3);
      }
      double next =
          evaluate(candidate, planes) + penalty(candidate, nullptr, nullptr);
      if (next < cost) {
        poses.swap(candidate);
        stats[2] = next;
        accepted++;
        improved = true;
        break;
      }
    }
    if (!improved || dx.norm() < 1e-5)
      break;
  }
  if (validate &&
      (held.size() < 8 || evaluate(poses, held) >= evaluate(prior, held)))
    return 0;
  for (int i = 0; i < count; i++)
    Map<RowPose>(matrices + 16 * i) = poses[i];
  return accepted;
}

extern "C" int probe_planes(int count, const int *offsets, const double *xyz,
                            double *poses, double *stats, double voxel,
                            const double *probe) {
  return solve_window(count, offsets, xyz, poses, stats, voxel, 0., 0., 0, 0,
                      0., 0., nullptr, nullptr, probe);
}
extern "C" int plane_system(int count, const int *offsets, const double *xyz,
                            double *poses, double *stats, double voxel,
                            double *H, double *g) {
  return solve_window(count, offsets, xyz, poses, stats, voxel, 0., 0., 0, 0,
                      0., 0., H, g);
}
extern "C" int solve_weighted(int count, const int *offsets, const double *xyz,
                            double *poses, double *stats, double voxel,
                            double cutoff, double regularization, int validate,
                            int fixed, double max_scan_points, double thickness_scale) {
  return solve_window(count, offsets, xyz, poses, stats, voxel, cutoff,
                      regularization, validate, fixed, max_scan_points,
                      thickness_scale, nullptr, nullptr);
}
extern "C" int solve_config(int count, const int *offsets, const double *xyz,
                            double *matrices, double *stats, double voxel,
                            double cutoff, double regularization, int validate,
                            int fixed) {
  return solve_weighted(count, offsets, xyz, matrices, stats, voxel, cutoff,
                        regularization, validate, fixed, 0., 0.);
}
extern "C" int solve(int count, const int *offsets, const double *xyz,
                     double *matrices, double *stats) {
  return solve_config(count, offsets, xyz, matrices, stats, .8, 1e-5, 0, 0, 0);
}
