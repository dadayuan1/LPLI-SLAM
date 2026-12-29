// Derived from FAST_LIO_ROS2 src/IMU_Processing.hpp, see src/fast_lio/LICENSE (GPL v2).
// Modified for LVI, 2026-12-29. Adapted from the local Oxford parallel deskew implementation.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <Eigen/Geometry>
#include <so3_math.h>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace lvi_deskew {
// The original std::sort can permute ties, affecting subsequent voxel sums.
// Skip it only for strictly increasing times. NaN breaks the ordering required
// by std::sort, so leave such input to the single backward cursor.
template<class Points>
inline bool order_points(Points& points) {
    bool strict = true;
    for (std::size_t i = 0; i < points.size(); ++i) {
        if (std::isnan(points[i].curvature)) return false;
        if (i && !(points[i - 1].curvature < points[i].curvature)) strict = false;
    }
    if (!strict) {
        std::sort(points.begin(), points.end(), [](const auto& a, const auto& b) {
            return a.curvature < b.curvature;
        });
    }
    return true;
}

namespace detail {
// The caller owns [lo, hi). Each worker scans the original IMU history
// backwards, including repeated offsets and retained older segments.
template<class Point, class Poses, class State>
inline void backward_block(Point* pts, std::size_t lo, std::size_t hi,
                           const Poses& poses, const State& imu_state) {
    using Eigen::Matrix3d;
    using Eigen::Vector3d;
    for (std::size_t k = poses.size() - 1; k > 0 && hi > lo; --k) {
        const auto& head = poses[k - 1];
        const auto& tail = poses[k];
        if (!(pts[hi - 1].curvature / double(1000) > head.offset_time)) continue;
        Matrix3d R_imu;
        Vector3d vel_imu, pos_imu, acc_imu, angvel_avr;
        const auto& r = head.rot;
        R_imu << r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8];
        vel_imu << head.vel[0], head.vel[1], head.vel[2];
        pos_imu << head.pos[0], head.pos[1], head.pos[2];
        acc_imu << tail.acc[0], tail.acc[1], tail.acc[2];
        angvel_avr << tail.gyr[0], tail.gyr[1], tail.gyr[2];
        do {
            const auto stamp = pts[hi - 1].curvature;
            const double dt = stamp / double(1000) - head.offset_time;
            Matrix3d R_i(R_imu * Exp(angvel_avr, dt));
            Vector3d T_ei(pos_imu + vel_imu * dt + 0.5 * acc_imu * dt * dt - imu_state.pos);
            // Reuse motion only at exactly equal timestamps within this block.
            do {
                auto& p = pts[--hi];
                Vector3d P_i(p.x, p.y, p.z);
                Vector3d P_compensate = imu_state.offset_R_L_I.conjugate() *
                    (imu_state.rot.conjugate() *
                      (R_i * (imu_state.offset_R_L_I * P_i + imu_state.offset_T_L_I)
                       + T_ei) - imu_state.offset_T_L_I);
                p.x = P_compensate(0);
                p.y = P_compensate(1);
                p.z = P_compensate(2);
            } while (hi > lo && pts[hi - 1].curvature == stamp);
        } while (hi > lo && pts[hi - 1].curvature / double(1000) > head.offset_time);
    }
}
} // namespace detail

template<class Points, class Poses, class State>
inline void backward(Points& points, const Poses& poses, const State& imu_state,
                     bool already_checked = false) {
    const std::size_t n = points.size();
    if (n == 0 || poses.size() < 2) return;
    auto* pts = points.data();
#ifdef _OPENMP
    if (n >= 4096 && !omp_in_parallel()) {
        // For ascending point times, a segment skipped for a newer point
        // must also fail for every older point, even if pose offsets jump.
        // Fall back to one cursor for unsorted point times (including NaNs).
        if (!already_checked) {
            for (std::size_t i = 1; i < n; ++i) {
                if (!(pts[i - 1].curvature <= pts[i].curvature)) {
                    detail::backward_block(pts, 0, n, poses, imu_state);
                    return;
                }
            }
        }
        // Allow at most two extra evaluations at split runs to keep work
        // balanced. No thread reads a point in an adjacent block.
        #pragma omp parallel for num_threads(3) schedule(static,1) default(none) \
                shared(poses, imu_state) firstprivate(pts, n)
        for (int b = 0; b < 3; ++b)
            detail::backward_block(pts, b * n / 3, (b + 1) * n / 3, poses, imu_state);
        return;
    }
#else
    (void)already_checked;
#endif
    detail::backward_block(pts, 0, n, poses, imu_state);
}
} // namespace lvi_deskew
