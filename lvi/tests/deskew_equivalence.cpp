// FAST_LIO_ROS2 deskew regression, see src/fast_lio/LICENSE (GPL v2).
// 2026-12-29: adapt the original single-cursor loop for synthetic inputs.
#include "backward_deskew.hpp"
#include <array>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Eigen::Matrix3d;
using Eigen::Quaterniond;
using Eigen::Vector3d;

// Mirror the fields used by the production template without ROS or PCL.
struct Point {
    float x, y, z, intensity, normal_x, normal_y, normal_z, curvature;
};
static_assert(sizeof(Point) == 8 * sizeof(float));
using Cloud = std::vector<Point>;

struct State {
    Vector3d pos{1., -5.02, .22}, offset_T_L_I{.12, -.078, .194};
    Quaterniond rot = Quaterniond(.97, .07, -.12, .2).normalized();
    Quaterniond offset_R_L_I = Quaterniond(.78, .06, .62, -.1).normalized();
};
struct Pose {
    double offset_time;
    std::array<double, 9> rot;
    Vector3d vel, pos, acc, gyr;
};
using History = std::vector<Pose>;

History history(const std::vector<double>& offsets) {
    History h;
    for (double t : offsets) {
        const double i = h.size();
        const Matrix3d r = Eigen::AngleAxisd(.003 * i, Vector3d(0., 1., 2.).normalized())
                               .toRotationMatrix();
        Pose p{t, {r(0,0),r(0,1),r(0,2),r(1,0),r(1,1),r(1,2),r(2,0),r(2,1),r(2,2)},
               {1.25, -.3, i * .02}, {1. + .01*i, -5. + t, .25},
               {.5 + .001*i, -2., .17}, {.02*i, -1., .25}};
        if (h.size() % 4 == 1) p.gyr.setZero();
        h.push_back(p);
    }
    return h;
}

Cloud cloud(std::size_t n, std::size_t group) {
    Cloud c;
    c.reserve(n);
    std::mt19937 rng(7721);
    std::uniform_real_distribution<float> value(-80.f, 80.f);
    const auto groups = (n + group - 1) / group;
    for (std::size_t i = 0; i < n; ++i) {
        const float stamp = 100.f * (i / group + 1) / groups;
        c.push_back({value(rng), value(rng), value(rng), float(i), -0.f, 9.25f, 1.e-5f, stamp});
    }
    return c;
}

// Reference from IMU_Processing.hpp before the parallel port. Keep every
// point's own Exp and translation, with one cursor across all IMU intervals.
void original(Cloud& points, const History& poses, const State& state) {
    if (points.empty() || poses.size() < 2) return;
    auto point = points.end() - 1;
    for (auto tail = poses.end() - 1; tail != poses.begin(); --tail) {
        const auto head = tail - 1;
        const auto& r = head->rot;
        Matrix3d rotation;
        rotation << r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8];
        for (; point->curvature / 1000. > head->offset_time; --point) {
            const double dt = point->curvature / 1000. - head->offset_time;
            Matrix3d R_i(rotation * Exp(tail->gyr, dt));
            Vector3d P_i(point->x, point->y, point->z);
            Vector3d T_ei(head->pos + head->vel * dt + .5 * tail->acc * dt * dt - state.pos);
            Vector3d out = state.offset_R_L_I.conjugate() * (state.rot.conjugate() *
                (R_i * (state.offset_R_L_I * P_i + state.offset_T_L_I) + T_ei) - state.offset_T_L_I);
            point->x = out(0);
            point->y = out(1);
            point->z = out(2);
            if (point == points.begin()) return;
        }
    }
}

bool earlier(Point& a, Point& b) { return a.curvature < b.curvature; }

void compare(const Cloud& expected, const Cloud& actual, int test) {
    if (expected.size() != actual.size()) throw std::runtime_error("point count changed");
    for (std::size_t i = 0; i < expected.size(); ++i) {
        // Intensity encodes input index, so a change in tie order also fails.
        if (std::memcmp(&expected[i], &actual[i], sizeof(Point)) != 0)
            throw std::runtime_error("deskew mismatch in case " + std::to_string(test) +
                                     " at point " + std::to_string(i));
    }
}
} // namespace

int main() {
    const State state;
    std::vector<double> offsets;
    for (int i = 0; i <= 40; ++i) offsets.push_back(i / 400.);
    const History regular = history(offsets);
    // Retained negative history, both sides of a posterior jump and repeated boundaries.
    const History jumps = history({-5., -.1, -.112, 0., .001, .0025, .0025, .025,
                                   .063, .04, .04, .038, .07, .1});
    int cases = 0;
    auto check = [&](const Cloud& input, const History& poses, bool sort_first = true) {
        Cloud expected = input, actual = input;
        bool ordered = false;
        if (sort_first) {
            std::sort(expected.begin(), expected.end(), earlier);
            ordered = lvi_deskew::order_points(actual);
            if (!ordered) throw std::runtime_error("failed to order finite offsets");
            compare(expected, actual, cases);
        }
        original(expected, poses, state);
        lvi_deskew::backward(actual, poses, state, ordered);
        compare(expected, actual, cases++);
    };
    for (unsigned n : {0, 1, 2, 3, 31, 4095, 4096, 4097, 75737}) {
        for (unsigned group : {1, 2, 64, 1024, 99999}) {
            const Cloud points = cloud(n, group);
            check(points, regular);
            check(points, jumps);
        }
    }
    Cloud edges = cloud(75413, 1);
    const std::array<float, 11> times{{-1.f, -0.f, 0.f, std::nextafter(25.f, 0.f),
        25.f, std::nextafter(25.f, 100.f), 40.f, 62.5f, 70.f, 100.f, 117.f}};
    for (std::size_t i = 0; i < edges.size(); ++i)
        edges[i].curvature = times[i * times.size() / edges.size()];
    check(edges, regular);
    check(edges, jumps);
    check(edges, {});
    check(edges, history({0.}));
    check(edges, history({0., .025, .025, .04, .07, .1}));
    check(edges, history({.12, .15, .16}));
    check(edges, history({-5., -4., -.2}));
    check(edges, jumps, false);
#ifdef _OPENMP
    Cloud nested = edges, reference = edges;
    original(reference, jumps, state);
    #pragma omp parallel num_threads(2)
    {
        #pragma omp single
        lvi_deskew::backward(nested, jumps, state);
    }
    compare(reference, nested, cases++);
#endif
    // Test the full ordering path and the cursor fallback for unsorted input.
    std::swap(edges[15], edges.back());
    check(edges, regular);
    check(edges, regular, false);
    std::shuffle(edges.begin(), edges.end(), std::mt19937(991));
    check(edges, jumps);
    check(edges, jumps, false);
    edges[50000].curvature = std::numeric_limits<float>::quiet_NaN();
    Cloud untouched = edges;
    if (lvi_deskew::order_points(edges)) throw std::runtime_error("accepted NaN point time");
    compare(untouched, edges, cases);
    check(edges, jumps, false);
    std::cout << "PASS " << cases << " bitwise deskew comparisons\n";
}
