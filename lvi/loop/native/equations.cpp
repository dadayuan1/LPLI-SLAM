// V34 plane checks and deterministic reduction. The source of the
// neighbours is the only change. No second spatial index or map storage.
#include "plane.hpp"
#include <array>
struct Five {
  P p[5];
}; // p.stamp holds the squared query distance here
extern "C" void planes(const Five *nn, int n, float *out) {
#pragma omp parallel for num_threads(3) schedule(static)
  for (int i = 0; i < n; i++) {
    Close c;
    c.d = nn[i].p[4].stamp;
    float f[11] = {};
    if (c.d <= 5.f) {
      std::copy_n(nn[i].p, 5, c.p);
      plane(c, f);
    }
    auto r = out + 6 * i;
    std::copy_n(f, 5, r);
    r[5] = f[3] > 0 ? nn[i].p[0].stamp : INFINITY;
  }
}
struct Partial {
  double H[6][6] = {}, rhs[6] = {}, weight = 0;
  int support = 0;
};
extern "C" int system6(const Q *q, int n, const float *coeff, const double *v, const double *ray,
                       const double *range2, const double *gate, double *H, double *rhs) {
  const double ang2 = std::pow(std::sin(0.02 * std::acos(-1.) / 180.), 2);
  constexpr int size = 64;
  int nb = (n + size - 1) / size;
  std::vector<Partial> blocks(nb);
#pragma omp parallel for num_threads(3) schedule(static)
  for (int b = 0; b < nb; b++) {
    auto &out = blocks[b];
    for (int i = b * size; i < std::min((b + 1) * size, n); i++) {
      auto f = coeff + 6 * i;
      if (!(f[3] > 0))
        continue;
      double x = f[0], y = f[1], z = f[2];
      double e = x * q[i].x + y * q[i].y + z * q[i].z + f[3];
      if (std::abs(e) >= gate[i])
        continue;
      const double *r = ray + 3 * i;
      const double *p = v + 3 * i;
      double cosr = x * r[0] + y * r[1] + z * r[2], inc = std::min(1., cosr * cosr / range2[i]);
      double w = 1. / (.001 + .05 * .05 * inc + ang2 * range2[i] * (1. - inc) + f[4]);
      double J[6] = {x, y, z, p[1] * z - p[2] * y, p[2] * x - p[0] * z, p[0] * y - p[1] * x};
      for (int j = 0; j < 6; j++) {
        double wj = w * J[j];
        out.rhs[j] -= wj * e;
        for (int l = 0; l <= j; l++)
          out.H[j][l] += wj * J[l];
      }
      out.weight += w;
      ++out.support;
    }
  }
  int count = 0;
  double weight = 0;
  std::fill_n(H, 36, 0.);
  std::fill_n(rhs, 6, 0.);
  for (auto &b : blocks) {
    count += b.support;
    weight += b.weight;
    for (int j = 0; j < 6; j++) {
      rhs[j] += b.rhs[j];
      for (int l = 0; l <= j; l++)
        H[j * 6 + l] += b.H[j][l];
    }
  }
  if (weight > 0)
    for (int j = 0; j < 6; j++) {
      rhs[j] *= count / weight;
      for (int l = 0; l <= j; l++)
        H[l * 6 + j] = H[j * 6 + l] = H[j * 6 + l] * (count / weight);
    }
  return count;
}
