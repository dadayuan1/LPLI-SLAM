#pragma once
// Five-neighbour plane fit shared by the tree endpoint and the backend.
#include <Eigen/QR>
#include <algorithm>
#include <array>
#include <vector>
#include <cmath>
#include <numeric>
#include <omp.h>
using namespace Eigen;
using std::vector;
struct P {
  float x, y, z, stamp;
};
struct Q {
  float x, y, z;
};
struct Close {
  P p[5];
  float d;
};
static inline void plane(const Close &c, float *row) {
  if (c.d > 5.f)
    return;
  Matrix<float, 5, 3> A;
  for (int j = 0; j < 5; j++) {
    const P &p = c.p[j];
    A(j, 0) = p.x;
    A(j, 1) = p.y;
    A(j, 2) = p.z;
  }
  Vector3f dir = A.colPivHouseholderQr().solve(Matrix<float, 5, 1>::Constant(-1.f));
  float d = dir.norm();
  if (d < 1e-8)
    return;
  dir /= d;
  float b = 1.f / d;
  Matrix<float, 5, 1> err = (A * dir).array() + b;
  if (err.cwiseAbs().maxCoeff() > .10f)
    return;
  for (int j = 0; j < 3; j++)
    row[j] = dir[j];
  row[3] = b;
  row[4] = err.squaredNorm() / 5;
  for (int j = 0; j < 5; j++)
    row[j + 5] = c.p[j].stamp;
  row[10] = c.d;
}
