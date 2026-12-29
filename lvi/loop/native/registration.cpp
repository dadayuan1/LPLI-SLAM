// Exact Euclidean 1-NN for registration only. Repack the SciPy KD ordering
// into fixed leaves with tight bounding boxes. No approximate termination.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace {
constexpr int B = 16;
struct Leaf {
  alignas(32) double x[B], y[B], z[B];
  int32_t idx[B];
};
struct Node {
  double lo[3], hi[3];
  int left, right;
  double bound(const double *p) const {
    double d[3];
    for (int k = 0; k < 3; k++)
      d[k] = std::max(0., std::max(lo[k] - p[k], p[k] - hi[k]));
    return d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
  }
};
struct Index {
  std::vector<Node> nodes;
  std::vector<Leaf> leaves;
  int build(const double *data, const int64_t *idx, int n) {
    const int here = nodes.size();
    nodes.emplace_back();
    if (n > B) {
      int a = build(data, idx, n / 2), b = build(data, idx + n / 2, n - n / 2);
      auto &t = nodes[here];
      t.left = a;
      t.right = b;
      for (int k = 0; k < 3; k++) {
        t.lo[k] = std::min(nodes[a].lo[k], nodes[b].lo[k]);
        t.hi[k] = std::max(nodes[a].hi[k], nodes[b].hi[k]);
      }
    } else {
      auto &t = nodes[here];
      t.left = -1;
      t.right = leaves.size();
      leaves.emplace_back();
      auto &leaf = leaves.back();
      for (int k = 0; k < 3; k++)
        t.lo[k] = t.hi[k] = data[3 * idx[0] + k];
      for (int j = 0; j < B; j++) {
        if (j >= n) {
          leaf.x[j] = leaf.y[j] = leaf.z[j] = std::numeric_limits<double>::infinity();
          leaf.idx[j] = -1;
          continue;
        }
        const double *p = data + 3 * idx[j];
        for (int k = 0; k < 3; k++) {
          t.lo[k] = std::min(t.lo[k], p[k]);
          t.hi[k] = std::max(t.hi[k], p[k]);
        }
        leaf.x[j] = p[0];
        leaf.y[j] = p[1];
        leaf.z[j] = p[2];
        leaf.idx[j] = idx[j];
      }
    }
    return here;
  }
  Index(const double *data, const int64_t *idx, int n) {
    const int count = 2 * ((n + B - 1) / B);
    leaves.reserve(count);
    nodes.reserve(count * 2);
    build(data, idx, n);
  }
  void search(int i, const double *p, double &best, int &nearest) const {
    const Node &t = nodes[i];
    if (t.left >= 0) {
      int a = t.left, b = t.right;
      double x = nodes[a].bound(p), y = nodes[b].bound(p);
      if (x > y) {
        std::swap(a, b);
        std::swap(x, y);
      }
      if (x <= best)
        search(a, p, best, nearest);
      if (y <= best)
        search(b, p, best, nearest);
      return;
    }
    const auto &leaf = leaves[t.right];
#ifdef __AVX2__
    const __m256d px = _mm256_set1_pd(p[0]), py = _mm256_set1_pd(p[1]), pz = _mm256_set1_pd(p[2]);
    for (int j = 0; j < B; j += 4) {
      const __m256d x = _mm256_sub_pd(px, _mm256_load_pd(leaf.x + j));
      const __m256d y = _mm256_sub_pd(py, _mm256_load_pd(leaf.y + j));
      const __m256d z = _mm256_sub_pd(pz, _mm256_load_pd(leaf.z + j));
      const __m256d d = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(x, x), _mm256_mul_pd(y, y)),
                                      _mm256_mul_pd(z, z));
      unsigned hits = _mm256_movemask_pd(_mm256_cmp_pd(d, _mm256_set1_pd(best), _CMP_LE_OQ));
      if (!hits)
        continue;
      alignas(32) double dist[4];
      _mm256_store_pd(dist, d);
      while (hits) {
        int k = __builtin_ctz(hits);
        hits &= hits - 1;
        if (dist[k] < best) {
          best = dist[k];
          nearest = leaf.idx[j + k];
        } else if (dist[k] == best && nearest != -1)
          nearest = -2; // native SciPy tie resolution
      }
    }
#else
    for (int j = 0; j < B; ++j) {
      double x = p[0] - leaf.x[j], y = p[1] - leaf.y[j], z = p[2] - leaf.z[j];
      double d = (x * x + y * y) + z * z;
      if (d < best) {
        best = d;
        nearest = leaf.idx[j];
      } else if (d == best && nearest != -1)
        nearest = -2;
    }
#endif
  }
};
} // namespace
extern "C" void *build(const double *p, const int64_t *order, int n) noexcept {
  try {
    return n > 0 ? new Index(p, order, n) : nullptr;
  } catch (...) {
    return nullptr;
  }
}
extern "C" void release(Index *t) { delete t; }
extern "C" int query(const Index *t, const double *p, int n, double r, int64_t *ids) {
  int tied = 0;
  for (int j = 0; j < n; j++, p += 3) {
    double best = r * r;
    int nearest = -1;
    if (t->nodes[0].bound(p) < best)
      t->search(0, p, best, nearest);
    ids[j] = nearest;
    tied += (nearest == -2);
  }
  return tied;
}
// Compact valid correspondences in unchanged query order. Return the count
// before testing normals as well, needed for the original fine-fit gate.
extern "C" int assemble(const double *p, const double *source_normal, const int64_t *ids,
                        const double *target, const double *normal, int n, int fine, double *J,
                        double *residual, int *raw) {
  const double cutoff = fine ? .90 : .82;
  int written = 0;
  *raw = 0;
  for (int j = 0; j < n; j++, p += 3, source_normal += 3) {
    if (ids[j] < 0)
      continue;
    ++*raw;
    auto a = normal + 3 * ids[j], q = target + 3 * ids[j];
    const double dot =
        (a[0] * source_normal[0] + a[2] * source_normal[2]) + a[1] * source_normal[1];
    if (!(std::abs(dot) > cutoff))
      continue;
    const double x = (p[0] - q[0]) * a[0], y = (p[1] - q[1]) * a[1], z = (p[2] - q[2]) * a[2];
    // np.sum and the installed contiguous float64 einsum use different orders.
    residual[written++] = fine ? (x + y) + z : (x + z) + y;
    J[0] = a[0];
    J[1] = a[1];
    J[2] = a[2];
    J[3] = p[1] * a[2] - p[2] * a[1];
    J[4] = p[2] * a[0] - p[0] * a[2];
    J[5] = p[0] * a[1] - p[1] * a[0];
    J += 6;
  }
  return written;
}
