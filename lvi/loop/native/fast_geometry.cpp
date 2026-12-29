// Fast path for small lidar scans. Match NumPy's float32/64 floor semantics,
// lexicographic (x,y,z) ordering and input-order double-precision accumulation.
// The low 16 bits are the original row index, so ties never permute returns.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

template <typename T> int group(const T *xyz, int size, T leaf, double *out) {
  if (size < 0 || size > 65536 || !(leaf > 0))
    return -1;
  thread_local std::vector<std::uint64_t> ordered;
  ordered.resize(size);
  for (int i = 0; i < size; ++i) {
    std::uint64_t key = 0;
    for (int c = 0; c < 3; ++c) {
      T cell = std::floor(xyz[3 * i + c] / leaf);
      if (!(cell >= -32768 && cell < 32768))
        return -1;
      key = (key << 16) | std::uint64_t(int(cell) + 32768);
    }
    ordered[i] = (key << 16) | std::uint64_t(i);
  }
  std::sort(ordered.begin(), ordered.end());
  int count = 0;
  for (int i = 0; i < size;) {
    const auto cell = ordered[i] >> 16;
    int start = i;
    double sum[3] = {};
    do {
      const T *p = xyz + 3 * (ordered[i++] & 65535);
      for (int c = 0; c < 3; c++)
        sum[c] += p[c];
    } while (i < size && (ordered[i] >> 16) == cell);
    for (int c = 0; c < 3; c++)
      *out++ = sum[c] / (i - start);
    ++count;
  }
  return count;
}
extern "C" int centroids(const void *xyz, int n, int bytes, double cell, double *out) noexcept {
  try {
    if (bytes == 4)
      return group(static_cast<const float *>(xyz), n, float(cell), out);
    if (bytes == 8)
      return group(static_cast<const double *>(xyz), n, cell, out);
  } catch (...) {
    return -1;
  }
  return -1;
}
