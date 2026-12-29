// Sparse, double-precision equivalent of max(irfft(sum(H * conj(Q)))).
// Each packed array starts with R+1 cell offsets followed by [sector, four channels] rows.
#include <algorithm>
#include <cstddef>
#include <vector>
extern "C" int line_similarity(int rings, int sectors, const double *q, const double *const *bank,
                               int n, double *scores) noexcept {
  try {
    std::vector<double> sum(sectors);
    const double *query = q + rings + 1;
    for (int k = 0; k < n; ++k) {
      std::fill(sum.begin(), sum.end(), 0.);
      const double *offset = bank[k], *hist = offset + rings + 1;
      for (int r = 0; r < rings; ++r) {
        if (q[r] == q[r + 1] || offset[r] == offset[r + 1])
          continue;
        const auto *he = hist + 5 * int(offset[r + 1]);
        const auto *qe = query + 5 * int(q[r + 1]);
        for (auto a = query + 5 * int(q[r]); a != qe; a += 5) {
          for (auto b = hist + 5 * int(offset[r]); b != he; b += 5) {
            int d = int(b[0]) - int(a[0]);
            if (d < 0)
              d += sectors;
            sum[d] += a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4];
          }
        }
      }
      scores[k] = *std::max_element(sum.begin(), sum.end());
    }
    return 0;
  } catch (...) {
    return -1;
  }
}
