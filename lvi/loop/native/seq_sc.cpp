// Compute the 7-yaw neighbourhood for one Scan Context query. Each pointer
// refers to a contiguous 60 x 20 column-normalized descriptor and 60 flags.
#include <cstdint>
#include <algorithm>
extern "C" void compare_sc(int m, const double *q, const double *const *bank, const int *seeds,
                           double *scores, uint8_t *yaw) {
  for (int j = 0; j < m; ++j) {
    const double *h = bank[j];
    double best = -1.;
    int angle = 0;
    for (int d = seeds[j] - 3; d <= seeds[j] + 3; ++d) {
      int count = 0;
      double sum = 0.;
      for (int b = 0; b < 60; ++b) {
        int y = (b + d + 60) % 60;
        if (!q[1200 + b] || !h[1200 + y])
          continue;
        double v = 0.;
        for (int k = 0; k < 20; ++k)
          v += q[20 * b + k] * h[20 * y + k];
        ++count;
        sum += v;
      }
      double val = sum / std::max(count, 1);
      int pos = (60 + d) % 60;
      if (val > best || (val == best && (60 - pos) % 60 < (60 - angle) % 60)) {
        best = val;
        angle = pos;
      }
    }
    scores[j] = best;
    yaw[j] = angle;
  }
}
