// Optional sparse implementation of seq_line_encoder.compare().
// g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared seq_line_kernel.cpp -o seq_line_kernel.so
#include <algorithm>
#include <cstdint>

// Input layout is 21 row offsets, 72 occupied sectors, 72 sight sectors,
// followed by cells with one azimuth index and six tensor coefficients.
extern "C" void seq_line_correlate(int count, const double *query, const double *const *bank,
                                   const uint8_t *yaw, double *line, float *aligned,
                                   uint8_t *counts) noexcept {
  uint8_t expanded[2][144]{};
  for (int v = 0; v < 2; ++v) {
    const double *mask = query + 21 + 72 * v;
    for (int k = 0; k < 72; ++k) {
      bool any = false;
      for (int j = -2; j <= 2; ++j)
        any |= mask[(k + j + 72) % 72] != 0.;
      expanded[v][k] = expanded[v][k + 72] = any;
    }
  }
  for (int i = 0; i < count; ++i) {
    const double *h = bank[i];
    double corr[72]{};
    for (int ring = 0; ring < 20; ++ring) {
      const double *qe = query + 165 + 7 * int(query[ring + 1]);
      const double *he = h + 165 + 7 * int(h[ring + 1]);
      for (auto a = query + 165 + 7 * int(query[ring]); a != qe; a += 7) {
        for (auto b = h + 165 + 7 * int(h[ring]); b != he; b += 7) {
          double c = 0.;
          for (int d = 1; d <= 6; ++d)
            c += a[d] * b[d];
          int shift = int(b[0]) - int(a[0]);
          corr[shift < 0 ? shift + 72 : shift] += c;
        }
      }
    }
    // Preserve the original score kernel's floating-point evaluation order.
    line[i] = (.65 * *std::max_element(corr, corr + 72)) / .65;
    double local = 0.;
    for (int k = -2; k <= 2; ++k)
      local = std::max(local, corr[(yaw[i] + 72 + k) % 72]);
    aligned[i] = float(local);
    for (int v = 0; v < 2; ++v) {
      const double *mask = h + 21 + 72 * v;
      int total = 0, matches = 0;
      for (int k = 0; k < 72; ++k) {
        int bit = int(mask[k]);
        total += bit;
        matches += bit & expanded[v][k + 72 - yaw[i]];
      }
      counts[4 * i + v] = uint8_t(matches);
      counts[4 * i + 2 + v] = uint8_t(total);
    }
  }
}
