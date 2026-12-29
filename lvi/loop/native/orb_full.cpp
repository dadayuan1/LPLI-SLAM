// Single-threaded symmetric ORB KNN. Inputs are dense arrays of n x 32 bytes.
// C++17. No -march=native needed.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define HAS_AVX2_KERNEL
#endif

namespace {
struct Nearest {
  // Both sides have >=2 descriptors. All distances >80 are equivalent to
  // 81: accepted first<=64 implies 5*first <=320 < 4*81.
  int first = 81, second = 81, index = -1;
  void offer(int d, int idx) {
    if (d < first) {
      second = first;
      first = d;
      index = idx;
    } else if (d < second)
      second = d; // ties at first fail the ratio
  }
  bool passes() const { return first <= 64 && 5 * first < 4 * second; }
};
#if defined(HAS_AVX2_KERNEL) && !defined(__clang__)
__attribute__((target_clones("popcnt","default")))
#endif
void scalar(int na, const uint8_t* da, int nb, const uint8_t* db,
            Nearest* a, Nearest* b) {
  for (int i = 0; i < na; ++i) {
    uint64_t x[4];
    std::memcpy(x, da + size_t(i) * 32, 32);
    for (int j = 0; j < nb; ++j) {
      uint64_t y[4];
      std::memcpy(y, db + size_t(j) * 32, 32);
      int d = 0;
      for (int k = 0; k < 4; ++k)
        d += __builtin_popcountll(x[k] ^ y[k]);
      if (d <= 80) {
        a[i].offer(d, j);
        b[j].offer(d, i);
      }
    }
  }
}
#ifdef HAS_AVX2_KERNEL
__attribute__((target("avx2"))) void avx2(int na, const uint8_t *da, int nb, const uint8_t *db,
                                          Nearest *a, Nearest *b) {
  const __m256i lut = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2,
                                       1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
  const __m256i mask = _mm256_set1_epi8(15);
  const __m256i limit = _mm256_set1_epi8(80);
  for (int j = 0; j < nb;) {
    const int count = std::min(nb - j, 32);
    alignas(32) uint8_t bt[32][32] = {};
    for (int u = 0; u < count; u++)
      for (int k = 0; k < 32; k++)
        bt[k][u] = db[size_t(j + u) * 32 + k];
    for (int i = 0; i < na; i++) {
      const uint8_t *x = da + size_t(i) * 32;
      __m256i sum = _mm256_setzero_si256();
#pragma GCC unroll 32
      for (int k = 0; k < 32; k++) {
        const __m256i z =
            _mm256_xor_si256(_mm256_set1_epi8((char)x[k]),
                             _mm256_load_si256(reinterpret_cast<const __m256i *>(bt[k])));
        const __m256i lo = _mm256_and_si256(z, mask);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(z, 4), mask);
        const __m256i c =
            _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi));
        sum = _mm256_adds_epu8(sum, c); // 256 saturates to 255, also rejected
      }
      const __m256i pass = _mm256_cmpeq_epi8(sum, _mm256_min_epu8(sum, limit));
      unsigned keep = unsigned(_mm256_movemask_epi8(pass)) & (UINT32_MAX >> (32 - count));
      if (keep) {
        alignas(32) uint8_t dist[32];
        _mm256_store_si256(reinterpret_cast<__m256i *>(dist), sum);
        do {
          const int u = __builtin_ctz(keep);
          a[i].offer(dist[u], j + u);
          b[j + u].offer(dist[u], i);
          keep &= keep - 1;
        } while (keep);
      }
    }
    j += count;
  }
}
#endif
} // namespace

// pairs has space for 2*min(na,nb) int32_t. stats (optional) has two
// uint64_t entries, identical to orb_node_pairs with a single shared node.
extern "C" int orb_full_pairs(int na, const uint8_t *da, int nb, const uint8_t *db, int32_t *pairs,
                              uint64_t *stats) noexcept {
  if (na < 0 || nb < 0 || (na && !da) || (nb && !db))
    return -2;
  const bool valid = na >= 2 && nb >= 2;
  if (stats) {
    stats[0] = na > 0 && nb > 0;
    stats[1] = valid ? uint64_t(na) * nb : 0;
  }
  if (!valid)
    return 0;
  if (!pairs)
    return -2;
  try {
    std::vector<Nearest> a(na), b(nb);
#ifdef HAS_AVX2_KERNEL
    if (na >= 32 && nb >= 32 && __builtin_cpu_supports("avx2"))
      avx2(na, da, nb, db, a.data(), b.data());
    else
#endif
      scalar(na, da, nb, db, a.data(), b.data());
    int n = 0;
    for (int i = 0; i < na; i++)
      if (a[i].passes()) {
        const int j = a[i].index;
        if (b[j].index == i && b[j].passes()) {
          pairs[2ULL * n] = i;
          pairs[2ULL * n + 1] = j;
          n++;
        }
      }
    return n;
  } catch (...) {
    return -1;
  }
}
