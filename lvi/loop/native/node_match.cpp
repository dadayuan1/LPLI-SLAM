// Symmetric k=2 Hamming matching over the intersection of ORB vocabulary nodes.
// Each frame supplies a stable node-sorted permutation of its native feature indices.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {
struct Best {
  int first = 257, second = 257, index = -1;
  void offer(int d, int i) {
    if (d < first) {
      second = first;
      first = d;
      index = i;
    } else if (d < second)
      second = d;
  }
  bool passes() const {
    // Require two actual neighbors, as in the old two KNN passes.
    return second <= 256 && first <= 64 && 5 * first < 4 * second;
  }
};
struct Set {
  int n;
  const uint8_t *descriptors;
  const uint32_t *nodes, *order;
  uint32_t node(int i) const { return nodes[order[i]]; }
  int end(int i) const {
    const auto id = node(i);
    while (++i < n && node(i) == id) {
    }
    return i;
  }
  bool valid() const {
    for (int i = 0; i < n; ++i)
      if (order[i] >= uint32_t(n))
        return false;
    return n >= 0;
  }
};
} // namespace

#if defined(__GNUC__) && !defined(__clang__) && (defined(__x86_64__) || defined(__i386__))
__attribute__((target_clones("popcnt", "default")))
#endif
static int
match(const Set &a, const Set &b, int32_t *pairs, uint64_t *stats) {
  std::vector<Best> forward(a.n), reverse(b.n);
  int i = 0, j = 0, count = 0;
  stats[0] = stats[1] = 0;
  while (i < a.n && j < b.n) {
    const auto x = a.node(i), y = b.node(j);
    if (x == UINT32_MAX || y == UINT32_MAX)
      break; // Zero-weight words have no node.
    if (x < y) {
      i = a.end(i);
      continue;
    }
    if (x > y) {
      j = b.end(j);
      continue;
    }
    const int ie = a.end(i), je = b.end(j);
    ++stats[0];
    if (ie - i >= 2 && je - j >= 2) {
      stats[1] += uint64_t(ie - i) * (je - j);
      for (int p = i; p < ie; ++p) {
        const int u = a.order[p];
        uint64_t left[4];
        std::memcpy(left, a.descriptors + size_t(u) * 32, 32);
        for (int q = j; q < je; ++q) {
          const int v = b.order[q];
          uint64_t right[4];
          std::memcpy(right, b.descriptors + size_t(v) * 32, 32);
          int d = 0;
          for (int k = 0; k < 4; ++k)
            d += __builtin_popcountll(left[k] ^ right[k]);
          forward[u].offer(d, v);
          reverse[v].offer(d, u);
        }
      }
    }
    i = ie;
    j = je;
  }
  // Keep the original historical descriptor order for downstream deterministic PnP.
  for (int u = 0; u < a.n; ++u) {
    if (!forward[u].passes())
      continue;
    const int v = forward[u].index;
    if (reverse[v].passes() && reverse[v].index == u) {
      pairs[2 * count] = u;
      pairs[2 * count + 1] = v;
      ++count;
    }
  }
  return count;
}

extern "C" int orb_node_pairs(int na, const uint8_t *da, const uint32_t *ida, const uint32_t *oa,
                              int nb, const uint8_t *db, const uint32_t *idb, const uint32_t *ob,
                              int32_t *pairs, uint64_t *stats) noexcept {
  try {
    const Set a{na, da, ida, oa}, b{nb, db, idb, ob};
    if (!a.valid() || !b.valid())
      return -2;
    return match(a, b, pairs, stats);
  } catch (...) {
    return -1;
  }
}
