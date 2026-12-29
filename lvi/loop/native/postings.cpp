// One index per VisualPlace. Dense slots are internal only: frame IDs can have gaps.
#include <algorithm>
#include <cstdint>
#include <new>
#include <unordered_map>
#include <vector>

namespace {
struct Posting {
  std::size_t slot;
  double weight;
};
struct Index {
  std::unordered_map<std::int64_t, std::size_t> slots;
  std::unordered_map<std::uint32_t, std::vector<Posting>> words;
};
struct Match {
  std::int64_t id;
  double score;
};
} // namespace

extern "C" {
Index *bow_create() noexcept {
  try {
    return new Index;
  } catch (...) {
    return nullptr;
  }
}
void bow_destroy(Index *index) noexcept { delete index; }

int bow_add(Index *index, std::int64_t id, std::size_t n, const std::uint32_t *words,
            const double *weights) noexcept {
  try {
    const auto slot = index->slots.size();
    if (!index->slots.emplace(id, slot).second)
      return -2;
    std::size_t k = 0;
    try {
      for (; k < n; ++k)
        index->words[words[k]].push_back({slot, weights[k]});
    } catch (...) {
      while (k)
        index->words.at(words[--k]).pop_back();
      index->slots.erase(id);
      throw;
    }
    return 0;
  } catch (...) {
    return -1;
  }
}

std::ptrdiff_t bow_query(const Index *index, std::size_t n, const std::uint32_t *words,
                         const double *weights, std::size_t count, const std::int64_t *eligible,
                         std::size_t limit, std::int64_t *ids, double *scores) noexcept {
  try {
    // Mark eligible slots once, including a separate flag for zero-valued hits.
    struct Score {
      bool allowed = false, hit = false;
      double sum = 0;
    };
    std::vector<Score> by_slot(index->slots.size());
    std::vector<std::int64_t> candidates;
    candidates.reserve(std::min(count, by_slot.size()));
    for (std::size_t i = 0; i < count; ++i) {
      const auto it = index->slots.find(eligible[i]);
      if (it == index->slots.end() || by_slot[it->second].allowed)
        continue;
      by_slot[it->second].allowed = true;
      candidates.push_back(eligible[i]);
    }
    // Preserve query word order and posting insertion order for exact FP64 sums.
    for (std::size_t k = 0; k < n; ++k) {
      const auto it = index->words.find(words[k]);
      if (it == index->words.end())
        continue;
      for (const auto &p : it->second) {
        auto &score = by_slot[p.slot];
        if (!score.allowed)
          continue;
        score.hit = true;
        score.sum += std::min(weights[k], p.weight);
      }
    }
    std::vector<Match> hits;
    hits.reserve(candidates.size());
    for (const auto id : candidates) {
      const auto &score = by_slot[index->slots.at(id)];
      if (score.hit)
        hits.push_back({id, score.sum});
    }
    const auto k = std::min(limit, hits.size());
    std::partial_sort(hits.begin(), hits.begin() + k, hits.end(),
                      [](const Match &a, const Match &b) {
                        return a.score == b.score ? a.id < b.id : a.score > b.score;
                      });
    for (std::size_t i = 0; i < k; ++i) {
      ids[i] = hits[i].id;
      scores[i] = hits[i].score;
    }
    return static_cast<std::ptrdiff_t>(k);
  } catch (...) {
    return -1;
  }
}
}
