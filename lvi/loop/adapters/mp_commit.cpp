// Read-only observation of the existing map ownership and KF export callbacks.
// Commit removed IDs before their matching ready marker, including empty batches.
// Replacement destinations remain authoritative in the existing alias snapshot.
#include "MapPoint.h"
#include <dlfcn.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <set>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace {
struct Journal {
  std::mutex mutex;
  std::vector<uint64_t> pending;
  std::set<std::tuple<uint64_t, uint64_t, bool>> seen;
  std::ofstream file;
  Journal() {
    const char *dir = std::getenv("LVI_DEPTH_STAGE_DIR");
    if (dir)
      file.open(std::string(dir) + "/loop_retired_ids.csv", std::ios::app);
  }
};
Journal &journal() {
  static Journal j;
  return j;
}
} // namespace

// Use the exact signatures exported by liblvi_async_owner. Wrapping only the
// two producer calls lets all local mapping, pose and matching code run normally.
namespace joint {
void pointRetired(uint64_t map, ORB_SLAM3::MapPoint *p) {
  static const auto next = reinterpret_cast<decltype(&pointRetired)>(
      dlsym(RTLD_NEXT, "_ZN5joint12pointRetiredEmPN9ORB_SLAM38MapPointE"));
  if (!next)
    throw std::runtime_error("Missing frontend pointRetired callback");
  const uint64_t id = p->mnId;
  next(map, p);
  if (map == 0) {
    auto &j = journal();
    std::lock_guard<std::mutex> guard(j.mutex);
    j.pending.push_back(id);
  }
}
} // namespace joint
extern "C" void before_ready(uint64_t, uint64_t, int64_t,
                             const char *) asm("_ZN9ORB_SLAM311LviBaExport8completeEmmlPKc");
void before_ready(uint64_t map, uint64_t kf, int64_t stamp, const char *stage) {
  static const auto next = reinterpret_cast<decltype(&before_ready)>(
      dlsym(RTLD_NEXT, "_ZN9ORB_SLAM311LviBaExport8completeEmmlPKc"));
  if (!next)
    throw std::runtime_error("Missing frontend complete callback");
  if (map == 0 && stage && (!strcmp(stage, "point") || !strcmp(stage, "line"))) {
    auto &j = journal();
    std::lock_guard<std::mutex> guard(j.mutex);
    if (j.seen.emplace(map, kf, !strcmp(stage, "point")).second) {
      j.file << map << ',' << kf << ',' << stamp << ',' << stage;
      for (auto id : j.pending)
        j.file << ',' << id;
      j.file << '\n' << std::flush;
      j.pending.clear();
    }
  }
  next(map, kf, stamp, stage);
}
