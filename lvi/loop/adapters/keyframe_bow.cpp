// Export the existing LocalMapping result once. No descriptor extraction or vocabulary work.
#include "KeyFrame.h"
#include "LviKfTiming.h"
#include <dlfcn.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace {
struct Orb {
  float x, y;
  unsigned char descriptor[32];
};
struct Word {
  uint32_t id;
  uint32_t reserved;
  double weight;
};
static_assert(sizeof(Orb) == 40 && sizeof(Word) == 16);

void publish(const ORB_SLAM3::KeyFrame &frame, const char *folder) {
  using namespace lvi_kf_detail;
  const auto begin = now();
  const auto &keys = frame.mvKeys;
  const auto &desc = frame.mDescriptors;
  if (desc.rows != static_cast<int>(keys.size()) ||
      (!keys.empty() && (desc.type() != CV_8UC1 || desc.cols != 32)))
    return;
  std::vector<Orb> points(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    points[i].x = keys[i].pt.x;
    points[i].y = keys[i].pt.y;
    std::memcpy(points[i].descriptor, desc.ptr(static_cast<int>(i)), 32);
  }
  std::vector<Word> words;
  words.reserve(frame.mBowVec.size());
  for (const auto &pair : frame.mBowVec)
    words.push_back({pair.first, 0, pair.second});
  // Preserve frontend feature indices. DBoW2 omits descriptors with zero
  // word weight, which must never be treated as belonging to a shared node.
  std::vector<uint32_t> nodes;
  if (!frame.mFeatVec.empty()) {
    nodes.assign(points.size(), UINT32_MAX);
    for (const auto &group : frame.mFeatVec) {
      for (const auto i : group.second) {
        if (i >= nodes.size() || nodes[i] != UINT32_MAX)
          return;
        nodes[i] = group.first;
      }
    }
  }
  // Bounded tmpfs slots. The reader validates the identity even after wraparound.
  const auto file = std::string(folder) + "/" + std::to_string(frame.mnId % 64) + ".bow";
  const auto tmp = file + ".partial";
  int64_t header[] = {nodes.empty() ? 1 : 2,
                      frame.mnOriginMapId,
                      static_cast<int64_t>(frame.mnId),
                      std::llround(frame.mTimeStamp * 1e9),
                      static_cast<int64_t>(points.size()),
                      static_cast<int64_t>(words.size())};
  std::ofstream out(tmp, std::ios::binary);
  out.write(reinterpret_cast<const char *>(header), sizeof(header));
  if (!points.empty())
    out.write(reinterpret_cast<const char *>(points.data()), points.size() * sizeof(Orb));
  if (!words.empty())
    out.write(reinterpret_cast<const char *>(words.data()), words.size() * sizeof(Word));
  if (!nodes.empty())
    out.write(reinterpret_cast<const char *>(nodes.data()), nodes.size() * sizeof(uint32_t));
  out.close();
  if (!out || std::rename(tmp.c_str(), file.c_str())) {
    std::remove(tmp.c_str());
    return;
  }
  const auto elapsed = now() - begin;
  static thread_local std::ofstream profile(std::string(folder) + "/export.csv", std::ios::app);
  profile << frame.mnId << ',' << header[3] << ',' << elapsed << '\n' << std::flush;
}
} // namespace

void ORB_SLAM3::KeyFrame::ComputeBoW() {
  using Fn = void (*)(KeyFrame *);
  static auto original =
      reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "_ZN9ORB_SLAM38KeyFrame10ComputeBoWEv"));
  if (!original)
    throw std::runtime_error("Missing original KeyFrame::ComputeBoW");
  original(this);
  static const char *folder = std::getenv("LVI_KF_BOW_DIR");
  // Only LocalMapping owns this publication. Tracking can also call ComputeBoW.
  const auto &p = lvi_kf_detail::current;
  if (folder && p.active && p.keyframe == this && p.id == mnId)
    publish(*this, folder);
}
