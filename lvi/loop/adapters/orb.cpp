#include <algorithm>
#include <exception>
#include <memory>
#include <opencv2/core.hpp>
#include "ORBextractor.h"
#include "ORBVocabulary.h"

struct VisualEngine {
  ORB_SLAM3::ORBextractor extractor{1000, 1.2f, 8, 15, 10};
  ORB_SLAM3::ORBVocabulary words;
};
extern "C" void *visual_open(const char *path) {
  try {
    auto engine = std::make_unique<VisualEngine>();
    if (!engine->words.loadFromTextFile(path))
      return nullptr;
    if (engine->words.getWeightingType() != DBoW2::TF_IDF ||
        engine->words.getScoringType() != DBoW2::L1_NORM)
      return nullptr;
    return engine.release();
  } catch (const std::exception &) {
    return nullptr;
  }
}
extern "C" void visual_close(void *handle) { delete static_cast<VisualEngine *>(handle); }
extern "C" int visual_extract(void *handle, const unsigned char *data, int h, int w, int capacity,
                              float *xy, unsigned char *descriptors, unsigned int *word_ids,
                              double *weights, int *word_count) {
  try {
    auto &engine = *static_cast<VisualEngine *>(handle);
    std::vector<cv::KeyPoint> keys;
    cv::Mat desc;
    std::vector<int> overlap{-1, -1};
    engine.extractor(cv::Mat(h, w, CV_8U, const_cast<unsigned char *>(data)), cv::noArray(), keys,
                     desc, overlap);
    if (static_cast<int>(keys.size()) > capacity)
      return -1;
    std::vector<cv::Mat> rows;
    rows.reserve(keys.size());
    for (int i = 0; i < desc.rows; ++i) {
      xy[2 * i] = keys[i].pt.x;
      xy[2 * i + 1] = keys[i].pt.y;
      std::copy_n(desc.ptr<unsigned char>(i), 32, descriptors + 32 * i);
      rows.push_back(desc.row(i));
    }
    DBoW2::BowVector bow;
    engine.words.transform(rows, bow);
    int j = 0;
    for (const auto &entry : bow) {
      word_ids[j] = entry.first;
      weights[j] = entry.second;
      ++j;
    }
    *word_count = j;
    return desc.rows;
  } catch (const std::exception &) {
    return -2;
  }
}
