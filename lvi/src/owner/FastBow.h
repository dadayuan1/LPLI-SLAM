// LVI local mapping, 2026-12-29. Adapted from the Oxford batch traversal.
// Uses the external DBoW2 vocabulary supplied by the private build.
#pragma once

#include "ORBVocabulary.h"
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace fastbow {
// Form pointers to the protected members of the base class. The caller's
// vocabulary remains an immutable ORBVocabulary, with no downcast or copy.
struct Access : public ORB_SLAM3::ORBVocabulary {
    static bool transform(const ORB_SLAM3::ORBVocabulary& voc, const cv::Mat& desc,
                          DBoW2::BowVector& words, DBoW2::FeatureVector& groups) {
        using namespace DBoW2;
        const auto& nodes = voc.*(&Access::m_nodes);
        const auto levels = voc.*(&Access::m_L);
        const auto mode = voc.*(&Access::m_weighting);
        const auto* scoring = voc.*(&Access::m_scoring_object);
        if (levels != 6 || desc.cols != 32 || desc.type() != CV_8UC1 || desc.empty() ||
            voc.empty() || (mode != TF && mode != TF_IDF)) return false;
        LNorm norm;
        if (!scoring || !scoring->mustNormalize(norm)) return false;

        // Commit only on success. A fallback must see the original vectors.
        BowVector bw;
        FeatureVector fv;
        constexpr int width = 16;
        for (int base = 0; base < desc.rows; base += width) {
            const int count = std::min(width, desc.rows - base);
            NodeId id[width] = {}, group[width] = {};
            std::uint64_t query[width][4];
            for (int i = 0; i < count; ++i)
                std::memcpy(query[i], desc.ptr(base + i), sizeof(query[i]));

            // Interleave independent walks. Preserve child order on ties and
            // group features four levels above the leaves, as KeyFrame does.
            for (int level = 1; level <= levels; ++level) {
                bool more = false;
                for (int i = 0; i < count; ++i) {
                    const auto& children = nodes[id[i]].children;
                    if (children.empty()) continue;
                    int best = 257;
                    const auto* q = query[i];
                    for (auto child : children) {
                        const auto& d = nodes[child].descriptor;
                        if (d.rows != 1 || d.cols != 32 || d.type() != CV_8UC1) return false;
                        std::uint64_t bin[4];
                        std::memcpy(bin, d.data, sizeof(bin));
                        const int dist = __builtin_popcountll(bin[0] ^ q[0])
                                       + __builtin_popcountll(bin[1] ^ q[1])
                                       + __builtin_popcountll(bin[2] ^ q[2])
                                       + __builtin_popcountll(bin[3] ^ q[3]);
                        if (dist < best) {
                            id[i] = child;
                            best = dist;
                        }
                    }
                    if (level == levels - 4) group[i] = id[i];
                    more |= !nodes[id[i]].children.empty();
                }
                if (!more) break;
            }
            for (int i = 0; i < count; ++i) {
                const auto& node = nodes[id[i]];
                if (!node.isLeaf() || !group[i]) return false;
                if (node.weight > 0) {
                    bw.addWeight(node.word_id, node.weight);
                    fv.addFeature(group[i], base + i);
                }
            }
        }
        bw.normalize(norm);
        words.swap(bw);
        groups.swap(fv);
        return true;
    }
};
} // namespace fastbow
