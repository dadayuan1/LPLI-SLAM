#include <dlfcn.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "LviGuidedDepth.h"

using Completion = ORB_SLAM3::LviGuidedDepth::Completion;
using Config = ORB_SLAM3::LviGuidedDepth::Config;
using Constructor = void (*)(Completion*, const cv::Mat&, const cv::Mat&, int64_t, const char*, Config);

extern "C" void guided_constructor(Completion*, const cv::Mat&, const cv::Mat&, int64_t, const char*, Config)
    asm("_ZN9ORB_SLAM314LviGuidedDepth10CompletionC1ERKN2cv3MatES5_lPKcNS0_6ConfigE");

extern "C" void guided_constructor(Completion* context, const cv::Mat& image,
                                    const cv::Mat& sparse, int64_t stamp, const char* stage, Config cfg)
{
    static const auto original = [] {
        void* handle = dlopen("libORB_SLAM3.so", RTLD_NOLOAD | RTLD_NOW);
        if (!handle) std::abort();
        auto function = reinterpret_cast<Constructor>(dlsym(handle,
            "_ZN9ORB_SLAM314LviGuidedDepth10CompletionC1ERKN2cv3MatES5_lPKcNS0_6ConfigE"));
        if (!function || function == guided_constructor) std::abort();
        return function;
    }();
    const char* end = std::getenv("LVI_INIT_SPAN_END_NS");
    const int64_t init_end_ns = end ? std::strtoll(end,nullptr,10) : 0;
    // Stamp conversion through floating-point seconds may shift a frame by
    // a fraction of a microsecond. Never change subsequent keyframe depth.
    if (std::strcmp(stage, "initial") == 0 && init_end_ns > 0) {
        const auto key = stamp <= init_end_ns + 2000
            ? "LVI_INIT_SPAN_EARLY_M" : "LVI_INIT_SPAN_LATE_M";
        const auto value = std::getenv(key);
        if (value) cfg.maxSpan = std::strtof(value, nullptr);
    }
    std::fprintf(stderr, "[INIT-SPAN-CHECK] stamp=%ld stage=%s span=%.2f radius=%d\n", long(stamp), stage, cfg.maxSpan, cfg.radius);
    original(context, image, sparse, stamp, stage, cfg);
}
