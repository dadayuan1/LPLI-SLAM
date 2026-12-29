// Incremental orthographic and camera views of an append-only point stream.
// A handle belongs to one serialized viewer. Callers supply a consistent prefix
// and all new gray assignments since their previous draw. No mmap is retained.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {
struct Point {
    float x, y, z;
    uint8_t r, g, b, observed;
};
static_assert(sizeof(Point) == 16);

constexpr float empty = -std::numeric_limits<float>::infinity();

// The nearest geometric and nearest colored points can be different. Keep
// both depths, so a later blue point cannot erase a still-visible observation.
struct Pixel {
    float front = empty, colored = empty;
    uint32_t owner = UINT32_MAX;
    uint8_t b = 28, g = 22, r = 16, gray = 0;

    void observe(float d, uint32_t id, uint8_t level) {
        // Break ties in scan order even when older points get colored later.
        if (d > colored || (d == colored && id < owner)) {
            colored = d;
            owner = id;
            gray = level;
        }
    }

    void write(uint8_t* out) const {
        if (colored != empty && colored >= front - .025f) {
            out[0] = out[1] = out[2] = gray;
        } else {
            out[0] = b;
            out[1] = g;
            out[2] = r;
        }
    }
};
static_assert(sizeof(Pixel) == 16);

struct Sample {
    Point p;
    uint32_t id;

    void observe(uint8_t gray) {
        p.r = p.g = p.b = gray;
        p.observed = 1;
    }
};

// Immutable point IDs index the original PLY. The map is a table of
// intervals, never a second point cloud. Every transform is absolute.
struct Block {
    uint32_t first;
    float m[12];

    bool operator==(const Block& b) const {
        return b.first == first && !std::memcmp(m, b.m, sizeof(m));
    }

    void apply(Point& p) const {
        const float x=p.x, y=p.y, z=p.z;
        p.x = m[0]*x + m[1]*y + m[2]*z + m[3];
        p.y = m[4]*x + m[5]*y + m[6]*z + m[7];
        p.z = m[8]*x + m[9]*y + m[10]*z + m[11];
    }
};

enum { gray_mode, reflectivity, elevation };

struct View {
    float m[12] = {};
    float top = 0;
    int w = 0, h = 0;
    uint32_t previous = 0, pending = 0;
    bool complete = false, perspective = false;
    std::vector<Pixel> pixels;
    static constexpr uint32_t run = 8;
    std::vector<Sample> samples;
    uint32_t sampling = 0;

    std::vector<Block> blocks;
    size_t block = 0;
    int mode = gray_mode;
    bool hide = false;

    // Either a sequential sweep through scan ranges or a late observation
    // of an arbitrary older ID. Cache the interval for consecutive IDs.
    inline void correct(Point& p, uint32_t id) {
        if (blocks.empty()) return;
        if (id < blocks[block].first ||
            (block+1 < blocks.size() && id >= blocks[block+1].first)) {
            block = size_t(std::upper_bound(blocks.begin(), blocks.end(), id,
                [](uint32_t n, const Block& b){return n < b.first;})-blocks.begin()-1);
        }
        blocks[block].apply(p);
    }

    template<bool camera> void project(Point p, uint32_t id, uint16_t color, const float* intensity) {
        if (hide && !color && !p.observed) return;
        correct(p,id);
        if (-p.z > top) return;
        float u = m[0]*p.x + m[1]*p.y + m[2]*p.z + m[3];
        float v = m[4]*p.x + m[5]*p.y + m[6]*p.z + m[7];
        float d;
        if constexpr (camera) {
            // The caller folds intrinsics, image orientation and pixel-center
            // offsets into the first two rows. Row three is optical depth (m).
            const float z = m[8]*p.x + m[9]*p.y + m[10]*p.z + m[11];
            if (!(z > .05f)) return;
            u /= z;
            v /= z;
            d = -z;
        }
        if (!(u >= 0 && v >= 0 && u < w && v < h)) return;
        if constexpr (!camera)
            d = m[8]*p.x + m[9]*p.y + m[10]*p.z + m[11];
        if (!std::isfinite(d)) return;
        Pixel& px = pixels[int(u) + w*int(v)];
        if (d > px.front) {
            px.front = d;
            if (mode == reflectivity) {
                const float a = intensity[id];
                px.b = px.g = px.r = uint8_t(std::clamp(std::isfinite(a) ? a : 0.f, 0.f, 255.f));
            } else if (mode == elevation) {
                // Display height is -world z. Low, middle, high are blue, teal, gold.
                const float a = std::clamp((2.f-p.z)/14.f, 0.f, 1.f);
                px.b = uint8_t(245.f - 183.f*a);
                px.g = uint8_t(112.f + 110.f*std::min(1.f, 2.f*a));
                px.r = uint8_t(42.f + 210.f*std::max(0.f, 2.f*a-1.f));
            } else {
                px.b = p.b;
                px.g = p.g;
                px.r = p.r;
            }
        }
        if (mode == gray_mode && (color || p.observed)) px.observe(d, id, color ? uint8_t(color-1) : p.r);
    }

    static Point load(const uint8_t* base, uint32_t id) {
        Point p;
        // A variable length PLY header need not be float aligned.
        std::memcpy(&p, base + sizeof(Point)*size_t(id), sizeof(Point));
        return p;
    }

    template<bool camera>
    void range(const uint8_t* base, const uint16_t* colors, uint32_t begin, uint32_t end, const float* intensity) {
        for (uint32_t i = begin; i < end; ++i)
            project<camera>(load(base, i), i, colors[i], intensity);
    }

    // Each power-of-two stratum inherits one of the samples from its two
    // children. Doubling the stride thus keeps a strict subset of the old
    // sample, instead of switching to a different set as the map grows.
    static uint32_t choose(uint32_t start, uint32_t step) {
        for (uint32_t bit = step/2; bit; bit >>= 1)
            if (start * 2654435769u & 0x80000000u) start |= bit;
        return start;
    }

    // Keep the interactive subset contiguous. At most one run is cached
    // per stratum, so finding a cached point by acquisition id is O(1).
    void update_samples(uint32_t n, const uint32_t* events, int updated) {
        if (n < previous || size_t(updated) > samples.size()) samples.clear();
        if (samples.empty()) return;
        for (int i = 0; i < updated; ++i) {
            const uint32_t* event = events + 2*size_t(i);
            const uint32_t id = event[0];
            const uint32_t j = id/(sampling*run)*run + id%run;
            if (j < samples.size() && samples[j].id == id && event[1] <= 255)
                samples[j].observe(uint8_t(event[1]));
        }
    }

    // Temporary motion preview only. Keep at least one complete recent ring
    // slot, then sample short runs from evenly spaced strata of older scans.
    template<bool camera>
    uint32_t preview(const uint8_t* base, const uint16_t* colors, uint32_t n, const float* intensity) {
        constexpr uint32_t recent = 175000, budget = 1000000;
        uint32_t history = n > recent ? n-recent : 0;
        uint32_t step = 1;
        while (history > budget*uint64_t(step)) step *= 2;
        if (step != sampling) {
            samples.clear();
            sampling = step;
        }
        if (step == 1) {
            range<camera>(base, colors, 0, n, intensity);
            return n;
        }
        const uint32_t stride = step*run;
        if (samples.capacity() < budget) samples.reserve(budget);
        const uint32_t blocks = history/stride;
        for (uint32_t block = samples.size()/run; block < blocks; ++block) {
            const uint32_t id = choose(block*step, step)*run;
            for (uint32_t j = id; j < id+run; ++j) {
                samples.push_back({load(base, j), j});
                if (colors[j]) samples.back().observe(uint8_t(colors[j]-1));
            }
        }
        for (const Sample& s : samples) project<camera>(s.p, s.id, 0, intensity);
        const uint32_t start = blocks*stride;
        range<camera>(base, colors, start, n, intensity);
        return uint32_t(samples.size()) + n-start;
    }

    // Width affects only the final image. It never changes the depth buffer.
    // Clip at the canvas border rather than wrapping into the next row.
    template<int diameter> void resolve(uint8_t* dst) const {
        constexpr int low = diameter/2, high = (diameter-1)/2;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const Pixel* best = &pixels[x + y*w];
                if constexpr (diameter > 1) {
                    for (int v = std::max(0,y-low); v <= std::min(h-1,y+high); ++v) {
                        const Pixel* row = &pixels[v*w];
                        for (int u = std::max(0,x-low); u <= std::min(w-1,x+high); ++u)
                            if (row[u].front > best->front) best = row+u;
                    }
                }
                best->write(dst);
                dst += 3;
            }
        }
    }
};
} // namespace

extern "C" void* draw_create() {
    try { return new View(); } catch (...) { return nullptr; }
}

extern "C" void draw_free(void* handle) {
    delete static_cast<View*>(handle);
}

extern "C" uint32_t draw_pending(void* handle) {
    return handle ? static_cast<View*>(handle)->pending : 0;
}

extern "C" void draw_reset(void* handle) {
    if (auto* v=static_cast<View*>(handle)) {
        v->complete=false;
        v->samples.clear();
        v->previous=v->pending=0;
    }
}

template<bool camera>
static int render(void* handle, const uint8_t* base, const uint16_t* colors,
                  int count, const uint32_t* events, int updated,
                  const float* matrix, int w, int h, float top,
                  int size, int fast, uint8_t* bgr, const uint32_t* starts=nullptr,
                  const float* transforms=nullptr, int blocks=0, const float* intensity=nullptr,
                  int mode=gray_mode, bool hide=false) {
    if (!handle || count < 0 || (count && (!base || !colors)) || !matrix || !bgr ||
        updated < 0 || (updated && !events) || w < 1 || h < 1 || w > 4096 || h > 4096 ||
        std::isnan(top) || (size != 1 && size != 2 && size != 3 && size != 5) ||
        (fast < 0 || fast > 2)) return -1;
    for (int i = 0; i < 12; ++i)
        if (!std::isfinite(matrix[i])) return -1;

    View& v = *static_cast<View*>(handle);
    const auto n = uint32_t(count);
    if (blocks < 0 || blocks > count || (blocks && (!starts || !transforms || *starts)) ||
        mode < gray_mode || mode > elevation || (mode == reflectivity && !intensity)) return -1;
    try {
        std::vector<Block> table(size_t(blocks),Block{});
        for (int i=0; i<blocks; ++i) {
            if (starts[i]>=n || (i && starts[i]<=starts[i-1])) return -1;
            table[i].first=starts[i];
            std::memcpy(table[i].m,transforms+size_t(i)*12,sizeof(table[i].m));
            for (float x: table[i].m) if (!std::isfinite(x)) return -1;
        }
        if (table!=v.blocks || mode!=v.mode || hide!=v.hide) {
            v.blocks.swap(table);
            v.block=0;
            v.complete=false;
            v.mode=mode;
            v.hide=hide;
        }
        const bool extend = fast != 1 && v.complete && v.perspective == camera &&
                            v.previous <= n && v.w == w && v.h == h && v.top == top &&
                            !std::memcmp(v.m, matrix, sizeof(v.m));
        v.update_samples(n, events, updated);
        if (!extend) {
            v.complete = false;
            v.perspective = camera;
            v.pixels.assign(size_t(w)*h, Pixel{});
            std::memcpy(v.m, matrix, sizeof(v.m));
            v.w = w;
            v.h = h;
            v.top = top;
            v.previous = 0;
            v.pending = 0;
        }
        // 1 = motion preview. 2 = live, restoring the full buffer after a
        // camera/graph/colour change. Draw current returns immediately and
        // revisit the unprocessed prefix in bounded newest-first chunks.
        uint32_t processed = 0;
        if (fast == 1 || (fast == 2 && !extend && n > 2000000)) {
            processed = v.preview<camera>(base, colors, n, intensity);
            if (fast == 2) v.pending = n;
        } else {
            v.range<camera>(base, colors, v.previous, n, intensity);
            processed = n - v.previous;
            const uint32_t older = (fast == 2 && v.pending > 2000000) ? v.pending-2000000 : 0;
            v.range<camera>(base, colors, older, v.pending, intensity);
            processed += v.pending - older;
            v.pending = older;
            // New points, including ones recolored between two draws, have
            // just read the latest table. Only revisit the older prefix.
            if (extend && (hide || mode == gray_mode)) {
                for (int i = 0; i < updated; ++i) {
                    const uint32_t* event = events + 2*size_t(i);
                    if (event[0] < v.previous && event[1] <= 255)
                        v.project<camera>(v.load(base, event[0]), event[0], uint16_t(event[1]+1), intensity);
                }
            }
        }
        v.previous = n;
        v.complete = fast != 1;
        switch (size) {
            case 1: v.resolve<1>(bgr); break;
            case 2: v.resolve<2>(bgr); break;
            case 3: v.resolve<3>(bgr); break;
            case 5: v.resolve<5>(bgr); break;
        }
        return int(processed);
    } catch (...) {
        v.complete = false;
        return -2;
    }
}

extern "C" int draw_frame(void* handle, const uint8_t* base, const uint16_t* colors,
                          int count, const uint32_t* events, int updated,
                          const float* matrix, int w, int h, float top,
                          int size, int fast, uint8_t* bgr) {
    return render<false>(handle, base, colors, count, events, updated,
                         matrix, w, h, top, size, fast, bgr);
}

extern "C" int draw_camera(void* handle, const uint8_t* base, const uint16_t* colors,
                           int count, const uint32_t* events, int updated,
                           const float* matrix, int w, int h, float top,
                           int size, int fast, uint8_t* bgr) {
    return render<true>(handle, base, colors, count, events, updated,
                        matrix, w, h, top, size, fast, bgr);
}

extern "C" int draw_blocks(void* handle, const uint8_t* base, const uint16_t* colors,
                           int count, const uint32_t* events, int updated,
                           const float* matrix, int w, int h, float top,
                           int size, int fast, uint8_t* bgr,
                           const uint32_t* starts, const float* transforms,
                           int blocks, const float* intensity, int mode, int hide, int camera) {
    const auto raster = camera ? render<true> : render<false>;
    return raster(handle, base, colors, count, events, updated, matrix, w, h, top,
                  size, fast, bgr, starts, transforms, blocks, intensity, mode, hide);
}
