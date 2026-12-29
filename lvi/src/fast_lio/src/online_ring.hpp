#pragma once

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

// Single producer, single reader. The reader releases each slot after copying.
// Never block tracking for a slow or detached viewer.
namespace online_cloud {
constexpr size_t slots = 32;
constexpr size_t stride = 4 * 1024 * 1024;
struct Header {
    uint64_t sequence, stamp, count, copy_ns;
};
static_assert(sizeof(Header) == 32 && __atomic_always_lock_free(8, nullptr));

class Publisher {
    char* data = nullptr;
    uint64_t next = 1;
public:
    Publisher() {
        if (!std::getenv("LVI_ONLINE_RING")) return;
        const int fd = open("deskew.ring", O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (fd < 0) {
            std::perror("deskew.ring");
            return;
        }
        constexpr size_t bytes = slots * stride;
        if (posix_fallocate(fd, 0, bytes) == 0) {
            void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            if (p != MAP_FAILED) data = static_cast<char*>(p);
        }
        close(fd);
        if (!data) std::fprintf(stderr, "Cannot allocate online cloud ring\n");
    }
    ~Publisher() { if (data) munmap(data, slots * stride); }
    template<class Points, class Scan>
    void publish(uint64_t stamp, const Points& points, const Scan& scan) {
        static_assert(sizeof(typename Points::value_type) == 12);
        if (!data) return;
        auto start = std::chrono::steady_clock::now();
        auto* h = reinterpret_cast<Header*>(data + (next-1) % slots * stride);
        size_t size = points.size() * 16;
        if (size > stride-sizeof(Header) || __atomic_load_n(&h->sequence, __ATOMIC_ACQUIRE)) {
            std::fprintf(stderr, "Online queue unavailable at %llu, disabling export\n",
                         static_cast<unsigned long long>(stamp));
            munmap(data, slots * stride);
            data = nullptr;
            return;
        }
        h->stamp = stamp;
        h->count = points.size();
        // Same finite-point order as the existing projection cache. The optional
        // intensity plane belongs only to the reader, never to the estimator.
        auto* payload = reinterpret_cast<char*>(h) + sizeof(Header);
        std::memcpy(payload, points.data(), points.size()*12);
        auto* intensity = reinterpret_cast<float*>(payload + points.size()*12);
        size_t i = 0;
        for (const auto& p : scan) {
            if (!(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z))) continue;
            if (i >= points.size()) return;
            intensity[i++] = p.intensity;
        }
        if (i != points.size()) return;
        h->copy_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now()-start).count();
        __atomic_store_n(&h->sequence, next++, __ATOMIC_RELEASE);
    }
};
}
