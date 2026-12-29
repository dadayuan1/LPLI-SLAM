#include <cstddef>
#include <cmath>
#include <cstdint>
#include <cstring>

// Reader for the scan ring protocol in docs/wire.md.
namespace {
constexpr size_t slots = 32;
constexpr size_t stride = 4 * 1024 * 1024;
struct Header {
    uint64_t sequence, stamp, count, copy_ns;
};
static_assert(sizeof(Header) == 32 && offsetof(Header, copy_ns) == 24);
static_assert(__atomic_always_lock_free(sizeof(uint64_t), nullptr));
}
extern "C" size_t ring_bytes() { return slots*stride; }
extern "C" size_t ring_capacity() { return (stride-sizeof(Header))/16; }

// Returns XYZ and intensity planes in exactly the same order. A slot is
// released only once both planes have been copied to reader-owned memory.
extern "C" int take_scan(char* base, uint64_t seq, uint64_t* info, float* output) {
    if(!base || !seq || !info || !output) return -1;
    auto* h = reinterpret_cast<Header*>(base + (seq-1)%slots * stride);
    const uint64_t available = __atomic_load_n(&h->sequence, __ATOMIC_ACQUIRE);
    if (!available) return 0;
    if (available != seq || !h->count || h->count>ring_capacity()) return -1;
    info[0] = h->stamp;
    info[1] = h->copy_ns;
    const auto n = h->count;
    std::memcpy(output, reinterpret_cast<char*>(h)+sizeof(Header), 16*n);
    __atomic_store_n(&h->sequence, uint64_t(0), __ATOMIC_RELEASE);
    return int(n);
}

struct Point { float x,y,z; uint8_t r,g,b,seen; };
static_assert(sizeof(Point)==16);
extern "C" int publish_xyz(const float* xyz,const float* strength,int count,
                           const double* t, float near_m, Point* dst, float* intensity) {
    int m=0;
    for(int i=0;i<count;++i){
        const float x=xyz[3*i],y=xyz[3*i+1],z=xyz[3*i+2];
        if(x*x+y*y+z*z<near_m*near_m) continue;
        auto coord=[&](int k){return float(t[k]*x+t[k+1]*y+t[k+2]*z+t[k+3]);};
        dst[m]={coord(0),coord(4),coord(8),120,171,195,0};
        intensity[m]=strength[i];
        ++m;
    }
    return m;
}
