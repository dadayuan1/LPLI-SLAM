// Single-writer grayscale fusion. No tracking state or mutable coordinates.
// Store only source point indices and small boxes, even on long trajectories.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace {
constexpr int W=720, H=540, TILE=16, TW=(W+TILE-1)/TILE, TH=(H+TILE-1)/TILE;
constexpr unsigned LEAF=48, FAN=8;
constexpr int MAX_POINTS=(4*1024*1024-32)/16;
constexpr float INF=std::numeric_limits<float>::infinity();
struct Vec { float x,y,z; };
struct Point { Vec xyz; uint8_t r,g,b,observed; };
struct Event { uint32_t id,gray; };
static_assert(sizeof(Point)==16 && sizeof(Vec)==12 && sizeof(Event)==8);
using Mat=std::array<double,12>;
Vec apply(const float* m,Vec p) {
    return {m[0]*p.x+m[1]*p.y+m[2]*p.z+m[3],
            m[4]*p.x+m[5]*p.y+m[6]*p.z+m[7],
            m[8]*p.x+m[9]*p.y+m[10]*p.z+m[11]};
}

// Subtract the camera offset in double precision on longer trajectories.
Vec apply(const double* m,Vec p) {
    return {float(m[0]*p.x+m[1]*p.y+m[2]*p.z+m[3]),
            float(m[4]*p.x+m[5]*p.y+m[6]*p.z+m[7]),
            float(m[8]*p.x+m[9]*p.y+m[10]*p.z+m[11])};
}

// camera = T_camera_native. Slot k of the immutable epoch supplies C_k.
// Project history via T_camera_native * inverse(C_current) * C_history.
Mat relative(const double* camera,const double* current,const double* history) {
    Mat m{};
    if(current==history) {
        std::copy_n(camera,12,m.begin());
        return m;
    }
    double a[9];
    for(int i=0;i<3;++i) {
        double t=camera[4*i+3];
        for(int j=0;j<3;++j) {
            double v=0;
            for(int k=0;k<3;++k) v+=double(camera[4*i+k])*current[4*j+k];
            a[3*i+j]=v;
            t+=v*(history[4*j+3]-current[4*j+3]);
        }
        m[4*i+3]=t;
        for(int j=0;j<3;++j) {
            double v=0;
            for(int k=0;k<3;++k) v+=a[3*i+k]*history[4*k+j];
            m[4*i+j]=v;
        }
    }
    return m;
}

struct UV { float u,v,z; int pixel; };
bool project(Vec p,const float* k,UV& uv) {
    if(!(p.z>.05f)) return false;
    float x=k[0]*p.x/p.z+k[2], y=k[1]*p.y/p.z+k[3];
    if(!(x>=0 && x<=W-1 && y>=0 && y<=H-1)) return false;
    uv={x,y,p.z,int(x+.5f)+int(y+.5f)*W};
    return true;
}
uint8_t sample(const uint8_t* image,const UV& uv) {
    int x=std::min(int(uv.u),W-2),y=std::min(int(uv.v),H-2);
    float fx=uv.u-float(x),fy=uv.v-float(y);
    const uint8_t* p=image+y*W+x;
    float a=p[0]+fx*(p[1]-p[0]), b=p[W]+fx*(p[W+1]-p[W]);
    return uint8_t(a+fy*(b-a)+.5f);
}

// Compute the minimum over a 5x5 neighbourhood in two linear passes.
// Each pixel still has its own depth and its own original image sample.
struct Range { float lo=INF,hi=-INF; };
struct Depth {
    std::vector<float> z=std::vector<float>(W*H),tmp=z;
    Range tiles[TH*TW];
    void clear() { std::fill(z.begin(),z.end(),INF); }
    void finish() {
        for(int y=0;y<H;y++) {
            const float* p=z.data()+y*W;
            float* r=tmp.data()+y*W;
            for(int x=0;x<W;++x) {
                r[x]=std::min(std::min(p[std::max(0,x-2)],p[std::max(0,x-1)]),
                    std::min(p[x],std::min(p[std::min(W-1,x+1)],p[std::min(W-1,x+2)])));
            }
        }
        std::fill_n(tiles,TW*TH,Range{});
        for(int y=0;y<H;y++) {
            const auto p=[&](int i){return tmp.data()+std::clamp(y+i,0,H-1)*W;};
            auto a=p(-2), b=p(-1), c=p(0), d=p(1), e=p(2);
            float* r=z.data()+y*W;
            for(int x=0;x<W;x++)
                r[x]=std::min(std::min(a[x],b[x]),std::min(c[x],std::min(d[x],e[x])));
            for(int t=0;t<TW;++t) {
                Range& h=tiles[y/TILE*TW+t];
                for(int x=t*TILE;x<std::min((t+1)*TILE,W);++x) {
                    float v=r[x];
                    h.lo=std::min(v,h.lo);
                    if(v<INF) h.hi=std::max(v,h.hi);
                }
            }
        }
    }
};

// Native-space 4 cm Morton keys are only a locality heuristic. Wrapped keys
// may put distant points in one leaf. Actual bounds use exact source XYZ.
uint32_t spread(float v) {
    uint32_t u=uint32_t(int(std::floor(v*25.f)))&1023;
    u=(u|(u<<16))&0x030000ffu;
    u=(u|(u<<8))&0x0300f00fu;
    u=(u|(u<<4))&0x030c30c3u;
    return (u|(u<<2))&0x09249249u;
}
uint32_t morton(Vec v){return spread(v.x)|(spread(v.y)<<1)|(spread(v.z)<<2);}
struct Key { uint32_t code,id; };
struct Box {
    Vec lo{INF,INF,INF},hi{-INF,-INF,-INF};
    unsigned left=0;
    void extend(Vec p) {
        lo={std::min(lo.x,p.x),std::min(lo.y,p.y),std::min(lo.z,p.z)};
        hi={std::max(hi.x,p.x),std::max(hi.y,p.y),std::max(hi.z,p.z)};
    }
};
struct Scan {
    // The Python owner keeps the source PLY mapping alive until paint_free.
    const Point* source;
    uint32_t offset;
    std::vector<uint32_t> ids;
    std::vector<std::vector<Box>> levels;
    unsigned cursor=0;

    Scan(const Point* data,uint32_t first,std::vector<Key>& keys,std::vector<Key>& scratch)
        : source(data),offset(first) {
        if(keys.empty()) return;
        scratch.resize(keys.size());
        for(unsigned shift=0;shift<30;shift+=10) {
            unsigned counts[1024]={};
            for(auto k:keys) ++counts[(k.code>>shift)&1023];
            unsigned sum=0;
            for(auto& c:counts) { unsigned n=c;c=sum;sum+=n; }
            for(auto k:keys) scratch[counts[(k.code>>shift)&1023]++]=k;
            keys.swap(scratch);
        }
        ids.resize(keys.size());
        levels.emplace_back((keys.size()+LEAF-1)/LEAF);
        for(unsigned i=0;i<keys.size();++i) {
            ids[i]=keys[i].id;
            Box& b=levels[0][i/LEAF];
            b.extend(source[ids[i]].xyz);
            ++b.left;
        }
        while(levels.back().size()>1) {
            auto& prev=levels.back();
            std::vector<Box> next((prev.size()+FAN-1)/FAN);
            for(unsigned i=0;i<prev.size();++i) {
                Box& b=next[i/FAN];
                b.extend(prev[i].lo); b.extend(prev[i].hi); b.left+=prev[i].left;
            }
            levels.push_back(std::move(next));
        }
    }
};

struct Search {
    const float* k;
    const uint8_t* photo;
    const Depth& depth;
    std::vector<Event>& updates;
    unsigned projections,boxes;
    Mat m{},abs_m{};
    bool full() const {return !projections||!boxes;}
    bool possible(const Box& b) const {
        Vec c{(b.lo.x+b.hi.x)*.5f,(b.lo.y+b.hi.y)*.5f,(b.lo.z+b.hi.z)*.5f};
        Vec e{(b.hi.x-b.lo.x)*.5f,(b.hi.y-b.lo.y)*.5f,(b.hi.z-b.lo.z)*.5f};
        Vec q=apply(m.data(),c), d=apply(abs_m.data(),e);
        float far=q.z+d.z+.0005f;
        if(far<.05f || k[0]*(q.x-d.x)>far*(W-k[2]) ||
            k[0]*(q.x+d.x)<-far*k[2] || k[1]*(q.y-d.y)>far*(H-k[3]) ||
            k[1]*(q.y+d.y)<-far*k[3]) return false;
        float near=q.z-d.z-.0005f;
        if(near<=.05f) return true;
        auto lower=[&](float x,float f,float o) {return o+f*x/(x>=0?far:near)-1.f;};
        auto upper=[&](float x,float f,float o) {return o+f*x/(x>=0?near:far)+1.f;};
        int x0=int(std::clamp(lower(q.x-d.x,k[0],k[2]),0.f,float(W-1)))/TILE;
        int x1=int(std::clamp(upper(q.x+d.x,k[0],k[2]),0.f,float(W-1)))/TILE;
        int y0=int(std::clamp(lower(q.y-d.y,k[1],k[3]),0.f,float(H-1)))/TILE;
        int y1=int(std::clamp(upper(q.y+d.y,k[1],k[3]),0.f,float(H-1)))/TILE;
        if((x1-x0+1)*(y1-y0+1)>16) return true;
        for(int y=y0;y<=y1;y++)
            for(int x=x0;x<=x1;x++) {
                const auto& t=depth.tiles[y*TW+x];
                if(t.hi>=near-.025f && t.lo<=far+.025f) return true;
            }
        return false;
    }

    // Each live ID appears in exactly one leaf. Queue rejected candidates
    // behind untested ones when the budget ends inside a leaf.
    void visit(Scan& s,unsigned level,unsigned i,unsigned left,unsigned right,unsigned width) {
        if(full() || i*width>=right || (i+1)*width<=left) return;
        Box& b=s.levels[level][i];
        if(!b.left) return;
        --boxes;
        if(!possible(b)) return;
        if(level) {
            unsigned end=std::min((i+1)*FAN,unsigned(s.levels[level-1].size()));
            for(unsigned j=i*FAN;j<end && !full();j++) {
                unsigned before=s.levels[level-1][j].left;
                visit(s,level-1,j,left,right,width/FAN);
                b.left-=before-s.levels[level-1][j].left;
            }
            return;
        }
        unsigned take=std::min(projections,b.left), n=0;
        auto ids=s.ids.data()+i*LEAF;
        for(unsigned j=0;j<take;++j) {
            uint32_t id=ids[j];
            UV uv;
            if(project(apply(m.data(),s.source[id].xyz),k,uv) &&
               std::abs(uv.z-depth.z[uv.pixel])<=.025f)
                updates.push_back({s.offset+id,sample(photo,uv)});
            else ids[n++]=id;
        }
        unsigned rest=b.left-take;
        if(rest) {
            std::memmove(ids+n,ids+take,rest*sizeof(*ids));
            std::rotate(ids,ids+n,ids+n+rest);
        }
        b.left=n+rest;
        projections-=take;
        s.cursor=rest?i:(i+1)%unsigned(s.levels[0].size());
    }

    void scan(Scan& s,const Mat& transform) {
        if(s.levels.empty()) return;
        m=transform;
        for(int i=0;i<12;i++) abs_m[i]=(i%4==3)?.0001f:std::abs(m[i]);
        unsigned top=unsigned(s.levels.size()-1);
        unsigned start=s.cursor, end=unsigned(s.levels[0].size()), width=1u<<(3*top);
        visit(s,top,0,start,end,width);
        if(start && !full()) visit(s,top,0,0,start,width);
        if(!s.levels.back()[0].left) {
            s.levels.clear();
            std::vector<uint32_t>().swap(s.ids);
        }
    }
};

struct Current { UV uv; uint32_t id; };
struct Painter {
    std::vector<Scan> scans;
    std::vector<Event> updates,direct;
    std::vector<Current> projected;
    std::vector<Key> keys,scratch;
    Depth depth;
    uint32_t total=0;
    size_t next=0;

    void revisit(const double* cam,const float* k,const uint8_t* photo,unsigned budget,
                 const double* rows,int count) {
        if(!budget || projected.empty() || scans.empty())return;
        Search search{k,photo,depth,updates,budget,budget/3+128};
        const auto transform=[&](size_t index)->const double* {
            if(!count) return nullptr;
            int lo=0,hi=count;
            while(lo+1<hi) {
                int mid=(lo+hi)/2;
                if(rows[mid*15+2]<=double(index)) lo=mid;
                else hi=mid;
            }
            return rows+lo*15+3;
        };
        auto curr=transform(scans.size());
        for(size_t i=0;i<scans.size()&&!search.full();i++) {
            size_t j=next;
            next=(next+1)%scans.size();
            if(scans[j].levels.empty()) continue;
            search.scan(scans[j],relative(cam,curr,transform(j)));
        }
    }

    int step(const float* xyz,int n,const float* world,const float* ext,const double* cam,
             const float* k,const uint8_t* photo,Point* dst,bool ready,
             const double* rows,int count,unsigned budget) {
        if(uint32_t(n)>UINT32_MAX-total) return -1;
        updates.clear();direct.clear();projected.clear();keys.clear();
        if(photo) depth.clear();
        for(int i=0;i<n;i++) {
            Vec w, q{};
            if(ready) {
                w=dst[i].xyz;
                if(photo) q=apply(cam,w);
            } else {
                Vec p{xyz[3*i],xyz[3*i+1],xyz[3*i+2]};
                if(!(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z))) return -1;
                w=apply(world,p);
                if(photo) q=apply(ext,p);
            }
            if(!(std::abs(w.x)<4e7f && std::abs(w.y)<4e7f && std::abs(w.z)<4e7f)) return -1;
            if(!ready) dst[i]={w,120,171,195,0};
            UV uv;
            if(photo && project(q,k,uv)) {
                depth.z[uv.pixel]=std::min(depth.z[uv.pixel],uv.z);
                projected.push_back({uv,unsigned(i)});
            }
        }
        if(!projected.empty()) {
            depth.finish();
            for(auto& d:projected) {
                if(d.uv.z-depth.z[d.uv.pixel]>.035f+.008f*d.uv.z) continue;
                uint8_t g=sample(photo,d.uv);
                direct.push_back({total+d.id,g});
                if(!ready) {
                    Point& p=dst[d.id]; p.r=p.g=p.b=g; p.observed=1;
                }
            }
            revisit(cam,k,photo,budget,rows,count);
        }
        // IDs are always absolute in output events and scan-local in the BVH.
        size_t j=0;
        for(unsigned i=0;i<unsigned(n);i++) {
            if(j<direct.size() && direct[j].id==total+i) {++j;continue;}
            keys.push_back({morton(dst[i].xyz),i});
        }
        scans.emplace_back(dst,total,keys,scratch);
        total+=n;
        return int(direct.size());
    }
};
} // namespace

extern "C" void* paint_create() {
    try {return new Painter;}
    catch(...) {return nullptr;}
}
extern "C" void paint_free(void* painter) {delete static_cast<Painter*>(painter);}
extern "C" int paint_step(void* handle,const float* xyz,int n,const float* world,
                          const float* ext,const double* cam,const float* k,const uint8_t* photo,
                          Point* dst,int ready,const double* rows,int count,unsigned budget,
                          const Event** updates,int* updated,const Event** direct) {
    if(!handle || !world || !ext || !cam || !k || n<0 || n>MAX_POINTS || (n&&((!xyz&&!ready)||!dst)) ||
       (count&&!rows) || count<0 || budget>144000 || !updates || !updated || !direct)
        return -1;
    try {
        auto& p=*static_cast<Painter*>(handle);
        int result=p.step(xyz,n,world,ext,cam,k,photo,dst,ready!=0,rows,count,budget);
        *updates=p.updates.data();
        *updated=int(p.updates.size());
        *direct=p.direct.data();
        return result;
    } catch(...) {return -2;}
}
