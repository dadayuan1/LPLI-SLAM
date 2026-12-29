#include <lvi_unified/DenseProject.hpp>
#include <random>
#include <stdexcept>

using namespace lvi_unified;

namespace {
// Original scalar Brown-Conrady projection and full image z-buffer scan.
template<class Transform> inline std::vector<DensePixel> referenceProject(const DenseSnapshot&snapshot,
                                            const DenseProjectionRequest&q,Transform transform){
    if(!validProjection(q))throw std::invalid_argument("bad dense depth query");
    const size_t size=static_cast<size_t>(q.width)*q.height;
    const float nan=std::numeric_limits<float>::quiet_NaN();
    thread_local std::vector<float> zbuf;
    thread_local std::vector<DensePixel> pixel;
    zbuf.assign(size,nan);pixel.resize(size);
    // Rwc row-major; Rcw = Rwc.transpose().
    const double fx=q.K[0],fy=q.K[4],cx=q.K[2],cy=q.K[5];
    const auto coeff=[&q](size_t i){return i<q.D.size()?q.D[i]:0.;};
    const double k1=coeff(0),k2=coeff(1),p1=coeff(2),p2=coeff(3),
                 k3=coeff(4),k4=coeff(5),k5=coeff(6),k6=coeff(7);
    for(size_t scan_index=0;scan_index<snapshot.scans.size();++scan_index){
        const auto& scan=snapshot.scans[scan_index];
        if(!scan || !scan->worldPoints)continue;
        // Snapshot scans only contain formally committed data <= image timestamp.
        for(const auto&raw:*scan->worldPoints){
            const auto p=transform(scan_index,raw);
            const double dx=p.x-q.twc[0],dy=p.y-q.twc[1],dz=p.z-q.twc[2];
            const double x=q.Rwc[0]*dx+q.Rwc[3]*dy+q.Rwc[6]*dz;
            const double y=q.Rwc[1]*dx+q.Rwc[4]*dy+q.Rwc[7]*dz;
            const double z=q.Rwc[2]*dx+q.Rwc[5]*dy+q.Rwc[8]*dz;
            if(!std::isfinite(z)||z<q.minZ||z>q.maxZ)continue;
            const double xn=x/z,yn=y/z;
            // Same conservative undistorted frustum as the existing preprocessor.
            const double u0=fx*xn+cx,v0=fy*yn+cy;
            if(u0 < -q.margin || u0>q.width-1+q.margin ||
               v0 < -q.margin || v0>q.height-1+q.margin)continue;
            const double r2=xn*xn+yn*yn,r4=r2*r2,r6=r4*r2;
            const double den=1.+k4*r2+k5*r4+k6*r6;
            if(!std::isfinite(den)||std::abs(den)<1.e-8)continue;
            const double radial=(1.+k1*r2+k2*r4+k3*r6)/den;
            const double xd=xn*radial+2*p1*xn*yn+p2*(r2+2*xn*xn);
            const double yd=yn*radial+p1*(r2+2*yn*yn)+2*p2*xn*yn;
            const double u=fx*xd+cx,v=fy*yd+cy;
            if(!std::isfinite(u)||!std::isfinite(v)||u < -.5 || v < -.5 ||
               u>=q.width-.5 || v>=q.height-.5)continue;
            const int ui=static_cast<int>(std::lround(u));
            const int vi=static_cast<int>(std::lround(v));
            if(ui<0||ui>=q.width||vi<0||vi>=q.height)continue;
            const size_t i=static_cast<size_t>(vi)*q.width+ui;
            if(!std::isfinite(zbuf[i])||z<zbuf[i]){
                zbuf[i]=static_cast<float>(z);
                pixel[i]=DensePixel{static_cast<uint32_t>(i),
                    static_cast<float>(z),p.x,p.y,p.z};
            }
        }
    }
    std::vector<DensePixel> out;
    out.reserve(std::min(size,snapshot.pointCount));
    for(size_t i=0;i<size;++i)if(std::isfinite(zbuf[i]))out.push_back(pixel[i]);
    return out;
}

void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

void append(DenseSnapshot& snapshot, std::vector<PointXYZ> points) {
    auto scan = std::make_shared<DenseScan>();
    scan->formallyCommitted = true;
    snapshot.pointCount += points.size();
    scan->worldPoints = std::make_shared<std::vector<PointXYZ>>(std::move(points));
    snapshot.scans.push_back(scan);
}
}

int main() {
    DenseSnapshot snapshot;
    std::mt19937 seed(17);
    std::uniform_real_distribution<float> sample(-8.f, 8.f);
    for (int i = 0; i < 3; ++i) {
        std::vector<PointXYZ> points{{0, 0, NAN}, {INFINITY, 0, 1}, {0, 0, 0}, {0, 0, 2}};
        for (int k = 0; k < 4096; ++k)
            points.push_back({sample(seed), sample(seed), sample(seed) + 2.f});
        append(snapshot, std::move(points));
    }
    for (int i = 0; i < 16; ++i) {
        DenseProjectionRequest q;
        q.width = i % 2 ? 128 : 95;
        q.height = i % 3 ? 96 : 71;
        q.margin = i;
        q.K = {60, 0, 46.2, 0, 64.3, 35.4, 0, 0, 1};
        if (i % 4 == 1) q.D = {0., 0., 0., 0.};
        if (i % 4 == 2) q.D = {0.0982, -0.04, -0.001, 0.0132, 0.1};
        if (i % 4 == 3) q.D = {-0.08, 0.05, 0.001, 0.002, -0.213, 0.14, 0.08, 0.01};
        if (i >= 8) {
            q.Rwc = {0, -1, 0, 1, 0, 0, 0, 0, 1};
            q.twc = {0.5, -0.1, 0.8};
        }
        const auto transform = [](size_t index, PointXYZ p) {
            p.x += float(index) * .05f;
            return p;
        };
        const auto reference = referenceProject(snapshot, q, transform);
        const auto result = projectDenseMapped(snapshot, q, transform);
        require(!result.empty() && result.size() == reference.size(), "pixel count changed");
        for (size_t j = 0; j < result.size(); ++j) {
            const auto& a = result[j];
            const auto& b = reference[j];
            require(a.index == b.index && a.depth == b.depth &&
                    a.wx == b.wx && a.wy == b.wy && a.wz == b.wz, "z-buffer changed");
        }
    }

    DenseSnapshot edges;
    append(edges, {{64, 0, 1}, {0, 0, 2}, {0.1f, 0, 1}, {63, 0, 1}});
    append(edges, {{0.2f, 0, 1}});
    DenseProjectionRequest q;
    q.width = 65;
    q.height = 1;
    auto pixels = projectDense(edges, q);
    require(pixels.size() == 3 && pixels[0].index == 0 && pixels[0].wx == 0.1f &&
            pixels[1].index == 63 && pixels[2].index == 64, "tie or word boundary");
    require(projectDense({}, q).empty(), "stale visibility from previous frame");
    q.width = -1;
    try {
        projectDense(edges, q);
    } catch (const std::invalid_argument&) {
        return 0;
    }
    throw std::runtime_error("invalid image geometry accepted");
}
