#pragma once
// DA-LVI C2C5C: dependency-free Brown-Conrady projector for committed dense LiDAR scans.
// Intrinsics and R_wc/t_wc are camera-frame quantities. No hidden LiDAR extrinsic.
#include <lvi_unified/Core.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace reference {using namespace lvi_unified;
struct DenseProjectionRequest {
    int width=0,height=0,margin=0;
    std::array<double,9> K{{1,0,0,0,1,0,0,0,1}};
    std::vector<double> D;
    std::array<double,9> Rwc{{1,0,0,0,1,0,0,0,1}};
    std::array<double,3> twc{{0,0,0}};
    double minZ=.3,maxZ=30.;
};
struct DensePixel {
    uint32_t index=0;
    float depth=0,wx=0,wy=0,wz=0;
};
inline bool validProjection(const DenseProjectionRequest&q){
    return q.width>0&&q.height>0&&q.width<=4096&&q.height<=4096&&
           static_cast<uint64_t>(q.width)*q.height<=6000000 &&
           q.margin>=0&&q.margin<=500&&q.K[0]>0&&q.K[4]>0&&
           q.minZ>0&&q.maxZ>q.minZ&&q.maxZ<=200&&
           (q.D.empty()||q.D.size()==4||q.D.size()==5||q.D.size()==8) &&
           std::all_of(q.K.begin(),q.K.end(),[](double a){return std::isfinite(a);}) &&
           std::all_of(q.Rwc.begin(),q.Rwc.end(),[](double a){return std::isfinite(a);}) &&
           std::all_of(q.twc.begin(),q.twc.end(),[](double a){return std::isfinite(a);}) &&
           std::all_of(q.D.begin(),q.D.end(),[](double a){return std::isfinite(a);});
}
inline std::vector<DensePixel> projectDense(const DenseSnapshot&snapshot,
                                            const DenseProjectionRequest&q){
    if(!validProjection(q))throw std::invalid_argument("bad dense depth query");
    const size_t size=static_cast<size_t>(q.width)*q.height;
    const float nan=std::numeric_limits<float>::quiet_NaN();
    std::vector<float> zbuf(size,nan);
    std::vector<DensePixel> pixel(size);
    // Rwc row-major; Rcw = Rwc.transpose().
    const double fx=q.K[0],fy=q.K[4],cx=q.K[2],cy=q.K[5];
    const auto coeff=[&q](size_t i){return i<q.D.size()?q.D[i]:0.;};
    const double k1=coeff(0),k2=coeff(1),p1=coeff(2),p2=coeff(3),
                 k3=coeff(4),k4=coeff(5),k5=coeff(6),k6=coeff(7);
    for(const auto&scan:snapshot.scans){
        if(!scan || !scan->worldPoints)continue;
        // Snapshot scans only contain formally committed data <= image timestamp.
        for(const auto&p:*scan->worldPoints){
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
} // namespace lvi_unified
