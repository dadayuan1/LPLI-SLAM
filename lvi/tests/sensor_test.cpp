#include "lvi_v9c2c3_predictor.hpp"
#include "pose_covariance.hpp"
#include "JointPolicy.h"
#include <iostream>
#include <stdexcept>
using namespace lvi_v9c2c3;
void check(bool ok){ if (!ok) throw std::runtime_error("sensor invariant failed"); }
int main(){
    constexpr auto t = 1000000000LL;
    for(int ms : {20,25,26,27,30,31}) {
        Predictor p;
        Pose out;
        Sample a{t,Eigen::Vector3d(0,0,1),Eigen::Vector3d(0,0,2)};
        check(p.push(a));
        check(!p.push(a));
        p.anchor(t,{},Eigen::Vector3d::Zero(),Eigen::Vector3d::Zero(),Eigen::Vector3d::Zero(),1.);
        check(!p.predict(out,t+10000000));
        a.ns+=ms*1000000;
        check(p.push(a));
        check(p.predict(out,t+10000000)==(ms<=25));
        if(ms<=25) {
            check(std::abs(out.v.z()-.02)<1e-12 && std::abs(out.p.z()-.0001)<1e-12);
            check(std::abs(Eigen::AngleAxisd(out.q).angle()-.01)<1e-10);
        } else check(std::abs(out.rejected_span_ms-10.)<1e-8);
        a.ns=t-1;
        check(!p.push(a) && !p.predict(out,t+10000000));
    }
    Eigen::Matrix<double,6,6> p=Eigen::Matrix<double,6,6>::Zero();
    p.diagonal()<<1,2,3,4,5,6;
    p(0,3)=p(3,0)=.5;
    auto R=Eigen::AngleAxisd(M_PI/2,Eigen::Vector3d::UnitZ()).toRotationMatrix();
    auto c=pose_covariance(p,R);
    check(c[0]==1 && c[7]==2 && c[14]==3 && std::abs(c[21]-5)<1e-12);
    check(std::abs(c[4]-.5)<1e-12 && std::abs(c[24]-.5)<1e-12);
    joint::LineSupport lines;
    lines.confirmed=8;lines.cells=3;lines.directions=2;
    check(joint::commitSupport(false,lines));
    --lines.directions;
    check(!joint::commitSupport(false,lines) && joint::commitSupport(true,lines));
    std::cout << "PASS sensor prediction, odometry covariance, line support\n";
}
