#pragma once
// V9-C2C3: IMU-only, non-authoritative pose extrapolation from last LIO posterior.
// No map or kf writes, no covariance claims. Corrected sensor timestamps only.
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <deque>
#include "lvi_imu_boundary.hpp"
namespace lvi_v9c2c3 {
struct Sample {
    std::int64_t ns=0;
    Eigen::Vector3d gyro=Eigen::Vector3d::Zero(),acc=Eigen::Vector3d::Zero();
};
struct Pose {
    Eigen::Vector3d p=Eigen::Vector3d::Zero(),v=Eigen::Vector3d::Zero();
    Eigen::Quaterniond q=Eigen::Quaterniond::Identity();
    double horizon_ms=0,max_gap_ms=0,rejected_span_ms=0;
};
class Predictor {
public:
    bool push(const Sample &s){
        if(s.ns<=0||!s.gyro.allFinite()||!s.acc.allFinite())return false;
        if(!imu_.empty()&&s.ns<=imu_.back().ns){
            if(s.ns==imu_.back().ns)return false;
            imu_.clear();valid_=false;return false;
        }
        imu_.push_back(s);
        while(imu_.size()>800)imu_.pop_front();
        return true;
    }
    void anchor(std::int64_t ns,const Pose &x,const Eigen::Vector3d &bg,
                const Eigen::Vector3d &ba,const Eigen::Vector3d &g,double accel_scale){
        valid_=ns>0&&x.p.allFinite()&&x.v.allFinite()&&std::isfinite(accel_scale)&&accel_scale>0;
        t0_=ns;x_=x;bg_=bg;ba_=ba;g_=g;scale_=accel_scale;
        // Retain one sample before the anchor for boundary interpolation.
        while(imu_.size()>2&&imu_[1].ns<t0_)imu_.pop_front();
    }
    bool predict(Pose &out,std::int64_t target_ns,std::int64_t max_horizon_ns=500000000LL)const{
        out=Pose{};
        if(!valid_||target_ns<=t0_||target_ns-t0_>max_horizon_ns||imu_.size()<2)return false;
        if(imu_.front().ns>t0_||imu_.back().ns<target_ns)return false;
        Pose z=x_;std::int64_t progressed=t0_;std::int64_t worst=0;
        for(std::size_t i=1;i<imu_.size();++i){
            const auto &a=imu_[i-1],&b=imu_[i];
            if(b.ns<=t0_)continue;
            if(a.ns>=target_ns)break;
            const auto step=b.ns-a.ns;
            if(step<=0)return false;
            worst=std::max(worst,step);
            const auto lo=std::max(a.ns,t0_), hi=std::min(b.ns,target_ns);
            if(hi<=lo)continue;
            const double dt=(hi-lo)*1e-9;
            if(step>25000000LL){
                // Even a boundary interpolation across a hole is not a valid prediction.
                out.rejected_span_ms+=(hi-lo)*1e-6;
            }
            if(out.rejected_span_ms>0){out.max_gap_ms=worst*1e-6;continue;}
            const double wa=lvi_imu_boundary::alpha(a.ns,b.ns,lo),wb=lvi_imu_boundary::alpha(a.ns,b.ns,hi);
            const Eigen::Vector3d omega=(a.gyro+(b.gyro-a.gyro)*(.5*(wa+wb)))-bg_;
            const Eigen::Vector3d accel=(a.acc+(b.acc-a.acc)*(.5*(wa+wb)))*scale_-ba_;
            const double angle=omega.norm()*dt;
            const Eigen::Quaterniond half=(angle>1e-12)?
                Eigen::Quaterniond(Eigen::AngleAxisd(.5*angle,omega.normalized())):
                Eigen::Quaterniond::Identity();
            const Eigen::Vector3d aw=(z.q*half)*accel+g_;
            z.p+=z.v*dt+.5*aw*dt*dt;z.v+=aw*dt;
            if(angle>1e-12)z.q=(z.q*Eigen::Quaterniond(Eigen::AngleAxisd(angle,omega.normalized()))).normalized();
            progressed=hi;
            if(progressed==target_ns)break;
        }
        if(progressed!=target_ns||!z.p.allFinite()||!z.v.allFinite())return false;
        z.horizon_ms=(target_ns-t0_)*1e-6;z.max_gap_ms=worst*1e-6;
        out=z;return true;
    }
    std::int64_t anchorNs()const{return t0_;}
    std::int64_t lastSampleNs()const{return imu_.empty()?0:imu_.back().ns;}
private:
    std::deque<Sample> imu_;
    bool valid_=false;std::int64_t t0_=0;
    Pose x_;
    Eigen::Vector3d bg_=Eigen::Vector3d::Zero(),ba_=Eigen::Vector3d::Zero(),g_=Eigen::Vector3d::Zero();
    double scale_=1;
};
}
