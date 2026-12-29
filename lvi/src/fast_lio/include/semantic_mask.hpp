#pragma once

#include <cmath>
#include <cstddef>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <Eigen/Core>

namespace lvi_semantic {

inline bool validCamera(const sensor_msgs::msg::CameraInfo& camera) {
    if (!camera.width || !camera.height || camera.k[0]<=0 || camera.k[4]<=0)
        return false;
    if (!(camera.d.empty() || camera.d.size()==4 || camera.d.size()==5 || camera.d.size()==8))
        return false;
    if (!camera.d.empty() && camera.distortion_model!="plumb_bob" &&
        camera.distortion_model!="rational_polynomial") return false;
    for (const auto value:camera.k) if (!std::isfinite(value)) return false;
    for (const auto value:camera.d) if (!std::isfinite(value)) return false;
    return true;
}

inline bool validMask(const sensor_msgs::msg::Image& mask) {
    return mask.encoding=="mono8" && mask.width && mask.height &&
        mask.step>=mask.width && mask.data.size()>=static_cast<std::size_t>(mask.step)*mask.height;
}

// Input is a camera-frame point at the same ExposureStart as the mask.
// YOLO masks use distorted raw-image pixels. CameraInfo supplies that distortion.
inline bool masked(const Eigen::Vector3d& point, const sensor_msgs::msg::Image& mask,
                   const sensor_msgs::msg::CameraInfo& camera) {
    if (!point.allFinite() || point.z()<=0) return false;
    const double x=point.x()/point.z(), y=point.y()/point.z();
    const double r2=x*x+y*y, r4=r2*r2, r6=r4*r2;
    const auto coefficient=[&camera](std::size_t i) {
        return i<camera.d.size()?camera.d[i]:0.;
    };
    const double radial=(1.+coefficient(0)*r2+coefficient(1)*r4+coefficient(4)*r6)/
        (1.+coefficient(5)*r2+coefficient(6)*r4+coefficient(7)*r6);
    const double xd=x*radial+2.*coefficient(2)*x*y+coefficient(3)*(r2+2.*x*x);
    const double yd=y*radial+coefficient(2)*(r2+2.*y*y)+2.*coefficient(3)*x*y;
    const double u=camera.k[0]*xd+camera.k[1]*yd+camera.k[2];
    const double v=camera.k[3]*xd+camera.k[4]*yd+camera.k[5];
    if (!std::isfinite(u) || !std::isfinite(v) ||
        u<0 || v<0 || u>=camera.width || v>=camera.height) return false;
    const auto col=static_cast<std::size_t>(u*mask.width/camera.width);
    const auto row=static_cast<std::size_t>(v*mask.height/camera.height);
    return mask.data[row*mask.step+col]!=0;
}

} // namespace lvi_semantic
