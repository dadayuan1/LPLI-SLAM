#pragma once
// Standalone numerical prototype. No map writes, ROS, or estimator priors.
// Quaternions use Ceres wxyz storage. q_wb rotates body to world.
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <ceres/ceres.h>
#include <ceres/rotation.h>

namespace probe {
template <class T> using V3 = Eigen::Matrix<T, 3, 1>;
template <class T> Eigen::Quaternion<T> Q(const T *p) {
  return {p[0], p[1], p[2], p[3]};
}
template <class T> V3<T> V(const T *p) { return {p[0], p[1], p[2]}; }
template <class T> V3<T> Log(const Eigen::Quaternion<T> &q) {
  T a[4] = {q.w(), q.x(), q.y(), q.z()}, r[3];
  ceres::QuaternionToAngleAxis(a, r);
  return V(r);
}
template <class T> Eigen::Quaternion<T> Exp(const V3<T> &x) {
  T q[4];
  ceres::AngleAxisToQuaternion(x.data(), q);
  return Q(q);
}
struct Camera {
  double fx = 350, fy = 350, cx = 360, cy = 270;
  Eigen::Quaterniond q_bc = Eigen::Quaterniond::Identity();
  Eigen::Vector3d t_bc = Eigen::Vector3d::Zero();
  template <class T> V3<T> inCamera(const T *q, const T *p, const T *pw) const {
    return q_bc.conjugate().cast<T>() *
           (Q(q).conjugate() * (V(pw) - V(p)) - t_bc.cast<T>());
  }
};
struct PointPixel {
  Camera c;
  double u, v, sigma;
  template <class T>
  bool operator()(const T *q, const T *p, const T *pw, T *r) const {
    auto pc = c.inCamera(q, p, pw);
    if (pc.z() <= T(.05))
      return false;
    r[0] = (T(c.fx) * pc.x() / pc.z() + T(c.cx - u)) / T(sigma);
    r[1] = (T(c.fy) * pc.y() / pc.z() + T(c.cy - v)) / T(sigma);
    return true;
  }
};
struct PointDepth {
  Camera c;
  double z, sigma;
  template <class T>
  bool operator()(const T *q, const T *p, const T *pw, T *r) const {
    r[0] = (c.inCamera(q, p, pw).z() - T(z)) / T(sigma);
    return true;
  }
};
// Infinite line has 4 DoF: SO(3) U plus signed distance alpha.
// n=alpha*U.col(0), d=U.col(1), ||d||=1, n dot d=0.
template <class T> void Line(const T *ql, const T *alpha, V3<T> &n, V3<T> &d) {
  n = Q(ql) * V3<T>(T(1), T(0), T(0)) * alpha[0];
  d = Q(ql) * V3<T>(T(0), T(1), T(0));
}
struct LinePixel {
  Camera c;
  Eigen::Vector4d uv;
  double sigma;
  template <class T>
  bool operator()(const T *q, const T *p, const T *line, T *r) const {
    V3<T> n, d;
    Line(line, line + 4, n, d);
    const auto q_wc = Q(q) * c.q_bc.cast<T>();
    const V3<T> p_wc = V(p) + Q(q) * c.t_bc.cast<T>();
    const V3<T> nc = q_wc.conjugate() * (n - p_wc.cross(d));
    const V3<T> dc = q_wc.conjugate() * d, cc = dc.cross(nc);
    for (int k = 0; k < 2; ++k) {
      V3<T> ray(T((uv[2 * k] - c.cx) / c.fx), T((uv[2 * k + 1] - c.cy) / c.fy),
                T(1));
      ray.normalize();
      const T cosine = dc.dot(ray), sep = T(1) - cosine * cosine;
      if (sep <= T(1e-10) || cc.dot(ray) * ray.z() / sep <= T(.05))
        return false;
    }
    V3<T> l(nc.x() / T(c.fx), nc.y() / T(c.fy),
            nc.z() - T(c.cx / c.fx) * nc.x() - T(c.cy / c.fy) * nc.y());
    const T den =
        ceres::sqrt(l.x() * l.x() + l.y() * l.y() + T(1e-24)) * T(sigma);
    r[0] = (l.x() * T(uv[0]) + l.y() * T(uv[1]) + l.z()) / den;
    r[1] = (l.x() * T(uv[2]) + l.y() * T(uv[3]) + l.z()) / den;
    return true;
  }
};
struct LineSupport {
  Camera c;
  Eigen::Vector3d pc;
  double sigma;
  template <class T>
  bool operator()(const T *q, const T *p, const T *line, T *r) const {
    V3<T> n, d;
    Line(line, line + 4, n, d);
    V3<T> pw =
        Q(q) * (c.q_bc.cast<T>() * pc.cast<T>() + c.t_bc.cast<T>()) + V(p);
    V3<T> e = (pw - d.cross(n)).cross(d) / T(sigma);
    Eigen::Map<V3<T>> result(r);
    result = e;
    return true;
  }
};
// Whiten common and differential displacement of a single fitted segment.
struct CorrelatedLineSupport {
  Camera camera;
  Eigen::Vector3d a, b;
  double common_sigma, differential_sigma;
  template<class T>
  bool operator()(const T* q, const T* p, const T* line, T* r) const {
    T first[3], second[3];
    if (!LineSupport{camera,a,1.}(q,p,line,first) ||
        !LineSupport{camera,b,1.}(q,p,line,second))
      return false;
    for (int i=0; i<3; ++i) {
      r[i]=(first[i]+second[i])/T(common_sigma);
      r[i+3]=(second[i]-first[i])/T(differential_sigma);
    }
    return true;
  }
};
struct Preintegration {
  double dt = 0;
  Eigen::Quaterniond dq = Eigen::Quaterniond::Identity();
  Eigen::Vector3d dv = Eigen::Vector3d::Zero(), dp = Eigen::Vector3d::Zero();
  Eigen::Vector3d bg0 = Eigen::Vector3d::Zero(), ba0 = Eigen::Vector3d::Zero();
  Eigen::Matrix3d JRg = Eigen::Matrix3d::Zero(), JVg = Eigen::Matrix3d::Zero(),
                  JVa = Eigen::Matrix3d::Zero(), JPg = Eigen::Matrix3d::Zero(),
                  JPa = Eigen::Matrix3d::Zero();
  Eigen::Matrix<double, 9, 9> sqrt_info =
      Eigen::Matrix<double, 9, 9>::Identity();
  Eigen::Vector3d gravity = {0, 0, -9.81};
};
struct Imu {
  Preintegration m;
  template <class T>
  bool operator()(const T *qi, const T *pi, const T *vi, const T *bgi,
                  const T *bai, const T *qj, const T *pj, const T *vj,
                  T *r) const {
    V3<T> dbg = V(bgi) - m.bg0.cast<T>(), dba = V(bai) - m.ba0.cast<T>();
    V3<T> dr = m.JRg.cast<T>() * dbg;
    auto corrected = m.dq.cast<T>() * Exp(dr);
    Eigen::Matrix<T, 9, 1> e;
    e.template segment<3>(0) =
        Log(corrected.conjugate() * Q(qi).conjugate() * Q(qj));
    e.template segment<3>(3) =
        Q(qi).conjugate() * (V(vj) - V(vi) - m.gravity.cast<T>() * T(m.dt)) -
        m.dv.cast<T>() - m.JVg.cast<T>() * dbg - m.JVa.cast<T>() * dba;
    e.template segment<3>(6) =
        Q(qi).conjugate() * (V(pj) - V(pi) - V(vi) * T(m.dt) -
                             m.gravity.cast<T>() * T(.5 * m.dt * m.dt)) -
        m.dp.cast<T>() - m.JPg.cast<T>() * dbg - m.JPa.cast<T>() * dba;
    Eigen::Map<Eigen::Matrix<T, 9, 1>> result(r);
    result = m.sqrt_info.cast<T>() * e;
    return true;
  }
};
struct ImuWithGravity {
  Preintegration m;
  template <class T>
  bool operator()(const T *qi, const T *pi, const T *vi, const T *bgi,
                  const T *bai, const T *qj, const T *pj, const T *vj,
                  const T *gravity, T *r) const {
    V3<T> dbg = V(bgi) - m.bg0.cast<T>(), dba = V(bai) - m.ba0.cast<T>();
    V3<T> dr = m.JRg.cast<T>() * dbg;
    auto corrected = m.dq.cast<T>() * Exp(dr);
    Eigen::Matrix<T, 9, 1> e;
    e.template segment<3>(0) =
        Log(corrected.conjugate() * Q(qi).conjugate() * Q(qj));
    e.template segment<3>(3) =
        Q(qi).conjugate() * (V(vj) - V(vi) - V(gravity) * T(m.dt)) -
        m.dv.cast<T>() - m.JVg.cast<T>() * dbg - m.JVa.cast<T>() * dba;
    e.template segment<3>(6) =
        Q(qi).conjugate() * (V(pj) - V(pi) - V(vi) * T(m.dt) -
                             V(gravity) * T(.5 * m.dt * m.dt)) -
        m.dp.cast<T>() - m.JPg.cast<T>() * dbg - m.JPa.cast<T>() * dba;
    Eigen::Map<Eigen::Matrix<T, 9, 1>> result(r);
    result = m.sqrt_info.cast<T>() * e;
    return true;
  }
};
struct BiasWalk {
  double inv_sigma;
  template <class T> bool operator()(const T *a, const T *b, T *r) const {
    for (int k = 0; k < 3; ++k)
      r[k] = T(inv_sigma) * (b[k] - a[k]);
    return true;
  }
};
} // namespace probe
