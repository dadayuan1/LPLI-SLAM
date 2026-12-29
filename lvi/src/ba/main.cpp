#include "EventWait.hpp"
#include "WindowBudget.hpp"
#include "factors.hpp"
#include "Marginalization.hpp"
#include "RadarWindow.hpp"
#include <omp.h>
#include "BootstrapTangent.hpp"
#include <Eigen/Eigenvalues>
#include <ImuTypes.h>
#include <algorithm>
#include <array>
#include <boost/property_tree/json_parser.hpp>
#include <boost/property_tree/ptree.hpp>
#include <cctype>
#include <ceres/product_manifold.h>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <thread>

struct AuditLoss : ceres::LossFunction {
 ceres::LossFunction* base; double scale=1;
 explicit AuditLoss(ceres::LossFunction* b):base(b){}
 ~AuditLoss(){delete base;}
 void Evaluate(double x,double* r)const override{if(base)base->Evaluate(x,r);else{r[0]=x;r[1]=1;r[2]=0;}for(int i=0;i<3;++i)r[i]*=scale;}
};
using namespace probe;
namespace fs = std::filesystem;
namespace pt = boost::property_tree;
using LineManifold = ceres::ProductManifold<ceres::QuaternionManifold,
                                            ceres::EuclideanManifold<1>>;
using Stamp = long long;
using Id = long long;
using M15 = Eigen::Matrix<double, 15, 15>;
// All metadata entries are flat scalar values. Preserve numeric/bool JSON types
// instead of property_tree's default stringification of every primitive.
void writeMetadata(const fs::path &path, const pt::ptree &tree) {
  std::ofstream f(path);
  f << "{\n";
  bool first = true;
  for (const auto &entry : tree) {
    if (!first)
      f << ",\n";
    first = false;
    const std::string value = entry.second.get_value<std::string>();
    char *end = nullptr;
    const double number = std::strtod(value.c_str(), &end);
    const bool numeric =
        !value.empty() && (std::isdigit(value[0]) || value[0] == '-') &&
        end == value.c_str() + value.size() && std::isfinite(number);
    f << "  " << std::quoted(entry.first) << ": ";
    if (numeric || value == "true" || value == "false")
      f << value;
    else
      f << std::quoted(value);
  }
  f << "\n}\n";
}
struct CSV {
  std::vector<std::string> header;
  std::map<std::string, size_t> col;
  std::vector<std::vector<std::string>> rows;
  static std::vector<std::string> split(std::string s) {
    if (!s.empty() && s.back() == '\r')
      s.pop_back();
    std::vector<std::string> v;
    std::stringstream f(s);
    std::string x;
    while (std::getline(f, x, ','))
      v.push_back(x);
    return v;
  }
  explicit CSV(const fs::path &p, bool required = true, std::uintmax_t* cursor = nullptr) {
    std::ifstream f(p);
    if (!f) {
      if (required)
        throw std::runtime_error("Missing CSV: " + p.string());
      return;
    }
    std::string s;
    if (!std::getline(f, s))
      throw std::runtime_error("Empty CSV: " + p.string());
    if (s.size() > 2 && (unsigned char)s[0] == 0xef)
      s = s.substr(3);
    header = split(s);
    for (size_t i = 0; i < header.size(); ++i)
      col[header[i]] = i;
    if(cursor && *cursor){
      if(fs::file_size(p)<*cursor)throw std::runtime_error("Append-only CSV truncated: "+p.string());
      f.seekg(*cursor);
    } else if(cursor) *cursor=static_cast<std::uintmax_t>(f.tellg());
    while (std::getline(f, s)) {
      if(cursor && f.eof())break; // leave incomplete final line for next request
      if(cursor)*cursor=static_cast<std::uintmax_t>(f.tellg());
      if (s.empty())
        continue;
      auto r = split(s);
      if (r.size() != header.size())
        throw std::runtime_error("Malformed row in " + p.string());
      rows.push_back(std::move(r));
    }
  }
  bool has(const std::string &k) const { return col.count(k); }
  double d(const std::vector<std::string> &r, const std::string &k) const {
    double v = std::stod(r.at(col.at(k)));
    if (!std::isfinite(v))
      throw std::runtime_error("Nonfinite " + k);
    return v;
  }
  Id id(const std::vector<std::string> &r, const std::string &k) const {
    return std::stoll(r.at(col.at(k)));
  }
};
struct State {
  double q[4] = {1, 0, 0, 0}, p[3] = {}, v[3] = {}, bg[3] = {}, ba[3] = {};
};
void setq(double *q, const Eigen::Quaterniond &a) {
  auto b = a.normalized();
  q[0] = b.w();
  q[1] = b.x();
  q[2] = b.y();
  q[3] = b.z();
}
void setv(double *p, const Eigen::Vector3d &a) {
  for (int i = 0; i < 3; ++i)
    p[i] = a[i];
}
struct Record {
  Stamp ns;
  State x;
  Eigen::Vector3d g;
  double scale;
  M15 cov;
  Eigen::Matrix<double,23,23> fullCov;
};
struct Node {
  Id id, map;
  Stamp ns;
  Camera cam;
  State x, raw;
  bool anchor = false, optimized = false;
  Id last_accepted_end = -1;
  Stamp last_accepted_ns = 0;
  double init_pose_delta = 0, init_rot_delta = 0;
};
struct PointObs {
  Id map, kf, id;
  double u, v, sigma;
  Eigen::Vector3d pw;
};
struct PointDepthObs {
  Id map, kf, id;
  double z, sigma;
};
struct LineObs {
  Id map, kf, id;
  Eigen::Vector4d uv;
  double sigma;
  Eigen::Vector3d a, b;
};
struct LineDepthObs {
  Id map, kf, id;
  Eigen::Vector3d a, b;
  double sigma, support_span, fit_rms;
};
struct Alias {
  Id map, from, to, event_kf;
  Stamp ns;
};
struct ImuSample {
  Stamp ns;
  Eigen::Vector3d w, a;
};
struct Config {
  Camera cam;
  Stamp bootstrap, end;
  double qg, qa, qbg, qba;
};

struct SharedState {double q[4]={1,0,0,0},t[3]={},g[3]={0,0,-9.809};};
std::vector<double*> navBlocks(State& s){return {s.q,s.p,s.v,s.bg,s.ba};}
std::vector<marginal::Block> navDescriptions(Id id){
 std::vector<marginal::Block> v;int index=0;
 for(auto name:{"q","p","v","bg","ba"}){marginal::Block b;b.key=std::to_string(id)+":"+name;b.kind=index==0?1:0;b.size=index++==0?4:3;v.push_back(b);}return v;
}
std::vector<marginal::Block> globalDescriptions(){return {{"global:q",1,4,{}},{"global:t",0,3,{}},{"global:g",2,3,{}}};}
std::vector<double*> allBlocks(State& s,SharedState& g){auto b=navBlocks(s);b.insert(b.end(),{g.q,g.t,g.g});return b;}
BootstrapTangent nativeState(const State& s,const SharedState& g){BootstrapTangent x;x.pos=V(s.p);x.rot=SO3(Q(s.q).toRotationMatrix());x.vel=V(s.v);x.bg=V(s.bg);x.ba=V(s.ba);x.offset_R_L_I=SO3(Q(g.q).toRotationMatrix());x.offset_T_L_I=V(g.t);x.grav=S2(V(g.g));return x;}
Eigen::Matrix<double,23,23> nativeJacobian(State s,SharedState g){
 auto base=nativeState(s,g);auto desc=navDescriptions(0);auto globals=globalDescriptions();desc.insert(desc.end(),globals.begin(),globals.end());Eigen::Matrix<double,23,23> J;int offset=0;
 for(size_t i=0;i<desc.size();++i){auto& b=desc[i];auto manifold=b.manifold();auto original=allBlocks(s,g);std::vector<double> value(original[i],original[i]+b.size);
  for(int k=0;k<b.tangent();++k){State plus=s,minus=s;SharedState gp=g,gm=g;auto ap=allBlocks(plus,gp),am=allBlocks(minus,gm);std::vector<double> delta(b.tangent(),0);delta[k]=1e-6;
   if(manifold){manifold->Plus(value.data(),delta.data(),ap[i]);delta[k]=-1e-6;manifold->Plus(value.data(),delta.data(),am[i]);}
   else {ap[i][k]+=1e-6;am[i][k]-=1e-6;}
   Eigen::Matrix<double,23,1> dp,dm;nativeState(plus,gp).boxminus(dp,base);nativeState(minus,gm).boxminus(dm,base);J.col(offset+k)=(dp-dm)/2e-6;
  }offset+=b.tangent();
 }return J;
}
SharedState loadShared(const fs::path& path,const Record& anchor){
 static std::map<std::string,std::uintmax_t> cursors;
 static std::map<std::string,std::vector<std::vector<std::string>>> rows;
 CSV c(path,true,&cursors[path.string()]);auto& saved=rows[path.string()];
 saved.insert(saved.end(),c.rows.begin(),c.rows.end());c.rows=saved;const std::vector<std::string>* row=nullptr;for(auto& r:c.rows)if(std::llabs(c.id(r,"stamp_ns")-anchor.ns)<2000){row=&r;break;}if(!row)throw std::runtime_error("missing full bootstrap metadata");
 SharedState s;Eigen::Matrix3d R;for(int i=0;i<3;++i)for(int j=0;j<3;++j)R(i,j)=c.d(*row,"R_IL"+std::to_string(i)+"_"+std::to_string(j));setq(s.q,Eigen::Quaterniond(R));for(int i=0;i<3;++i){s.t[i]=c.d(*row,"t_IL"+std::string(1,"xyz"[i]));s.g[i]=anchor.g[i];}return s;
}
struct PoseRegularizer {
  State reference;
  double position_sigma, angle_sigma;
  template<class T>
  bool operator()(const T* q, const T* p, T* residual) const {
    const auto rotation=Q(reference.q).conjugate().cast<T>()*Q(q);
    const V3<T> translation=V(p)-V(reference.p).cast<T>();
    Eigen::Map<Eigen::Matrix<T,6,1>> e(residual);
    e.template head<3>()=translation/T(position_sigma);
    e.template tail<3>()=Log(rotation)/T(angle_sigma);
    return true;
  }
};
struct InitPrior {
  State ref;
  M15 S;
  template <class T>
  bool operator()(const T *q, const T *p, const T *v, const T *bg, const T *ba,
                  T *r) const {
    Eigen::Matrix<T, 15, 1> e;
    e.template segment<3>(0) = Log(Q(ref.q).cast<T>().conjugate() * Q(q));
    e.template segment<3>(3) = V(p) - V(ref.p).cast<T>();
    e.template segment<3>(6) = V(v) - V(ref.v).cast<T>();
    e.template segment<3>(9) = V(bg) - V(ref.bg).cast<T>();
    e.template segment<3>(12) = V(ba) - V(ref.ba).cast<T>();
    Eigen::Map<Eigen::Matrix<T, 15, 1>> result(r);
    result = S.cast<T>() * e;
    return true;
  }
};
template <int N>
Eigen::Matrix<double, N, N> whitening(const Eigen::Matrix<double, N, N> &cov) {
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, N, N>> e(
      (cov + cov.transpose()) * .5);
  if (e.info() != Eigen::Success || e.eigenvalues().minCoeff() < -1e-8)
    throw std::runtime_error("Invalid covariance");
  return e.eigenvalues()
             .cwiseMax(1e-12)
             .array()
             .sqrt()
             .inverse()
             .matrix()
             .asDiagonal() *
         e.eigenvectors().transpose();
}
Config loadConfig(const fs::path &p) {
  pt::ptree tree;
  pt::read_json(p.string(), tree);
  Config c;
  Eigen::Matrix4d T;
  int i = 0;
  for (auto &r : tree.get_child("T_BC")) {
    if (i >= 4 || r.second.size() != 4) throw std::runtime_error("T_BC must be 4x4");
    int j = 0;
    for (auto &v : r.second) {
      T(i, j++) = v.second.get_value<double>();
    }
    if (j != 4)
      throw std::runtime_error("T_BC columns");
    ++i;
  }
  if (i != 4 || !T.allFinite() || !T.row(3).isApprox(Eigen::RowVector4d(0,0,0,1),1e-8) || T.block<3,3>(0,0).determinant() <= 0 || (T.block<3, 3>(0, 0).transpose() * T.block<3, 3>(0, 0) -
                 Eigen::Matrix3d::Identity())
                        .norm() > 1e-5)
    throw std::runtime_error("Invalid T_BC");
  c.cam.q_bc = Eigen::Quaterniond(T.block<3, 3>(0, 0)).normalized();
  c.cam.t_bc = T.block<3, 1>(0, 3);
  c.bootstrap = tree.get<Stamp>("bootstrap_stamp_ns");
  c.end = tree.get<Stamp>("end_stamp_ns");
  c.qg = tree.get<double>("imu_sample_variance.gyro");
  c.qa = tree.get<double>("imu_sample_variance.acc");
  c.qbg = tree.get<double>("imu_sample_variance.gyro_bias");
  c.qba = tree.get<double>("imu_sample_variance.acc_bias");
  return c;
}
std::vector<Record> loadStates(const fs::path &p) {
  struct Cache {std::uintmax_t cursor=0;std::vector<Record> values;};
  static std::map<std::string,Cache> caches;
  auto& cache=caches[p.string()];
  CSV c(p,true,&cache.cursor);
  auto& out=cache.values;
  int ix[15] = {3, 4, 5, 0, 1, 2, 12, 13, 14, 15, 16, 17, 18, 19, 20};
  for (const auto &r : c.rows) {
    Record s;
    s.ns = c.id(r, "stamp_ns");
    setq(s.x.q, {c.d(r, "qw"), c.d(r, "qx"), c.d(r, "qy"), c.d(r, "qz")});
    for (int i = 0; i < 3; ++i) {
      std::string a = std::string(1, "xyz"[i]);
      s.x.p[i] = c.d(r, "p" + a);
      s.x.v[i] = c.d(r, "v" + a);
      s.x.bg[i] = c.d(r, "bg" + a);
      s.x.ba[i] = c.d(r, "ba" + a);
      s.g[i] = c.d(r, "g" + a);
    }
    s.scale = c.d(r, "accel_scale");
    for (int i = 0; i < 15; ++i)
      for (int j = 0; j < 15; ++j)
        s.cov(i, j) =
            c.d(r, "P" + std::to_string(ix[i]) + "_" + std::to_string(ix[j]));
    for(int i=0;i<23;++i)for(int j=0;j<23;++j)
      s.fullCov(i,j)=c.d(r,"P"+std::to_string(i)+"_"+std::to_string(j));
    out.push_back(s);
  }
  std::sort(out.begin(), out.end(),
            [](auto &a, auto &b) { return a.ns < b.ns; });
  return out;
}
const Record &nearest(const std::vector<Record> &states, Stamp ns) {
  auto i = std::lower_bound(states.begin(), states.end(), ns,
                            [](const auto &a, Stamp t) { return a.ns < t; });
  if (i == states.end())
    --i;
  if (i != states.begin() &&
      std::llabs((i - 1)->ns - ns) < std::llabs(i->ns - ns))
    --i;
  if (std::llabs(i->ns - ns) > 5000)
    throw std::runtime_error("No exposure state for " + std::to_string(ns));
  return *i;
}
std::vector<Node> loadNodes(const fs::path &p, const Config &cfg,
                            const std::vector<Record> &states, Id endKf) {
  CSV c(p);
  std::vector<Node> v;
  std::set<std::pair<Id, Id>> seen;
  for (auto &r : c.rows) {
    Node n;
    n.ns = c.id(r, "stamp_ns");
    n.id = c.id(r, "kf_id");
    n.map = c.id(r, "map_id");
    if (n.ns <= cfg.bootstrap || n.ns > cfg.end + 512 || (endKf >= 0 && n.id > endKf))
      continue;
    if (!seen.insert({n.map, n.id}).second)
      throw std::runtime_error("Duplicate KF");
    n.cam = cfg.cam;
    n.cam.fx = c.d(r, "fx");
    n.cam.fy = c.d(r, "fy");
    n.cam.cx = c.d(r, "cx");
    n.cam.cy = c.d(r, "cy");
    auto &s = nearest(states, n.ns);
    n.x = n.raw = s.x;
    Eigen::Quaterniond qwc(c.d(r, "qw"), c.d(r, "qx"), c.d(r, "qy"),
                           c.d(r, "qz"));
    Eigen::Vector3d pwc(c.d(r, "tx"), c.d(r, "ty"), c.d(r, "tz"));
    auto qwb = (qwc * cfg.cam.q_bc.conjugate()).normalized();
    Eigen::Vector3d pwb = pwc - qwb * cfg.cam.t_bc;
    n.init_pose_delta = (pwb - V(s.x.p)).norm();
    n.init_rot_delta = Log(Q(s.x.q).conjugate() * qwb).norm();
    if (n.init_pose_delta > .02 || n.init_rot_delta > .02)
      throw std::runtime_error("KF / posterior / extrinsic mismatch at KF " +
                               std::to_string(n.id));
    setq(n.x.q, qwb);
    setv(n.x.p, pwb);
    n.raw = n.x;
    v.push_back(n);
  }
  std::sort(v.begin(), v.end(), [](auto &a, auto &b) { return a.ns < b.ns; });
  if (v.empty())
    throw std::runtime_error("No post-bootstrap KFs");
  for (auto &n : v)
    if (n.map != v[0].map)
      throw std::runtime_error("Multiple maps unsupported");
  return v;
}
std::vector<ImuSample> loadImu(const fs::path &p) {
  struct Cache {std::uintmax_t cursor=0;std::vector<ImuSample> values;};
  static std::map<std::string,Cache> caches;
  auto& cache=caches[p.string()];
  CSV c(p,true,&cache.cursor);
  auto& v=cache.values;
  for (auto &r : c.rows) {
    ImuSample s;
    s.ns = c.id(r, "stamp_ns");
    for (int i = 0; i < 3; ++i) {
      std::string a(1, "xyz"[i]);
      s.w[i] = c.d(r, "w" + a);
      s.a[i] = c.d(r, "a" + a);
    }
    if (!v.empty() && s.ns <= v.back().ns)
      throw std::runtime_error("Nonmonotonic IMU");
    v.push_back(s);
  }
  return v;
}
ImuSample interpolateImu(const std::vector<ImuSample> &imu, Stamp ns) {
  auto p = std::lower_bound(imu.begin(), imu.end(), ns,
                            [](auto &a, Stamp n) { return a.ns < n; });
  if (p == imu.end() || (p == imu.begin() && p->ns != ns))
    throw std::runtime_error("IMU does not bracket KF");
  if (p->ns == ns)
    return *p;
  auto l = p - 1;
  double a = double(ns - l->ns) / double(p->ns - l->ns);
  return {ns, (1 - a) * l->w + a * p->w, (1 - a) * l->a + a * p->a};
}
struct ImuEdge {
  Preintegration m;
  double bgSigma, baSigma, maxGapMs = 0;
  int gaps25 = 0, samples = 0;
};
ImuEdge integrate(const std::vector<ImuSample> &imu, const Node &left,
                  const Node &right, const Config &cfg, const Record &anchor) {
  using namespace ORB_SLAM3;
  IMU::Bias bias(left.x.ba[0], left.x.ba[1], left.x.ba[2], left.x.bg[0],
                 left.x.bg[1], left.x.bg[2]);
  IMU::Calib cal(
      Sophus::SE3f(cfg.cam.q_bc.cast<float>(), cfg.cam.t_bc.cast<float>()),
      std::sqrt(cfg.qg), std::sqrt(cfg.qa), 0, 0);
  IMU::Preintegrated pre(bias, cal);
  std::vector<ImuSample> segments{interpolateImu(imu, left.ns)};
  for (auto it = std::upper_bound(imu.begin(), imu.end(), left.ns,
                                  [](Stamp n, auto &a) { return n < a.ns; });
       it != imu.end() && it->ns < right.ns; ++it)
    segments.push_back(*it);
  segments.push_back(interpolateImu(imu, right.ns));
  ImuEdge out;
  double walkg = 0, walka = 0;
  for (size_t i = 1; i < segments.size(); ++i) {
    double dt = double(segments[i].ns - segments[i - 1].ns) * 1e-9;
    if (!(dt > 0 && dt <= .5))
      throw std::runtime_error("IMU gap outside (0,500ms]; real sample endpoints only");
    out.maxGapMs = std::max(out.maxGapMs, dt * 1000);
    if (dt >= .025)
      ++out.gaps25;
    const char* noiseMode=std::getenv("LVI_IMU_NOISE_CONTINUOUS");
    const double noiseScale=(noiseMode && std::string(noiseMode)=="1")?1.0/(200.0*dt):1.0;
    pre.Nga.diagonal().head<3>().setConstant(cfg.qg*noiseScale);
    pre.Nga.diagonal().tail<3>().setConstant(cfg.qa*noiseScale);
    pre.NgaWalk.diagonal().head<3>().setConstant(cfg.qbg * dt * dt * noiseScale);
    pre.NgaWalk.diagonal().tail<3>().setConstant(cfg.qba * dt * dt * noiseScale);
    auto a = ((segments[i].a + segments[i - 1].a) * (.5 * anchor.scale)).eval();
    auto w = ((segments[i].w + segments[i - 1].w) * .5).eval();
    pre.IntegrateNewMeasurement(a.cast<float>(), w.cast<float>(), dt);
    walkg += cfg.qbg * dt * dt * noiseScale;
    walka += cfg.qba * dt * dt * noiseScale;
    ++out.samples;
  }
  out.m.dt = double(right.ns - left.ns) * 1e-9;
  out.m.dq = Eigen::Quaterniond(pre.dR.cast<double>()).normalized();
  out.m.dv = pre.dV.cast<double>();
  out.m.dp = pre.dP.cast<double>();
  out.m.JRg = pre.JRg.cast<double>();
  out.m.JVg = pre.JVg.cast<double>();
  out.m.JVa = pre.JVa.cast<double>();
  out.m.JPg = pre.JPg.cast<double>();
  out.m.JPa = pre.JPa.cast<double>();
  out.m.bg0 = V(left.x.bg);
  out.m.ba0 = V(left.x.ba);
  out.m.gravity = anchor.g;
  out.m.sqrt_info = whitening<9>(pre.C.block<9, 9>(0, 0).cast<double>());
  out.bgSigma = std::sqrt(walkg);
  out.baSigma = std::sqrt(walka);
  if (std::abs(out.m.dt - pre.dT) > 1e-4)
    throw std::runtime_error("Preintegration time mismatch");
  return out;
}
std::vector<PointObs> loadPointObs(const fs::path &p) {
  struct Cache {std::uintmax_t cursor=0;std::vector<PointObs> values;};
  static std::map<std::string,Cache> caches;
  auto& cache=caches[p.string()];
  CSV c(p,true,&cache.cursor);
  auto& v=cache.values;
  for (auto &r : c.rows)
    v.push_back({c.id(r, "map_id"),
                 c.id(r, "kf_id"),
                 c.id(r, "point_id"),
                 c.d(r, "u"),
                 c.d(r, "v"),
                 c.d(r, "sigma_px"),
                 {c.d(r, "world_x"), c.d(r, "world_y"), c.d(r, "world_z")}});
  return v;
}
std::vector<PointDepthObs> loadPointDepth(const fs::path &p) {
  struct Cache {std::uintmax_t cursor=0;std::vector<PointDepthObs> values;};
  static std::map<std::string,Cache> caches;
  auto& cache=caches[p.string()];
  CSV c(p,true,&cache.cursor);
  auto& v=cache.values;
  for (auto &r : c.rows)
    v.push_back({c.id(r, "map_id"), c.id(r, "kf_id"), c.id(r, "point_id"),
                 c.d(r, "z"), c.d(r, "sigma_z")});
  return v;
}
std::vector<LineObs> loadLineObs(const fs::path &p) {
  struct Cache {std::uintmax_t cursor=0;std::vector<LineObs> values;};
  static std::map<std::string,Cache> caches;
  auto& cache=caches[p.string()];
  CSV c(p,true,&cache.cursor);
  auto& v=cache.values;
  for (auto &r : c.rows)
    v.push_back({c.id(r, "map_id"),
                 c.id(r, "kf_id"),
                 c.id(r, "line_id"),
                 {c.d(r, "u1"), c.d(r, "v1"), c.d(r, "u2"), c.d(r, "v2")},
                 c.d(r, "sigma_px"),
                 {c.d(r, "ax"), c.d(r, "ay"), c.d(r, "az")},
                 {c.d(r, "bx"), c.d(r, "by"), c.d(r, "bz")}});
  return v;
}
std::vector<LineDepthObs> loadLineDepth(const fs::path &p) {
  struct Cache {std::uintmax_t cursor=0;std::vector<LineDepthObs> values;};
  static std::map<std::string,Cache> caches;
  auto& cache=caches[p.string()];
  CSV c(p,true,&cache.cursor);
  auto& v=cache.values;
  for (auto &r : c.rows)
    v.push_back({c.id(r, "map_id"),
                 c.id(r, "kf_id"),
                 c.id(r, "line_id"),
                 {c.d(r, "ax_cam"), c.d(r, "ay_cam"), c.d(r, "az_cam")},
                 {c.d(r, "bx_cam"), c.d(r, "by_cam"), c.d(r, "bz_cam")},
                 c.d(r, "sigma_m"),
                 c.has("fit_span") ? c.d(r,"fit_span") : 0.,
                 c.has("fit_rms_m") ? c.d(r,"fit_rms_m") : 0.});
  return v;
}
std::vector<Alias> loadAlias(const fs::path &p, const std::string &kind) {
  CSV c(p, false);
  std::vector<Alias> v;
  if (c.rows.empty() || !c.has("stamp_ns"))
    return v;
  for (auto &r : c.rows)
    v.push_back({c.id(r, "map_id"), c.id(r, "from_" + kind + "_id"),
                 c.id(r, "to_" + kind + "_id"),
                 c.has("event_kf_id") ? c.id(r, "event_kf_id") : -1,
                 c.id(r, "stamp_ns")});
  return v;
}
using AliasMap = std::map<Id, Id>;
Id canonical(Id id, const AliasMap &m) {
  std::set<Id> seen;
  while (m.count(id)) {
    if (!seen.insert(id).second)
      throw std::runtime_error("Alias cycle");
    id = m.at(id);
  }
  return id;
}
struct AliasAudit {
  int applied = 0, future = 0, invalid = 0, usedFuture = 0;
  Id maxKf = -1;
  Stamp maxNs = 0;
};
AliasMap aliasAt(const std::vector<Alias> &all, Id map, Stamp ns, Id kf,
                 AliasAudit &audit) {
  AliasMap m;
  for (auto &a : all) {
    if (a.map != map)
      continue;
    if (a.ns <= 0 || a.event_kf < 0 || a.from == a.to) {
      ++audit.invalid;
      continue;
    }
    if (a.ns > ns || a.event_kf > kf) {
      ++audit.future;
      continue;
    }
    m[a.from] = a.to;
    ++audit.applied;
    audit.maxKf = std::max(audit.maxKf, a.event_kf);
    audit.maxNs = std::max(audit.maxNs, a.ns);
    if (a.ns > ns || a.event_kf > kf)
      ++audit.usedFuture;
  }
  return m;
}
void writeState(std::ostream &f, const Node &n, bool accepted) {
  f << n.id << ',' << n.ns;
  for (double v : n.x.p)
    f << ',' << v;
  f << ',' << n.x.q[1] << ',' << n.x.q[2] << ',' << n.x.q[3] << ',' << n.x.q[0];
  for (auto p : {n.x.v, n.x.bg, n.x.ba})
    for (int k = 0; k < 3; ++k)
      f << ',' << p[k];
  f << ',' << accepted << ',' << n.last_accepted_end << ','
    << n.last_accepted_ns << ','
    << (accepted ? "conditional_BA"
                 : (n.anchor ? "bootstrap_posterior"
                             : "corrected_live_posterior_initial_guess"))
    << '\n';
}
std::string stateHeader() {
  return "kf_id,stamp_ns,px,py,pz,qx,qy,qz,qw,vx,vy,vz,bgx,bgy,bgz,bax,bay,baz,"
         "accepted,last_accepted_end_kf_id,last_accepted_end_stamp_ns,estimate_"
         "source\n";
}
bool initializeLine(const Eigen::Vector3d &a, const Eigen::Vector3d &b,
                    std::array<double, 5> &x) {
  Eigen::Vector3d d = b - a;
  if (d.norm() < .03)
    return false;
  d.normalize();
  auto n = a.cross(d);
  double alpha = n.norm();
  if (alpha < 1e-5)
    return false;
  Eigen::Matrix3d U;
  U.col(0) = n / alpha;
  U.col(1) = d;
  U.col(2) = U.col(0).cross(U.col(1));
  Eigen::Quaterniond q(U);
  x = {q.w(), q.x(), q.y(), q.z(), alpha};
  return true;
}

void testNativeMarginal(){
 State s;setq(s.q,Eigen::Quaterniond(Eigen::AngleAxisd(.7,Eigen::Vector3d(1,2,3).normalized())));s.p[0]=3;
 SharedState g;setq(g.q,Eigen::Quaterniond(Eigen::AngleAxisd(.3,Eigen::Vector3d(2,-1,4).normalized())));g.g[0]=.1;g.g[1]=-.2;Eigen::Vector3d gv=V(g.g).normalized()*9.809;setv(g.g,gv);
 const auto T=nativeJacobian(s,g);
 double identity[4]={1,0,0,0},increment[3]={1e-5,0,0},rotated[4];ceres::QuaternionManifold().Plus(identity,increment,rotated);
 const double radiansPerTangent=Eigen::AngleAxisd(Q(rotated)).angle()/1e-5;
 if((T.block<3,3>(3,0)-radiansPerTangent*Q(s.q).toRotationMatrix().transpose()).norm()>1e-7||
    (T.block<3,3>(6,15)-radiansPerTangent*Q(g.q).toRotationMatrix().transpose()).norm()>1e-7)throw std::runtime_error("quaternion tangent conversion failed");
 Eigen::Matrix<double,23,23> A;for(int i=0;i<23;++i)for(int j=0;j<23;++j)A(i,j)=std::sin(i*13+j*7+.2);
 Eigen::Matrix<double,23,23> P=(A*A.transpose()+Eigen::Matrix<double,23,23>::Identity())*1e-5;
 marginal::Prior prior;prior.blocks=navDescriptions(0);auto gd=globalDescriptions();prior.blocks.insert(prior.blocks.end(),gd.begin(),gd.end());auto blocks=allBlocks(s,g);
 ceres::Problem problem;for(size_t i=0;i<blocks.size();++i){auto& b=prior.blocks[i];b.reference.assign(blocks[i],blocks[i]+b.size);auto m=b.manifold();problem.AddParameterBlock(blocks[i],b.size,m.release());}
 prior.A=whitening<23>(P)*T;prior.b=Eigen::VectorXd::Zero(23);problem.AddResidualBlock(new marginal::PriorCost(prior),nullptr,blocks);
 const auto C=marginal::covariance(problem,blocks);const Eigen::Matrix<double,23,23> actual=T*C*T.transpose();const double error=(actual-P).norm()/P.norm();
 if(error>1e-7)throw std::runtime_error("full 23D bootstrap covariance roundtrip failed");
 std::cout<<"PASS 23D correlated bootstrap covariance roundtrip; runtime quaternion left tangent to IKFoM right-radian; gravity sphere tangent; relative_error="<<error<<" radians_per_tangent="<<radiansPerTangent<<std::endl;
}
int main(int argc, char **argv) {
  try {
    if(argc==2&&std::string(argv[1])=="--test-native"){testNativeMarginal();return 0;}
    fs::path data, out, liveControl;
    long long liveSequence=0;
    std::string mode = "point-lines";
    int window = 10, maxIterations = 12;
    Id endKf = -1;
    bool pointAliases = false,useMarginal=false;
    auto readDepthWeight = [](const char* name) {
      const char* value = std::getenv(name);
      if (!value) return 1.0;
      size_t used = 0;
      const double weight = std::stod(value, &used);
      if (std::string(value).size() != used || !(weight > 0 && weight <= 1))
        throw std::runtime_error(std::string("Invalid depth weight: ") + name);
      return weight;
    };
    const double depthWeight = readDepthWeight("LVI_BA_DEPTH_WEIGHT");
    const char* anchorParameter=std::getenv("LVI_BA_ABSOLUTE_ANCHOR_M");
    const double poseRegularizer=anchorParameter ? std::stod(anchorParameter) : 0.;
    if (!std::isfinite(poseRegularizer) || (anchorParameter && poseRegularizer<=0.))
      throw std::runtime_error("Invalid pose regularizer");
    const char* angleParameter=std::getenv("LVI_BA_ATTITUDE_ANCHOR_RAD");
    const double attitudeRegularizer=angleParameter ? std::stod(angleParameter) : 0.;
    if (angleParameter && !(std::isfinite(attitudeRegularizer) && attitudeRegularizer>0.))
      throw std::runtime_error("Invalid attitude regularizer");
    const char* trackParameter=std::getenv("LVI_BA_CARRIED_POINTS");
    const size_t maxCarriedPoints=trackParameter ? std::stoul(trackParameter) : 64;
    if (maxCarriedPoints>256)
      throw std::runtime_error("Carried-point budget exceeds 256");
    const bool recordedFrontend=experimentFlag("LVI_BA_RECORDED_FRONTEND");
    const double probeWeight = readDepthWeight("LVI_BA_DEPTH_PROBE_WEIGHT");
    std::set<Id> depthProbeKfs;
    if (const char* path = std::getenv("LVI_BA_DEPTH_PROBE_KFS")) {
      std::ifstream file(path);
      for (Id id; file >> id;) depthProbeKfs.insert(id);
      if (depthProbeKfs.empty() || !(probeWeight < depthWeight))
        throw std::runtime_error("Missing probe keyframes or invalid probe depth weight");
    }
    auto depthLoss = [](double weight) -> ceres::LossFunction* {
      auto* robustLoss = new ceres::HuberLoss(2.5);
      if (weight == 1) return robustLoss;
      return new ceres::ScaledLoss(robustLoss, weight, ceres::TAKE_OWNERSHIP);
    };
    fs::path radarScans;
    double radarVoxel = .55, radarSigma = .08;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto value = [&]() {
        if (++i >= argc)
          throw std::runtime_error("Missing CLI value");
        return std::string(argv[i]);
      };
      if (a == "--data")
        data = value();
      else if (a == "--out")
        out = value();
      else if (a == "--mode")
        mode = value();
      else if (a == "--window")
        window = std::stoi(value());
      else if (a == "--max-iterations")
        maxIterations = std::stoi(value());
      else if (a == "--end-kf")
        endKf = std::stoll(value());
      else if(a == "--live-control")
        liveControl=value();
      else if (a == "--radar-scans")
        radarScans = value();
      else if (a == "--radar-voxel")
        radarVoxel = std::stod(value());
      else if (a == "--radar-sigma")
        radarSigma = std::stod(value());
      else if(a == "--marginalize")
        useMarginal=true;
      else if (a == "--point-aliases")
        pointAliases = true;
      else
        throw std::runtime_error("Unknown option: " + a);
    }
    if (data.empty() || out.empty() || window < 3 || maxIterations < 1 ||
        (mode != "points" && mode != "point-lines"))
      throw std::runtime_error(
          "Usage: local_vi_ba --data DIR --out DIR --mode points|point-lines "
          "[--window 10 --max-iterations 12 --end-kf N]");
    std::unique_ptr<radar_ba::Window> radar;
    if (!radarScans.empty()) {
      if (useMarginal || mode != "point-lines")
        throw std::runtime_error("Radar planes require a fixed-boundary point-line window");
      radar = std::make_unique<radar_ba::Window>(radarScans, radarVoxel, radarSigma);
    }
    // Controller publishes a request only after both point/line export-ready
    // markers. It holds subsequent acquisition until solver and owners ack.
    auto waitRequest=[&]() {
      if(liveControl.empty())return false;
      std::unique_ptr<EventWait> events; if(experimentFlag("LVI_BA_FAST_CONTROL"))events.reset(new EventWait(liveControl.string()));
      const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(180);
      while(std::chrono::steady_clock::now()<deadline){
        if(fs::exists(liveControl/"stop"))return false;
        std::ifstream f(liveControl/"request");long long seq=-1,kid=-1;
        if(f>>seq>>kid && seq>liveSequence){
          if(seq!=liveSequence+1 || kid<=endKf)throw std::runtime_error("Nonmonotonic live request");
          liveSequence=seq;endKf=kid;return true;
        }
        if(events)events->wait();else std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
      throw std::runtime_error("Live controller timed out");
    };
    if(!liveControl.empty() && !waitRequest())return 0;
    fs::create_directories(out);
    auto cfg = loadConfig(data / "calibration.json");
    auto records = loadStates(data / "states.csv");
    const Record anchorRec = nearest(records, cfg.bootstrap);
    if (anchorRec.scale <= 0 || anchorRec.g.norm() < 9 ||
        anchorRec.g.norm() > 11)
      throw std::runtime_error("Invalid anchor gravity/scale");
    SharedState shared=loadShared(data/"state_metadata.csv",anchorRec);
    auto nodes = loadNodes(data / "keyframes.csv", cfg, records, endKf);
    Node anchor;
    anchor.id = -1;
    anchor.map = nodes[0].map;
    anchor.ns = cfg.bootstrap;
    anchor.cam = cfg.cam;
    anchor.x = anchor.raw = anchorRec.x;
    anchor.anchor = true;
    nodes.insert(nodes.begin(), anchor);
    auto imu = loadImu(data / "imu.csv");
    auto po = loadPointObs(data / "point_observations.csv");
    auto pd = loadPointDepth(data / "point_depths.csv");
    auto lo = loadLineObs(data / "line_observations.csv");
    auto ld = loadLineDepth(data / "line_depths.csv");
    auto pa = loadAlias(data / "point_aliases.csv", "point"),
         la = loadAlias(data / "line_aliases.csv", "line");
    std::ofstream causal(out / "causal.csv"), stats(out / "window_stats.csv"),
        initAudit(out / "initialization_audit.csv");
    causal << std::setprecision(17) << stateHeader();
    stats << std::setprecision(17)
          << "end_kf_id,end_stamp_ns,initial_cost,final_cost,iterations,wall_"
             "ms,success,accepted,point_count,line_count,point_obs,line_obs,"
             "depth_factors,imu_edges,boundary_mode,point_depth_factors,line_"
             "depth_factors,imu_gap25_count,max_imu_gap_ms,duplicate_conflicts,"
             "used_future_aliases,max_pose_translation_update,max_pose_"
             "rotation_update,invalid_geometry,used_aliases,current_point_obs,"
             "current_line_obs,current_landmarks,inertial_only_current,future_"
             "aliases_skipped,invalid_aliases_skipped,max_applied_alias_kf,max_"
             "applied_alias_stamp_ns,current_visual_pose_rank,current_visual_"
             "pose_min_eigenvalue,current_visual_pose_max_eigenvalue\n";
    initAudit << std::setprecision(17)
              << "kf_id,stamp_ns,body_translation_disagreement_m,body_rotation_"
                 "disagreement_rad\n";
    for (auto &n : nodes)
      initAudit << n.id << ',' << n.ns << ',' << n.init_pose_delta << ','
                << n.init_rot_delta << '\n';
    writeState(causal, nodes[0], false);
    std::map<Id, std::array<double, 3>> pointValues;
    std::map<Id, std::array<double, 5>> lineValues;
    std::set<Id> optimizedPointIds, optimizedLineIds;
    int acceptedWindows = 0, failedWindows = 0, totalConflicts = 0;
    marginal::Prior carried;
    size_t marginalFirst=0;
    const bool frozenValidation = experimentFlag("LVI_BA_FROZEN_MULTIVIEW");
    if (frozenValidation && (!useMarginal || mode != "points" || pointAliases))
      throw std::runtime_error("Frozen multiview requires marginal point-only BA with static point IDs");
    const bool checkWeakPointShift = experimentFlag("LVI_BA_FROZEN_POINT_WEAK_SHIFT");
    const bool frozenLines = experimentFlag("LVI_BA_FROZEN_LINES");
    const bool correlatedLines = experimentFlag("LVI_BA_CORRELATED_LINE_DEPTH");
    if (frozenLines && (!useMarginal || mode != "point-lines"))
      throw std::runtime_error("Frozen line validation requires a marginal line window");
    std::ofstream lineValidationAudit;
    if (frozenLines) {
      lineValidationAudit.open(out/"frozen_lines.csv");
      lineValidationAudit << "kf_id,stamp_ns,prev_count,current_count,prev_bins,current_bins,"
                             "prev_before,prev_after,current_before,current_after,"
                             "weak_shift_m,baseline_acceptable,accepted\n";
    }
    std::ofstream frozenAudit;
    if (frozenValidation) {
      frozenAudit.open(out / "frozen_multiview.csv");
      frozenAudit << "kf_id,stamp_ns,previous_count,current_count,previous_cells,current_cells,"
                     "previous_before,previous_after,current_before,current_after,weak_shift_m,baseline_acceptable,accepted\n";
    }
    const bool adaptiveBA = std::getenv("LVI_ADAPTIVE_BA") && std::string(std::getenv("LVI_ADAPTIVE_BA"))=="1";
    if(adaptiveBA && (!useMarginal || mode!="points"))throw std::runtime_error("Adaptive experiment requires marginal point-only BA");
    bool baPaused=false; int healthyStreak=0, pausedWindows=0;
    const bool restartBA=std::getenv("LVI_BA_RESTART") && std::string(std::getenv("LVI_BA_RESTART"))=="1";
    const bool validateEvery=std::getenv("LVI_BA_VALIDATE_EVERY") && std::string(std::getenv("LVI_BA_VALIDATE_EVERY"))=="1";
    const bool depthGate=std::getenv("LVI_BA_DEPTH_GATE") && std::string(std::getenv("LVI_BA_DEPTH_GATE"))=="1";
    const bool stratifiedHoldout=std::getenv("LVI_BA_STRATIFIED_HOLDOUT") && std::string(std::getenv("LVI_BA_STRATIFIED_HOLDOUT"))=="1";
    std::ofstream qualityAudit(out/"depth_quality_gate.csv");
    std::ofstream fixedAudit(out/"fixed_holdout.csv");fixedAudit<<"kf_id,stamp_ns,enabled,before,after_fixed,after_refit,fixed_ok,accepted\n";
    qualityAudit<<"kf_id,stamp_ns,depth_shared,depth_cells,depth_weak_ok,depth_strong_ok,eligible_holdout,held_count,held_cells,depth_gate,stratified,accepted,reason\n";
    bool restartArmed=false; Id segmentBoundary=-999999;
    std::ofstream restartAudit(out/"restart.csv");
    restartAudit<<"kf_id,boundary_kf,boundary_ns,prior_rank,prior_cols,old_prior_discarded\n";

    std::ofstream adaptiveAudit(out/"adaptive_ba.csv");
    adaptiveAudit<<"kf_id,stamp_ns,shared,raw_current,shared_fraction,grid_cells,max_angle_median_deg,weak,strong,healthy_streak,paused,resume_trial,held_count,held_before,held_after,accepted,passive_advance,first_before,first_after,reason\n";

    std::set<Id> retiredPoints,retiredLines;
    std::set<Id> carriedPoints;
    std::map<Id, Id> pointNeedsNewObservation;
    std::ofstream pointGeometryAudit(out / "point_geometry_rejections.csv");
    pointGeometryAudit << "kf_id,point_id,last_observation_kf,retry,min_range_m,views\n";
    std::ofstream factorAudit(out/"factor_audit.csv"),factorPoses(out/"factor_poses.csv");
    factorAudit<<std::setprecision(17)<<"kf_id,stamp_ns,variant,group,blocks,cost,raw_squared_half\n";
    factorPoses<<std::setprecision(17)<<"kf_id,stamp_ns,variant,usable,px,py,pz,qx,qy,qz,qw,vx,vy,vz,bgx,bgy,bgz,bax,bay,baz,gx,gy,gz,iterations\n";
    const int factorStart=std::getenv("LVI_FACTOR_PROBE_START")?std::stoi(std::getenv("LVI_FACTOR_PROBE_START")):-1;
    const int factorEnd=std::getenv("LVI_FACTOR_PROBE_END")?std::stoi(std::getenv("LVI_FACTOR_PROBE_END")):-1;
    std::ofstream depthProbe;
    if (!depthProbeKfs.empty()) {
      depthProbe.open(out / "depth_weight_probe.csv");
      depthProbe << std::setprecision(17)
                 << "kf_id,stamp_ns,probe_usable,point_obs,point_depth_factors,nominal_weight,probe_weight,"
                    "nominal_px,nominal_py,nominal_pz,probe_px,probe_py,probe_pz\n";
    }
    std::ofstream trackAudit(out / "retained_tracks.csv");
    trackAudit << "kf_id,stamp_ns,carried_into_window,carried_to_next_window,accepted\n";
    std::ofstream marginalAudit(out/"marginalization.csv");
    marginalAudit<<"kf_id,first_index,prior_rank,prior_cols,retired_points,retired_lines,cov_min_eigenvalue,cov_ms,accepted\n";

    const int totalMainLimit=std::getenv("LVI_BA_TOTAL_MAIN_ITERATIONS")?std::stoi(std::getenv("LVI_BA_TOTAL_MAIN_ITERATIONS")):0;
    if(totalMainLimit<0)throw std::runtime_error("negative_total_main_iterations");
    std::ofstream phaseAudit(out/"phase_timing.csv");
    phaseAudit<<"kf_id,stamp_ns,accepted,paused,main_limit,main_iterations,main_calls,budget_exhausted,geometry_budget_reject,validation_calls,validation_fit_calls,covariance_calls,main_solve_ms,validation_ms,passive_marginal_ms,candidate_marginal_ms,marginal_ms,covariance_ms,other_ms,window_ms\n";
    std::ofstream radarAudit;
    if (radar) {
      radarAudit.open(out/"radar_factors.csv");
      radarAudit << "kf_id,stamp_ns,scans,planes,rank,linearization_ms\n";
    }
    std::ofstream windowPoses(out/"accepted_window_poses.csv");
    windowPoses << "end_kf_id,px0,py0,pz0,qx0,qy0,qz0,qw0," << stateHeader();
    windowPoses << std::setprecision(17);
    std::ofstream sparseAudit(out/"sparse_posterior.csv");sparseAudit<<"kf_id,cov_fast_total,cov_fallback_total\n";
    double maxMillis = 0, totalMillis = 0;
    auto writeSnapshot=[&](){
    std::ofstream final(out / "optimized.csv");
    final << std::setprecision(17) << stateHeader();
    for (auto &n : nodes)
      writeState(final, n, n.optimized);
    std::ofstream pm(out / "point_map.csv");
    pm << std::setprecision(17) << "point_id,x,y,z\n";
    for (auto &kv : pointValues)
      if (optimizedPointIds.count(kv.first))
        pm << kv.first << ',' << kv.second[0] << ',' << kv.second[1] << ','
           << kv.second[2] << '\n';
    std::ofstream lm(out / "line_map.csv");
    lm << std::setprecision(17)
       << "line_id,nx,ny,nz,dx,dy,dz,qw,qx,qy,qz,alpha\n";
    for (auto &kv : lineValues) {
      if (!optimizedLineIds.count(kv.first))
        continue;
      Eigen::Vector3d n, d;
      Line(kv.second.data(), kv.second.data() + 4, n, d);
      lm << kv.first;
      for (int j = 0; j < 3; ++j)
        lm << ',' << n[j];
      for (int j = 0; j < 3; ++j)
        lm << ',' << d[j];
      for (auto a : kv.second)
        lm << ',' << a;
      lm << '\n';
    }
    };
    for (size_t end = 1;; ++end) {
      if(end>=nodes.size()){
        if(liveControl.empty() || !waitRequest())break;
        auto freshRecords=loadStates(data/"states.csv");
        auto fresh=loadNodes(data/"keyframes.csv",cfg,freshRecords,endKf);
        std::set<Id> present;for(const auto& n:nodes)present.insert(n.id);
        size_t appended=0;
        for(auto& n:fresh)if(!present.count(n.id) && (!experimentFlag("LVI_ASYNC_BA") || n.id==endKf)){
          if(n.ns<=nodes.back().ns)throw std::runtime_error("Late live KF");
          nodes.push_back(n);++appended;
          initAudit<<n.id<<','<<n.ns<<','<<n.init_pose_delta<<','<<n.init_rot_delta<<'\n';
        }
        if(appended!=1)throw std::runtime_error("Live request must add exactly one KF");
        po=loadPointObs(data/"point_observations.csv");pd=loadPointDepth(data/"point_depths.csv");
        lo=loadLineObs(data/"line_observations.csv");ld=loadLineDepth(data/"line_depths.csv");
        pa=loadAlias(data/"point_aliases.csv","point");la=loadAlias(data/"line_aliases.csv","line");
        imu=loadImu(data/"imu.csv");
      }

      auto beginTime = std::chrono::steady_clock::now();
      WindowBudget mainBudget(totalMainLimit);
      double mainSolveMs=0,validationMs=0,passiveMarginalMs=0,candidateMarginalMs=0,totalCovarianceMs=0;
      int validationCalls=0,validationFitCalls=0,covarianceCalls=0;bool geometryBudgetReject=false;
      size_t first = end + 1 > size_t(window) ? end + 1 - window : 0;
      if(useMarginal)first=marginalFirst;
      else while (first > 0 && !nodes[first].optimized)
        --first;
      const SharedState sharedBefore=shared;
      marginal::Prior candidatePrior, passivePrior;
      std::set<Id> retiringPoints,retiringLines;
      std::set<Id> nextCarriedPoints;
      const auto lookupCarriedBefore = carriedPoints;
      Eigen::Matrix<double,23,23> latestCov=Eigen::Matrix<double,23,23>::Zero();
      double covarianceMs=0;bool covarianceOK=!useMarginal;
      Node &cur = nodes[end];
      const bool probeDepth = depthProbeKfs.count(cur.id) > 0;
      const bool factorProbe=cur.id>=factorStart && cur.id<=factorEnd;
      Node &prev = nodes[end - 1];
      Eigen::Quaterniond correction =
          (Q(prev.x.q) * Q(prev.raw.q).conjugate()).normalized();
      Eigen::Vector3d shift = V(prev.x.p) - correction * V(prev.raw.p);
      setq(cur.x.q, correction * Q(cur.raw.q));
      setv(cur.x.p, correction * V(cur.raw.p) + shift);
      setv(cur.x.v, correction * V(cur.raw.v));
      setv(cur.x.bg, V(prev.x.bg));
      setv(cur.x.ba, V(prev.x.ba));
      // Live frontend already used the previous applied BA correction. Do not
      // apply that correction a second time to this new exposure's initial guess.
      if(!liveControl.empty() || recordedFrontend)cur.x=cur.raw;

      std::map<Id, Node *> active;
      std::vector<State> before;
      for (size_t i = first; i <= end; ++i) {
        active[nodes[i].id] = &nodes[i];
        before.push_back(nodes[i].x);
      }
      AliasAudit aliasAudit;
      auto pal = pointAliases ? aliasAt(pa, cur.map, cur.ns, cur.id, aliasAudit)
                              : AliasMap{},
           lal = aliasAt(la, cur.map, cur.ns, cur.id, aliasAudit);
      if(useMarginal){std::set<Id> rp,rl;for(Id id:retiredPoints)rp.insert(canonical(id,pal));for(Id id:retiredLines)rl.insert(canonical(id,lal));retiredPoints=std::move(rp);retiredLines=std::move(rl);}
      std::map<std::pair<Id, Id>, PointObs> pobs;
      std::set<std::pair<Id, Id>> badp;
      std::map<std::pair<Id, Id>, LineObs> lobs;
      std::set<std::pair<Id, Id>> badl;
      int conflicts = 0, invalid = 0;
      for (auto o : po)
        if (o.map == cur.map && active.count(o.kf) && (!restartBA || o.kf>segmentBoundary)) {
          o.id = canonical(o.id, pal);
          if(useMarginal&&retiredPoints.count(o.id))continue;
          auto key = std::make_pair(o.kf, o.id);
          if (badp.count(key))
            continue;
          if (pobs.count(key)) {
            auto &q = pobs.at(key);
            if (std::hypot(q.u - o.u, q.v - o.v) > 1e-5) {
              pobs.erase(key);
              badp.insert(key);
              ++conflicts;
            }
          } else
            pobs[key] = o;
        }
      if (mode == "point-lines")
        for (auto o : lo)
          if (o.map == cur.map && active.count(o.kf) && (!restartBA || o.kf>segmentBoundary)) {
            o.id = canonical(o.id, lal);
            if(useMarginal&&retiredLines.count(o.id))continue;
            auto key = std::make_pair(o.kf, o.id);
            if (badl.count(key))
              continue;
            if (lobs.count(key)) {
              auto &q = lobs.at(key);
              Eigen::Vector4d reversed;
              reversed << o.uv.tail<2>(), o.uv.head<2>();
              if (std::min((q.uv - o.uv).norm(), (q.uv - reversed).norm()) >
                  1e-5) {
                lobs.erase(key);
                badl.insert(key);
                ++conflicts;
              }
            } else
              lobs[key] = o;
          }
      std::map<std::pair<Id, Id>, PointDepthObs> pdepth;
      std::set<std::pair<Id, Id>> badpd;
      for (auto o : pd)
        if (o.map == cur.map && active.count(o.kf) && (!restartBA || o.kf>segmentBoundary)) {
          o.id = canonical(o.id, pal);
          if(useMarginal&&retiredPoints.count(o.id))continue;
          auto key = std::make_pair(o.kf, o.id);
          if (badp.count(key) || !pobs.count(key) || badpd.count(key) ||
              !(o.z > .1 && o.sigma > 0))
            continue;
          if (pdepth.count(key)) {
            if (std::abs(pdepth.at(key).z - o.z) > 1e-6) {
              pdepth.erase(key);
              badpd.insert(key);
              ++conflicts;
            }
          } else
            pdepth[key] = o;
        }
      struct FrozenObservation {
        PointObs pixels;
        std::array<double, 3> point;
      };
      std::array<std::vector<FrozenObservation>, 2> frozenChecks;
      std::array<std::set<int>, 2> frozenCells;
      if (frozenValidation) {
        const auto reserved = [](Id id) {
          return static_cast<uint64_t>(id) % 5 == 0;
        };
        std::map<Id, std::array<double, 3>> frozenPoints;
        for (const auto& item : pdepth) {
          const auto& depth = item.second;
          if (!reserved(depth.id) || depth.kf >= prev.id || frozenPoints.count(depth.id))
            continue;
          const auto& pixels = pobs.at(item.first);
          const Node& node = *active.at(depth.kf);
          const Camera& cam = node.cam;
          const Eigen::Vector3d pc((pixels.u-cam.cx)*depth.z/cam.fx,
                                   (pixels.v-cam.cy)*depth.z/cam.fy, depth.z);
          const Eigen::Vector3d pw = Q(node.raw.q) * (cam.q_bc * pc + cam.t_bc) + V(node.raw.p);
          if (pw.allFinite())
            frozenPoints.emplace(depth.id, std::array<double, 3>{{pw.x(), pw.y(), pw.z()}});
        }
        for (auto it = pobs.begin(); it != pobs.end();) {
          const auto& pixels = it->second;
          if (!reserved(pixels.id)) {
            ++it;
            continue;
          }
          const auto point = frozenPoints.find(pixels.id);
          if ((pixels.kf == prev.id || pixels.kf == cur.id) && point != frozenPoints.end() &&
              pixels.sigma > 0 && pixels.u >= 0 && pixels.u < 720 && pixels.v >= 0 && pixels.v < 540) {
            const int frame = pixels.kf == cur.id;
            frozenChecks[frame].push_back({pixels, point->second});
            frozenCells[frame].insert(int(pixels.u/180) + 4 * int(pixels.v/180));
          }
          // Reserve whole tracks so their pixels and depths never enter a BA prior.
          pdepth.erase(it->first);
          it = pobs.erase(it);
        }
      }
      const auto frozenCost = [&](size_t frame, const Node& node, const State& state) {
        double sum = 0;
        for (const auto& entry : frozenChecks[frame]) {
          const auto& o = entry.pixels;
          double residual[2];
          const PointPixel factor{node.cam, o.u, o.v, o.sigma};
          if (!factor(state.q, state.p, entry.point.data(), residual))
            return std::numeric_limits<double>::infinity();
          const double squared = residual[0]*residual[0] + residual[1]*residual[1];
          sum += squared <= 5.991 ? squared : 2*std::sqrt(5.991*squared) - 5.991;
        }
        return sum / std::max(size_t(1), frozenChecks[frame].size());
      };

      std::map<std::pair<Id, Id>, LineDepthObs> ldepth;
      std::set<std::pair<Id, Id>> badld;
      for (auto o : ld)
        if (o.map == cur.map && active.count(o.kf) && (!restartBA || o.kf>segmentBoundary)) {
          o.id = canonical(o.id, lal);
          if(useMarginal&&retiredLines.count(o.id))continue;
          auto key = std::make_pair(o.kf, o.id);
          if (!lobs.count(key) || badl.count(key) || badld.count(key) ||
              o.sigma <= 0)
            continue;
          if (ldepth.count(key)) {
            auto &x = ldepth.at(key);
            double same = std::min((x.a - o.a).norm() + (x.b - o.b).norm(),
                                   (x.a - o.b).norm() + (x.b - o.a).norm());
            if (same > 1e-5) {
              ldepth.erase(key);
              badld.insert(key);
              ++conflicts;
            }
          } else
            ldepth[key] = o;
        }
      struct FrozenLineObservation {
        LineObs pixels;
        Eigen::Vector3d a, b;
      };
      std::array<std::vector<FrozenLineObservation>,2> lineChecks;
      std::array<std::set<int>,2> lineDirections;
      if (frozenLines) {
        std::set<Id> previously_trained;
        for (const auto& entry : lal)
          if (static_cast<uint64_t>(entry.first)%4!=0)
            previously_trained.insert(canonical(entry.first,lal));
        const auto held = [&](Id id) {
          return static_cast<uint64_t>(id)%4==0 && !previously_trained.count(id);
        };
        std::map<Id, std::pair<Eigen::Vector3d,Eigen::Vector3d>> geometry;
        for (const auto& entry : ldepth) {
          const auto& depth=entry.second;
          if (!held(depth.id) || depth.kf>=prev.id || geometry.count(depth.id) ||
              !depth.a.allFinite() || !depth.b.allFinite() || (depth.b-depth.a).norm()<.05)
            continue;
          const Node& n=*active.at(depth.kf);
          const auto q=Q(n.raw.q);
          const Eigen::Vector3d a=q*(n.cam.q_bc*depth.a+n.cam.t_bc)+V(n.raw.p);
          const Eigen::Vector3d b=q*(n.cam.q_bc*depth.b+n.cam.t_bc)+V(n.raw.p);
          geometry.emplace(depth.id,std::make_pair(a,b));
        }
        for (auto i=lobs.begin(); i!=lobs.end();) {
          const auto& pixels=i->second;
          if (!held(pixels.id)) {
            ++i;
            continue;
          }
          const auto line=geometry.find(pixels.id);
          if ((pixels.kf==prev.id || pixels.kf==cur.id) && line!=geometry.end() &&
              pixels.sigma>0 && pixels.uv.allFinite()) {
            const int index=pixels.kf==cur.id;
            const Eigen::Vector2d d=pixels.uv.tail<2>()-pixels.uv.head<2>();
            if (d.norm()>1.) {
              const double pi=3.141592653589793;
              const double direction=std::fmod(std::atan2(d.y(),d.x())+pi,pi);
              lineDirections[index].insert(std::min(5,int(direction*6/3.141592653589793)));
              lineChecks[index].push_back({pixels,line->second.first,line->second.second});
            }
          }
          ldepth.erase(i->first);
          i=lobs.erase(i);
        }
      }
      auto frozenLineCost = [&](int index, const Node& node, const State& state,
                                Eigen::Matrix3d* translation_info=nullptr) {
        double sum=0.;
        for (const auto& check : lineChecks[index]) {
          const auto& observation=check.pixels;
          Eigen::Vector3d a=node.cam.inCamera(state.q,state.p,check.a.data());
          Eigen::Vector3d b=node.cam.inCamera(state.q,state.p,check.b.data());
          const Eigen::Vector3d n=a.cross(b);
          Eigen::Vector3d l(n.x()/node.cam.fx,n.y()/node.cam.fy,
              n.z()-node.cam.cx*n.x()/node.cam.fx-node.cam.cy*n.y()/node.cam.fy);
          const double den=l.head<2>().norm();
          if (!l.allFinite() || den<1e-9 || a.z()<.05 || b.z()<.05)
            return std::numeric_limits<double>::infinity();
          l/=den*observation.sigma;
          const double x=l.x()*observation.uv[0]+l.y()*observation.uv[1]+l.z();
          const double y=l.x()*observation.uv[2]+l.y()*observation.uv[3]+l.z();
          const double squared=x*x+y*y;
          sum+=squared<=5.991?squared:2*std::sqrt(5.991*squared)-5.991;
          if (translation_info) {
            const Eigen::Vector3d normal=Q(state.q)*node.cam.q_bc*n.normalized();
            *translation_info+=normal*normal.transpose();
          }
        }
        return sum/std::max(size_t(1),lineChecks[index].size());
      };

      std::map<Id, int> pn, ln;
      std::map<Id, Id> lastPointObservation;
      std::set<Id> hasPointDepth, hasLineDepth;
      for (auto &kv : pobs) {
        ++pn[kv.second.id];
        lastPointObservation[kv.second.id] = kv.second.kf;
      }
      for (auto &kv : lobs)
        ++ln[kv.second.id];
      for (auto &kv : pdepth)
        hasPointDepth.insert(kv.second.id);
      for (auto &kv : ldepth)
        hasLineDepth.insert(kv.second.id);
      std::set<Id> pointIds, lineIds;
      auto center = [](const Node *n) -> Eigen::Vector3d {
        return V(n->x.p) + Q(n->x.q) * n->cam.t_bc;
      };
      using PointRay = std::pair<Eigen::Vector3d, Eigen::Vector3d>;
      auto sufficientParallax = [](const std::vector<PointRay>& rays) {
        for (size_t i = 0; i < rays.size(); ++i)
          for (size_t j = i + 1; j < rays.size(); ++j)
            if ((rays[i].second - rays[j].second).norm() > .05 &&
                rays[i].first.cross(rays[j].first).norm() >
                    std::sin(.5 * M_PI / 180))
              return true;
        return false;
      };
      auto pointParallax = [&](Id id) {
        std::vector<PointRay> rays;
        for (auto &kv : pobs) {
          auto &o = kv.second;
          if (o.id != id)
            continue;
          auto *n = active.at(o.kf);
          Eigen::Vector3d ray((o.u - n->cam.cx) / n->cam.fx,
                              (o.v - n->cam.cy) / n->cam.fy, 1);
          rays.push_back(
              {(Q(n->x.q) * n->cam.q_bc) * ray.normalized(), center(n)});
        }
        return sufficientParallax(rays);
      };
      auto lineParallax = [&](Id id) {
        std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>> planes;
        for (auto &kv : lobs) {
          auto &o = kv.second;
          if (o.id != id)
            continue;
          auto *n = active.at(o.kf);
          Eigen::Vector3d a(o.uv[0], o.uv[1], 1), b(o.uv[2], o.uv[3], 1);
          Eigen::Vector3d l = a.cross(b),
                          nc(n->cam.fx * l.x(), n->cam.fy * l.y(),
                             n->cam.cx * l.x() + n->cam.cy * l.y() + l.z());
          if (nc.norm() < 1e-8)
            continue;
          planes.push_back(
              {(Q(n->x.q) * n->cam.q_bc) * nc.normalized(), center(n)});
        }
        for (size_t i = 0; i < planes.size(); ++i)
          for (size_t j = i + 1; j < planes.size(); ++j)
            if ((planes[i].second - planes[j].second).norm() > .05 &&
                planes[i].first.cross(planes[j].first).norm() >
                    std::sin(.5 * M_PI / 180))
              return true;
        return false;
      };
      for (auto &kv : pobs) {
        auto &o = kv.second;
        auto rejected = pointNeedsNewObservation.find(o.id);
        if (rejected != pointNeedsNewObservation.end() &&
            lastPointObservation.at(o.id) <= rejected->second &&
            !hasPointDepth.count(o.id))
          continue;
        if (pn[o.id] < 2 ||
            (!hasPointDepth.count(o.id) && !pointParallax(o.id)))
          continue;
        if (!pointValues.count(o.id)) {
          Eigen::Vector3d p = correction * o.pw + shift;
          if (!liveControl.empty()) {
            // Prefer the newest front-end snapshot. It already incorporates
            // the BA feedback that was committed before that exposure.
            auto latest = pobs.find({cur.id, o.id});
            const PointObs& seed = latest != pobs.end() ? latest->second : o;
            const Node& source = *active.at(seed.kf);
            const Eigen::Quaterniond delta =
                (Q(source.x.q) * Q(source.raw.q).conjugate()).normalized();
            p = V(source.x.p) + delta * (seed.pw - V(source.raw.p));
          }
          pointValues[o.id] = {p.x(), p.y(), p.z()};
        }
        pointIds.insert(o.id);
      }
      for (auto &kv : lobs) {
        auto &o = kv.second;
        if (ln[o.id] < 2 || (!hasLineDepth.count(o.id) && !lineParallax(o.id)))
          continue;
        if (!lineValues.count(o.id)) {
          std::array<double, 5> x;
          if (!initializeLine(correction * o.a + shift,
                              correction * o.b + shift, x)) {
            ++invalid;
            continue;
          }
          lineValues[o.id] = x;
        }
        lineIds.insert(o.id);
      }
      if (radar && experimentFlag("LVI_BA_RADAR_REFERENCE")) {
        auto budget = [](std::set<Id>& ids, const auto& views, size_t limit) {
          if (ids.size() <= limit) return;
          std::vector<Id> ranked(ids.begin(), ids.end());
          std::sort(ranked.begin(), ranked.end(), [&](Id a, Id b) {
            if (views.at(a) != views.at(b)) return views.at(a) > views.at(b);
            return uint64_t(a)*11400714819323198485ull < uint64_t(b)*11400714819323198485ull;
          });
          ids = std::set<Id>(ranked.begin(), ranked.begin()+limit);
        };
        budget(pointIds,pn,96);
        budget(lineIds,ln,40);
      }
      for (auto it = pointIds.begin(); it != pointIds.end();) {
        int validViews = 0;
        for (auto &kv : pobs) {
          auto &o = kv.second;
          if (o.id != *it)
            continue;
          auto *n = active.at(o.kf);
          auto pc = n->cam.inCamera(n->x.q, n->x.p, pointValues[o.id].data());
          if (pc.allFinite() && pc.z() > .1 && o.sigma > 0)
            ++validViews;
        }
        if (validViews < 2) {
          it = pointIds.erase(it);
          ++invalid;
        } else
          ++it;
      }
      // A carried landmark belongs to the prior even when it is occluded.
      // Its block must stay in the graph until it is eliminated from that prior.
      pointIds.insert(carriedPoints.begin(), carriedPoints.end());
      for (auto it = lineIds.begin(); it != lineIds.end();) {
        int validViews = 0;
        for (auto &kv : lobs) {
          auto &o = kv.second;
          if (o.id != *it || o.sigma <= 0)
            continue;
          auto *n = active.at(o.kf);
          double residual[2];
          if (LinePixel{n->cam, o.uv, o.sigma}(
                  n->x.q, n->x.p, lineValues[o.id].data(), residual) &&
              std::isfinite(residual[0]) && std::isfinite(residual[1]))
            ++validViews;
        }
        if (validViews < 2) {
          it = lineIds.erase(it);
          ++invalid;
        } else
          ++it;
      }

      int sharedCount=0, rawCurrent=0, gridCells=0, depthShared=0;
      std::set<int> depthCells;std::set<Id> olderDepth;
      for(const auto& d:pdepth)if(d.second.kf!=cur.id && d.second.z>.1 && d.second.sigma>0 && std::isfinite(d.second.z) && std::isfinite(d.second.sigma))olderDepth.insert(d.second.id);
      double sharedFraction=0, medianAngle=0;
      bool weakGeometry=false,strongGeometry=false,skipSolve=false,resumeTrial=false;
      std::string adaptiveReason="disabled";
      if(adaptiveBA){
        for(const auto& o:po)if(o.kf==cur.id && o.map==cur.map)++rawCurrent;
        std::set<int> cells;std::vector<double> angles;
        const auto currentRotation=Q(cur.x.q)*cur.cam.q_bc;
        for(const auto& kv:pobs){
          const auto& o=kv.second;
          if(o.kf!=cur.id || !pointIds.count(o.id) || o.sigma<=0)continue;
          const Eigen::Vector3d currentRay=(currentRotation*Eigen::Vector3d((o.u-cur.cam.cx)/cur.cam.fx,(o.v-cur.cam.cy)/cur.cam.fy,1)).normalized();
          double best=-1.;
          for(const auto& item:pobs){
            const auto& prevObs=item.second;
            if(prevObs.id!=o.id || prevObs.kf==cur.id || prevObs.sigma<=0)continue;
            const auto* n=active.at(prevObs.kf);
            const Eigen::Vector3d ray=((Q(n->x.q)*n->cam.q_bc)*Eigen::Vector3d((prevObs.u-n->cam.cx)/n->cam.fx,(prevObs.v-n->cam.cy)/n->cam.fy,1)).normalized();
            best=std::max(best,std::acos(std::clamp(currentRay.dot(ray),-1.,1.))*180./M_PI);
          }
          if(best<0)continue;
          angles.push_back(best);
          if(olderDepth.count(o.id)){
            ++depthShared;
            if(o.u>=0 && o.u<720 && o.v>=0 && o.v<540)depthCells.insert(std::min(3,int(o.u/180))+4*std::min(2,int(o.v/180)));
          }
          // LAB cam0 is 720x540. Grid uses measured undistorted pixels.
          if(o.u>=0 && o.u<720 && o.v>=0 && o.v<540)
            cells.insert(std::min(3,int(o.u/180))+4*std::min(2,int(o.v/180)));
        }
        sharedCount=angles.size();gridCells=cells.size();sharedFraction=double(sharedCount)/std::max(1,rawCurrent);
        if(!angles.empty()){std::sort(angles.begin(),angles.end());medianAngle=.5*(angles[(angles.size()-1)/2]+angles[angles.size()/2]);}
        weakGeometry=sharedCount<20 || sharedFraction<.20 || gridCells<4 || (medianAngle<1. && !(depthGate && depthShared>=20 && depthCells.size()>=4));
        strongGeometry=sharedCount>=30 && sharedFraction>=.30 && gridCells>=6 && (medianAngle>=1.5 || (depthGate && depthShared>=30 && depthCells.size()>=6));
        if(weakGeometry){baPaused=true;healthyStreak=0;adaptiveReason="weak_geometry";}
        if(baPaused){
          healthyStreak=strongGeometry?healthyStreak+1:0;
          resumeTrial=healthyStreak>=3;
          skipSolve=!resumeTrial;
          if(!weakGeometry)adaptiveReason=resumeTrial?"resume_validation":"recovering_geometry";
        }else adaptiveReason="active";
      }


      if(restartBA && adaptiveBA && resumeTrial && !restartArmed){
        // Rebase on the earliest current-window ESIKF posterior. Measurements
        // at or before this boundary are excluded from the rebuilt graph.
        auto currentRecords=loadStates(data/"states.csv");
        const Record boundary=nearest(currentRecords,nodes[first].ns);
        if(std::llabs(boundary.ns-nodes[first].ns)>2000)throw std::runtime_error("Missing restart boundary posterior");
        shared=loadShared(data/"state_metadata.csv",boundary);
        for(size_t i=first;i<=end;++i)nodes[i].x=nodes[i].raw;
        nodes[first].x=boundary.x;
        carried=marginal::Prior{};
        carried.blocks=navDescriptions(nodes[first].id);
        auto desc=globalDescriptions();carried.blocks.insert(carried.blocks.end(),desc.begin(),desc.end());
        auto refs=allBlocks(nodes[first].x,shared);
        for(size_t i=0;i<carried.blocks.size();++i)carried.blocks[i].reference.assign(refs[i],refs[i]+carried.blocks[i].size);
        carried.A=whitening<23>(boundary.fullCov)*nativeJacobian(nodes[first].x,shared);
        carried.b=Eigen::VectorXd::Zero(23);
        carriedPoints.clear();retiredPoints.clear();retiredLines.clear();
        pointValues.clear();lineValues.clear();optimizedPointIds.clear();optimizedLineIds.clear();pointNeedsNewObservation.clear();
        marginalFirst=first;segmentBoundary=nodes[first].id;
        restartAudit<<cur.id<<','<<segmentBoundary<<','<<nodes[first].ns<<",23,23,1\n";restartAudit.flush();
        restartArmed=true;
        --end;continue; // Rebuild factors and geometry with the strict boundary.
      }
      if(restartArmed){
        restartArmed=false;
        resumeTrial=!weakGeometry;skipSolve=weakGeometry;
        adaptiveReason=weakGeometry?"restart_weak_geometry":"resume_validation";
      }
      const bool validateCurrent=resumeTrial || (validateEvery && adaptiveBA && !skipSolve);
      std::set<std::pair<Id, Id>> usedPointKeys, usedLineKeys;
      // Reserve current-frame measurements on established tracks. Their pixels
      // and same-frame depths never enter this window's optimization or prior.
      std::set<Id> selectedHoldout;
      int eligibleHoldout=0;std::set<int> heldCells;
      if(validateCurrent && stratifiedHoldout){
        std::map<int,std::vector<Id>> bins;
        for(const auto& item:pobs){const auto& o=item.second;
          if(o.kf!=cur.id || pn[o.id]<3 || !pointIds.count(o.id) || o.sigma<=0 || !olderDepth.count(o.id))continue;
          if(o.u<0 || o.u>=720 || o.v<0 || o.v>=540)continue;
          bins[std::min(3,int(o.u/180))+4*std::min(2,int(o.v/180))].push_back(o.id);++eligibleHoldout;
        }
        for(auto& b:bins)std::sort(b.second.begin(),b.second.end(),[](Id a,Id b){return uint64_t(a)*11400714819323198485ull<uint64_t(b)*11400714819323198485ull;});
        // Reserve approximately 20%, never over 25%; cannot manufacture 8 checks
        // when fewer than 32 independently trainable candidates exist.
        size_t target=std::min(size_t(32),std::min(size_t(eligibleHoldout/4),std::max(size_t(8),size_t((eligibleHoldout+4)/5))));
        for(size_t rank=0;selectedHoldout.size()<target;++rank){bool added=false;
          for(const auto& b:bins){if(rank<b.second.size() && selectedHoldout.size()<target){selectedHoldout.insert(b.second[rank]);added=true;}}
          if(!added)break;
        }
      }
      std::vector<PointObs> heldObservations;
      for (auto it = pobs.begin(); it != pobs.end();) {
        const auto& o = it->second;
        if (validateCurrent && o.kf == cur.id && (stratifiedHoldout?selectedHoldout.count(o.id):o.id % 5 == 0) && pn[o.id] >= 3 &&
            pointIds.count(o.id) && o.sigma > 0 && std::any_of(pdepth.begin(),pdepth.end(),[&](const auto& entry){return entry.second.id==o.id && entry.second.kf!=cur.id;})) {
          heldObservations.push_back(o);
          if(o.u>=0 && o.u<720 && o.v>=0 && o.v<540)heldCells.insert(std::min(3,int(o.u/180))+4*std::min(2,int(o.v/180)));
          pdepth.erase(it->first);
          it = pobs.erase(it);
        } else {
          ++it;
        }
      }
      std::map<Id,std::array<double,3>> frozenHeld;
      const bool fixedGuard=std::getenv("LVI_BA_FIXED_HOLDOUT") && std::string(std::getenv("LVI_BA_FIXED_HOLDOUT"))=="1";
      auto validationCost = [&](const State& state) {
        PhaseTime timer(validationMs);++validationCalls;
        double cost = 0;
        for (const auto& o : heldObservations) {
          // Predict the landmark from training views only, with their poses
          // fixed at the hypothesis being evaluated. Current held-out pixels
          // and depths are absent from both fits.
          auto seed = pointValues.find(o.id);
          if (seed == pointValues.end()) return 1e30;
          std::array<double, 3> predicted = seed->second;
          ceres::Problem prediction;
          prediction.AddParameterBlock(predicted.data(), 3);
          for (const auto& entry : pobs) {
            const auto& train = entry.second;
            if (train.id != o.id || train.kf == cur.id) continue;
            auto* view = active.at(train.kf);
            prediction.AddResidualBlock(
                new ceres::AutoDiffCostFunction<PointPixel, 2, 4, 3, 3>(
                    new PointPixel{view->cam, train.u, train.v, train.sigma}),
                new ceres::HuberLoss(2.45), view->x.q, view->x.p, predicted.data());
            prediction.SetParameterBlockConstant(view->x.q);
            prediction.SetParameterBlockConstant(view->x.p);
          }
          for (const auto& entry : pdepth) {
            const auto& train = entry.second;
            if (train.id != o.id || train.kf == cur.id) continue;
            auto* view = active.at(train.kf);
            prediction.AddResidualBlock(
                new ceres::AutoDiffCostFunction<PointDepth, 1, 4, 3, 3>(
                    new PointDepth{view->cam, train.z, train.sigma}),
                depthLoss(depthWeight), view->x.q, view->x.p, predicted.data());
            prediction.SetParameterBlockConstant(view->x.q);
            prediction.SetParameterBlockConstant(view->x.p);
          }
          ceres::Solver::Options fitOptions;
          fitOptions.max_num_iterations = 12;
          fitOptions.linear_solver_type = ceres::DENSE_QR;
          fitOptions.num_threads = 1;
          ceres::Solver::Summary fit;
          ++validationFitCalls;ceres::Solve(fitOptions, &prediction, &fit);
          if (!fit.IsSolutionUsable()) return 1e30;
          if(!frozenHeld.count(o.id))frozenHeld[o.id]=predicted;
          auto pc = cur.cam.inCamera(state.q, state.p, predicted.data());
          if (!pc.allFinite() || pc.z() <= .1) return 1e30;
          double du = (cur.cam.fx * pc.x() / pc.z() + cur.cam.cx - o.u) / o.sigma;
          double dv = (cur.cam.fy * pc.y() / pc.z() + cur.cam.cy - o.v) / o.sigma;
          double squared = du * du + dv * dv;
          cost += squared <= 5.991 ? squared : 2 * std::sqrt(5.991 * squared) - 5.991;
        }
        return cost / std::max(size_t(1), heldObservations.size());
      };
      bool validationCached=false;double cachedHeldAfter=0,cachedFixedAfter=0;
      double heldBefore = validateCurrent ? validationCost(cur.x) : 0;
      auto fixedCost=[&](const State& state){PhaseTime timer(validationMs);++validationCalls;double cost=0;
        for(const auto& o:heldObservations){auto it=frozenHeld.find(o.id);if(it==frozenHeld.end())return 1e30;
          auto pc=cur.cam.inCamera(state.q,state.p,it->second.data());if(!pc.allFinite()||pc.z()<=.1)return 1e30;
          double du=(cur.cam.fx*pc.x()/pc.z()+cur.cam.cx-o.u)/o.sigma,dv=(cur.cam.fy*pc.y()/pc.z()+cur.cam.cy-o.v)/o.sigma;
          double sq=du*du+dv*dv;cost+=sq<=5.991?sq:2*std::sqrt(5.991*sq)-5.991;
        }return cost/std::max(size_t(1),heldObservations.size());};

      auto pointsBefore = pointValues;
      auto linesBefore = lineValues;
      double initialCost = 0, finalCost = 0;
      int iterations = 0, pointObs = 0, lineObs = 0, pointDepth = 0,
          lineDepth = 0, gaps25 = 0;
      double maxGap = 0;
      bool usable = false;
      int pointGeometryRetries = 0;
      for (int outer = 0; outer < 2; ++outer) {
        ceres::Problem problem;
        struct FactorRecord {std::string group; ceres::ResidualBlockId id; AuditLoss* loss;};
        std::vector<FactorRecord> factorRecords;
        auto addFactor=[&](const std::string& group,ceres::CostFunction* cost,ceres::LossFunction* loss,auto... blocks){
          auto* wrapped=new AuditLoss(loss);
          auto id=problem.AddResidualBlock(cost,wrapped,blocks...);
          factorRecords.push_back({group,id,wrapped});return id;
        };
        for (size_t i = first; i <= end; ++i) {
          auto &s = nodes[i].x;
          problem.AddParameterBlock(s.q, 4, new ceres::QuaternionManifold);
          problem.AddParameterBlock(s.p, 3);
          problem.AddParameterBlock(s.v, 3);
          problem.AddParameterBlock(s.bg, 3);
          problem.AddParameterBlock(s.ba, 3);
        }
        if(useMarginal){
          problem.AddParameterBlock(shared.q,4,new ceres::QuaternionManifold);
          problem.AddParameterBlock(shared.t,3);
          problem.AddParameterBlock(shared.g,3,new ceres::SphereManifold<3>);
          std::map<std::string,double*> lookup;
          for(size_t i=first;i<=end;++i){auto ds=navDescriptions(nodes[i].id);auto bs=navBlocks(nodes[i].x);for(size_t k=0;k<ds.size();++k)lookup[ds[k].key]=bs[k];}
          for (Id id : carriedPoints)
            lookup["point:" + std::to_string(id)] = pointValues.at(id).data();
          lookup["global:q"]=shared.q;lookup["global:t"]=shared.t;lookup["global:g"]=shared.g;
          marginal::Prior prior=carried;
          if(prior.empty()){
            if(first!=0)throw std::runtime_error("lost bootstrap prior");
            prior.blocks=navDescriptions(nodes[0].id);auto gd=globalDescriptions();prior.blocks.insert(prior.blocks.end(),gd.begin(),gd.end());
            State anchorState=anchorRec.x;SharedState anchorGlobal=loadShared(data/"state_metadata.csv",anchorRec);auto refs=allBlocks(anchorState,anchorGlobal);
            for(size_t k=0;k<prior.blocks.size();++k)prior.blocks[k].reference.assign(refs[k],refs[k]+prior.blocks[k].size);
            prior.A=whitening<23>(anchorRec.fullCov)*nativeJacobian(anchorState,anchorGlobal);prior.b=Eigen::VectorXd::Zero(23);
          }
          std::vector<double*> pars;for(auto& block:prior.blocks)pars.push_back(lookup.at(block.key));
          addFactor("prior",new marginal::PriorCost(prior),nullptr,pars);
        }else {
        if (first == 0) {
          addFactor("prior",
              new ceres::AutoDiffCostFunction<InitPrior, 15, 4, 3, 3, 3, 3>(
                  new InitPrior{anchorRec.x, whitening<15>(anchorRec.cov)}),
              nullptr, nodes[0].x.q, nodes[0].x.p, nodes[0].x.v, nodes[0].x.bg,
              nodes[0].x.ba);
        } else {
          auto &s = nodes[first].x;
          for (double *p : {s.q, s.p, s.v, s.bg, s.ba})
            problem.SetParameterBlockConstant(p);
        }
        }
        if (radar && experimentFlag("LVI_BA_RADAR_REFERENCE")) {
          for (size_t i=first+1; i<=end; ++i) {
            auto& node=nodes[i];
            std::ifstream input(radarScans/(std::to_string(node.ns)+".ref"));
            State reference=node.raw;
            if (!(input>>reference.p[0]>>reference.p[1]>>reference.p[2])) continue;
            addFactor("scan_reference",new ceres::AutoDiffCostFunction<PoseRegularizer,6,4,3>(
              new PoseRegularizer{reference,.004,.0015}),new ceres::HuberLoss(3.),
              node.x.q,node.x.p);
          }
        }
        if (radar && first > 0) {
          std::vector<radar_ba::Pose> poses;
          for (size_t i = first; i <= end; ++i)
            poses.push_back({nodes[i].ns, nodes[i].x.q, nodes[i].x.p});
          auto lidar = radar->linearize(poses);
          radarAudit << cur.id << ',' << cur.ns << ',' << lidar.scans << ','
                     << lidar.planes << ',' << lidar.rank << ',' << lidar.ms << '\n';
          radarAudit.flush();
          if (!lidar.factor.empty())
            addFactor("radar_planes", new marginal::PriorCost(lidar.factor), nullptr, lidar.blocks);
        }
        gaps25 = 0;
        maxGap = 0;
        for (size_t i = first + 1; i <= end; ++i) {
          auto edge = integrate(imu, nodes[i - 1], nodes[i], cfg, anchorRec);
          auto &a = nodes[i - 1].x;
          auto &b = nodes[i].x;
          gaps25 += edge.gaps25;
          maxGap = std::max(maxGap, edge.maxGapMs);
          if(useMarginal)
            addFactor("imu",new ceres::AutoDiffCostFunction<ImuWithGravity,9,4,3,3,3,3,4,3,3,3>(new ImuWithGravity{edge.m}),nullptr,a.q,a.p,a.v,a.bg,a.ba,b.q,b.p,b.v,shared.g);
          else
          addFactor("imu",
              new ceres::AutoDiffCostFunction<Imu, 9, 4, 3, 3, 3, 3, 4, 3, 3>(
                  new Imu{edge.m}),
              nullptr, a.q, a.p, a.v, a.bg, a.ba, b.q, b.p, b.v);
          addFactor("bias",
              new ceres::AutoDiffCostFunction<BiasWalk, 3, 3, 3>(
                  new BiasWalk{1 / std::max(1e-9, edge.bgSigma)}),
              nullptr, a.bg, b.bg);
          addFactor("bias",
              new ceres::AutoDiffCostFunction<BiasWalk, 3, 3, 3>(
                  new BiasWalk{1 / std::max(1e-9, edge.baSigma)}),
              nullptr, a.ba, b.ba);
        }
        std::vector<ceres::ResidualBlockId> inertialResiduals;
        problem.GetResidualBlocks(&inertialResiduals);
        std::set<ceres::ResidualBlockId> poseRegularizerFactors;
        // A temporary reference for the older part of this window. The
        // frontend and BA use shared observations, so do not marginalize
        // these regularizers into the carried measurement prior.
        if (poseRegularizer > 0. && end>=first+3) {
          const size_t last=std::min(first+3,end-2);
          for (size_t i=first; i<=last; ++i) {
            if (nodes[i].anchor) continue;
            auto& node=nodes[i];
            const double angleSigma=poseRegularizer/2.;
            poseRegularizerFactors.insert(addFactor("pose_regularizer",
                new ceres::AutoDiffCostFunction<PoseRegularizer,6,4,3>(
                    new PoseRegularizer{node.raw,poseRegularizer,angleSigma}),
                nullptr,node.x.q,node.x.p));
          }
        }
        if (attitudeRegularizer > 0. && end >= first+2) {
          // Match the older part of the window to the inertial/filter attitude.
          // This is a temporary regularizer and is excluded from the carried prior.
          for (size_t i=first; i<end; ++i) {
            auto& node=nodes[i];
            if (node.anchor) continue;
            poseRegularizerFactors.insert(addFactor("attitude_regularizer",
                new ceres::AutoDiffCostFunction<PoseRegularizer,6,4,3>(
                    new PoseRegularizer{node.raw, std::numeric_limits<double>::infinity(),
                                        attitudeRegularizer}),
                nullptr,node.x.q,node.x.p));
          }
        }
        for (Id id : pointIds)
          problem.AddParameterBlock(pointValues[id].data(), 3);
        for (Id id : lineIds) {
          problem.AddParameterBlock(lineValues[id].data(), 5, new LineManifold);
          problem.SetParameterLowerBound(lineValues[id].data(), 4, 1e-5);
        }
        pointObs = lineObs = pointDepth = lineDepth = 0;
        usedPointKeys.clear();
        usedLineKeys.clear();
        for (auto &kv : pobs) {
          auto &o = kv.second;
          if (!pointIds.count(o.id))
            continue;
          auto *n = active.at(o.kf);
          auto p = n->cam.inCamera(n->x.q, n->x.p, pointValues[o.id].data());
          if (p.z() <= .1 || o.sigma <= 0) {
            ++invalid;
            continue;
          }
          addFactor("pixel",
              new ceres::AutoDiffCostFunction<PointPixel, 2, 4, 3, 3>(
                  new PointPixel{n->cam, o.u, o.v, o.sigma}),
              new ceres::HuberLoss(2.45), n->x.q, n->x.p,
              pointValues[o.id].data());
          usedPointKeys.insert(kv.first);
          ++pointObs;
        }
        std::vector<ceres::LossFunctionWrapper*> probeLosses;
        for (auto &kv : pdepth) {
          auto &o = kv.second;
          if (!pointIds.count(o.id) || !(o.z > .1 && o.sigma > 0))
            continue;
          auto *n = active.at(o.kf);
          ceres::LossFunction* loss = depthLoss(depthWeight);
          if (probeDepth) {
            auto* wrapper = new ceres::LossFunctionWrapper(loss, ceres::TAKE_OWNERSHIP);
            probeLosses.push_back(wrapper);
            loss = wrapper;
          }
          addFactor("depth",
              new ceres::AutoDiffCostFunction<PointDepth, 1, 4, 3, 3>(
                  new PointDepth{n->cam, o.z, o.sigma}),
              loss, n->x.q, n->x.p,
              pointValues[o.id].data());
          ++pointDepth;
        }
        for (auto &kv : lobs) {
          auto &o = kv.second;
          if (!lineIds.count(o.id) || o.sigma <= 0)
            continue;
          auto *n = active.at(o.kf);
          double preResidual[2];
          if (!LinePixel{n->cam, o.uv, o.sigma}(
                  n->x.q, n->x.p, lineValues[o.id].data(), preResidual)) {
            ++invalid;
            continue;
          }
          addFactor("line_pixel",
              new ceres::AutoDiffCostFunction<LinePixel, 2, 4, 3, 5>(
                  new LinePixel{n->cam, o.uv, o.sigma}),
              new ceres::HuberLoss(2.45), n->x.q, n->x.p,
              lineValues[o.id].data());
          usedLineKeys.insert(kv.first);
          ++lineObs;
        }
        for (auto &kv : ldepth) {
          auto &o = kv.second;
          if (!lineIds.count(o.id) || o.sigma <= 0)
            continue;
          auto *n = active.at(o.kf);
          if (correlatedLines && (o.b-o.a).norm()>.05 && (o.a+o.b).norm()>.05) {
            const double viewing_sine=(o.b-o.a).normalized().cross((o.a+o.b).normalized()).norm();
            const double extent=std::clamp(o.support_span,.25,1.);
            const double fit=std::hypot(o.sigma,std::max(0.,o.fit_rms));
            const double sigma=fit/std::sqrt(extent*std::max(.25,viewing_sine));
            // rho=0.5 is a diagnostic within-fit correlation. The factor's
            // scale also includes the original per-fit sqrt(2) inflation.
            addFactor("line_depth",
                new ceres::AutoDiffCostFunction<CorrelatedLineSupport, 6, 4, 3, 5>(
                    new CorrelatedLineSupport{n->cam,o.a,o.b,std::sqrt(6.)*sigma,std::sqrt(2.)*sigma}),
                new ceres::HuberLoss(2.8), n->x.q,n->x.p,lineValues[o.id].data());
            ++lineDepth;
          } else {
          for (auto p : {o.a, o.b}) {
            addFactor("line_depth",
                new ceres::AutoDiffCostFunction<LineSupport, 3, 4, 3, 5>(
                    new LineSupport{n->cam, p, o.sigma * std::sqrt(2.)}),
                new ceres::HuberLoss(2.8), n->x.q, n->x.p,
                lineValues[o.id].data());
            ++lineDepth;
          }
          }
        }
        ceres::Solver::Options options;
        options.linear_solver_type = ceres::SPARSE_SCHUR;
        options.max_num_iterations = maxIterations;
        options.num_threads = 1;
        options.function_tolerance = 1e-7;
        options.gradient_tolerance = 1e-10;
        options.parameter_tolerance = 1e-8;
        options.linear_solver_ordering =
            std::make_shared<ceres::ParameterBlockOrdering>();
        for (Id id : pointIds)
          options.linear_solver_ordering->AddElementToGroup(
              pointValues[id].data(), carriedPoints.count(id) ? 1 : 0);
        for (Id id : lineIds)
          options.linear_solver_ordering->AddElementToGroup(
              lineValues[id].data(), 0);
        for (size_t i = first; i <= end; ++i) {
          auto &s = nodes[i].x;
          for (double *p : {s.q, s.p, s.v, s.bg, s.ba})
            options.linear_solver_ordering->AddElementToGroup(p, 1);
        }
        if(useMarginal)for(auto* p:{shared.q,shared.t,shared.g})options.linear_solver_ordering->AddElementToGroup(p,1);
        if (pointIds.empty() && lineIds.empty()) {
          options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
          options.linear_solver_ordering.reset();
        }
        std::vector<double*> probeBlocks;
        using BlockValues = std::vector<std::vector<double>>;
        auto saveProbeBlocks = [&]() {
          BlockValues values;
          values.reserve(probeBlocks.size());
          for (double* block : probeBlocks)
            values.emplace_back(block, block + problem.ParameterBlockSize(block));
          return values;
        };
        auto restoreProbeBlocks = [&](const BlockValues& values) {
          for (size_t j = 0; j < probeBlocks.size(); ++j)
            std::copy(values[j].begin(), values[j].end(), probeBlocks[j]);
        };
        if (probeDepth || factorProbe) problem.GetParameterBlocks(&probeBlocks);
        const auto probeInitial = saveProbeBlocks();
        auto logFactorCosts=[&](const std::string& variant){
          std::map<std::string,std::vector<ceres::ResidualBlockId>> groups;
          for(const auto& f:factorRecords)groups[f.group].push_back(f.id);
          for(const auto& g:groups){ceres::Problem::EvaluateOptions eo;eo.residual_blocks=g.second;eo.apply_loss_function=true;double cost=0,raw=0;problem.Evaluate(eo,&cost,nullptr,nullptr,nullptr);eo.apply_loss_function=false;problem.Evaluate(eo,&raw,nullptr,nullptr,nullptr);factorAudit<<cur.id<<','<<cur.ns<<','<<variant<<','<<g.first<<','<<g.second.size()<<','<<cost<<','<<raw<<'\n';}
        };
        auto logFactorPose=[&](const std::string& variant,bool usable,int its){
          factorPoses<<cur.id<<','<<cur.ns<<','<<variant<<','<<usable;
          for(double* block:{cur.x.p})for(int i=0;i<3;++i)factorPoses<<','<<block[i];
          factorPoses<<','<<cur.x.q[1]<<','<<cur.x.q[2]<<','<<cur.x.q[3]<<','<<cur.x.q[0];
          for(double* block:{cur.x.v,cur.x.bg,cur.x.ba,shared.g})for(int i=0;i<3;++i)factorPoses<<','<<block[i];
          factorPoses<<','<<its<<'\n';
        };


        if((adaptiveBA || frozenValidation || frozenLines) && outer==0 && end-first+1>=size_t(window)){
          PhaseTime timer(passiveMarginalMs);
          // No new visual/depth measurement enters this fallback prior.
          // Eliminate carried landmarks jointly; their remaining live factors are not absorbed during pause.
          auto removed=navBlocks(nodes[first].x);for(Id id:carriedPoints)removed.push_back(pointValues.at(id).data());std::set<double*> removeSet(removed.begin(),removed.end());
          std::vector<ceres::ResidualBlockId> selected;
          for(auto residual:inertialResiduals){
            std::vector<double*> pars;problem.GetParameterBlocksForResidualBlock(residual,&pars);
            if(std::any_of(pars.begin(),pars.end(),[&](double* x){return removeSet.count(x);}))selected.push_back(residual);
          }
          if(selected.empty())throw std::runtime_error("Missing passive marginal factors");
          std::vector<double*> kept;std::vector<marginal::Block> desc;
          for(size_t i=first+1;i<=end;++i){auto bs=navBlocks(nodes[i].x);auto ds=navDescriptions(nodes[i].id);kept.insert(kept.end(),bs.begin(),bs.end());desc.insert(desc.end(),ds.begin(),ds.end());}
          kept.insert(kept.end(),{shared.q,shared.t,shared.g});auto globals=globalDescriptions();desc.insert(desc.end(),globals.begin(),globals.end());
          // Carried landmark variables were marginalized above, not left as orphan blocks.
          passivePrior=marginal::fromProblem(problem,selected,removed,kept,desc);
        }
        if(skipSolve){
          ceres::Problem::EvaluateOptions eo;
          usable=problem.Evaluate(eo,&initialCost,nullptr,nullptr,nullptr);
          finalCost=initialCost;
          if(!usable)throw std::runtime_error("Invalid passive BA graph");
          break;
        }

        ceres::Solver::Summary summary;
        options.max_num_iterations=mainBudget.allowance(maxIterations);
        if(options.max_num_iterations<=0){usable=false;break;}
        {PhaseTime timer(mainSolveMs);ceres::Solve(options, &problem, &summary);}
        mainBudget.charge(summary,options.max_num_iterations);
        finalCost = summary.final_cost;
        iterations += int(summary.iterations.size());
        usable = summary.IsSolutionUsable() && std::isfinite(finalCost) &&
                 finalCost <= summary.initial_cost + 1e-5;
        if (usable && useMarginal) {
          // The admission check uses measured rays. Recheck the actual fitted
          // rays before covariance: a free point can move toward infinity
          // despite measured parallax and a low pixel residual.
          std::map<Id, std::vector<PointRay>> fittedRays;
          std::map<Id, double> ranges;
          for (const auto& key : usedPointKeys) {
            const auto& obs = pobs.at(key);
            if (hasPointDepth.count(obs.id) || carriedPoints.count(obs.id))
              continue;
            const auto* node = active.at(obs.kf);
            const auto* point = pointValues.at(obs.id).data();
            const auto cameraPoint = node->cam.inCamera(node->x.q, node->x.p, point);
            if (!cameraPoint.allFinite() || cameraPoint.z() <= .1)
              continue;
            const Eigen::Vector3d cameraCenter = center(node);
            const Eigen::Vector3d worldRay = V(point) - cameraCenter;
            fittedRays[obs.id].emplace_back(worldRay.normalized(), cameraCenter);
            const double range = worldRay.norm();
            auto inserted = ranges.emplace(obs.id, range);
            if (!inserted.second)
              inserted.first->second = std::min(inserted.first->second, range);
          }
          std::vector<Id> weakPoints;
          for (Id id : pointIds) {
            if (hasPointDepth.count(id) || carriedPoints.count(id))
              continue;
            const auto& rays = fittedRays[id];
            if (!sufficientParallax(rays)) {
              weakPoints.push_back(id);
              pointGeometryAudit << cur.id << ',' << id << ',' << lastPointObservation.at(id)
                                 << ',' << pointGeometryRetries << ',' << ranges[id]
                                 << ',' << rays.size() << '\n';
            }
          }
          if (!weakPoints.empty()) {
            pointGeometryAudit.flush();
            for (Id id : weakPoints) {
              pointIds.erase(id);
              pointsBefore.erase(id);
              optimizedPointIds.erase(id);
              pointNeedsNewObservation[id] = lastPointObservation.at(id);
            }
            if (++pointGeometryRetries > 2 || mainBudget.exhausted()) {
              geometryBudgetReject=mainBudget.exhausted();
              usable = false;
              break;
            }
            shared = sharedBefore;
            for (size_t i = first; i <= end; ++i)
              nodes[i].x = before[i - first];
            pointValues = pointsBefore;
            lineValues = linesBefore;
            outer = -1;
            continue;
          }
        }
        // Compare initial/final values under this SAME factor set and bias
        // linearization. Restore values in place: Ceres owns pointers into
        // these arrays.
        std::vector<State> solvedStates;
        for (size_t i = first; i <= end; ++i) {
          solvedStates.push_back(nodes[i].x);
          nodes[i].x = before[i - first];
        }
        std::map<Id, std::array<double, 3>> solvedPoints;
        for (Id id : pointIds) {
          solvedPoints[id] = pointValues[id];
          pointValues[id] = pointsBefore.at(id);
        }
        std::map<Id, std::array<double, 5>> solvedLines;
        for (Id id : lineIds) {
          solvedLines[id] = lineValues[id];
          lineValues[id] = linesBefore.at(id);
        }
        const auto solvedShared=shared;if(useMarginal)shared=sharedBefore;
        ceres::Problem::EvaluateOptions evaluateOptions;
        double sameObjectiveInitial = 0;
        bool comparable = problem.Evaluate(
            evaluateOptions, &sameObjectiveInitial, nullptr, nullptr, nullptr);
        for (size_t i = first; i <= end; ++i)
          nodes[i].x = solvedStates[i - first];
        for (auto &kv : solvedPoints)
          pointValues[kv.first] = kv.second;
        for (auto &kv : solvedLines)
          lineValues[kv.first] = kv.second;
        if(useMarginal)shared=solvedShared;
        initialCost = comparable ? sameObjectiveInitial
                                 : std::numeric_limits<double>::quiet_NaN();
        usable = usable && comparable && std::isfinite(initialCost);
        if (!usable)
          break;
        double bgMove = 0, baMove = 0;
        for (size_t i = first; i <= end; ++i) {
          bgMove = std::max(
              bgMove, (V(nodes[i].x.bg) - V(before[i - first].bg)).norm());
          baMove = std::max(
              baMove, (V(nodes[i].x.ba) - V(before[i - first].ba)).norm());
        }
        if(useMarginal&&(outer==1||(bgMove<.001&&baMove<.01)||mainBudget.exhausted())){
          // Only the terminal solved graph is tested. The same original holdout
          // is evaluated once; rejected candidates do not need writeback P/prior.
          bool skipWritebackMath=false;
          if(experimentFlag("LVI_BA_LAZY_POSTERIOR") && adaptiveBA && validateCurrent){
            cachedHeldAfter=validationCost(cur.x);cachedFixedAfter=fixedCost(cur.x);validationCached=true;
            const bool checked=heldObservations.size()>=8 && std::isfinite(cachedHeldAfter) && cachedHeldAfter<1e29 && cachedHeldAfter<=heldBefore+1e-6;
            const bool fixedChecked=!fixedGuard || (std::isfinite(cachedFixedAfter)&&cachedFixedAfter<=std::max(heldBefore,5.991)+1e-6);
            skipWritebackMath=!(checked&&fixedChecked);
          }
          if(!skipWritebackMath){
          if(factorProbe){
            const auto nominal=saveProbeBlocks();
            logFactorCosts("nominal");logFactorPose("nominal",usable,summary.iterations.size());
            restoreProbeBlocks(probeInitial);logFactorCosts("initial");logFactorPose("initial",true,0);
            for(const std::string group:{"pixel","depth","imu","prior","bias"}){
              restoreProbeBlocks(probeInitial);
              for(auto& f:factorRecords)f.loss->scale=f.group==group?.1:1.;
              ceres::Solver::Summary candidate;ceres::Solve(options,&problem,&candidate);
              // Report every candidate's costs under the ORIGINAL weights.
              for(auto& f:factorRecords)f.loss->scale=1.;
              logFactorCosts(group+"_x0.1");logFactorPose(group+"_x0.1",candidate.IsSolutionUsable(),candidate.iterations.size());
            }
            restoreProbeBlocks(nominal);
            factorAudit.flush();factorPoses.flush();
          }

          if (!probeLosses.empty()) {
            // Paired solve from the same starting state, with precisely the
            // same factors and linearized prior. Only depth loss is scaled.
            const Eigen::Vector3d nominal = V(cur.x.p);
            const auto probeNominal = saveProbeBlocks();
            restoreProbeBlocks(probeInitial);
            for (auto* loss : probeLosses)
              loss->Reset(depthLoss(probeWeight), ceres::TAKE_OWNERSHIP);
            ceres::Solver::Summary candidate;
            ceres::Solve(options, &problem, &candidate);
            const Eigen::Vector3d shifted = V(cur.x.p);
            depthProbe << cur.id << ',' << cur.ns << ','
                       << (candidate.IsSolutionUsable() && shifted.allFinite()) << ','
                       << pointObs << ',' << pointDepth << ',' << depthWeight << ',' << probeWeight
                       << ',' << nominal.x() << ',' << nominal.y() << ',' << nominal.z()
                       << ',' << shifted.x() << ',' << shifted.y() << ',' << shifted.z() << '\n';
            depthProbe.flush();
            restoreProbeBlocks(probeNominal);
            for (auto* loss : probeLosses)
              loss->Reset(depthLoss(depthWeight), ceres::TAKE_OWNERSHIP);
          }
          try {
            {
            PhaseTime timer(totalCovarianceMs);++covarianceCalls;
            const auto startCov=std::chrono::steady_clock::now();
            const auto C=marginal::covariance(problem,allBlocks(cur.x,shared));
            const auto T=nativeJacobian(cur.x,shared);latestCov=T*C*T.transpose();latestCov=((latestCov+latestCov.transpose())*.5).eval();
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double,23,23>> ce(latestCov);
            if(ce.info()!=Eigen::Success||ce.eigenvalues().minCoeff()<=0)throw std::runtime_error("non-SPD 23D posterior");
            covarianceMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-startCov).count();
            }
            if(end-first+1>=size_t(window)){
              PhaseTime timer(candidateMarginalMs);
              auto oldest=navBlocks(nodes[first].x);std::set<double*> oldset(oldest.begin(),oldest.end());
              std::vector<ceres::ResidualBlockId> all;problem.GetResidualBlocks(&all);
              std::set<Id> incidentPoints = carriedPoints;
              std::map<double*, Id> pointByBlock, lineByBlock;
              for (Id id : pointIds) pointByBlock.emplace(pointValues.at(id).data(), id);
              for (Id id : lineIds) lineByBlock.emplace(lineValues.at(id).data(), id);
              for (auto residual : all) {
                if (poseRegularizerFactors.count(residual)) continue;
                std::vector<double*> parameters;
                problem.GetParameterBlocksForResidualBlock(residual, &parameters);
                if (std::none_of(parameters.begin(), parameters.end(),
                                 [&](double* block) { return oldset.count(block) != 0; }))
                  continue;
                for (double* block : parameters) {
                  auto point = pointByBlock.find(block);
                  if (point != pointByBlock.end()) incidentPoints.insert(point->second);
                  auto line = lineByBlock.find(block);
                  if (line != lineByBlock.end()) retiringLines.insert(line->second);
                }
              }

              // An established track can leave and re-enter the field of
              // view over consecutive KFs. Keep its prior through short gaps.
              std::map<Id, int> validViews, recentViews;
              const Id recentStart = nodes[std::max(first, end > 2 ? end - 2 : size_t{0})].id;
              for (const auto& key : usedPointKeys) {
                ++validViews[key.second];
                if (key.first >= recentStart) ++recentViews[key.second];
              }
              std::vector<Id> candidates;
              for (Id id : incidentPoints)
                if (recentViews[id] > 0 && (carriedPoints.count(id) || validViews[id] >= 2))
                  candidates.push_back(id);
              std::sort(candidates.begin(), candidates.end(), [&](Id a, Id b) {
                if (recentViews[a] != recentViews[b]) return recentViews[a] > recentViews[b];
                if (validViews[a] != validViews[b]) return validViews[a] > validViews[b];
                return a < b;
              });
              nextCarriedPoints.clear();
              for (size_t i = 0; i < std::min(maxCarriedPoints, candidates.size()); ++i)
                nextCarriedPoints.insert(candidates[i]);

              std::set<double*> removedGeometry;
              for (Id id : incidentPoints) {
                if (nextCarriedPoints.count(id)) continue;
                retiringPoints.insert(id);
                removedGeometry.insert(pointValues.at(id).data());
              }
              for (Id id : retiringLines)
                removedGeometry.insert(lineValues.at(id).data());
              std::vector<ceres::ResidualBlockId> selected;
              for (auto residual : all) {
                if (poseRegularizerFactors.count(residual)) continue;
                std::vector<double*> parameters;
                problem.GetParameterBlocksForResidualBlock(residual, &parameters);
                if (std::any_of(parameters.begin(), parameters.end(), [&](double* block) {
                      return oldset.count(block) || removedGeometry.count(block);
                    }))
                  selected.push_back(residual);
              }
              std::vector<double*> removed(removedGeometry.begin(), removedGeometry.end());
              removed.insert(removed.end(), oldest.begin(), oldest.end());
              std::vector<double*> kept;
              std::vector<marginal::Block> desc;
              for (size_t i = first + 1; i <= end; ++i) {
                auto blocks = navBlocks(nodes[i].x);
                auto descriptors = navDescriptions(nodes[i].id);
                kept.insert(kept.end(), blocks.begin(), blocks.end());
                desc.insert(desc.end(), descriptors.begin(), descriptors.end());
              }
              kept.insert(kept.end(), {shared.q, shared.t, shared.g});
              auto globals = globalDescriptions();
              desc.insert(desc.end(), globals.begin(), globals.end());
              for (Id id : nextCarriedPoints) {
                kept.push_back(pointValues.at(id).data());
                desc.push_back({"point:" + std::to_string(id), 0, 3, {}});
              }
              candidatePrior=marginal::fromProblem(problem,selected,removed,kept,desc);
            }
            covarianceOK=true;
          }catch(const std::exception& e){std::cerr<<"MARGINAL_REJECT KF="<<cur.id<<" "<<e.what()<<std::endl;usable=false;covarianceOK=false;}
        }
        } // expensive posterior only for holdout-eligible candidates
        if ((bgMove < .001 && baMove < .01) || mainBudget.exhausted())
          break;
      }
      double maxDp = 0, maxDr = 0;
      for (size_t i = first; i <= end; ++i) {
        auto &s = nodes[i].x;
        maxDp = std::max(maxDp, (V(s.p) - V(before[i - first].p)).norm());
        maxDr = std::max(
            maxDr, Log(Q(before[i - first].q).conjugate() * Q(s.q)).norm());
        if (!V(s.p).allFinite() || !V(s.v).allFinite() ||
            !V(s.bg).allFinite() || !V(s.ba).allFinite())
          usable = false;
      }
      int currentPointObs = 0, currentLineObs = 0;
      for (auto &key : usedPointKeys)
        if (key.first == cur.id)
          ++currentPointObs;
      for (auto &key : usedLineKeys)
        if (key.first == cur.id)
          ++currentLineObs;
      int postBadDepth = 0, postBadLine = 0;
      for (auto &kv : pobs) {
        auto &o = kv.second;
        if (!usedPointKeys.count(kv.first))
          continue;
        auto *n = active.at(o.kf);
        auto pc = n->cam.inCamera(n->x.q, n->x.p, pointValues[o.id].data());
        if (!pc.allFinite() || pc.z() <= .05)
          ++postBadDepth;
      }
      for (auto &kv : lobs) {
        auto &o = kv.second;
        if (!usedLineKeys.count(kv.first))
          continue;
        auto *n = active.at(o.kf);
        double residual[2];
        if (!LinePixel{n->cam, o.uv, o.sigma}(
                n->x.q, n->x.p, lineValues[o.id].data(), residual) ||
            !std::isfinite(residual[0]) || !std::isfinite(residual[1]))
          ++postBadLine;
      }
      invalid += postBadDepth + postBadLine;
      Eigen::Matrix<double, 6, 6> visualPoseH =
          Eigen::Matrix<double, 6, 6>::Zero();
      auto accumulatePoseJac = [&](ceres::CostFunction &cost,
                                   double *landmark) {
        double residual[2], jq[8], jp[6];
        const double *pars[3] = {cur.x.q, cur.x.p, landmark};
        double *jacs[3] = {jq, jp, nullptr};
        if (!cost.Evaluate(pars, residual, jacs))
          return;
        Eigen::Matrix<double, 4, 3, Eigen::RowMajor> plus;
        ceres::QuaternionManifold().PlusJacobian(cur.x.q, plus.data());
        Eigen::Map<Eigen::Matrix<double, 2, 4, Eigen::RowMajor>> Jq(jq);
        Eigen::Map<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>> Jp(jp);
        Eigen::Matrix<double, 2, 6> J;
        J.leftCols<3>() = Jq * plus * .5;
        J.rightCols<3>() = Jp;
        double nr = std::hypot(residual[0], residual[1]);
        double weight = nr > 2.45 ? 2.45 / nr : 1.;
        if (J.allFinite())
          visualPoseH += weight * J.transpose() * J;
      };
      for (auto &key : usedPointKeys)
        if (key.first == cur.id) {
          auto &o = pobs.at(key);
          ceres::AutoDiffCostFunction<PointPixel, 2, 4, 3, 3> cost(
              new PointPixel{cur.cam, o.u, o.v, o.sigma});
          accumulatePoseJac(cost, pointValues[o.id].data());
        }
      for (auto &key : usedLineKeys)
        if (key.first == cur.id) {
          auto &o = lobs.at(key);
          ceres::AutoDiffCostFunction<LinePixel, 2, 4, 3, 5> cost(
              new LinePixel{cur.cam, o.uv, o.sigma});
          accumulatePoseJac(cost, lineValues[o.id].data());
        }
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> poseEigen(
          visualPoseH);
      int poseRank = 0;
      double minPoseEigen = 0, maxPoseEigen = 0;
      if (poseEigen.info() == Eigen::Success) {
        minPoseEigen = std::max(0., poseEigen.eigenvalues().minCoeff());
        maxPoseEigen = std::max(0., poseEigen.eigenvalues().maxCoeff());
        for (double eig : poseEigen.eigenvalues())
          if (eig > std::max(1e-8, maxPoseEigen * 1e-8))
            ++poseRank;
      }
      bool accepted = usable && covarianceOK && std::isfinite(initialCost) &&
                      finalCost <= initialCost + 1e-5 && postBadDepth == 0 &&
                      postBadLine == 0 && (pointObs + lineObs >= 2) &&
                      (!pointIds.empty() || !lineIds.empty());

      double heldAfter=validationCached?cachedHeldAfter:(validateCurrent?validationCost(cur.x):0);
      double fixedAfter=validationCached?cachedFixedAfter:(validateCurrent?fixedCost(cur.x):0);
      bool fixedOK=!fixedGuard || (std::isfinite(fixedAfter) && fixedAfter<=std::max(heldBefore,5.991)+1e-6);
      if(adaptiveBA){
        accepted=accepted && !skipSolve && fixedOK;
        if(validateCurrent){
          const bool validated=heldObservations.size()>=8 && std::isfinite(heldAfter) && heldAfter<1e29 && heldAfter<=heldBefore+1e-6;
          accepted=accepted && validated;
          adaptiveReason=resumeTrial?(accepted?"resume_accepted":"resume_rejected"):(accepted?"validated_active":"validation_rejected");
        }
        if(accepted){baPaused=false;healthyStreak=0;}
        else {baPaused=true;if(!skipSolve){healthyStreak=0;if(!validateCurrent)adaptiveReason="solver_rejected";}}
      }

      if (frozenValidation) {
        PhaseTime timer(validationMs);
        const bool enough = frozenChecks[0].size() >= 8 && frozenChecks[1].size() >= 8 &&
                            frozenCells[0].size() >= 4 && frozenCells[1].size() >= 4;
        const double prevBefore = frozenCost(0, prev, prev.raw);
        const double prevAfter = frozenCost(0, prev, prev.x);
        const double curBefore = frozenCost(1, cur, cur.raw);
        const double curAfter = frozenCost(1, cur, cur.x);
        double weakShift = 0.;
        bool pointGeometryOK = true;
        if (checkWeakPointShift && enough) {
          Eigen::Matrix3d info=Eigen::Matrix3d::Zero();
          const Eigen::Matrix3d camera_from_world=(Q(cur.raw.q)*cur.cam.q_bc).toRotationMatrix().transpose();
          for (const auto& check: frozenChecks[1]) {
            const auto p=cur.cam.inCamera(cur.raw.q,cur.raw.p,check.point.data());
            if (!p.allFinite() || p.z()<.05) continue;
            Eigen::Matrix<double,2,3> J;
            J << cur.cam.fx/p.z(),0.,-cur.cam.fx*p.x()/(p.z()*p.z()),
                 0.,cur.cam.fy/p.z(),-cur.cam.fy*p.y()/(p.z()*p.z());
            J=J*camera_from_world/check.pixels.sigma;
            info.noalias()+=J.transpose()*J;
          }
          Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> spectrum(info);
          pointGeometryOK=spectrum.info()==Eigen::Success && spectrum.eigenvalues().maxCoeff()>0.;
          if (pointGeometryOK) {
            weakShift=std::abs(spectrum.eigenvectors().col(0).dot(V(cur.x.p)-V(cur.raw.p)));
            pointGeometryOK=spectrum.eigenvalues().minCoeff()>=.01*spectrum.eigenvalues().maxCoeff() ||
                            weakShift<=.01;
          }
        }
        const bool wasAccepted = accepted;
        accepted = accepted && enough && pointGeometryOK && std::isfinite(prevBefore + curBefore + prevAfter + curAfter) &&
                   prevAfter <= 1.02 * prevBefore && curAfter <= 1.02 * curBefore &&
                   prevAfter + curAfter < prevBefore + curBefore;
        frozenAudit << std::setprecision(17) << cur.id << ',' << cur.ns << ','
                    << frozenChecks[0].size() << ',' << frozenChecks[1].size() << ','
                    << frozenCells[0].size() << ',' << frozenCells[1].size() << ','
                    << prevBefore << ',' << prevAfter << ',' << curBefore << ',' << curAfter << ','
                    << weakShift << ',' << wasAccepted << ',' << accepted << '\n';
        frozenAudit.flush();
      }

      if (frozenLines) {
        PhaseTime timer(validationMs);
        Eigen::Matrix3d info=Eigen::Matrix3d::Zero();
        const double a=frozenLineCost(0,prev,prev.raw), b=frozenLineCost(0,prev,prev.x);
        const double c=frozenLineCost(1,cur,cur.raw,&info), d=frozenLineCost(1,cur,cur.x);
        bool enough=lineChecks[0].size()>=4 && lineChecks[1].size()>=4 &&
                    lineDirections[0].size()>=2 && lineDirections[1].size()>=2;
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(info);
        const double weak=std::abs(es.eigenvectors().col(0).dot(V(cur.x.p)-V(cur.raw.p)));
        const bool stable_geometry=es.info()==Eigen::Success &&
           (es.eigenvalues().minCoeff()>=.01*es.eigenvalues().maxCoeff() || weak<=.01);
        const bool beforeGate=accepted;
        accepted=accepted && enough && stable_geometry && std::isfinite(a+b+c+d) &&
                 b<=1.02*a && d<=1.02*c && b+d<a+c;
        lineValidationAudit << std::setprecision(17)<<cur.id<<','<<cur.ns<<','
          <<lineChecks[0].size()<<','<<lineChecks[1].size()<<','
          <<lineDirections[0].size()<<','<<lineDirections[1].size()<<','
          <<a<<','<<b<<','<<c<<','<<d<<','<<weak<<','<<beforeGate<<','<<accepted<<'\n';
        lineValidationAudit.flush();
      }
      if (!accepted) {
        if(useMarginal)shared=sharedBefore;
        for (size_t i = first; i <= end; ++i)
          nodes[i].x = before[i - first];
        pointValues = std::move(pointsBefore);
        lineValues = std::move(linesBefore);
        if(skipSolve)++pausedWindows;else ++failedWindows;
      } else {
        ++acceptedWindows;
        optimizedPointIds.insert(pointIds.begin(), pointIds.end());
        for (Id id : pointIds)
          pointNeedsNewObservation.erase(id);
        optimizedLineIds.insert(lineIds.begin(), lineIds.end());
        for (size_t i = first; i <= end; ++i) {
          if (!useMarginal && i == first && first > 0)
            continue;
          nodes[i].optimized = true;
          nodes[i].last_accepted_end = cur.id;
          nodes[i].last_accepted_ns = cur.ns;
        }
      }
      if(useMarginal&&accepted){
        std::ofstream posterior(out/"posterior23.txt.tmp");posterior<<std::setprecision(17)<<cur.id<<' '<<cur.ns<<'\n';
        for(auto x:shared.g)posterior<<x<<' ';posterior<<'\n';
        for(auto x:shared.t)posterior<<x<<' ';posterior<<shared.q[1]<<' '<<shared.q[2]<<' '<<shared.q[3]<<' '<<shared.q[0]<<'\n';
        for(int i=0;i<23;++i)for(int j=0;j<23;++j)posterior<<latestCov(i,j)<<' ';posterior<<'\n';posterior.close();fs::rename(out/"posterior23.txt.tmp",out/"posterior23.txt");
        if(!candidatePrior.empty()){carried=std::move(candidatePrior);retiredPoints.insert(retiringPoints.begin(),retiringPoints.end());retiredLines.insert(retiringLines.begin(),retiringLines.end());carriedPoints=nextCarriedPoints;marginalFirst=first+1;}
      }

      bool passiveAdvanced=false;
      if((adaptiveBA || frozenValidation || frozenLines) && !accepted && !passivePrior.empty()){
        carried=std::move(passivePrior);retiredPoints.insert(carriedPoints.begin(),carriedPoints.end());carriedPoints.clear();marginalFirst=first+1;passiveAdvanced=true;
      }
      if((adaptiveBA || frozenValidation || frozenLines) && end-first+1>=size_t(window) && marginalFirst!=first+1)
        throw std::runtime_error("Validated window failed to advance");
      if(adaptiveBA){
        adaptiveAudit<<std::setprecision(17)<<cur.id<<','<<cur.ns<<','<<sharedCount<<','<<rawCurrent<<','<<sharedFraction<<','<<gridCells<<','<<medianAngle<<','<<weakGeometry<<','<<strongGeometry<<','<<healthyStreak<<','<<skipSolve<<','<<resumeTrial<<','<<heldObservations.size()<<','<<heldBefore<<','<<heldAfter<<','<<accepted<<','<<passiveAdvanced<<','<<first<<','<<marginalFirst<<','<<adaptiveReason<<'\n';adaptiveAudit.flush();qualityAudit<<cur.id<<','<<cur.ns<<','<<depthShared<<','<<depthCells.size()<<','<<(depthShared>=20 && depthCells.size()>=4)<<','<<(depthShared>=30 && depthCells.size()>=6)<<','<<eligibleHoldout<<','<<heldObservations.size()<<','<<heldCells.size()<<','<<depthGate<<','<<stratifiedHoldout<<','<<accepted<<','<<adaptiveReason<<'\n';qualityAudit.flush();
      }

      fixedAudit<<std::setprecision(17)<<cur.id<<','<<cur.ns<<','<<fixedGuard<<','<<heldBefore<<','<<fixedAfter<<','<<heldAfter<<','<<fixedOK<<','<<accepted<<'\n';fixedAudit.flush();
      if(useMarginal){Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double,23,23>> ce(latestCov);marginalAudit<<cur.id<<','<<first<<','<<carried.A.rows()<<','<<carried.A.cols()<<','<<retiredPoints.size()<<','<<retiredLines.size()<<','<<(accepted?ce.eigenvalues().minCoeff():0)<<','<<covarianceMs<<','<<accepted<<'\n';marginalAudit.flush();}
      trackAudit << cur.id << ',' << cur.ns << ','
                 << std::count_if(pointIds.begin(), pointIds.end(), [&](Id id) {
                      return lookupCarriedBefore.count(id) != 0;
                    })
                 << ',' << carriedPoints.size() << ',' << accepted << '\n';
      trackAudit.flush();
      double millis = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - beginTime)
                          .count();
      const double classified=mainSolveMs+validationMs+passiveMarginalMs+candidateMarginalMs+totalCovarianceMs;
      if(classified>millis+1e-6)throw std::runtime_error("overlapping_phase_timers");
      phaseAudit<<std::setprecision(17)<<cur.id<<','<<cur.ns<<','<<accepted<<','<<skipSolve<<','<<totalMainLimit<<','<<mainBudget.used<<','<<mainBudget.calls<<','<<mainBudget.exhausted()<<','<<geometryBudgetReject<<','<<validationCalls<<','<<validationFitCalls<<','<<covarianceCalls<<','<<mainSolveMs<<','<<validationMs<<','<<passiveMarginalMs<<','<<candidateMarginalMs<<','<<(passiveMarginalMs+candidateMarginalMs)<<','<<totalCovarianceMs<<','<<(millis-classified)<<','<<millis<<'\n';phaseAudit.flush();
      sparseAudit<<cur.id<<','<<marginal::sparseCovUsed<<','<<marginal::sparseCovFallback<<'\n';sparseAudit.flush();
      maxMillis = std::max(maxMillis, millis);
      totalMillis += millis;
      totalConflicts += conflicts;
      stats << cur.id << ',' << cur.ns << ',' << initialCost << ',' << finalCost
            << ',' << iterations << ',' << millis << ',' << usable << ','
            << accepted << ',' << pointIds.size() << ',' << lineIds.size()
            << ',' << pointObs << ',' << lineObs << ','
            << pointDepth + lineDepth << ',' << end - first << ','
            << (useMarginal?"square_root_marginal_prior":(first == 0 ? "bootstrap_prior" : "fixed_previous_BA_boundary"))
            << ',' << pointDepth << ',' << lineDepth << ',' << gaps25 << ','
            << maxGap << ',' << conflicts << ',' << aliasAudit.usedFuture << ','
            << maxDp << ',' << maxDr << ',' << invalid << ','
            << pal.size() + lal.size() << ',' << currentPointObs << ','
            << currentLineObs << ',' << currentPointObs + currentLineObs << ','
            << (currentPointObs + currentLineObs == 0) << ','
            << aliasAudit.future << ',' << aliasAudit.invalid << ','
            << aliasAudit.maxKf << ',' << aliasAudit.maxNs << ',' << poseRank
            << ',' << minPoseEigen << ',' << maxPoseEigen << '\n';
      stats.flush();
      if (accepted) {
        for (size_t i=first; i<=end; ++i) {
          const auto& ref=nodes[i].raw;
          windowPoses << cur.id;
          for (double value : ref.p) windowPoses << ',' << value;
          windowPoses << ',' << ref.q[1] << ',' << ref.q[2] << ','
                      << ref.q[3] << ',' << ref.q[0] << ',';
          writeState(windowPoses, nodes[i], true);
        }
        windowPoses.flush();
      }
      writeState(causal, cur, accepted);
      causal.flush();
      if(!liveControl.empty() && end+1==nodes.size()){
        if(accepted || !experimentFlag("LVI_BA_FAST_CONTROL"))writeSnapshot();
        const auto temp=liveControl/"ready.tmp";
        {std::ofstream f(temp);f<<liveSequence<<' '<<cur.id<<' '<<cur.ns<<' '<<accepted<<'\n';}
        fs::rename(temp,liveControl/"ready");
      }
      std::cout << "KF=" << cur.id << " accepted=" << accepted
                << " cost=" << initialCost << "->" << finalCost
                << " pts=" << pointIds.size() << " lines=" << lineIds.size()
                << " ms=" << millis << std::endl;
    }
    writeSnapshot();
    pt::ptree meta;
    meta.put("implementation",
             "offline conditional local visual-inertial BA; fixed-boundary "
             "approximation, not exact marginalized smoothing");
    meta.put("mode", mode);
    meta.put("window", window);
    meta.put("boundary_rejection_policy",
             "Target window size is extended backward to the latest previously "
             "accepted BA boundary (or raw22 bootstrap) if the nominal oldest "
             "state has never been accepted; an ESIKF-only fallback is never "
             "silently hard-fixed as a new prior.");
    meta.put("states", nodes.size());
    meta.put("depth_supported_geometry_gate",depthGate);
    meta.put("spatially_stratified_holdout",stratifiedHoldout);
    meta.put("frozen_multiview_validation",frozenValidation);
    meta.put("absolute_pose_regularizer_m",poseRegularizer);
    meta.put("attitude_regularizer_rad",attitudeRegularizer);
    meta.put("carry_budget",maxCarriedPoints);
    meta.put("recorded_frontend",recordedFrontend);
    meta.put("frozen_line_validation",frozenLines);
    meta.put("correlated_line_depth",correlatedLines);
    meta.put("validate_every_writeback",validateEvery);
    meta.put("adaptive_restart_enabled",restartBA);
    meta.put("restart_policy","Replace prior with boundary ESIKF Gaussian; exclude all pixels/depths at or before boundary; later states are initial guesses only; map correlations with boundary prior remain approximate");
    meta.put("adaptive_paused_windows",pausedWindows);
    meta.put("accepted_windows", acceptedWindows);
    meta.put("failed_windows", failedWindows);
    meta.put("bootstrap_stamp_ns", cfg.bootstrap);
    meta.put("last_stamp_ns", nodes.back().ns);
    meta.put(
        "body_pose_convention",
        "T_WB; qx,qy,qz,qw in output; input camera pose converted by T_BC");
    meta.put(
        "causal_definition",
        "Latest KF after solving only KFs/observations with stamps <= this KF. "
        "This is causal with respect to the exported KF graph, not a real-time "
        "live estimator or a per-camera-frame trajectory.");
    meta.put("initial_prior",
             "Only bootstrap raw22 15D state covariance. Later ESIKF states "
             "are numerical initial guesses, not added pose measurements.");
    meta.put("fixed_boundary_caution",
             "After dropping bootstrap, oldest active BA state is held fixed. "
             "Its uncertainty/cross-correlations are not propagated; "
             "overlapping windows are conditional reoptimizations, not "
             "independent probabilistic posteriors.");
    meta.put("depth_caution",
             "Birth camera-frame z and fitted line support endpoints are "
             "heuristic noisy measurements from three-scan projection, with "
             "unmodeled shared aggregation/fit correlations; not exact "
             "independent raw lidar ranges.");
    meta.put("line_endpoint_noise",
             "Two fitted support endpoints each use sqrt(2)*sigma_m to limit "
             "duplicated within-fit information; no claim of full correlation "
             "modeling.");
    meta.put("point_aliases_enabled", pointAliases);
    meta.put("point_alias_rows", pa.size());
    meta.put("line_alias_rows", la.size());
    meta.put(
        "alias_causality",
        "Only timestamped line aliases with 0<=event_kf_id<=current KF and "
        "0<stamp<=current KF timestamp are used; future/invalid events are "
        "counted separately. Point aliases disabled by default because their "
        "registered-KF event timestamp is a scheduling upper bound.");
    meta.put("duplicate_conflicts_total", totalConflicts);
    meta.put("max_window_ms", maxMillis);
    meta.put("total_solver_ms", totalMillis);
    meta.put("gravity_fixed_from_bootstrap", true);
    meta.put("accel_scale", anchorRec.scale);
    meta.put("noise_continuous_mode",std::getenv("LVI_IMU_NOISE_CONTINUOUS")?std::getenv("LVI_IMU_NOISE_CONTINUOUS"):"0");
    meta.put(
        "imu_noise",
        "Original FAST-LIO sample variances; navigation covariance propagated "
        "by ORB Preintegrated B*Q*B^T with actual dt; bias walk covariance "
        "sum(Q_bias*dt^2). No uniform resampling; >=25ms segments logged.");
    meta.put("ground_truth_used", false);
    meta.put("point_depth_loss_weight", depthWeight);
    meta.put("live_writeback", !liveControl.empty());
    meta.put("live_writeback_scope", "Controller must separately acknowledge actual state/map application; solver ready alone is not writeback evidence.");
    meta.put("marginalization",useMarginal);
    if(useMarginal){
      meta.put("implementation","square-root sliding-window VI BA with joint 23D covariance");
      meta.put("initial_prior","Full raw22 23D IKFoM bootstrap Gaussian; later ESIKF states are initial guesses only");
      meta.put("boundary_rejection_policy","Retain last accepted prior and entire current window on rejection; no hard-fixed new boundary");
      meta.put("fixed_boundary_caution","No fixed boundary. First-order square-root prior, frozen at marginalization points; robust-weighted Gaussian covariance remains approximate");
      meta.put("gravity_fixed_from_bootstrap",false);
      meta.put("landmark_retirement","Landmarks touching removed KF are eliminated with all their active-window factors, then permanently retired from BA; future observations of retired IDs are omitted, never reintroduced as independent landmarks. Frontend map is retained.");
      meta.put("extrinsic_scope","Lidar-to-IMU nuisance variable with correlated bootstrap prior; camera-to-IMU calibration fixed; projected depth shared correlations unmodeled");
      meta.put("covariance","Ceres SPARSE_QR joint marginal blocks incl all state/landmark uncertainty, transformed to IKFoM 23D tangent; no Hessian damping added as information");
    }
    meta.put("geometry_admission",
             "At least two distinct active KFs, and active birth depth or "
             ">=0.5 degree ray/interpretation-plane parallax with >=5cm camera "
             "baseline; no arbitrary feature count cap.");
    meta.put("rejected_output_source",
             "accepted=0 causal rows preserve "
             "corrected_live_posterior_initial_guess, which includes the "
             "source ESIKF visual updates; it is NOT an independent IMU-only "
             "fallback and must be excluded from BA-success accuracy claims.");
    meta.put("current_pose_rank_diagnostic",
             "Robust-weighted 6x6 pose Jacobian information at the latest KF "
             "with landmarks held fixed; rotational increments in radians, "
             "translation in meters. Rank threshold max(1e-8,lambda_max*1e-8). "
             "This is a conditional geometry diagnostic, not joint VI "
             "observability or posterior covariance.");
    meta.put("current_KF_support",
             "window_stats reports "
             "current_point_obs,current_line_obs,current_landmarks,inertial_"
             "only_current; an accepted node with zero current visual factors "
             "is a propagated inertial state constrained by visual information "
             "at other window nodes, not direct visual tracking success.");
    meta.put("cost_comparison",
             "initial_cost is the original window-before parameter values "
             "reevaluated under the final outer pass factor set and "
             "preintegration linearization; final_cost uses the retained "
             "solution under that identical objective. Each inner solve also "
             "requires its own cost nonincrease.");
    meta.put("acceptance",
             "Finite usable solution, total cost nonincrease, positive point "
             "depth, nondegenerate projected lines, and nonzero multiview "
             "visual factors. Rejected windows roll back and causal "
             "accepted=0; final rows carry last accepted optimization window.");
    writeMetadata(out / "meta.json", meta);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "ERROR: " << e.what() << std::endl;
    return 2;
  }
}
