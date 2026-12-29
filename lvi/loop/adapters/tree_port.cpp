// Only the FAST-LIO process touches the ikd-tree. No pointer crosses the socket.
// The realtime writer only waits for a short traversal block, never for the
// solver, IPC, logging, a complete scan, or the other process.
#include "tree_port.hpp"
#include <unistd.h>
#include "plane.hpp"
#include <algorithm>
#include <atomic>
#include <array>
#include <deque>
#include <thread>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <poll.h>
#include <cerrno>
#include <cstdlib>
#include <stdexcept>
#include <cstring>
#include <fstream>
#include <iostream>
#include <chrono>
#include <omp.h>

namespace loop_port {
namespace {
using Time = std::chrono::steady_clock;
using Stamp = int64_t;
using XYZ = std::array<float, 3>;

// Codes 4/5 return the original five-neighbour plane.
using Coeff = std::array<float, 6>;
struct Stats {
  int64_t reused, chunks, restarts, workers;
};
struct Frame {
  Stamp stamp;
  std::array<double, 16> pose;
  std::vector<XYZ> xyz;
};
struct Ask {
  int32_t code, n;
  Stamp key;
};
struct Reply {
  int32_t status, n;
  Stamp epoch, stamp;
  double wait, work;
};
static_assert(sizeof(Ask) == 16 && sizeof(Reply) == 40);
static std::mutex change, cache;
static std::atomic<bool> quitting{false}, requesting{false};
static std::atomic<int> peer{-1};
static int listener = -1;
static std::thread worker;
static std::deque<Frame> scans;
static Stamp version = 0, lastStamp = 0, lastWait = 0;
static std::ofstream trace;
static bool enabled = false;
static std::string path;
static double ms(Time::duration a) { return std::chrono::duration<double, std::milli>(a).count(); }
static bool transfer(int fd, void *data, size_t n, bool send_data) {
  char *p = static_cast<char *>(data);
  while (n > 0 && !quitting) {
    ssize_t m = send_data ? send(fd, p, n, MSG_NOSIGNAL) : recv(fd, p, n, 0);
    if (m < 0 && errno == EINTR)
      continue;
    if (m <= 0)
      return false;
    p += m;
    n -= m;
  }
  return !n;
}
static void serve(Tree &tree, int fd) {
  std::vector<XYZ> q;

  std::vector<Coeff> coeff;
  const int capacity = std::clamp(omp_get_num_procs(), 1, 5);
  const int extra =
      std::getenv("LVI_SCAN_WORKERS") ? std::atoi(std::getenv("LVI_SCAN_WORKERS")) : 5;
  const int pool = std::clamp(extra, 1, capacity);
  std::vector<Tree::ScanBound> bounds;
  std::vector<Tree::PointVector> hits;
  Stamp cached = -1;
  Ask req;
  while (transfer(fd, &req, sizeof(req), false)) {
    Reply res{};
    if (req.code == 1) {
      Frame f{};
      {
        std::lock_guard<std::mutex> l(cache);
        auto p = std::find_if(scans.rbegin(), scans.rend(),
                              [&](auto &s) { return std::abs(s.stamp - req.key) <= 2000; });
        if (p == scans.rend())
          res.status = -1;
        else
          f = *p;
      }
      res.stamp = f.stamp;
      res.n = f.xyz.size();
      if (!transfer(fd, &res, sizeof(res), true))
        break;
      if (!res.status && (!transfer(fd, &f.pose, sizeof(f.pose), true) ||
                          !transfer(fd, f.xyz.data(), f.xyz.size() * sizeof(XYZ), true)))
        break;
      continue;
    }
    if ((req.code != 4 && req.code != 5) || req.n < 1 || req.n > 50000)
      break;
    const int workers = pool;
    Stats meter{0, 0, 0, workers};
    coeff.resize(req.n);
    q.resize(req.n);
    if (!transfer(fd, q.data(), q.size() * sizeof(XYZ), false))
      break;
    if (!(req.code & 1) || hits.size() != q.size())
      cached = -1;
    hits.resize(q.size());
    bounds.resize(q.size());
    const auto start = Time::now();
    // No search is performed across a mutation. If a writer catches up
    // mid-batch discard the partial result and restart on the new tree.
    int first = 0, retries = 0;
    while (first < req.n && !quitting) {
      auto time0 = Time::now();
      while (requesting && !quitting)
        std::this_thread::yield();
      std::unique_lock<std::mutex> guard(change);
      res.wait += ms(Time::now() - time0);
      if (first && res.epoch != version) {
        first = 0;
        cached = -1;
        ++retries;
      }
      if (retries > 4 || !tree.Root_Node) {
        res.status = -2;
        break;
      }
      res.epoch = version;
      res.stamp = lastStamp;
      // Lock only a bounded portion, then yield to foreground map updates.
      const int stop = std::min(req.n, first + 512);
      int reused = 0;
      ++meter.chunks;
      auto match = [&](int i) -> int {
        pcl::PointXYZINormal p;
        p.x = q[i][0];
        p.y = q[i][1];
        p.z = q[i][2];
        thread_local std::vector<float> dist;
        auto &a = hits[i];
        auto &b = bounds[i];
        if (cached != version)
          b = {};
        bool hit = tree.scan_five(p, a, dist, b);
        auto &f = coeff[i];
        f.fill(0);
        f[5] = INFINITY;
        if (a.size() == 5 && dist[4] <= 5.f) {
          Close c;
          c.d = dist[4];
          for (int j = 0; j < 5; j++)
            c.p[j] = {a[j].x, a[j].y, a[j].z, dist[j]};
          float tmp[11] = {};
          plane(c, tmp);
          std::copy_n(tmp, 5, f.data());
          if (tmp[3] > 0)
            f[5] = dist[0];
        }
        return int(hit);
      };
#pragma omp parallel for num_threads(workers) schedule(dynamic, 12) reduction(+ : reused)
      for (int i = first; i < stop; ++i)
        reused += match(i);
      meter.reused += reused;
      first = stop;
    }
    cached = res.status ? -1 : res.epoch;
    res.n = res.status ? 0 : req.n;
    res.work = ms(Time::now() - start) - res.wait;
    meter.restarts = retries;
    if (!transfer(fd, &res, sizeof(res), true))
      break;
    if (res.status)
      continue;
    if (!transfer(fd, &meter, sizeof(meter), true))
      break;
    if (!transfer(fd, coeff.data(), res.n * sizeof(Coeff), true))
      break;
  }
}
} // namespace
std::unique_lock<std::mutex> writing(Stamp stamp) {
  if (!enabled)
    return {};
  auto start = Time::now();
  requesting = true;
  std::unique_lock<std::mutex> hold(change);
  requesting = false;
  lastWait = std::chrono::duration_cast<std::chrono::nanoseconds>(Time::now() - start).count();
  if (stamp)
    lastStamp = stamp;
  ++version;
  return hold;
}
void publish(Stamp t, const Tree::PointVector &cloud, const double *pose) {
  if (!enabled)
    return;
  Frame f;
  f.stamp = t;
  std::copy_n(pose, 16, f.pose.begin());
  f.xyz.reserve(cloud.size());
  for (const auto &p : cloud)
    f.xyz.push_back({p.x, p.y, p.z});
  std::lock_guard<std::mutex> l(cache);
  scans.push_back(std::move(f));
  if (scans.size() > 64)
    scans.pop_front();
  trace << t << ',' << version << ',' << lastWait << ',' << cloud.size() << '\n';
}
void start(Tree &tree) {
  const char *env = getenv("LVI_FRONT_TREE_SOCKET");
  if (!env || !*env)
    return;
  path = env;
  sockaddr_un a{};
  a.sun_family = AF_UNIX;
  if (path.size() >= sizeof(a.sun_path))
    throw std::runtime_error("long ikd socket name");
  std::strcpy(a.sun_path, path.c_str());
  listener = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (listener < 0 || bind(listener, (sockaddr *)&a, sizeof(a)) || chmod(path.c_str(), 0600) ||
      listen(listener, 1))
    throw std::runtime_error("tree endpoint unavailable");
  trace.open("tree_writer.csv");
  trace << "stamp_ns,version,wait_ns,points\n";
  enabled = true;
  worker = std::thread([&tree]() {
    while (!quitting) {
      pollfd p{listener, POLLIN, 0};
      if (poll(&p, 1, 100) <= 0)
        continue;
      int fd = accept4(listener, nullptr, nullptr, SOCK_CLOEXEC);
      if (fd < 0)
        continue;
      peer = fd;
      serve(tree, fd);
      peer = -1;
      close(fd);
    }
  });
}
void stop() {
  if (!enabled)
    return;
  quitting = true;
  int fd = peer.load();
  if (fd >= 0)
    shutdown(fd, SHUT_RDWR);
  worker.join();
  close(listener);
  unlink(path.c_str());
  trace.close();
  enabled = false;
}
} // namespace loop_port
