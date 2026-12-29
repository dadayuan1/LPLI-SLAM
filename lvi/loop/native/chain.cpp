// A path of odometry edges plus one closure to any node m.
// Eliminate in increasing node order. Only column m needs extra blocks.
#include <Eigen/Dense>
#include <vector>
using namespace Eigen;
using M = Matrix<double, 6, 6>;
using R = Matrix<double, 6, 6, RowMajor>;
using V = Matrix<double, 6, 1>;
struct Node {
  M D = M::Zero(), U = M::Zero(), C = M::Zero();
  V b = V::Zero();
};
extern "C" int chain(int n, int a, int m, const double *J, const double *r, double *out) {
  if (!(0 <= a && a < m && m < n))
    return 0;
  std::vector<Node> h(n);
  for (int k = 0; k < n; k++) {
    int i = k == n - 1 ? a : k, j = k == n - 1 ? m : k + 1;
    Map<const R> A(J + 72 * k), B(J + 72 * k + 36);
    Map<const V> e(r + 6 * k);
    h[j].D.noalias() += B.transpose() * B;
    h[j].b.noalias() -= B.transpose() * e;
    if (i) {
      h[i].D.noalias() += A.transpose() * A;
      h[i].b.noalias() -= A.transpose() * e;
      M &off = (j == i + 1) ? h[i].U : h[i].C;
      off.noalias() += A.transpose() * B;
    }
  }
  for (int i = 1; i < n; i++) {
    Node &p = h[i];
    p.D.diagonal().array() += 1e-8;
    LLT<M> f(p.D);
    if (f.info() != Success)
      return 0;
    p.b = f.solve(p.b);
    if (i == n - 1)
      break;
    Node &q = h[i + 1];
    M u = p.U;
    p.U = f.solve(u);
    q.D.noalias() -= u.transpose() * p.U;
    q.b.noalias() -= u.transpose() * p.b;
    if (a && i >= a && i + 1 < m) {
      M c = p.C;
      p.C = f.solve(c);
      h[m].D.noalias() -= c.transpose() * p.C;
      h[m].b.noalias() -= c.transpose() * p.b;
      M &fill = i + 2 == m ? q.U : q.C;
      fill.noalias() -= u.transpose() * p.C;
    }
  }
  for (int i = n - 1; i >= 1; i--) {
    auto &p = h[i];
    if (i + 1 < n)
      p.b.noalias() -= p.U * h[i + 1].b;
    if (a && i >= a && i + 1 < m)
      p.b.noalias() -= p.C * h[m].b;
    Map<V>(out + 6 * (i - 1)) = p.b;
  }
  return 1;
}
