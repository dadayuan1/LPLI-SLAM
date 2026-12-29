#include "tree_port.hpp"
#include <unistd.h>
#include <cstdio>
#include <array>
static loop_port::Tree tree;
int main() {
  loop_port::Tree::PointVector points;
  for (int i = -25; i <= 25; i++)
    for (int j = -25; j <= 25; j++) {
      pcl::PointXYZINormal p{};
      p.x = i * .08f;
      p.y = j * .08f;
      p.z = 2;
      points.push_back(p);
    }
  loop_port::start(tree);
  {
    auto lock = loop_port::writing(123456);
    tree.Build(points);
  }
  std::array<double, 16> t{};
  for (int i = 0; i < 16; i += 5)
    t[i] = 1.;
  loop_port::publish(123456, points, t.data());
  getchar();
  loop_port::stop();
}
