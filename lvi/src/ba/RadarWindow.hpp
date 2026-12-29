#pragma once

#include "Marginalization.hpp"
#include <chrono>
#include <filesystem>

namespace radar_ba {
struct Pose {
  long long stamp;
  double* rotation;
  double* position;
};

struct Linearization {
  marginal::Prior factor;
  std::vector<double*> blocks;
  int scans = 0;
  int planes = 0;
  int rank = 0;
  double ms = 0.;
};

class Window {
 public:
  Window(std::filesystem::path directory, double voxel, double sigma);
  Linearization linearize(const std::vector<Pose>& poses);

 private:
  std::filesystem::path directory_;
  double voxel_;
  double sigma_;
  std::map<long long, std::vector<float>> scans_;
};
}
