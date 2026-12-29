// LVI local mapping, 2026-12-29. Keep the owner interface usable from C++11.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace point_rows {
std::string observation(std::uint64_t map, std::uint64_t kf, std::uint64_t id,
                        double u, double v, double sigma, double x, double y, double z,
                        std::size_t feature);
} // namespace point_rows
