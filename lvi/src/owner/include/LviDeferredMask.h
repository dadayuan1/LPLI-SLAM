#pragma once
#include <stdexcept>

namespace ORB_SLAM3 {
// A frame with no valid same-exposure mask is discarded before tracking.
class LviMaskUnavailable : public std::runtime_error {
public:
    explicit LviMaskUnavailable(const char* message) : std::runtime_error(message) {}
};
}
