#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

namespace {

const cv::Size window{17, 17};
constexpr int levels = 2;

struct Exposure {
  cv::Mat image;
  std::vector<cv::Mat> pyramid;
};

double patchCorrelation(const cv::Mat& before, const cv::Mat& after,
                        cv::Point2f a, cv::Point2f b) {
  cv::Mat left, right;
  cv::getRectSubPix(before, {15, 15}, a, left);
  cv::getRectSubPix(after, {15, 15}, b, right);
  double ll = 0, rr = 0, lr = 0, l = 0, r = 0;
  for (int i = 0; i != 225; ++i) {
    const double x = left.ptr<unsigned char>()[i];
    const double y = right.ptr<unsigned char>()[i];
    l += x;
    r += y;
    ll += x * x;
    rr += y * y;
    lr += x * y;
  }
  return (lr - l * r / 225.) /
         std::max(1., std::sqrt((ll - l * l / 225.) * (rr - r * r / 225.)));
}

}  // namespace

extern "C" void* prepare_revisit_exposure(const unsigned char* data, int width, int height) {
  try {
    auto exposure = std::make_unique<Exposure>();
    exposure->image = cv::Mat(height, width, CV_8UC1, const_cast<unsigned char*>(data));
    cv::buildOpticalFlowPyramid(exposure->image, exposure->pyramid, window, levels);
    return exposure.release();
  } catch (const cv::Exception&) {
    return nullptr;
  }
}

extern "C" void release_revisit_exposure(void* exposure) {
  delete static_cast<Exposure*>(exposure);
}

// Retain the OpenCV LK defaults and the original tests. Use caller-owned buffers.
extern "C" int track_revisit(const unsigned char* first, const void* current_exposure,
                             const double* homography,
                             const float* pixels, int count, float* measurements,
                             unsigned char* accepted) {
  try {
    const Exposure& exposure = *static_cast<const Exposure*>(current_exposure);
    const cv::Mat& current = exposure.image;
    const cv::Mat anchor(current.size(), CV_8UC1, const_cast<unsigned char*>(first));
    const cv::Mat transform(3, 3, CV_64F, const_cast<double*>(homography));
    const cv::Mat positions(count, 1, CV_32FC2, const_cast<float*>(pixels));
    cv::Mat warped;
    cv::warpPerspective(anchor, warped, transform, current.size());
    std::vector<cv::Mat> warped_pyramid;
    cv::buildOpticalFlowPyramid(warped, warped_pyramid, window, levels);
    std::vector<cv::Point2f> forward, backward;
    std::vector<unsigned char> forward_ok, backward_ok;
    std::vector<float> error, backward_error;
    const cv::TermCriteria stop(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 30, .01);
    cv::calcOpticalFlowPyrLK(warped_pyramid, exposure.pyramid, positions, forward, forward_ok, error, window, levels, stop);
    cv::calcOpticalFlowPyrLK(exposure.pyramid, warped_pyramid, forward, backward, backward_ok, backward_error, window, levels, stop);
    for (int i = 0; i < count; ++i) {
      const cv::Point2f initial = positions.at<cv::Point2f>(i);
      measurements[2 * i] = forward[i].x;
      measurements[2 * i + 1] = forward[i].y;
      const cv::Point2f round_trip = backward[i] - initial;
      const cv::Point2f motion = forward[i] - initial;
      accepted[i] = forward_ok[i] && backward_ok[i] && error[i] < 32 &&
                    round_trip.dot(round_trip) < .42 * .42 && motion.dot(motion) < 13 * 13 &&
                    patchCorrelation(warped, current, initial, forward[i]) > .8;
    }
    return 0;
  } catch (const cv::Exception&) {
    return -1;
  }
}
