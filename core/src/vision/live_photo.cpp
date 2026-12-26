#include "twintilt/vision/live_photo.hpp"

#include <algorithm>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace twintilt::vision {

std::vector<unsigned char> EncodeLivePhoto(const cv::Mat& frame) {
  constexpr double kWidth = 640.0;
  constexpr int kJpegQuality = 75;
  std::vector<unsigned char> photo;
  if (frame.empty()) return photo;
  const double scale = std::min(1.0, kWidth / frame.cols);
  cv::Mat small;
  cv::resize(frame, small, {}, scale, scale, cv::INTER_AREA);
  if (!cv::imencode(".jpg", small, photo, {cv::IMWRITE_JPEG_QUALITY, kJpegQuality})) photo.clear();
  return photo;
}

}  // namespace twintilt::vision
