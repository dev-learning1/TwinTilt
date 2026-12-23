#include "twintilt/vision/ball_detector.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <string>

namespace twintilt::vision {

namespace {

constexpr double kPi = 3.14159265358979323846;

void RequireRange(const char* name, int value, int lo, int hi) {
  if (value < lo || value > hi) {
    throw std::invalid_argument(std::string("BallDetectorConfig.") + name + "는 " +
                                std::to_string(lo) + "~" + std::to_string(hi) +
                                " 범위여야 합니다: " + std::to_string(value));
  }
}

void RequireUnit(const char* name, double value) {
  if (!std::isfinite(value) || value <= 0.0 || value > 1.0) {
    throw std::invalid_argument(std::string("BallDetectorConfig.") + name +
                                "는 (0, 1] 범위여야 합니다: " + std::to_string(value));
  }
}

}  // namespace

void ValidateBallDetectorConfig(const BallDetectorConfig& config) {
  RequireRange("hue_min", config.hue_min, 0, 179);
  RequireRange("hue_max", config.hue_max, 0, 179);
  RequireRange("sat_min", config.sat_min, 0, 255);
  RequireRange("val_min", config.val_min, 0, 255);
  RequireRange("morph_kernel_px", config.morph_kernel_px, 0, 31);
  if (config.hue_min > config.hue_max) {
    // 빨강처럼 0을 걸치는 색상은 아직 지원하지 않는다
    throw std::invalid_argument("BallDetectorConfig.hue_min은 hue_max 이하여야 합니다");
  }
  if (!std::isfinite(config.min_radius_px) || config.min_radius_px <= 0.0 ||
      !std::isfinite(config.max_radius_px) || config.max_radius_px < config.min_radius_px) {
    throw std::invalid_argument(
        "BallDetectorConfig.min_radius_px·max_radius_px는 0 < min ≤ max여야 합니다");
  }
  RequireUnit("min_fill_ratio", config.min_fill_ratio);
  RequireUnit("min_aspect_ratio", config.min_aspect_ratio);
}

BallDetector::BallDetector(const BallDetectorConfig& config) : config_(config) {
  ValidateBallDetectorConfig(config_);
  if (config_.morph_kernel_px > 0) {
    kernel_ = cv::getStructuringElement(cv::MORPH_ELLIPSE,
                                        cv::Size(config_.morph_kernel_px, config_.morph_kernel_px));
  }
}

std::optional<BallDetection> BallDetector::Detect(const cv::Mat& bgr, cv::Rect roi, const std::optional<Eigen::Vector2d>& hint_px) {
  if (hint_px && !hint_px->allFinite()) {
    return std::nullopt;
  }
  // 점수가 작을수록 좋다: 힌트가 있으면 거리, 없으면 면적이 클수록
  std::optional<BallDetection> best;
  double best_score = std::numeric_limits<double>::infinity();
  for (const BallDetection& candidate : DetectCandidates(bgr, roi)) {
    const double score = hint_px ? (candidate.center_px - *hint_px).squaredNorm() : -static_cast<double>(candidate.area_px);
    if (score < best_score) {
      best_score = score;
      best = candidate;
    }
  }
  return best;
}

const std::vector<BallDetection>& BallDetector::DetectCandidates(const cv::Mat& bgr, cv::Rect roi) {
  candidates_.clear();
  if (bgr.empty() || bgr.type() != CV_8UC3) {
    return candidates_;
  }
  const cv::Rect full(0, 0, bgr.cols, bgr.rows);
  roi = roi.area() > 0 ? (roi & full) : full;
  if (roi.area() == 0) {
    return candidates_;
  }
  try {
    cv::cvtColor(bgr(roi), hsv_, cv::COLOR_BGR2HSV);
    cv::inRange(hsv_, cv::Scalar(config_.hue_min, config_.sat_min, config_.val_min), cv::Scalar(config_.hue_max, 255, 255), mask_);
    if (!kernel_.empty()) {
      // 닫기: 반사광 때문에 생긴 공 안의 구멍을 메운다. 열기: 작은 점 노이즈를 지운다
      cv::morphologyEx(mask_, mask_, cv::MORPH_CLOSE, kernel_);
      cv::morphologyEx(mask_, mask_, cv::MORPH_OPEN, kernel_);
    }
    const int n = cv::connectedComponentsWithStats(mask_, labels_, stats_, centroids_, 8, CV_32S);

    const double min_area = kPi * config_.min_radius_px * config_.min_radius_px;
    const double max_area = kPi * config_.max_radius_px * config_.max_radius_px;
    for (int i = 1; i < n; ++i) {  // 0은 배경
      const int area = stats_.at<int>(i, cv::CC_STAT_AREA);
      if (area < min_area || area > max_area) {
        continue;
      }
      const int w = stats_.at<int>(i, cv::CC_STAT_WIDTH);
      const int h = stats_.at<int>(i, cv::CC_STAT_HEIGHT);
      const double aspect = static_cast<double>(std::min(w, h)) / std::max(w, h);
      const double d = 0.5 * (w + h);
      const double fill = area / (kPi * d * d / 4.0);
      if (aspect < config_.min_aspect_ratio || fill < config_.min_fill_ratio) {
        continue;
      }
      BallDetection candidate;
      candidate.center_px = {centroids_.at<double>(i, 0) + roi.x, centroids_.at<double>(i, 1) + roi.y};
      candidate.area_px = area;
      candidate.radius_px = std::sqrt(area / kPi);
      candidates_.push_back(candidate);
    }
  } catch (const cv::Exception&) {
    candidates_.clear();
  }
  return candidates_;
}

}  // namespace twintilt::vision
