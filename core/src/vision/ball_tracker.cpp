#include "twintilt/vision/ball_tracker.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace twintilt::vision {

BallTracker::BallTracker(const BallTrackerConfig& config)
    : config_(config), detector_(config.detector), kalman_(config.kalman) {
  if (config_.search_half_size_px < 1) {
    throw std::invalid_argument("BallTrackerConfig.search_half_size_px는 1 이상이어야 합니다: " +
                                std::to_string(config_.search_half_size_px));
  }
}

void BallTracker::Reset() noexcept { kalman_.Reset(); }

FrameResult BallTracker::ProcessFrame(double t_sec, const cv::Mat& bgr,
                                      const BoardProjection& projection) {
  FrameResult result;

  // 1. 예측 위치가 있으면 그 둘레에서 먼저 찾는다
  std::optional<Eigen::Vector2d> hint_px;
  if (const auto predicted = kalman_.Estimate(t_sec)) {
    hint_px = projection.BoardToPixel(predicted->pos_m);
  }
  if (hint_px && hint_px->allFinite()) {
    const int h = config_.search_half_size_px;
    const cv::Rect roi(static_cast<int>(std::lround(hint_px->x())) - h,
                       static_cast<int>(std::lround(hint_px->y())) - h, 2 * h + 1, 2 * h + 1);
    result.detection = detector_.Detect(bgr, roi, hint_px);
  } else {
    hint_px.reset();
  }
  // 2. 못 찾았으면 영상 전체에서 찾는다 (처음, 놓친 뒤, 예측이 틀렸을 때)
  if (!result.detection) {
    result.searched_full_frame = true;
    result.detection = detector_.Detect(bgr, {}, hint_px);
  }
  if (!result.detection) {
    result.status = FrameResult::Status::kNotFound;
    return result;
  }

  // 3. 판 좌표로 바꿔 거른다
  result.board_m = projection.PixelToBoard(result.detection->center_px);
  if (!result.board_m) {
    result.status = FrameResult::Status::kProjectionFail;
    return result;
  }
  result.update = kalman_.Update(t_sec, *result.board_m);
  result.status = FrameResult::Status::kUpdated;
  return result;
}

}  // namespace twintilt::vision
