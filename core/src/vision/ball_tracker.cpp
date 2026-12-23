#include "twintilt/vision/ball_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace twintilt::vision {

BallTracker::BallTracker(const BallTrackerConfig& config)
    : config_(config), detector_(config.detector), kalman_(config.kalman) {
  const Eigen::Vector2d limit = config_.board_size_m / 2.0 - Eigen::Vector2d::Constant(config_.ball_radius_m - config_.on_board_margin_m);
  if (!config_.board_size_m.allFinite() || !std::isfinite(config_.ball_radius_m) || config_.ball_radius_m <= 0.0 ||
      !std::isfinite(config_.on_board_margin_m) || config_.on_board_margin_m < 0.0 || !limit.allFinite() || (limit.array() <= 0.0).any()) {
    throw std::invalid_argument("BallTrackerConfig: board_size_m·ball_radius_m은 유한한 양수, on_board_margin_m은 0 이상이고 공이 판 안에 들어가야 합니다");
  }
  if (config_.search_half_size_px < 1) {
    throw std::invalid_argument("BallTrackerConfig.search_half_size_px는 1 이상이어야 합니다: " +
                                std::to_string(config_.search_half_size_px));
  }
}

void BallTracker::Reset() noexcept { kalman_.Reset(); }

std::optional<cv::Rect> BallTracker::BoardRoi(const BoardProjection& projection, cv::Size image) const noexcept {
  // 공 중심이 갈 수 있는 범위 (IsBallOnBoard와 같은 경계)
  const Eigen::Vector2d limit = config_.board_size_m / 2.0 - Eigen::Vector2d::Constant(config_.ball_radius_m - config_.on_board_margin_m);
  double x_min = std::numeric_limits<double>::infinity(), y_min = x_min;
  double x_max = -x_min, y_max = -x_min;
  double pad_px = 0.0;  // 공 중심에서 가장자리까지 [px]. 덩어리 전체가 사각형 안에 들어오게 넓힌다
  for (const double sx : {-1.0, 1.0}) {
    for (const double sy : {-1.0, 1.0}) {
      const Eigen::Vector2d corner(sx * limit.x(), sy * limit.y());
      const auto px = projection.BoardToPixel(corner);
      const auto edge = projection.BoardToPixel(corner + Eigen::Vector2d(sx * config_.ball_radius_m, 0.0));
      if (!px || !edge || !px->allFinite() || !edge->allFinite()) return std::nullopt;
      x_min = std::min(x_min, px->x());
      x_max = std::max(x_max, px->x());
      y_min = std::min(y_min, px->y());
      y_max = std::max(y_max, px->y());
      pad_px = std::max(pad_px, (*edge - *px).norm());
    }
  }
  pad_px += 2.0;
  const cv::Rect roi(static_cast<int>(std::floor(x_min - pad_px)), static_cast<int>(std::floor(y_min - pad_px)),
                     static_cast<int>(std::ceil(x_max - x_min + 2.0 * pad_px)) + 1,
                     static_cast<int>(std::ceil(y_max - y_min + 2.0 * pad_px)) + 1);
  return roi & cv::Rect(0, 0, image.width, image.height);
}

bool BallTracker::SelectCandidate(const cv::Mat& bgr, cv::Rect roi, const std::optional<Eigen::Vector2d>& hint_px, const BoardProjection& projection, FrameResult& result) {
  // 판 좌표로 바꿀 수 있고 판 안에 있는 후보만 고른다. 점수가 작을수록 좋다: 힌트가 있으면 거리, 없으면 면적이 클수록
  double best_score = std::numeric_limits<double>::infinity();
  bool found = false;
  for (const BallDetection& candidate : detector_.DetectCandidates(bgr, roi)) {
    const std::optional<Eigen::Vector2d> board_m = projection.PixelToBoard(candidate.center_px);
    const bool on_board = board_m && IsBallOnBoard(*board_m, config_.board_size_m, config_.ball_radius_m, config_.on_board_margin_m);
    if (!on_board) {
      // 버린 후보는 고른 후보가 없을 때만 기록용으로 남긴다 (판 밖이 투영 실패보다 앞선다)
      if (!found && (!result.detection || (board_m && !result.board_m))) {
        result.detection = candidate;
        result.board_m = board_m;
        result.status = board_m ? FrameResult::Status::kOffBoard : FrameResult::Status::kProjectionFail;
      }
      continue;
    }
    const double score = hint_px ? (candidate.center_px - *hint_px).squaredNorm() : -static_cast<double>(candidate.area_px);
    if (score < best_score) {
      best_score = score;
      found = true;
      result.detection = candidate;
      result.board_m = board_m;
    }
  }
  return found;
}

FrameResult BallTracker::ProcessFrame(double t_sec, const cv::Mat& bgr, const BoardProjection& projection) {
  FrameResult result;
  // 0. 찾을 범위는 판 영역이다. 판 모서리를 투영하지 못하면 영상 전체
  const std::optional<cv::Rect> board_roi = BoardRoi(projection, bgr.size());
  if (board_roi && board_roi->area() == 0) {
    return result;  // 판이 영상 밖: 찾을 곳이 없다 (kNotFound)
  }

  // 1. 예측 위치가 있으면 그 둘레(판 영역 안)에서 먼저 찾는다
  std::optional<Eigen::Vector2d> hint_px;
  if (const auto predicted = kalman_.Estimate(t_sec)) {
    hint_px = projection.BoardToPixel(predicted->pos_m);
  }
  if (hint_px && !hint_px->allFinite()) hint_px.reset();
  bool found = false;
  if (hint_px) {
    const int h = config_.search_half_size_px;
    cv::Rect roi(static_cast<int>(std::lround(hint_px->x())) - h, static_cast<int>(std::lround(hint_px->y())) - h, 2 * h + 1, 2 * h + 1);
    if (board_roi) roi &= *board_roi;
    // 빈 사각형을 넘기면 영상 전체를 찾으므로, 겹치는 곳이 없으면 건너뛴다
    if (roi.area() > 0) found = SelectCandidate(bgr, roi, hint_px, projection, result);
  }
  // 2. 못 찾았으면 판 영역 전체에서 찾는다 (처음, 놓친 뒤, 예측이 틀렸을 때)
  if (!found) {
    result = {};
    result.searched_full_frame = true;
    found = SelectCandidate(bgr, board_roi.value_or(cv::Rect()), hint_px, projection, result);
  }
  // 판 안의 후보가 없으면 kNotFound, 판 밖·투영 실패 후보만 있었으면 그 상태로 끝낸다
  if (!found) return result;

  // 3. 칼만 필터로 거른다
  result.update = kalman_.Update(t_sec, *result.board_m);
  result.status = FrameResult::Status::kUpdated;
  return result;
}

}  // namespace twintilt::vision
