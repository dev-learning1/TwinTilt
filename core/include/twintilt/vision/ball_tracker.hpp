#pragma once

#include <Eigen/Core>
#include <opencv2/core.hpp>
#include <optional>

#include "twintilt/vision/ball_detector.hpp"
#include "twintilt/vision/ball_kalman.hpp"
#include "twintilt/vision/board_projection.hpp"

namespace twintilt::vision {

// 공 추적 설정 (계획서 기능 14). 값은 configs/vision.yaml과 같게 둔다
struct BallTrackerConfig {
  BallDetectorConfig detector;
  BallKalmanConfig kalman;
  // 예측 위치 둘레에서 먼저 찾는 정사각형 영역의 반폭 [px]. 못 찾으면 영상 전체에서 찾는다.
  // 1.5 m/s × 1/30 s = 50mm ≈ 45px(0.7m 높이)에 공 반지름과 여유를 더한 값
  int search_half_size_px = 80;
};

// 한 프레임을 처리한 결과 (기록·디버깅용)
struct FrameResult {
  enum class Status {
    kNotFound,        // 공을 찾지 못했다
    kProjectionFail,  // 찾았지만 판 좌표로 바꾸지 못했다
    kUpdated,         // 칼만 필터에 넣었다 (update에 결과)
  };
  Status status = Status::kNotFound;
  // 예측 영역에서 못 찾아 영상 전체를 찾았는지 (예측이 없을 때도 true)
  bool searched_full_frame = false;
  std::optional<BallDetection> detection;
  std::optional<Eigen::Vector2d> board_m;  // 검출을 판 좌표로 바꾼 값 (거르기 전)
  std::optional<UpdateResult> update;
};

// 카메라 프레임마다 공을 찾아(BallDetector) 판 좌표로 바꾸고(BoardProjection) 거른다(BallKalman).
// 제어 루프는 Estimate로 원하는 시각의 공 위치를 읽고, 그 위치를 obs_builder에 넣는다.
class BallTracker {
 public:
  explicit BallTracker(const BallTrackerConfig& config = {});

  void Reset() noexcept;

  // t_sec: 프레임의 촬영 시각 (BallKalman::Update와 같은 시계) [s], bgr: 8비트 BGR 영상,
  // projection: 이 프레임의 변환
  FrameResult ProcessFrame(double t_sec, const cv::Mat& bgr, const BoardProjection& projection);

  // BallKalman::Estimate와 같다. 공을 놓쳤으면 std::nullopt
  std::optional<BallEstimate> Estimate(double t_sec) const noexcept {
    return kalman_.Estimate(t_sec);
  }

  const BallTrackerConfig& config() const noexcept { return config_; }

 private:
  BallTrackerConfig config_;
  BallDetector detector_;
  BallKalman kalman_;
};

}  // namespace twintilt::vision
