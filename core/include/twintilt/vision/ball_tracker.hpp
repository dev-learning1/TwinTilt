#pragma once

#include <Eigen/Core>
#include <opencv2/core.hpp>
#include <optional>

#include "twintilt/vision/ball_detector.hpp"
#include "twintilt/vision/ball_kalman.hpp"
#include "twintilt/vision/board_projection.hpp"
#include "twintilt/vision/pinhole_board_projection.hpp"

namespace twintilt::vision {

// 공 추적 설정 (계획서 기능 14). 값은 configs/vision.yaml과 같게 둔다
struct BallTrackerConfig {
  BallDetectorConfig detector;
  BallKalmanConfig kalman;
  // 예측 위치 둘레에서 먼저 찾는 정사각형 영역의 반폭 [px]. 못 찾으면 영상 전체에서 찾는다.
  // 1.5 m/s × 1/30 s = 50mm ≈ 45px(0.7m 높이)에 공 반지름과 여유를 더한 값
  int search_half_size_px = 80;
  // 판 안쪽 크기 [X, Y] [m]와 공 반지름 [m]. 미로 파일(configs/mazes/*.yaml)의 board_size_m, ball_radius_m을 넣는다.
  // 공은 판 영역(공 중심이 갈 수 있는 범위를 영상에 투영한 사각형) 안에서만 찾고, 판 밖으로 나온 검출은 버린다.
  // 판 밖의 주황 물체를 공으로 잡지 않기 위해서다 (12.20 불 끈 방: 판 밖 주황 덩어리가 모양 검사를 통과함)
  Eigen::Vector2d board_size_m{0.300, 0.293};
  double ball_radius_m = 0.020;
  // IsBallOnBoard의 여유. 벽에 붙은 공이 실물에서 벽 쪽으로 최대 약 4 mm 더 읽혀서(12.20, 위 외벽 가운데 130.2 mm)
  // 기본 5 mm(kBallOnBoardMarginM)로는 경계까지 1.3 mm만 남는다. 판 밖 주황 덩어리는 판에서 훨씬 멀어 10 mm로도 걸러진다
  double on_board_margin_m = 0.010;
};

// 한 프레임을 처리한 결과 (기록·디버깅용)
struct FrameResult {
  enum class Status {
    kNotFound,        // 공을 찾지 못했다
    kOffBoard,        // 판 밖의 후보만 찾았다 (칼만 필터에 넣지 않음)
    kProjectionFail,  // 찾았지만 판 좌표로 바꾸지 못했다
    kUpdated,         // 칼만 필터에 넣었다 (update에 결과)
  };
  Status status = Status::kNotFound;
  // 예측 영역에서 못 찾아 판 영역 전체를 찾았는지 (예측이 없을 때도 true)
  bool searched_full_frame = false;
  // 고른 검출. kOffBoard·kProjectionFail이면 버린 후보 (기록용)
  std::optional<BallDetection> detection;
  std::optional<Eigen::Vector2d> board_m;  // 검출을 판 좌표로 바꾼 값 (칼만 필터로 거르기 전)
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
  // 칼만 필터 상태 (다른 스레드에 복사해 넘길 때 쓴다)
  const BallKalman& kalman() const noexcept { return kalman_; }

 private:
  // 판 영역을 영상에 투영한 외접 사각형 (영상 안으로 자름. 판이 영상 밖이면 빈 사각형).
  // 판 모서리를 투영하지 못하면 std::nullopt (이때는 영상 전체에서 찾는다)
  std::optional<cv::Rect> BoardRoi(const BoardProjection& projection, cv::Size image) const noexcept;
  // roi 안의 후보 가운데 판 안에 있는 것을 골라 result의 detection·board_m에 넣고 true.
  // 고를 것이 없으면 false이고, 버린 후보가 있었으면 그 후보와 상태(kOffBoard·kProjectionFail)를 남긴다
  bool SelectCandidate(const cv::Mat& bgr, cv::Rect roi, const std::optional<Eigen::Vector2d>& hint_px, const BoardProjection& projection, FrameResult& result);

  BallTrackerConfig config_;
  BallDetector detector_;
  BallKalman kalman_;
};

}  // namespace twintilt::vision
