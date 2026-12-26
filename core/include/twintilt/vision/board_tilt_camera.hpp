#pragma once

#include <Eigen/Core>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "twintilt/vision/ball_tracker.hpp"
#include "twintilt/vision/board_pose.hpp"
#include "twintilt/vision/camera_calibration.hpp"
#include "twintilt/vision/camera_settings.hpp"
#include "twintilt/vision/frame_recorder.hpp"
#include "twintilt/vision/pinhole_board_projection.hpp"

namespace twintilt::vision {

// 기준 자세 대비 판 기울기. a·b는 12.17 tilt.py와 같은 정의다 (판 윗면 법선을 기준 자세 좌표로 옮겨 구한다)
struct BoardTilt {
  double t = 0.0;      // 받은 시각 (twintilt::MonotonicSec)
  double a_deg = 0.0;  // 앞뒤: -atan2(ny, nz)
  double b_deg = 0.0;  // 좌우: -atan2(nx, nz)
  double nx = 0.0, ny = 0.0;
  int markers = 0;
};

// 한 프레임의 공 추적 결과 (BoardTiltCamera가 공도 추적할 때)
struct BallSample {
  double t = 0.0;            // 프레임을 받은 시각 (twintilt::MonotonicSec). 아직 프레임이 없으면 0
  int64_t frame = 0;         // 카메라에서 읽은 프레임 번호 (1부터). 같은 번호는 같은 프레임이다
  bool board_pose = false;   // 이 프레임에서 판 자세를 썼는지 (없으면 공을 찾지 않았다)
  FrameResult::Status status = FrameResult::Status::kNotFound;
  std::optional<Eigen::Vector2d> meas_m;  // 이 프레임에서 잰 공 위치 (판 좌표, 칼만 필터 전). kUpdated일 때만
  std::optional<BallEstimate> estimate;   // 이 프레임 시각의 칼만 추정. 공을 놓쳤으면 없음
};

// 회전 행렬 여러 개의 평균 (합을 가장 가까운 회전으로 투영한다). 비어 있으면 std::invalid_argument
Eigen::Matrix3d AverageRotation(const std::vector<Eigen::Matrix3d>& rotations);

// 기준 자세 r0 대비 현재 판 자세 r의 기울기를 구한다 (t와 markers는 채우지 않는다)
BoardTilt TiltFromRotation(const Eigen::Matrix3d& r0, const Eigen::Matrix3d& r);

// 카메라를 열어 별도 스레드로 판 자세를 추정하고 기준 자세 대비 기울기를 계속 갱신한다.
// 처음 reference_frames장의 평균을 기준 자세로 삼는다 (그동안 판은 가만히 있어야 한다).
// camera는 장치를 열 때 적용할 설정이다 (기본값은 해상도만 설정). 카메라를 열지 못하면 std::runtime_error.
// ball을 주면 같은 프레임으로 공도 추적한다 (run_real과 같은 경로: 판 자세 → 투영 → BallTracker).
// 카메라 하나를 두 프로그램이 함께 열 수 없어서, 판 기울기와 공 위치를 한 스레드에서 같이 구한다
class BoardTiltCamera {
 public:
  BoardTiltCamera(const std::string& device, const CameraIntrinsics& intrinsics, const BoardPoseConfig& markers,
                  int reference_frames = 20, const CameraSettings& camera = {},
                  const std::optional<BallTrackerConfig>& ball = std::nullopt);
  ~BoardTiltCamera();
  BoardTiltCamera(const BoardTiltCamera&) = delete;
  BoardTiltCamera& operator=(const BoardTiltCamera&) = delete;

  BoardTilt Latest() const;
  // 기준 자세를 잡았는지 (그 전에는 Latest가 의미 없다)
  bool Ready() const noexcept { return ready_; }
  // 마지막 프레임의 공 추적 결과. 공 추적을 켜지 않았으면 기본값(frame 0)
  BallSample LatestBall() const;
  // t_sec 시각(twintilt::MonotonicSec)으로 예측한 공 상태. 제어 루프가 카메라 지연만큼 앞으로 예측해 쓴다
  // (BallKalman::Estimate). 공을 놓쳤거나 공 추적을 켜지 않았으면 std::nullopt
  std::optional<BallEstimate> EstimateBall(double t_sec) const;
  // 장치에 실제로 적용된 카메라 설정 (연 직후의 DescribeCamera)
  const std::string& Description() const noexcept { return description_; }
  // 프레임마다 recorder에 넘긴다 (공 검출 위치 포함). nullptr이면 멈춘다. 다른 스레드에서 불러도 된다.
  // 끝낼 때 nullptr로 바꾼 뒤 recorder를 없애면 남은 프레임을 다 쓰고 닫는다
  void SetRecorder(std::shared_ptr<FrameRecorder> recorder);
  // 앞에서 부탁한 프레임을 돌려주고 다음 프레임을 부탁한다. 아직 없으면 빈 Mat (화면 표시용).
  // 부탁받은 프레임만 복사하므로 부르지 않으면 카메라 스레드에 일이 늘지 않는다. 한 스레드에서만 부른다
  cv::Mat TakeFrame();

 private:
  void Run();
  // 공 추적을 켰을 때 프레임마다 부른다 (카메라 스레드)
  void TrackBall(double t, const cv::Mat& frame, const std::optional<BoardPoseEstimate>& est);

  cv::VideoCapture cap_;
  BoardPoseEstimator estimator_;
  std::string description_;
  // 공 추적 (켰을 때만). 카메라 스레드만 쓴다
  std::unique_ptr<PinholeBoardProjection> projection_;
  std::unique_ptr<BallTracker> tracker_;
  int64_t frames_ = 0;
  // 마지막 프레임의 공 검출과 반영 여부 (카메라 스레드만 쓴다. 녹화용)
  std::optional<BallDetection> last_detection_;
  bool last_measured_ = false;
  std::shared_ptr<FrameRecorder> recorder_;  // mutex_로 보호
  std::atomic<bool> frame_wanted_{false};
  cv::Mat taken_frame_;  // mutex_로 보호
  const int reference_frames_;
  Eigen::Matrix3d r0_ = Eigen::Matrix3d::Identity();
  std::atomic<bool> stop_{false};
  std::atomic<bool> ready_{false};
  mutable std::mutex mutex_;
  BoardTilt latest_;
  BallSample latest_ball_;
  BallKalman ball_kalman_;  // 마지막 프레임 처리 뒤 칼만 필터의 복사본 (mutex_로 보호)
  std::thread thread_;
};

}  // namespace twintilt::vision
