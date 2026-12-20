#pragma once

#include <Eigen/Core>
#include <atomic>
#include <mutex>
#include <opencv2/videoio.hpp>
#include <string>
#include <thread>
#include <vector>

#include "twintilt/vision/board_pose.hpp"
#include "twintilt/vision/camera_calibration.hpp"
#include "twintilt/vision/camera_settings.hpp"

namespace twintilt::vision {

// 기준 자세 대비 판 기울기. a·b는 12.17 tilt.py와 같은 정의다 (판 윗면 법선을 기준 자세 좌표로 옮겨 구한다)
struct BoardTilt {
  double t = 0.0;      // 받은 시각 (twintilt::MonotonicSec)
  double a_deg = 0.0;  // 앞뒤: -atan2(ny, nz)
  double b_deg = 0.0;  // 좌우: -atan2(nx, nz)
  double nx = 0.0, ny = 0.0;
  int markers = 0;
};

// 회전 행렬 여러 개의 평균 (합을 가장 가까운 회전으로 투영한다). 비어 있으면 std::invalid_argument
Eigen::Matrix3d AverageRotation(const std::vector<Eigen::Matrix3d>& rotations);

// 기준 자세 r0 대비 현재 판 자세 r의 기울기를 구한다 (t와 markers는 채우지 않는다)
BoardTilt TiltFromRotation(const Eigen::Matrix3d& r0, const Eigen::Matrix3d& r);

// 카메라를 열어 별도 스레드로 판 자세를 추정하고 기준 자세 대비 기울기를 계속 갱신한다.
// 처음 reference_frames장의 평균을 기준 자세로 삼는다 (그동안 판은 가만히 있어야 한다).
// camera는 장치를 열 때 적용할 설정이다 (기본값은 해상도만 설정). 카메라를 열지 못하면 std::runtime_error
class BoardTiltCamera {
 public:
  BoardTiltCamera(const std::string& device, const CameraIntrinsics& intrinsics, const BoardPoseConfig& markers,
                  int reference_frames = 20, const CameraSettings& camera = {});
  ~BoardTiltCamera();
  BoardTiltCamera(const BoardTiltCamera&) = delete;
  BoardTiltCamera& operator=(const BoardTiltCamera&) = delete;

  BoardTilt Latest() const;
  // 기준 자세를 잡았는지 (그 전에는 Latest가 의미 없다)
  bool Ready() const noexcept { return ready_; }

 private:
  void Run();

  cv::VideoCapture cap_;
  BoardPoseEstimator estimator_;
  const int reference_frames_;
  Eigen::Matrix3d r0_ = Eigen::Matrix3d::Identity();
  std::atomic<bool> stop_{false};
  std::atomic<bool> ready_{false};
  mutable std::mutex mutex_;
  BoardTilt latest_;
  std::thread thread_;
};

}  // namespace twintilt::vision
