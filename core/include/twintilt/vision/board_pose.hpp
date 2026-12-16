#pragma once

#include <Eigen/Core>
#include <opencv2/aruco.hpp>
#include <opencv2/core.hpp>
#include <optional>
#include <string>
#include <vector>

#include "twintilt/vision/pinhole_board_projection.hpp"

namespace twintilt::vision {

// 판에 붙인 마커 하나. 좌표는 판 좌표계 [m] (docs/obs_spec.md 1절, z = 0은 판 안쪽 바닥)
struct BoardMarker {
  int id = 0;
  Eigen::Vector3d center_m = Eigen::Vector3d::Zero();
  // 위에서 봐서 반시계 방향으로 돌려 붙인 각도. 0이면 마커 그림의 위쪽이 +Y를 본다
  double yaw_rad = 0.0;
};

// 판 자세 추정 설정 (계획서 기능 13). 값은 configs/board_markers.yaml에서 읽는다
struct BoardPoseConfig {
  double marker_size_m = 0.030;
  std::vector<BoardMarker> markers;  // 마커 사전은 DICT_4X4_50
  int min_markers = 2;               // 마커 하나로는 평면 자세가 뒤집혀 나올 수 있다
  double max_reproj_rmse_px = 2.0;
  double pose_hold_sec = 0.1;
};

// 설정값이 올바른지 확인한다. 아니면 std::invalid_argument를 던진다 (초기화 때만 부른다)
void ValidateBoardPoseConfig(const BoardPoseConfig& config);

// configs/board_markers.yaml을 읽고 검사한다. 읽지 못하거나 값이 틀리면 예외를 던진다
BoardPoseConfig LoadBoardPoseConfig(const std::string& path);

// 한 프레임의 판 자세. pose는 PinholeBoardProjection::SetPose에 그대로 넣는다
struct BoardPoseEstimate {
  BoardPose pose;      // 판 → 카메라 (OpenCV 카메라 좌표계)
  double t_sec = 0.0;  // 이 자세를 구한 프레임의 촬영 시각
  double reproj_rmse_px = 0.0;
  int marker_count = 0;
  bool held = false;  // 이번 프레임에서 못 구해 이전 자세를 그대로 준 것
};

// 영상에서 ArUco 마커를 찾아 모든 모서리를 한꺼번에 solvePnP해 판 자세를 구한다.
// OpenCV 예외는 안에서 잡아 "못 구함"으로 처리한다.
class BoardPoseEstimator {
 public:
  // 설정이나 내부 파라미터가 틀리면 std::invalid_argument
  BoardPoseEstimator(const BoardPoseConfig& config, const CameraIntrinsics& camera);

  // 반환값이 있으면 projection.SetPose(estimate->pose), 없으면 projection.ClearPose()를 부른다.
  // t_sec: 프레임의 촬영 시각 (BallTracker와 같은 시계) [s], image: 8비트 흑백 또는 BGR.
  // 못 구했으면 pose_hold_sec 동안 마지막 자세(held = true), 그 뒤에는 std::nullopt
  std::optional<BoardPoseEstimate> Update(double t_sec, const cv::Mat& image);

  void Reset() noexcept { last_.reset(); }
  const BoardPoseConfig& config() const noexcept { return config_; }

 private:
  std::optional<BoardPoseEstimate> Solve(double t_sec, const cv::Mat& image);

  BoardPoseConfig config_;
  cv::Matx33d camera_matrix_;
  cv::Vec<double, 5> distortion_;
  cv::Ptr<cv::aruco::Dictionary> dictionary_;
  cv::Ptr<cv::aruco::DetectorParameters> parameters_;
  std::optional<BoardPoseEstimate> last_;
};

}  // namespace twintilt::vision
