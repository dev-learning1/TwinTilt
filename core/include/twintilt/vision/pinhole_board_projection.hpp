#pragma once

#include <Eigen/Core>
#include <array>
#include <optional>

#include "twintilt/vision/board_projection.hpp"

namespace twintilt::vision {

// IsBallOnBoard의 기본 여유 [m]
inline constexpr double kBallOnBoardMarginM = 0.005;

// 카메라 내부 파라미터 (핀홀 + 렌즈 왜곡). 픽셀 원점은 왼쪽 위 픽셀의 중심이다 (OpenCV와 같다).
struct CameraIntrinsics {
  double fx = 0.0;  // 초점 거리 [px]
  double fy = 0.0;
  double cx = 0.0;  // 주점 [px]
  double cy = 0.0;
  // 왜곡 계수 (k1, k2, p1, p2, k3). OpenCV·RealSense "Brown-Conrady" 모델과 같은 순서·의미다.
  // 모두 0이면 왜곡 계산을 건너뛴다. [확인 필요] D435 컬러 스트림이 보고하는 모델이
  // "Inverse Brown-Conrady"이고 계수가 0이 아니면, 계수의 방향이 반대이므로 그대로 넣으면 안 된다
  std::array<double, 5> distortion{};
};

// 판 자세: 판 좌표계 점을 카메라 좌표계로 옮기는 변환 p_cam = rotation · p_board + translation_m.
// 카메라 좌표계는 OpenCV 방식(x 오른쪽, y 아래, z 카메라 앞)이다. solvePnP의 (rvec, tvec)와 같은
// 뜻이다.
struct BoardPose {
  Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
  Eigen::Vector3d translation_m = Eigen::Vector3d::Zero();

  // solvePnP 출력 (회전 벡터 [rad], 이동 [m])으로 만든다
  static BoardPose FromRotationVector(const Eigen::Vector3d& rvec,
                                      const Eigen::Vector3d& tvec_m) noexcept;
};

// 설정값이 올바른지 확인한다. 아니면 std::invalid_argument를 던진다 (초기화 때만 부른다)
void ValidateCameraIntrinsics(const CameraIntrinsics& intrinsics);

// 판 자세를 아는 핀홀 카메라로 픽셀과 판 좌표를 바꾼다 (BoardProjection 구현).
//
// 판 자세는 ArUco 마커로 프레임마다 추정해(카메라 보정, B) SetPose로 넣는다. 변환 기준 평면은 판
// 좌표계 z = plane_height_m (공 중심 높이 = 공 반지름)이다. 판이 기울어도 이 평면은 판과 함께
// 기울므로 바닥 호모그래피와 달리 기울기·높이 오차가 없다.
//
// PixelToBoard: 왜곡을 되돌린 픽셀 광선을 평면과 교차시킨다.
// BoardToPixel: 평면 위 점을 카메라로 투영하고 왜곡을 적용한다. 영상 밖 좌표도 돌려준다 (자르지
// 않음).
//
// SetPose·PixelToBoard·BoardToPixel은 메모리 할당과 예외 없이 끝난다 (생성자 제외).
class PinholeBoardProjection : public BoardProjection {
 public:
  // plane_height_m: 판 바닥에서 변환 기준 평면까지 높이 [m]. 공 추적은 공 반지름(0.020)을 넣는다
  PinholeBoardProjection(const CameraIntrinsics& intrinsics, double plane_height_m);

  // 이 프레임의 판 자세. 값이 NaN·inf이거나 rotation이 회전 행렬이 아니면(직교 오차 1e-6 초과,
  // 행렬식 음수) 거절하고 false. 이때 자세는 없는 상태가 되어 두 변환이 std::nullopt를 돌려준다
  bool SetPose(const BoardPose& pose) noexcept;
  // 자세를 지운다 (마커를 못 찾은 프레임 등)
  void ClearPose() noexcept { has_pose_ = false; }
  bool has_pose() const noexcept { return has_pose_; }

  // 자세가 없거나, 입력이 NaN·inf거나, 왜곡을 되돌리지 못하거나, 광선이 평면과 카메라 앞에서
  // 만나지 않으면 std::nullopt
  std::optional<Eigen::Vector2d> PixelToBoard(const Eigen::Vector2d& pixel) const noexcept override;

  // 자세가 없거나, 입력이 NaN·inf거나, 점이 카메라 앞에 있지 않거나, 왜곡 모델이 뒤집히는
  // 범위(시야 훨씬 밖)면 std::nullopt
  std::optional<Eigen::Vector2d> BoardToPixel(
      const Eigen::Vector2d& board_m) const noexcept override;

  const CameraIntrinsics& intrinsics() const noexcept { return intrinsics_; }
  double plane_height_m() const noexcept { return plane_height_m_; }

 private:
  // 정규화 좌표(z = 1 평면) ↔ 왜곡된 정규화 좌표
  std::optional<Eigen::Vector2d> Distort(const Eigen::Vector2d& normalized) const noexcept;
  std::optional<Eigen::Vector2d> Undistort(const Eigen::Vector2d& distorted) const noexcept;

  CameraIntrinsics intrinsics_;
  double plane_height_m_;
  bool has_distortion_;

  bool has_pose_ = false;
  Eigen::Matrix3d rotation_ = Eigen::Matrix3d::Identity();       // 판 → 카메라
  Eigen::Vector3d translation_m_ = Eigen::Vector3d::Zero();      // 판 → 카메라
  Eigen::Matrix3d rotation_inv_ = Eigen::Matrix3d::Identity();   // 카메라 → 판
  Eigen::Vector3d camera_in_board_m_ = Eigen::Vector3d::Zero();  // 판 좌표계의 카메라 중심
};

// 공 중심이 판 위에 있을 수 있는 자리인지. 공 중심은 벽에서 공 반지름만큼 떨어져 있으므로 한 변이
// board_size_m - 2 * ball_radius_m인 직사각형 안에 있어야 한다. 검출 오차를 감안해 각 변에
// margin_m만큼 여유를 둔다. 밖이면 잘못 찾은 값이므로 "공을 못 찾은 프레임"처럼 다룬다.
// board_size_m·ball_radius_m은 미로 파일(configs/mazes/*.yaml)의 값을 넘긴다
bool IsBallOnBoard(const Eigen::Vector2d& ball_m, const Eigen::Vector2d& board_size_m,
                   double ball_radius_m, double margin_m = kBallOnBoardMarginM) noexcept;

}  // namespace twintilt::vision
