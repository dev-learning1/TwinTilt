#include "twintilt/vision/pinhole_board_projection.hpp"

#include <Eigen/Geometry>
#include <Eigen/LU>
#include <cmath>
#include <stdexcept>
#include <string>

namespace twintilt::vision {

namespace {

// 왜곡을 되돌리는 고정점 반복 횟수 상한. 보통 렌즈(|k1| < 0.5)는 10번 안에 수렴한다
constexpr int kUndistortIterations = 20;
// 되돌린 점을 다시 왜곡했을 때 허용하는 차이 (정규화 좌표). fx = 600 px에서 약 6e-7 px
constexpr double kUndistortTolerance = 1e-9;
// 회전 행렬의 직교 오차 허용치 (RᵀR - I의 원소 최댓값)
constexpr double kRotationTolerance = 1e-6;
// 이보다 가까운(또는 뒤의) 점은 투영하지 않는다 [m]
constexpr double kMinDepthM = 1e-6;
// 광선이 평면과 거의 평행하면 교차하지 않는 것으로 본다 (광선 방향의 평면 법선 성분)
constexpr double kMinRayNormal = 1e-12;

bool IsPositiveFinite(double v) { return std::isfinite(v) && v > 0.0; }

}  // namespace

BoardPose BoardPose::FromRotationVector(const Eigen::Vector3d& rvec,
                                        const Eigen::Vector3d& tvec_m) noexcept {
  BoardPose pose;
  const double angle = rvec.norm();
  if (!std::isfinite(angle)) {
    pose.rotation.setConstant(std::nan(""));  // SetPose가 거절한다
  } else if (angle > 0.0) {
    pose.rotation = Eigen::AngleAxisd(angle, rvec / angle).toRotationMatrix();
  }
  pose.translation_m = tvec_m;
  return pose;
}

void ValidateCameraIntrinsics(const CameraIntrinsics& intrinsics) {
  if (!IsPositiveFinite(intrinsics.fx) || !IsPositiveFinite(intrinsics.fy)) {
    throw std::invalid_argument(
        "CameraIntrinsics.fx·fy는 유한한 양수여야 합니다: " + std::to_string(intrinsics.fx) + ", " +
        std::to_string(intrinsics.fy));
  }
  if (!std::isfinite(intrinsics.cx) || !std::isfinite(intrinsics.cy)) {
    throw std::invalid_argument("CameraIntrinsics.cx·cy는 유한해야 합니다");
  }
  for (const double k : intrinsics.distortion) {
    if (!std::isfinite(k)) {
      throw std::invalid_argument("CameraIntrinsics.distortion은 유한해야 합니다");
    }
  }
}

PinholeBoardProjection::PinholeBoardProjection(const CameraIntrinsics& intrinsics,
                                               double plane_height_m)
    : intrinsics_(intrinsics), plane_height_m_(plane_height_m), has_distortion_(false) {
  ValidateCameraIntrinsics(intrinsics_);
  if (!std::isfinite(plane_height_m_)) {
    throw std::invalid_argument("plane_height_m은 유한해야 합니다: " +
                                std::to_string(plane_height_m_));
  }
  for (const double k : intrinsics_.distortion) {
    has_distortion_ = has_distortion_ || k != 0.0;
  }
}

bool PinholeBoardProjection::SetPose(const BoardPose& pose) noexcept {
  has_pose_ = false;
  if (!pose.rotation.allFinite() || !pose.translation_m.allFinite()) {
    return false;
  }
  const double orthogonality =
      (pose.rotation.transpose() * pose.rotation - Eigen::Matrix3d::Identity())
          .cwiseAbs()
          .maxCoeff();
  if (orthogonality > kRotationTolerance || pose.rotation.determinant() <= 0.0) {
    return false;
  }
  rotation_ = pose.rotation;
  translation_m_ = pose.translation_m;
  rotation_inv_ = rotation_.transpose();
  camera_in_board_m_ = -(rotation_inv_ * translation_m_);
  has_pose_ = true;
  return true;
}

std::optional<Eigen::Vector2d> PinholeBoardProjection::Distort(
    const Eigen::Vector2d& n) const noexcept {
  if (!has_distortion_) {
    return n;
  }
  const auto& [k1, k2, p1, p2, k3] = intrinsics_.distortion;
  const double x = n.x();
  const double y = n.y();
  const double r2 = x * x + y * y;
  const double radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
  // 반지름 방향으로 단조 증가하는 범위만 쓴다 (d(r·radial)/dr > 0). 넘으면 시야 밖 점이 영상 안으로
  // 접혀 들어온다
  const double slope = 1.0 + r2 * (3.0 * k1 + r2 * (5.0 * k2 + r2 * 7.0 * k3));
  if (radial <= 0.0 || slope <= 0.0) {
    return std::nullopt;
  }
  return Eigen::Vector2d(x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x),
                         y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y);
}

std::optional<Eigen::Vector2d> PinholeBoardProjection::Undistort(
    const Eigen::Vector2d& d) const noexcept {
  if (!has_distortion_) {
    return d;
  }
  const auto& [k1, k2, p1, p2, k3] = intrinsics_.distortion;
  // 고정점 반복 (OpenCV undistortPoints와 같은 방식): n = (d - 접선 왜곡(n)) / 반지름 배율(n)
  Eigen::Vector2d n = d;
  for (int i = 0; i < kUndistortIterations; ++i) {
    const double x = n.x();
    const double y = n.y();
    const double r2 = x * x + y * y;
    const double radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
    if (!(radial > 0.0)) {
      return std::nullopt;
    }
    const double dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
    const double dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
    n = Eigen::Vector2d((d.x() - dx) / radial, (d.y() - dy) / radial);
  }
  // 수렴했는지 다시 왜곡해서 확인한다
  const std::optional<Eigen::Vector2d> check = Distort(n);
  if (!check || !((*check - d).cwiseAbs().maxCoeff() <= kUndistortTolerance)) {
    return std::nullopt;
  }
  return n;
}

std::optional<Eigen::Vector2d> PinholeBoardProjection::PixelToBoard(
    const Eigen::Vector2d& pixel) const noexcept {
  if (!has_pose_ || !pixel.allFinite()) {
    return std::nullopt;
  }
  const Eigen::Vector2d distorted((pixel.x() - intrinsics_.cx) / intrinsics_.fx,
                                  (pixel.y() - intrinsics_.cy) / intrinsics_.fy);
  const std::optional<Eigen::Vector2d> n = Undistort(distorted);
  if (!n) {
    return std::nullopt;
  }
  // 카메라 광선 (z = 1)을 판 좌표계로 옮겨 평면 z = plane_height_m과 교차시킨다
  const Eigen::Vector3d ray = rotation_inv_ * Eigen::Vector3d(n->x(), n->y(), 1.0);
  if (std::abs(ray.z()) < kMinRayNormal) {
    return std::nullopt;
  }
  const double s = (plane_height_m_ - camera_in_board_m_.z()) / ray.z();
  if (!(s > 0.0)) {
    return std::nullopt;  // 평면이 카메라 뒤에서 만난다
  }
  const Eigen::Vector3d point = camera_in_board_m_ + s * ray;
  return Eigen::Vector2d(point.x(), point.y());
}

std::optional<Eigen::Vector2d> PinholeBoardProjection::BoardToPixel(
    const Eigen::Vector2d& board_m) const noexcept {
  if (!has_pose_ || !board_m.allFinite()) {
    return std::nullopt;
  }
  const Eigen::Vector3d cam =
      rotation_ * Eigen::Vector3d(board_m.x(), board_m.y(), plane_height_m_) + translation_m_;
  if (!(cam.z() > kMinDepthM)) {
    return std::nullopt;
  }
  const std::optional<Eigen::Vector2d> d = Distort(cam.head<2>() / cam.z());
  if (!d) {
    return std::nullopt;
  }
  return Eigen::Vector2d(intrinsics_.fx * d->x() + intrinsics_.cx,
                         intrinsics_.fy * d->y() + intrinsics_.cy);
}

bool IsBallOnBoard(const Eigen::Vector2d& ball_m, const Eigen::Vector2d& board_size_m,
                   double ball_radius_m, double margin_m) noexcept {
  const Eigen::Array2d limit_m = board_size_m.array() / 2.0 - ball_radius_m + margin_m;
  // NaN이면 비교가 거짓이라 판 밖으로 본다
  return (ball_m.array().abs() <= limit_m).all();
}

}  // namespace twintilt::vision
