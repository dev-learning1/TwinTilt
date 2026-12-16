#pragma once

#include <Eigen/Core>
#include <optional>

namespace twintilt::vision {

// 영상 픽셀과 판 좌표계 사이의 변환. 구현은
// PinholeBoardProjection(pinhole_board_projection.hpp)이고, 그 프레임의 판 자세는 카메라
// 보정(계획서 기능 13)이 ArUco로 추정해 넣는다.
//
// 판 좌표계는 docs/obs_spec.md 2절과 같다: 원점은 판 안쪽 바닥 중심, +X는 오른쪽 손잡이(arm_r) 쪽,
// +Y는 판의 위쪽 변 쪽 [m]. 공 추적은 공 중심의 (x, y)가 필요하므로, 변환은 바닥이 아니라
// **공 중심 높이의 평면(바닥에서 공 반지름 20mm 위)** 기준이다. 판이 기울면 이 평면도 함께 기운다.
// 판 자세는 프레임마다 바뀔 수 있으므로(ArUco로 매 프레임 추정), 공 추적은 프레임마다 그 프레임의
// 변환을 받는다.
//
// 두 함수 모두 20Hz 루프 안에서 불리므로 메모리 할당과 예외 없이 끝나야 한다.
class BoardProjection {
 public:
  virtual ~BoardProjection() = default;

  // 픽셀 좌표(원점은 왼쪽 위 픽셀의 중심) → 판 좌표계 공 중심 (x, y) [m].
  // 변환할 수 없으면(판 자세를 모름, 광선이 평면과 만나지 않음) std::nullopt
  virtual std::optional<Eigen::Vector2d> PixelToBoard(
      const Eigen::Vector2d& pixel) const noexcept = 0;

  // 판 좌표계 공 중심 (x, y) [m] → 픽셀 좌표. 공 추적이 예측 위치 근처만 찾을 때 쓴다.
  // 변환할 수 없으면 std::nullopt
  virtual std::optional<Eigen::Vector2d> BoardToPixel(
      const Eigen::Vector2d& board_m) const noexcept = 0;
};

}  // namespace twintilt::vision
