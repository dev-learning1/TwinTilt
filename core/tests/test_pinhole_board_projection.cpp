#include <gtest/gtest.h>

#include <Eigen/Geometry>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "twintilt/vision/pinhole_board_projection.hpp"

namespace {

using namespace twintilt::vision;  // 시험 파일 안에서만

constexpr double kBallRadiusM = 0.020;
constexpr double kCameraHeightM = 0.7;  // 판 바닥 위 카메라 높이
constexpr double kPi = 3.14159265358979323846;

// D435 컬러 848×480과 비슷한 값
CameraIntrinsics D435Like() {
  CameraIntrinsics k;
  k.fx = 615.0;
  k.fy = 615.0;
  k.cx = 423.5;
  k.cy = 239.5;
  return k;
}

CameraIntrinsics WithDistortion() {
  CameraIntrinsics k = D435Like();
  k.distortion = {0.10, -0.20, 0.001, -0.0005, 0.05};
  return k;
}

// 판 중심 위에서 똑바로 내려다보는 카메라 (영상 오른쪽 = 판 +X, 영상 위쪽 = 판 +Y).
// 판은 수평에서 pitch(+Y축 회전), roll(-X축 회전)만큼 기울고, 카메라는 판 중심에서 offset만큼 비켜
// 있다. maze_board.xml의 짐벌 관절과 같은 축 순서다 (pitch 먼저, roll은 그 안쪽)
BoardPose TopCamera(double pitch_rad, double roll_rad,
                    const Eigen::Vector3d& offset_m = Eigen::Vector3d::Zero()) {
  const Eigen::Matrix3d tilt = (Eigen::AngleAxisd(pitch_rad, Eigen::Vector3d::UnitY()) *
                                Eigen::AngleAxisd(roll_rad, -Eigen::Vector3d::UnitX()))
                                   .toRotationMatrix();
  // 수평 판 좌표계 → 카메라 (OpenCV: x 오른쪽, y 아래, z 앞)
  const Eigen::Matrix3d level_to_cam = Eigen::Vector3d(1.0, -1.0, -1.0).asDiagonal();
  const Eigen::Vector3d camera_level = Eigen::Vector3d(0.0, 0.0, kCameraHeightM) + offset_m;
  BoardPose pose;
  pose.rotation = level_to_cam * tilt;
  pose.translation_m = -(level_to_cam * camera_level);
  return pose;
}

PinholeBoardProjection Projection(const CameraIntrinsics& k, const BoardPose& pose,
                                  double plane_m = kBallRadiusM) {
  PinholeBoardProjection p(k, plane_m);
  EXPECT_TRUE(p.SetPose(pose));
  return p;
}

TEST(PinholeBoardProjection, LevelBoardMatchesPinholeFormula) {
  const PinholeBoardProjection p = Projection(D435Like(), TopCamera(0.0, 0.0));
  const double depth = kCameraHeightM - kBallRadiusM;  // 카메라에서 공 중심 평면까지
  const Eigen::Vector2d board(0.10, -0.05);
  const Eigen::Vector2d expected(423.5 + 615.0 * 0.10 / depth, 239.5 + 615.0 * 0.05 / depth);

  const auto px = p.BoardToPixel(board);
  ASSERT_TRUE(px.has_value());
  EXPECT_NEAR(px->x(), expected.x(), 1e-9);
  EXPECT_NEAR(px->y(), expected.y(), 1e-9);

  const auto center = p.PixelToBoard(Eigen::Vector2d(423.5, 239.5));
  ASSERT_TRUE(center.has_value());
  EXPECT_NEAR(center->norm(), 0.0, 1e-12);
}

void ExpectRoundTrip(const PinholeBoardProjection& p, double tolerance_m) {
  // 판 안쪽 300 × 293 mm 전체
  for (double x = -0.15; x <= 0.15 + 1e-9; x += 0.025) {
    for (double y = -0.145; y <= 0.145 + 1e-9; y += 0.029) {
      const Eigen::Vector2d board(x, y);
      const auto px = p.BoardToPixel(board);
      ASSERT_TRUE(px.has_value()) << x << ", " << y;
      const auto back = p.PixelToBoard(*px);
      ASSERT_TRUE(back.has_value()) << x << ", " << y;
      EXPECT_LT((*back - board).norm(), tolerance_m) << x << ", " << y;
    }
  }
}

TEST(PinholeBoardProjection, RoundTripOnTiltedBoard) {
  const double tilt = 15.0 * kPi / 180.0;  // 기울기 한계
  for (const auto& [pitch, roll] : {std::pair{tilt, 0.0}, {0.0, -tilt}, {tilt, tilt}}) {
    const PinholeBoardProjection p =
        Projection(D435Like(), TopCamera(pitch, roll, Eigen::Vector3d(0.03, -0.02, 0.0)));
    ExpectRoundTrip(p, 1e-9);
  }
}

TEST(PinholeBoardProjection, RoundTripWithDistortion) {
  const double tilt = 15.0 * kPi / 180.0;
  const PinholeBoardProjection p = Projection(WithDistortion(), TopCamera(tilt, -tilt));
  ExpectRoundTrip(p, 1e-8);
}

TEST(PinholeBoardProjection, DistortionMovesPixels) {
  const BoardPose pose = TopCamera(0.0, 0.0);
  const PinholeBoardProjection plain = Projection(D435Like(), pose);
  const PinholeBoardProjection distorted = Projection(WithDistortion(), pose);
  const Eigen::Vector2d corner(0.15, 0.145);
  EXPECT_GT((*distorted.BoardToPixel(corner) - *plain.BoardToPixel(corner)).norm(), 1.0);
  // 광축 위는 왜곡이 없다
  EXPECT_LT((*distorted.BoardToPixel(Eigen::Vector2d::Zero()) -
             *plain.BoardToPixel(Eigen::Vector2d::Zero()))
                .norm(),
            1e-9);
}

TEST(PinholeBoardProjection, BallCenterPlaneDiffersFromFloorOnTiltedBoard) {
  // 바닥 기준으로 변환하면 기운 판의 가장자리에서 공 위치가 수 mm 어긋난다 (공 중심 평면을 쓰는
  // 이유)
  const double tilt = 15.0 * kPi / 180.0;
  const BoardPose pose = TopCamera(tilt, 0.0);
  const PinholeBoardProjection ball = Projection(D435Like(), pose, kBallRadiusM);
  const PinholeBoardProjection floor = Projection(D435Like(), pose, 0.0);
  const Eigen::Vector2d board(0.15, 0.0);
  const auto px = ball.BoardToPixel(board);
  ASSERT_TRUE(px.has_value());
  const auto on_floor = floor.PixelToBoard(*px);
  ASSERT_TRUE(on_floor.has_value());
  EXPECT_GT((*on_floor - board).norm(), 0.004);
}

TEST(PinholeBoardProjection, NoPoseGivesNothing) {
  PinholeBoardProjection p(D435Like(), kBallRadiusM);
  EXPECT_FALSE(p.has_pose());
  EXPECT_FALSE(p.PixelToBoard(Eigen::Vector2d(400.0, 200.0)).has_value());
  EXPECT_FALSE(p.BoardToPixel(Eigen::Vector2d::Zero()).has_value());

  ASSERT_TRUE(p.SetPose(TopCamera(0.0, 0.0)));
  EXPECT_TRUE(p.PixelToBoard(Eigen::Vector2d(400.0, 200.0)).has_value());
  p.ClearPose();
  EXPECT_FALSE(p.has_pose());
  EXPECT_FALSE(p.PixelToBoard(Eigen::Vector2d(400.0, 200.0)).has_value());
}

TEST(PinholeBoardProjection, RejectsInvalidPose) {
  PinholeBoardProjection p(D435Like(), kBallRadiusM);
  const BoardPose good = TopCamera(0.1, 0.0);

  BoardPose nan_pose = good;
  nan_pose.translation_m.x() = std::numeric_limits<double>::quiet_NaN();
  BoardPose scaled = good;
  scaled.rotation *= 1.01;  // 회전 행렬이 아님
  BoardPose mirrored = good;
  mirrored.rotation.col(0) *= -1.0;  // 행렬식 -1 (좌우 반전)

  for (const BoardPose& bad : {nan_pose, scaled, mirrored}) {
    ASSERT_TRUE(p.SetPose(good));
    EXPECT_FALSE(p.SetPose(bad));
    EXPECT_FALSE(p.has_pose());  // 거절하면 이전 자세도 쓰지 않는다
    EXPECT_FALSE(p.BoardToPixel(Eigen::Vector2d::Zero()).has_value());
  }
}

TEST(PinholeBoardProjection, RejectsNonFiniteInput) {
  const PinholeBoardProjection p = Projection(D435Like(), TopCamera(0.0, 0.0));
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  EXPECT_FALSE(p.PixelToBoard(Eigen::Vector2d(nan, 10.0)).has_value());
  EXPECT_FALSE(p.PixelToBoard(Eigen::Vector2d(10.0, inf)).has_value());
  EXPECT_FALSE(p.BoardToPixel(Eigen::Vector2d(nan, 0.0)).has_value());
}

TEST(PinholeBoardProjection, RayParallelOrBehindGivesNothing) {
  // 카메라가 공 중심 평면보다 30 mm 위에서 판 +X 방향을 수평으로 본다
  BoardPose pose;
  // 카메라 z(앞) = 판 +X, 카메라 x(오른쪽) = 판 -Y, 카메라 y(아래) = 판 -Z
  pose.rotation << 0.0, -1.0, 0.0,  //
      0.0, 0.0, -1.0,               //
      1.0, 0.0, 0.0;
  pose.translation_m = -(pose.rotation * Eigen::Vector3d(-0.3, 0.0, kBallRadiusM + 0.03));
  const PinholeBoardProjection p = Projection(D435Like(), pose);

  // 영상 중심 광선은 평면과 평행
  EXPECT_FALSE(p.PixelToBoard(Eigen::Vector2d(423.5, 239.5)).has_value());
  // 영상 위쪽 광선은 위로 가서 평면(카메라 아래)을 카메라 뒤에서만 만난다
  EXPECT_FALSE(p.PixelToBoard(Eigen::Vector2d(423.5, 100.0)).has_value());
  // 영상 아래쪽 광선은 앞에서 평면을 만난다
  const auto hit = p.PixelToBoard(Eigen::Vector2d(423.5, 300.0));
  ASSERT_TRUE(hit.has_value());
  EXPECT_GT(hit->x(), -0.3);
  // 카메라 뒤의 점은 투영하지 않는다
  EXPECT_FALSE(p.BoardToPixel(Eigen::Vector2d(-0.5, 0.0)).has_value());
}

TEST(PinholeBoardProjection, StrongDistortionFoldIsRejected) {
  CameraIntrinsics k = D435Like();
  k.distortion = {-0.5, 0.0, 0.0, 0.0, 0.0};  // r² > 1/1.5에서 단조성이 깨진다
  const PinholeBoardProjection p = Projection(k, TopCamera(0.0, 0.0));
  EXPECT_TRUE(p.BoardToPixel(Eigen::Vector2d(0.1, 0.0)).has_value());
  // 정규화 좌표 r ≈ 1.5 (시야 훨씬 밖)
  EXPECT_FALSE(p.BoardToPixel(Eigen::Vector2d(1.0, 0.0)).has_value());
}

TEST(BoardPose, FromRotationVectorMatchesAngleAxis) {
  const Eigen::Vector3d axis = Eigen::Vector3d(1.0, -2.0, 0.5).normalized();
  const BoardPose pose = BoardPose::FromRotationVector(0.7 * axis, Eigen::Vector3d(0.1, 0.2, 0.3));
  EXPECT_TRUE(pose.rotation.isApprox(Eigen::AngleAxisd(0.7, axis).toRotationMatrix(), 1e-12));
  EXPECT_TRUE(pose.translation_m.isApprox(Eigen::Vector3d(0.1, 0.2, 0.3)));

  const BoardPose zero =
      BoardPose::FromRotationVector(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());
  EXPECT_TRUE(zero.rotation.isIdentity());

  const BoardPose bad = BoardPose::FromRotationVector(
      Eigen::Vector3d(std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0), Eigen::Vector3d::Zero());
  PinholeBoardProjection p(D435Like(), kBallRadiusM);
  EXPECT_FALSE(p.SetPose(bad));
}

TEST(CameraIntrinsics, ValidationRejectsBadValues) {
  CameraIntrinsics k = D435Like();
  k.fx = 0.0;
  EXPECT_THROW(ValidateCameraIntrinsics(k), std::invalid_argument);
  k = D435Like();
  k.cy = std::numeric_limits<double>::infinity();
  EXPECT_THROW(ValidateCameraIntrinsics(k), std::invalid_argument);
  k = D435Like();
  k.distortion[2] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(PinholeBoardProjection(k, kBallRadiusM), std::invalid_argument);
  EXPECT_THROW(PinholeBoardProjection(D435Like(), std::numeric_limits<double>::quiet_NaN()),
               std::invalid_argument);
  EXPECT_NO_THROW(ValidateCameraIntrinsics(WithDistortion()));
}

TEST(IsBallOnBoard, UsesBallRadiusAndMargin) {
  const Eigen::Vector2d board(0.300, 0.293);
  // 공 중심 한계: x ±130, y ±126.5 mm. 여유 5 mm를 더해 ±135, ±131.5 mm까지 받는다
  EXPECT_TRUE(IsBallOnBoard({0.135, -0.1315}, board, kBallRadiusM));
  EXPECT_FALSE(IsBallOnBoard({0.136, 0.0}, board, kBallRadiusM));
  EXPECT_FALSE(IsBallOnBoard({0.0, -0.132}, board, kBallRadiusM));
  EXPECT_TRUE(IsBallOnBoard({0.130, 0.1265}, board, kBallRadiusM, 0.0));
  EXPECT_FALSE(IsBallOnBoard({0.131, 0.0}, board, kBallRadiusM, 0.0));
  EXPECT_FALSE(IsBallOnBoard({std::numeric_limits<double>::quiet_NaN(), 0.0}, board, kBallRadiusM));
}

}  // namespace
