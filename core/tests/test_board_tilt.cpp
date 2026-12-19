#include <gtest/gtest.h>

#include <Eigen/Geometry>
#include <stdexcept>
#include <vector>

#include "twintilt/units.hpp"
#include "twintilt/vision/board_tilt_camera.hpp"

using namespace twintilt;
using vision::AverageRotation;
using vision::TiltFromRotation;

namespace {
Eigen::Matrix3d Rx(double deg) { return Eigen::AngleAxisd(DegToRad(deg), Eigen::Vector3d::UnitX()).toRotationMatrix(); }
Eigen::Matrix3d Ry(double deg) { return Eigen::AngleAxisd(DegToRad(deg), Eigen::Vector3d::UnitY()).toRotationMatrix(); }
}  // namespace

TEST(BoardTilt, IsZeroAtTheReferencePose) {
  const Eigen::Matrix3d r0 = Rx(10.0) * Ry(-4.0);
  const auto t = TiltFromRotation(r0, r0);
  EXPECT_NEAR(t.a_deg, 0.0, 1e-9);
  EXPECT_NEAR(t.b_deg, 0.0, 1e-9);
}

TEST(BoardTilt, SignsMatchTheTiltPyDefinition) {
  // 기준 자세 기준으로 x축 둘레 +5°는 a=+5°, y축 둘레 +5°는 b=-5° (12.17 tilt.py와 같은 정의)
  const Eigen::Matrix3d r0 = Eigen::Matrix3d::Identity();
  EXPECT_NEAR(TiltFromRotation(r0, Rx(5.0)).a_deg, 5.0, 1e-9);
  EXPECT_NEAR(TiltFromRotation(r0, Rx(5.0)).b_deg, 0.0, 1e-9);
  EXPECT_NEAR(TiltFromRotation(r0, Ry(5.0)).b_deg, -5.0, 1e-9);
  EXPECT_NEAR(TiltFromRotation(r0, Ry(5.0)).a_deg, 0.0, 1e-9);
}

TEST(BoardTilt, IsRelativeToTheReferenceNotTheCamera) {
  // 기준이 이미 비스듬해도 기준 대비 같은 변화는 같은 기울기로 나온다
  const Eigen::Matrix3d r0 = Rx(20.0);
  const auto t = TiltFromRotation(r0, r0 * Rx(3.0));
  EXPECT_NEAR(t.a_deg, 3.0, 1e-9);
}

TEST(AverageRotation, AveragesAndStaysARotation) {
  const Eigen::Matrix3d avg = AverageRotation({Rx(2.0), Rx(-2.0), Rx(0.0)});
  EXPECT_NEAR((avg - Eigen::Matrix3d::Identity()).norm(), 0.0, 1e-9);
  const Eigen::Matrix3d tilted = AverageRotation({Rx(10.0), Rx(10.0)});
  EXPECT_NEAR((tilted - Rx(10.0)).norm(), 0.0, 1e-9);
  EXPECT_NEAR((tilted * tilted.transpose() - Eigen::Matrix3d::Identity()).norm(), 0.0, 1e-9);
  EXPECT_NEAR(tilted.determinant(), 1.0, 1e-9);
}

TEST(AverageRotation, RejectsEmpty) { EXPECT_THROW(AverageRotation({}), std::invalid_argument); }
