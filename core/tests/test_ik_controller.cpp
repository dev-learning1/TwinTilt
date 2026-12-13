#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>

#include "twintilt/control/ik_controller.hpp"

namespace {

using namespace twintilt::control;  // 시험 파일 안에서만

constexpr double kDeg = 3.14159265358979323846 / 180.0;

// fr5_dual.xml의 keyframe "home"
DualJoints Home() {
  JointVector q;
  q << 0.316045, -1.127391, -2.125570, -1.459424, 1.570792, 0.316049;
  return {q, q};
}

void ExpectReaches(const IkController& ik, const Eigen::Vector2d& tilt, const DualJoints& q) {
  const DualPoses targets = ik.HandTargets(tilt);
  for (int a = 0; a < kArmCount; ++a) {
    const Eigen::Isometry3d hand = ik.config().base[a] * ForwardKinematics(ik.config().arm, q[a]);
    EXPECT_LT((hand.translation() - targets[a].translation()).norm(), 1e-5);
    EXPECT_LT((hand.linear() - targets[a].linear()).norm(), 1e-5);
  }
}

TEST(IkController, HomeHoldsLevelBoard) {
  const IkController ik(DefaultIkControllerConfig());
  const DualPoses targets = ik.HandTargets(Eigen::Vector2d::Zero());
  for (int a = 0; a < kArmCount; ++a) {
    const Eigen::Isometry3d hand =
        ik.config().base[a] * ForwardKinematics(ik.config().arm, Home()[a]);
    EXPECT_LT((hand.translation() - targets[a].translation()).norm(), 1e-4);
  }
}

TEST(IkController, ReachesWholeTiltRange) {
  const IkController ik(DefaultIkControllerConfig());
  for (int pitch = -15; pitch <= 15; pitch += 5) {
    for (int roll = -15; roll <= 15; roll += 5) {
      const Eigen::Vector2d tilt(pitch * kDeg, roll * kDeg);
      const DualIkResult result = ik.Solve(tilt, Home());
      ASSERT_EQ(result.status, IkStatus::kOk) << pitch << ", " << roll;
      ExpectReaches(ik, tilt, result.joints_rad);
    }
  }
}

// 실제 루프처럼 1°씩 이어서 풀면 관절이 튀지 않는다
TEST(IkController, SmallTiltStepsMoveJointsSmoothly) {
  const IkController ik(DefaultIkControllerConfig());
  DualJoints q = Home();
  for (int i = 0; i <= 15; ++i) {
    const DualIkResult result = ik.Solve(Eigen::Vector2d(i * kDeg, -i * kDeg), q);
    ASSERT_EQ(result.status, IkStatus::kOk);
    for (int a = 0; a < kArmCount; ++a) {
      EXPECT_LT((result.joints_rad[a] - q[a]).cwiseAbs().maxCoeff(), 5.0 * kDeg);
    }
    q = result.joints_rad;
  }
}

TEST(IkController, PositivePitchLowersRightHand) {
  const IkController ik(DefaultIkControllerConfig());
  const DualPoses hands = ik.HandTargets(Eigen::Vector2d(10.0 * kDeg, 0.0));
  EXPECT_GT(hands[0].translation().z(), hands[1].translation().z());
}

TEST(IkController, UnreachableKeepsBothArmsStill) {
  IkControllerConfig config = DefaultIkControllerConfig();
  config.base[1].translation().x() = 3.0;  // 오른팔만 닿지 않게 옮긴다
  const IkController ik(config);
  const DualIkResult result = ik.Solve(Eigen::Vector2d(5.0 * kDeg, 0.0), Home());
  EXPECT_EQ(result.status, IkStatus::kNotConverged);
  EXPECT_EQ(result.joints_rad[0], Home()[0]);
  EXPECT_EQ(result.joints_rad[1], Home()[1]);
}

TEST(IkController, ReportsJointLimit) {
  IkControllerConfig config = DefaultIkControllerConfig();
  config.arm.upper_rad[0] = 0.0;  // home의 J1(0.316)이 한계를 넘는다
  const IkController ik(config);
  EXPECT_EQ(ik.Solve(Eigen::Vector2d::Zero(), Home()).status, IkStatus::kJointLimit);
}

TEST(IkController, RejectsNonFiniteInput) {
  const IkController ik(DefaultIkControllerConfig());
  const double nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(ik.Solve(Eigen::Vector2d(nan, 0.0), Home()).status, IkStatus::kInvalidInput);
}

TEST(IkController, RejectsBadConfig) {
  IkControllerConfig config = DefaultIkControllerConfig();
  config.damping = 0.0;
  EXPECT_THROW(IkController{config}, std::invalid_argument);
}

}  // namespace
