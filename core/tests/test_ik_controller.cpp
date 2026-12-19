#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>

#include "twintilt/control/ik_controller.hpp"
#include "twintilt/testing/fr5_home.hpp"
#include "twintilt/units.hpp"

namespace {

using namespace twintilt::control;  // 시험 파일 안에서만

constexpr double kDeg = twintilt::DegToRad(1.0);

DualJoints Home() { return twintilt::testing::Fr5HomeJoints(); }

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

// 실제 배치: 12.17 시작 자세(두 팔이 판을 잡은 자세)에서 판 수평 목표에 3 mm 안으로 닿는다
DualJoints RealStart() {
  JointVector l;  // 192.168.57.3 = arm_l
  l << 16.77, -109.42, -129.23, -29.54, 91.03, 17.30;
  JointVector r;  // 192.168.57.2 = arm_r
  r << -10.06, -68.15, 123.28, -146.23, -89.01, -12.24;
  return {l * kDeg, r * kDeg};
}

TEST(IkController, RealLayoutMatchesStartPose) {
  const IkController ik(RealIkControllerConfig());
  const DualPoses targets = ik.HandTargets(Eigen::Vector2d::Zero());
  for (int a = 0; a < kArmCount; ++a) {
    const Eigen::Isometry3d hand =
        ik.config().base[a] * ForwardKinematics(ik.config().arm, RealStart()[a]);
    EXPECT_LT((hand.translation() - targets[a].translation()).norm(), 3e-3) << a;
  }
}

TEST(IkController, RealLayoutReachesTiltRange) {
  const IkController ik(RealIkControllerConfig());
  DualJoints seed = RealStart();
  const DualIkResult level = ik.Solve(Eigen::Vector2d::Zero(), seed);
  ASSERT_EQ(level.status, IkStatus::kOk);
  seed = level.joints_rad;
  for (int pitch = -15; pitch <= 15; pitch += 5) {
    for (int roll = -15; roll <= 15; roll += 5) {
      const Eigen::Vector2d tilt(pitch * kDeg, roll * kDeg);
      const DualIkResult result = ik.Solve(tilt, seed);
      ASSERT_EQ(result.status, IkStatus::kOk) << pitch << ", " << roll;
      ExpectReaches(ik, tilt, result.joints_rad);
    }
  }
}

// 측정한 시작 자세로 보정하면 기울기 0의 IK가 그 자세를 그대로 돌려준다
TEST(IkController, CalibratedGripReproducesMeasuredPose) {
  const DualJoints measured = RealStart();
  const IkController ik(CalibrateGripFromJoints(RealIkControllerConfig(), measured));
  const DualIkResult result = ik.Solve(Eigen::Vector2d::Zero(), measured);
  ASSERT_EQ(result.status, IkStatus::kOk);
  for (int a = 0; a < kArmCount; ++a) {
    EXPECT_LT((result.joints_rad[a] - measured[a]).cwiseAbs().maxCoeff(), 1e-4) << a;
  }
}

// 판을 30 mm 든 자세로 보정하면 회전 중심이 그만큼 올라간다
TEST(IkController, CalibratedGripFollowsLiftedBoard) {
  IkControllerConfig lifted = RealIkControllerConfig();
  lifted.board_pivot_m.z() += 0.03;
  const DualIkResult up = IkController(lifted).Solve(Eigen::Vector2d::Zero(), RealStart());
  ASSERT_EQ(up.status, IkStatus::kOk);
  const IkControllerConfig calibrated = CalibrateGripFromJoints(RealIkControllerConfig(), up.joints_rad);
  EXPECT_NEAR(calibrated.board_pivot_m.z(), RealIkControllerConfig().board_pivot_m.z() + 0.03, 1e-3);
  EXPECT_NEAR(calibrated.board_pivot_m.x(), 0.0, 2e-3);
  EXPECT_NEAR(calibrated.board_pivot_m.y(), 0.0, 2e-3);
}

// 보정한 설정으로 기울여도 두 손이 목표에 닿는다
TEST(IkController, CalibratedGripReachesTiltRange) {
  const IkController ik(CalibrateGripFromJoints(RealIkControllerConfig(), RealStart()));
  DualJoints seed = RealStart();
  for (int pitch = -10; pitch <= 10; pitch += 5) {
    for (int roll = -10; roll <= 10; roll += 5) {
      const Eigen::Vector2d tilt(pitch * kDeg, roll * kDeg);
      const DualIkResult result = ik.Solve(tilt, seed);
      ASSERT_EQ(result.status, IkStatus::kOk) << pitch << ", " << roll;
      ExpectReaches(ik, tilt, result.joints_rad);
    }
  }
}

TEST(IkController, CalibrateGripRejectsNonFinite) {
  DualJoints bad = RealStart();
  bad[1][2] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(CalibrateGripFromJoints(RealIkControllerConfig(), bad), std::invalid_argument);
}
