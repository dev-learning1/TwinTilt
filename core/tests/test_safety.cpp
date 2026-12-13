#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>

#include "twintilt/control/safety.hpp"
#include "twintilt/testing/fr5_home.hpp"
#include "twintilt/units.hpp"

namespace {

using namespace twintilt::control;  // 시험 파일 안에서만

constexpr double kDeg = twintilt::DegToRad(1.0);
constexpr double kDt = 0.05;

// 명령을 그대로 따라가는 가짜 로봇
struct Robot {
  SafetyFilter safety;
  DualJoints joints;
  double now_sec = 0.0;

  explicit Robot(const SafetyConfig& config = {}) : safety(config, DefaultIkControllerConfig()) {
    joints = twintilt::testing::Fr5HomeJoints();
  }

  void Feedback() {
    for (int a = 0; a < kArmCount; ++a) {
      safety.OnFeedback(a, joints[a], now_sec);
    }
  }

  StopReason Start(const Eigen::Vector2d& tilt = Eigen::Vector2d::Zero()) {
    Feedback();
    return safety.Start(tilt, now_sec);
  }

  SafetyCommand Step(const Eigen::Vector2d& target) {
    now_sec += kDt;
    Feedback();
    const SafetyCommand command = safety.Step(target, now_sec);
    joints = command.joints_rad;
    return command;
  }
};

TEST(Safety, DoesNothingBeforeStart) {
  Robot robot;
  EXPECT_EQ(robot.Step(Eigen::Vector2d(0.1, 0.0)).stop, StopReason::kNotStarted);
}

// 정책이 낼 수 있는 가장 큰 행동(축마다 스텝당 1°)은 줄이지 않는다
TEST(Safety, PassesFullPolicyRate) {
  Robot robot;
  ASSERT_EQ(robot.Start(), StopReason::kNone);
  const Eigen::Vector2d corners[] = {{15, 15}, {-15, 15}, {-15, -15}, {15, -15}, {0, 0}};
  Eigen::Vector2d target(0.0, 0.0);
  for (const Eigen::Vector2d& corner : corners) {
    const Eigen::Vector2d goal = corner * kDeg;
    while ((goal - target).norm() > 1e-9) {
      target += (goal - target).cwiseMax(-kDeg).cwiseMin(kDeg);
      const SafetyCommand command = robot.Step(target);
      ASSERT_EQ(command.stop, StopReason::kNone);
      ASSERT_FALSE(command.limited) << (target / kDeg).transpose();
    }
  }
}

TEST(Safety, ClipsTiltAndRate) {
  Robot robot;
  ASSERT_EQ(robot.Start(), StopReason::kNone);
  SafetyCommand command = robot.Step(Eigen::Vector2d(40.0 * kDeg, 0.0));
  EXPECT_TRUE(command.limited);
  EXPECT_NEAR(command.tilt_rad[0], 1.0 * kDeg, 1e-12);
  for (int i = 0; i < 40; ++i) {
    command = robot.Step(Eigen::Vector2d(40.0 * kDeg, 0.0));
    ASSERT_EQ(command.stop, StopReason::kNone);
  }
  EXPECT_NEAR(command.tilt_rad[0], 15.0 * kDeg, 1e-12);
}

TEST(Safety, SlowsDownToHandSpeedLimit) {
  SafetyConfig config;
  config.max_hand_speed_mps = 0.01;
  Robot robot(config);
  ASSERT_EQ(robot.Start(), StopReason::kNone);
  const IkControllerConfig ik = DefaultIkControllerConfig();
  const DualJoints before = robot.joints;
  const SafetyCommand command = robot.Step(Eigen::Vector2d(1.0 * kDeg, 0.0));
  ASSERT_EQ(command.stop, StopReason::kNone);
  EXPECT_TRUE(command.limited);
  EXPECT_GT(command.tilt_rad[0], 0.0);
  for (int a = 0; a < kArmCount; ++a) {
    const double moved = (ForwardKinematics(ik.arm, command.joints_rad[a]).translation() -
                          ForwardKinematics(ik.arm, before[a]).translation())
                             .norm();
    EXPECT_LE(moved, 0.01 * kDt + 1e-9);
  }
}

TEST(Safety, StopsBothArmsWhenOneArmGoesSilent) {
  Robot robot;
  ASSERT_EQ(robot.Start(), StopReason::kNone);
  SafetyCommand command;
  for (int i = 0; i < 10; ++i) {
    robot.now_sec += kDt;
    robot.safety.OnFeedback(0, robot.joints[0], robot.now_sec);  // 왼팔만 온다
    command = robot.safety.Step(Eigen::Vector2d::Zero(), robot.now_sec);
  }
  EXPECT_EQ(command.stop, StopReason::kCommTimeout);
  // 통신이 돌아와도 Start 전에는 풀리지 않는다
  EXPECT_EQ(robot.Step(Eigen::Vector2d::Zero()).stop, StopReason::kCommTimeout);
  EXPECT_EQ(robot.Start(), StopReason::kNone);
}

TEST(Safety, EmergencyStopIsLatched) {
  Robot robot;
  ASSERT_EQ(robot.Start(), StopReason::kNone);
  const DualJoints before = robot.joints;
  robot.safety.EmergencyStop();
  const SafetyCommand command = robot.Step(Eigen::Vector2d(5.0 * kDeg, 0.0));
  EXPECT_EQ(command.stop, StopReason::kEmergency);
  EXPECT_EQ(command.joints_rad[0], before[0]);
  EXPECT_EQ(command.joints_rad[1], before[1]);
}

TEST(Safety, RefusesStartWhenPoseDoesNotMatch) {
  Robot robot;
  robot.joints[1][0] += 10.0 * kDeg;
  EXPECT_EQ(robot.Start(), StopReason::kStartPose);
  EXPECT_EQ(robot.Step(Eigen::Vector2d::Zero()).stop, StopReason::kStartPose);
}

TEST(Safety, RestartsFromTiltedPose) {
  Robot robot;
  ASSERT_EQ(robot.Start(), StopReason::kNone);
  Eigen::Vector2d tilt;
  for (int i = 0; i < 8; ++i) {
    tilt = robot.Step(Eigen::Vector2d(8.0 * kDeg, -4.0 * kDeg)).tilt_rad;
  }
  robot.safety.EmergencyStop();
  EXPECT_EQ(robot.Start(tilt), StopReason::kNone);
}

TEST(Safety, StopsOnBadInput) {
  Robot robot;
  ASSERT_EQ(robot.Start(), StopReason::kNone);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(robot.Step(Eigen::Vector2d(nan, 0.0)).stop, StopReason::kInvalidInput);
}

TEST(Safety, RejectsBadConfig) {
  SafetyConfig config;
  config.feedback_timeout_sec = 0.0;
  EXPECT_THROW((SafetyFilter{config, DefaultIkControllerConfig()}), std::invalid_argument);
}

}  // namespace
