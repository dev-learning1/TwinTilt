#include <gtest/gtest.h>

#include <Eigen/Core>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "twintilt/control/tilt_action.hpp"
#include "twintilt/units.hpp"

namespace {

using twintilt::control::AccumulateTiltTarget;
using twintilt::control::DeltaTiltFromAction;
using twintilt::control::HandleDeltaFromAction;
using twintilt::control::TiltAction;
using twintilt::control::TiltActionConfig;

constexpr double kDeg = twintilt::DegToRad(1.0);

// obs_spec 4절 식: Δθx = (a_l높이 − a_r높이)/2 · sin 1°, Δθy = (a_l손목 + a_r손목)/2 · 1°
TEST(TiltAction, FullActionGivesOneDegreePerAxis) {
  const TiltActionConfig config;
  const auto delta = DeltaTiltFromAction(TiltAction(1.0, 1.0, -1.0, 1.0), config);
  ASSERT_TRUE(delta.has_value());
  EXPECT_NEAR(delta->x(), std::sin(1.0 * kDeg), 1e-12);
  EXPECT_NEAR(delta->y(), 1.0 * kDeg, 1e-12);
}

// run_real --action-scale: 스텝당 최대 기울기를 줄이면 자른 행동에 같은 배수를 곱한 것과 같다
TEST(TiltAction, SmallerMaxStepScalesClippedAction) {
  TiltActionConfig scaled;
  scaled.max_step_tilt_rad *= 0.6;
  const TiltAction action(3.0, -0.4, -1.0, -2.0);  // 범위를 넘는 값은 먼저 [-1, 1]로 잘린다
  const auto full = DeltaTiltFromAction(action, TiltActionConfig{});
  const auto small = DeltaTiltFromAction(action, scaled);
  ASSERT_TRUE(full && small);
  EXPECT_NEAR(small->x(), 0.6 * full->x(), 1e-6);
  EXPECT_NEAR(small->y(), 0.6 * full->y(), 1e-12);
}

// 부호 (obs_spec 1절): 왼쪽 손잡이가 올라가고 오른쪽이 내려가면 pitch +
TEST(TiltAction, PitchSignFollowsHandleHeights) {
  const TiltActionConfig config;
  const auto left_up = DeltaTiltFromAction(TiltAction(0.5, 0.0, 0.0, 0.0), config);
  const auto right_up = DeltaTiltFromAction(TiltAction(0.0, 0.0, 0.5, 0.0), config);
  ASSERT_TRUE(left_up && right_up);
  EXPECT_GT(left_up->x(), 0.0);
  EXPECT_LT(right_up->x(), 0.0);
  EXPECT_DOUBLE_EQ(left_up->y(), 0.0);
}

// 판에 영향 없는 두 방향(높이 합, 손목 차)은 Δθ에 들어가지 않는다
TEST(TiltAction, NullDirectionsAreDropped) {
  const TiltActionConfig config;
  const auto same_height = DeltaTiltFromAction(TiltAction(0.7, 0.0, 0.7, 0.0), config);
  const auto twist = DeltaTiltFromAction(TiltAction(0.0, 0.4, 0.0, -0.4), config);
  ASSERT_TRUE(same_height && twist);
  EXPECT_NEAR(same_height->norm(), 0.0, 1e-15);
  EXPECT_NEAR(twist->norm(), 0.0, 1e-15);
}

// Δθ는 손잡이 간격 L과 무관하고, Δh는 L에 비례한다
TEST(TiltAction, HandleSpanCancelsInTiltButScalesHeight) {
  TiltActionConfig narrow;
  narrow.handle_span_m = 0.2;
  TiltActionConfig wide;
  wide.handle_span_m = 0.4;
  const TiltAction action(0.3, -0.2, -0.6, 0.9);
  const auto delta_narrow = DeltaTiltFromAction(action, narrow);
  const auto delta_wide = DeltaTiltFromAction(action, wide);
  ASSERT_TRUE(delta_narrow && delta_wide);
  EXPECT_NEAR((*delta_narrow - *delta_wide).norm(), 0.0, 1e-15);

  const auto handle = HandleDeltaFromAction(action, wide);
  ASSERT_TRUE(handle.has_value());
  EXPECT_NEAR(handle->height_m[0], 0.3 * 0.2 * std::sin(1.0 * kDeg), 1e-15);
  EXPECT_NEAR(handle->height_m[1], -0.6 * 0.2 * std::sin(1.0 * kDeg), 1e-15);
  EXPECT_NEAR(handle->wrist_rad[0], -0.2 * kDeg, 1e-15);
  EXPECT_NEAR(handle->wrist_rad[1], 0.9 * kDeg, 1e-15);
}

TEST(TiltAction, ActionIsClippedToUnitRange) {
  const TiltActionConfig config;
  const auto big = DeltaTiltFromAction(TiltAction(5.0, 3.0, -5.0, 3.0), config);
  const auto unit = DeltaTiltFromAction(TiltAction(1.0, 1.0, -1.0, 1.0), config);
  ASSERT_TRUE(big && unit);
  EXPECT_DOUBLE_EQ(big->x(), unit->x());
  EXPECT_DOUBLE_EQ(big->y(), unit->y());
}

TEST(TiltAction, NonFiniteActionIsRejected) {
  const TiltActionConfig config;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  EXPECT_FALSE(DeltaTiltFromAction(TiltAction(nan, 0, 0, 0), config).has_value());
  EXPECT_FALSE(DeltaTiltFromAction(TiltAction(0, 0, 0, inf), config).has_value());
  EXPECT_FALSE(
      AccumulateTiltTarget(Eigen::Vector2d(nan, 0), Eigen::Vector2d::Zero(), config).has_value());
}

TEST(TiltAction, TargetIsClippedToMaxTilt) {
  const TiltActionConfig config;
  const Eigen::Vector2d target(14.5 * kDeg, -14.8 * kDeg);
  const auto next = AccumulateTiltTarget(target, Eigen::Vector2d(1.0 * kDeg, -1.0 * kDeg), config);
  ASSERT_TRUE(next.has_value());
  EXPECT_DOUBLE_EQ(next->x(), 15.0 * kDeg);
  EXPECT_DOUBLE_EQ(next->y(), -15.0 * kDeg);

  const auto inside = AccumulateTiltTarget(Eigen::Vector2d::Zero(),
                                           Eigen::Vector2d(0.5 * kDeg, 0.25 * kDeg), config);
  ASSERT_TRUE(inside.has_value());
  EXPECT_DOUBLE_EQ(inside->x(), 0.5 * kDeg);
  EXPECT_DOUBLE_EQ(inside->y(), 0.25 * kDeg);
}

TEST(TiltAction, InvalidConfigThrows) {
  TiltActionConfig config;
  config.handle_span_m = 0.0;
  EXPECT_THROW(twintilt::control::ValidateTiltActionConfig(config), std::invalid_argument);
  config = TiltActionConfig{};
  config.max_tilt_rad = std::numeric_limits<double>::infinity();
  EXPECT_THROW(twintilt::control::ValidateTiltActionConfig(config), std::invalid_argument);
  EXPECT_NO_THROW(twintilt::control::ValidateTiltActionConfig(TiltActionConfig{}));
}

}  // namespace
