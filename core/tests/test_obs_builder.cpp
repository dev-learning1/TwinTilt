#include <gtest/gtest.h>

#include <Eigen/Core>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>

#include "twintilt/obs/obs_builder.hpp"
#include "twintilt/testing/empty_board_path_query.hpp"
#include "twintilt/units.hpp"

namespace {

using twintilt::obs::kBallPosIndex;
using twintilt::obs::kBallVelIndex;
using twintilt::obs::kObsDim;
using twintilt::obs::kPathDistIndex;
using twintilt::obs::kTiltIndex;
using twintilt::obs::kTiltRateIndex;
using twintilt::obs::kWaypointDirIndex;
using twintilt::obs::ObsBuilder;
using twintilt::obs::ObsConfig;
using twintilt::testing::EmptyBoardPathQuery;

constexpr double kDegToRad = twintilt::DegToRad(1.0);
constexpr float kTol = 1e-6f;

// 출구 (0.10, 0), d_max 0.4 m인 벽 없는 판
std::shared_ptr<const EmptyBoardPathQuery> MakeQuery() {
  return std::make_shared<EmptyBoardPathQuery>(Eigen::Vector2d(0.10, 0.0), 0.4);
}

TEST(ObsBuilder, FirstStepNormalizesAndZeroesRates) {
  ObsBuilder builder(ObsConfig{}, MakeQuery());
  const auto obs = builder.Build(Eigen::Vector2d(0.075, -0.07325),
                                 Eigen::Vector2d(7.5 * kDegToRad, -3.0 * kDegToRad));
  ASSERT_TRUE(obs.has_value());
  ASSERT_EQ(obs->size(), static_cast<size_t>(kObsDim));

  // 위치: x ÷ 0.150, y ÷ 0.1465 (판 안쪽 300×293 mm의 절반)
  EXPECT_NEAR((*obs)[kBallPosIndex], 0.5f, kTol);
  EXPECT_NEAR((*obs)[kBallPosIndex + 1], -0.5f, kTol);
  // 첫 스텝은 이전 값이 없어 속도·각속도 0
  EXPECT_EQ((*obs)[kBallVelIndex], 0.0f);
  EXPECT_EQ((*obs)[kBallVelIndex + 1], 0.0f);
  EXPECT_EQ((*obs)[kTiltRateIndex], 0.0f);
  EXPECT_EQ((*obs)[kTiltRateIndex + 1], 0.0f);
  // 기울기: ÷ 15°
  EXPECT_NEAR((*obs)[kTiltIndex], 0.5f, kTol);
  EXPECT_NEAR((*obs)[kTiltIndex + 1], -0.2f, kTol);
  // 경유점 방향과 경로 거리: 거리맵 결과를 그대로, 거리는 ÷ d_max
  const Eigen::Vector2d to_exit = Eigen::Vector2d(0.10, 0.0) - Eigen::Vector2d(0.075, -0.07325);
  EXPECT_NEAR((*obs)[kWaypointDirIndex], to_exit.normalized().x(), kTol);
  EXPECT_NEAR((*obs)[kWaypointDirIndex + 1], to_exit.normalized().y(), kTol);
  EXPECT_NEAR((*obs)[kPathDistIndex], to_exit.norm() / 0.4, kTol);
}

TEST(ObsBuilder, RatesAreDifferenceOverControlPeriod) {
  ObsBuilder builder(ObsConfig{}, MakeQuery());
  ASSERT_TRUE(builder.Build(Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(0.0, 0.0)).has_value());
  // 0.05 s 동안 x +10 mm, y -5 mm → 0.2, -0.1 m/s (÷ 1 m/s). 기울기 +0.5°, -0.25° → 10, -5 °/s (÷
  // 20 °/s)
  const auto obs = builder.Build(Eigen::Vector2d(0.010, -0.005),
                                 Eigen::Vector2d(0.5 * kDegToRad, -0.25 * kDegToRad));
  ASSERT_TRUE(obs.has_value());
  EXPECT_NEAR((*obs)[kBallVelIndex], 0.2f, kTol);
  EXPECT_NEAR((*obs)[kBallVelIndex + 1], -0.1f, kTol);
  EXPECT_NEAR((*obs)[kTiltRateIndex], 0.5f, kTol);
  EXPECT_NEAR((*obs)[kTiltRateIndex + 1], -0.25f, kTol);
}

TEST(ObsBuilder, RatesAreClippedToUnit) {
  ObsBuilder builder(ObsConfig{}, MakeQuery());
  ASSERT_TRUE(builder.Build(Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(0.0, 0.0)).has_value());
  // 0.05 s에 100 mm → 2 m/s, 2° → 40 °/s: 모두 ±1로 잘린다
  const auto obs = builder.Build(Eigen::Vector2d(-0.100, 0.100),
                                 Eigen::Vector2d(2.0 * kDegToRad, -2.0 * kDegToRad));
  ASSERT_TRUE(obs.has_value());
  EXPECT_EQ((*obs)[kBallVelIndex], -1.0f);
  EXPECT_EQ((*obs)[kBallVelIndex + 1], 1.0f);
  EXPECT_EQ((*obs)[kTiltRateIndex], 1.0f);
  EXPECT_EQ((*obs)[kTiltRateIndex + 1], -1.0f);
}

TEST(ObsBuilder, ResetMakesNextStepFirst) {
  ObsBuilder builder(ObsConfig{}, MakeQuery());
  ASSERT_TRUE(builder.Build(Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(0.0, 0.0)).has_value());
  builder.Reset();
  const auto obs = builder.Build(Eigen::Vector2d(0.05, 0.05), Eigen::Vector2d(0.1, 0.1));
  ASSERT_TRUE(obs.has_value());
  EXPECT_EQ((*obs)[kBallVelIndex], 0.0f);
  EXPECT_EQ((*obs)[kTiltRateIndex], 0.0f);
}

TEST(ObsBuilder, NonFiniteInputIsRejectedWithoutChangingState) {
  ObsBuilder builder(ObsConfig{}, MakeQuery());
  ASSERT_TRUE(builder.Build(Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(0.0, 0.0)).has_value());
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  EXPECT_FALSE(builder.Build(Eigen::Vector2d(nan, 0.0), Eigen::Vector2d(0.0, 0.0)).has_value());
  EXPECT_FALSE(builder.Build(Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(0.0, inf)).has_value());
  // 거부된 호출은 이전 값을 바꾸지 않는다: 차분은 첫 정상 호출(0, 0) 기준
  const auto obs = builder.Build(Eigen::Vector2d(0.005, 0.0), Eigen::Vector2d(0.0, 0.0));
  ASSERT_TRUE(obs.has_value());
  EXPECT_NEAR((*obs)[kBallVelIndex], 0.1f, kTol);
}

TEST(ObsBuilder, BoardSizeComesFromConfig) {
  ObsConfig config;
  config.board_size_m = Eigen::Vector2d(0.200, 0.100);
  ObsBuilder builder(config, MakeQuery());
  const auto obs = builder.Build(Eigen::Vector2d(0.050, 0.050), Eigen::Vector2d(0.0, 0.0));
  ASSERT_TRUE(obs.has_value());
  EXPECT_NEAR((*obs)[kBallPosIndex], 0.5f, kTol);
  EXPECT_NEAR((*obs)[kBallPosIndex + 1], 1.0f, kTol);
}

TEST(ObsBuilder, RejectsInvalidSetup) {
  ObsConfig bad;
  bad.control_period_sec = 0.0;
  EXPECT_THROW(ObsBuilder(bad, MakeQuery()), std::invalid_argument);
  bad = ObsConfig{};
  bad.board_size_m.y() = std::nan("");
  EXPECT_THROW(ObsBuilder(bad, MakeQuery()), std::invalid_argument);
  EXPECT_THROW(ObsBuilder(ObsConfig{}, nullptr), std::invalid_argument);
  EXPECT_THROW(ObsBuilder(ObsConfig{},
                          std::make_shared<EmptyBoardPathQuery>(Eigen::Vector2d(0.0, 0.0), 0.0)),
               std::invalid_argument);
}

}  // namespace
