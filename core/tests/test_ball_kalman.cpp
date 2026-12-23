#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

#include "twintilt/vision/ball_kalman.hpp"

namespace {

using namespace twintilt::vision;  // 시험 파일 안에서만

constexpr double kFrameSec = 1.0 / 60.0;  // 카메라 60 fps

TEST(BallKalman, FirstUpdateStartsTrackAtMeasurement) {
  BallKalman kf;
  EXPECT_FALSE(kf.Estimate(0.0).has_value());
  EXPECT_EQ(kf.Update(1.0, {0.01, -0.02}), UpdateResult::kInitialized);
  const auto e = kf.Estimate(1.0);
  ASSERT_TRUE(e.has_value());
  EXPECT_NEAR(e->pos_m.x(), 0.01, 1e-12);
  EXPECT_NEAR(e->pos_m.y(), -0.02, 1e-12);
  EXPECT_DOUBLE_EQ(e->vel_mps.norm(), 0.0);
}

TEST(BallKalman, LearnsConstantVelocityAndPredicts) {
  BallKalman kf;
  const Eigen::Vector2d v(0.3, -0.2);
  const Eigen::Vector2d p0(-0.1, 0.1);
  double t = 0.0;
  for (int i = 0; i < 60; ++i, t += kFrameSec) {
    kf.Update(t, p0 + v * t);
  }
  const double t_last = t - kFrameSec;
  const auto e = kf.Estimate(t_last + 0.05);  // 제어 루프가 한 스텝 뒤 시각을 묻는다
  ASSERT_TRUE(e.has_value());
  EXPECT_NEAR((e->vel_mps - v).norm(), 0.0, 1e-3);
  EXPECT_NEAR((e->pos_m - (p0 + v * (t_last + 0.05))).norm(), 0.0, 1e-4);
  EXPECT_NEAR(e->since_measurement_sec, 0.05, 1e-12);
}

TEST(BallKalman, EstimateDoesNotChangeState) {
  BallKalman kf;
  kf.Update(0.0, {0.0, 0.0});
  kf.Update(kFrameSec, {0.005, 0.0});
  const auto a = kf.Estimate(0.2);
  const auto b = kf.Estimate(0.2);
  ASSERT_TRUE(a && b);
  EXPECT_EQ(a->pos_m, b->pos_m);
  EXPECT_EQ(a->vel_mps, b->vel_mps);
}

// 카메라 노이즈(랜덤화와 같은 ±2mm 균등)가 있을 때 측정보다 정확해야 한다
TEST(BallKalman, ReducesMeasurementNoise) {
  BallKalman kf;
  std::mt19937 rng(0);
  std::uniform_real_distribution<double> noise(-0.002, 0.002);
  const Eigen::Vector2d v(0.2, 0.1);
  double sum_meas = 0.0, sum_est = 0.0;
  int count = 0;
  double t = 0.0;
  for (int i = 0; i < 600; ++i, t += kFrameSec) {
    const Eigen::Vector2d truth = v * t;
    const Eigen::Vector2d z = truth + Eigen::Vector2d(noise(rng), noise(rng));
    ASSERT_NE(kf.Update(t, z), UpdateResult::kRejected);
    if (i >= 60) {  // 수렴 뒤
      const auto e = kf.Estimate(t);
      ASSERT_TRUE(e.has_value());
      sum_meas += (z - truth).squaredNorm();
      sum_est += (e->pos_m - truth).squaredNorm();
      ++count;
    }
  }
  const double rms_meas = std::sqrt(sum_meas / count);
  const double rms_est = std::sqrt(sum_est / count);
  EXPECT_LT(rms_est, 0.8 * rms_meas) << "측정 " << rms_meas << " m, 추정 " << rms_est << " m";
}

// 벽에 부딪혀 속도가 뒤집혀도 측정을 버리지 않고 몇 프레임 안에 따라간다
TEST(BallKalman, FollowsWallBounce) {
  BallKalman kf;
  const double speed = 0.6;  // 성공 판정 기준보다 빠른, 학습 중 나온 최고 수준
  const double wall_t = 0.5;
  double t = 0.0;
  for (int i = 0; i < 60; ++i, t += kFrameSec) {
    // 벽 x = 0.3·0.5 = 0.15에서 반발 계수 0.5로 튄다
    const double x = t < wall_t ? speed * t : speed * wall_t - 0.5 * speed * (t - wall_t);
    EXPECT_NE(kf.Update(t, {x, 0.0}), UpdateResult::kRejected) << "t = " << t;
  }
  const auto e = kf.Estimate(t - kFrameSec);
  ASSERT_TRUE(e.has_value());
  EXPECT_NEAR(e->vel_mps.x(), -0.5 * speed, 0.02);
}

TEST(BallKalman, RejectsSingleOutlierThenRestartsOnPersistentJump) {
  BallKalmanConfig config;
  config.max_consecutive_rejects = 3;
  BallKalman kf(config);
  double t = 0.0;
  for (int i = 0; i < 10; ++i, t += kFrameSec) {
    kf.Update(t, {0.0, 0.0});
  }
  // 한 번 튄 잘못 검출은 버리고 상태를 바꾸지 않는다
  EXPECT_EQ(kf.Update(t, {0.1, 0.1}), UpdateResult::kRejected);
  t += kFrameSec;
  EXPECT_EQ(kf.Update(t, {0.0, 0.0}), UpdateResult::kAccepted);
  t += kFrameSec;
  // 계속 같은 곳에 나오면 추적이 틀린 것이다
  EXPECT_EQ(kf.Update(t, {0.1, 0.1}), UpdateResult::kRejected);
  t += kFrameSec;
  EXPECT_EQ(kf.Update(t, {0.1, 0.1}), UpdateResult::kRejected);
  t += kFrameSec;
  EXPECT_EQ(kf.Update(t, {0.1, 0.1}), UpdateResult::kInitialized);
  const auto e = kf.Estimate(t);
  ASSERT_TRUE(e.has_value());
  EXPECT_NEAR((e->pos_m - Eigen::Vector2d(0.1, 0.1)).norm(), 0.0, 1e-12);
}

TEST(BallKalman, LosesBallAfterTimeout) {
  BallKalman kf;  // lost_timeout_sec = 0.5
  kf.Update(0.0, {0.0, 0.0});
  kf.Update(0.1, {0.01, 0.0});
  EXPECT_TRUE(kf.Estimate(0.1 + 0.49).has_value());
  EXPECT_FALSE(kf.Estimate(0.1 + 0.51).has_value());
  // 놓친 뒤 들어온 측정은 어디에 있든 새로 시작한다
  EXPECT_EQ(kf.Update(0.7, {0.1, 0.1}), UpdateResult::kInitialized);
  EXPECT_TRUE(kf.Estimate(0.7).has_value());
}

TEST(BallKalman, RejectsStaleAndInvalidInput) {
  BallKalman kf;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(kf.Update(nan, {0.0, 0.0}), UpdateResult::kInvalid);
  EXPECT_EQ(kf.Update(0.0, {nan, 0.0}), UpdateResult::kInvalid);
  EXPECT_FALSE(kf.has_track());
  kf.Update(1.0, {0.0, 0.0});
  EXPECT_EQ(kf.Update(1.0, {0.0, 0.0}), UpdateResult::kStale);
  EXPECT_EQ(kf.Update(0.9, {0.0, 0.0}), UpdateResult::kStale);
  EXPECT_FALSE(kf.Estimate(nan).has_value());
}

TEST(BallKalman, ResetClearsTrack) {
  BallKalman kf;
  kf.Update(0.0, {0.0, 0.0});
  kf.Reset();
  EXPECT_FALSE(kf.has_track());
  EXPECT_FALSE(kf.Estimate(0.0).has_value());
}

TEST(BallKalman, ValidatesConfig) {
  BallKalmanConfig bad;
  bad.meas_noise_m = 0.0;
  EXPECT_THROW(BallKalman{bad}, std::invalid_argument);
  bad = {};
  bad.lost_timeout_sec = std::numeric_limits<double>::infinity();
  EXPECT_THROW(BallKalman{bad}, std::invalid_argument);
  bad = {};
  bad.max_consecutive_rejects = 0;
  EXPECT_THROW(BallKalman{bad}, std::invalid_argument);
}

}  // namespace
