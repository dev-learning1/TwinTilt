#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>

#include "twintilt/real/torque_guard.hpp"

namespace {

using twintilt::real::TorqueGuard;
using twintilt::real::TorqueGuardConfig;
using twintilt::real::TorqueTrip;

constexpr double kDt = 0.008;

// 한 관절의 명령·측정 차이만 diff로 두고 cycles주기를 넣는다. 정지하면 그 이유
std::optional<TorqueTrip> Feed(TorqueGuard& g, double& t, int arm, int joint, double diff, int cycles) {
  TorqueGuard::Torques command{}, measured{};
  command[arm][joint] = 0.2;
  measured[arm][joint] = 0.2 - diff;
  std::optional<TorqueTrip> trip;
  for (int i = 0; i < cycles && !trip; ++i, t += kDt) trip = g.Check(t, command, measured);
  return trip;
}

TEST(TorqueGuard, StopsOnlyAfterStayingOverTheLimit) {
  TorqueGuard g(TorqueGuardConfig{});
  double t = 100.0;
  EXPECT_FALSE(Feed(g, t, 1, 3, 0.12, 5));  // 0.032초까지는 계속한다
  const auto trip = Feed(g, t, 1, 3, 0.12, 1);  // 0.04초
  ASSERT_TRUE(trip);
  EXPECT_EQ(trip->arm, 1);
  EXPECT_EQ(trip->joint, 3);
  EXPECT_NEAR(trip->diff, 0.12, 1e-12);
  EXPECT_DOUBLE_EQ(trip->limit, 0.1);
  EXPECT_NEAR(g.peak_ratio(), 1.2, 1e-9);
}

TEST(TorqueGuard, SpikesDoNotAddUp) {
  TorqueGuard g(TorqueGuardConfig{});
  double t = 0.0;
  for (int i = 0; i < 50; ++i) {
    EXPECT_FALSE(Feed(g, t, 0, 1, -0.5, 4));  // 반대 방향으로 튀어도 같다
    EXPECT_FALSE(Feed(g, t, 0, 1, 0.1, 1));
  }
  // 관절이 바뀌면 이어지지 않는다
  EXPECT_FALSE(Feed(g, t, 0, 1, 0.5, 4));
  EXPECT_FALSE(Feed(g, t, 0, 2, 0.5, 4));
}

TEST(TorqueGuard, EveryJointHasItsOwnLimit) {
  const TorqueGuardConfig c;
  for (int a = 0; a < 2; ++a) {
    for (int k = 0; k < 6; ++k) {
      TorqueGuard g(c);
      double t = 0.0;
      EXPECT_FALSE(Feed(g, t, a, k, c.limit[k] * 0.99, 100));
      EXPECT_TRUE(Feed(g, t, a, k, c.limit[k] * 1.01, 100));
    }
  }
}

TEST(TorqueGuard, BrokenValuesStopAndResetClears) {
  TorqueGuard g(TorqueGuardConfig{});
  double t = 0.0;
  EXPECT_FALSE(Feed(g, t, 0, 0, std::numeric_limits<double>::quiet_NaN(), 5));
  g.Reset();
  EXPECT_DOUBLE_EQ(g.peak_ratio(), 0.0);
  EXPECT_FALSE(Feed(g, t, 0, 0, std::numeric_limits<double>::quiet_NaN(), 5));
  EXPECT_TRUE(Feed(g, t, 0, 0, std::numeric_limits<double>::quiet_NaN(), 1));
}

TEST(TorqueGuard, RejectsBadConfig) {
  TorqueGuardConfig c;
  c.limit[2] = 0.0;
  EXPECT_THROW(TorqueGuard{c}, std::invalid_argument);
  c = {};
  c.hold_sec = -0.1;
  EXPECT_THROW(TorqueGuard{c}, std::invalid_argument);
}

}  // namespace
