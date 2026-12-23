#include <gtest/gtest.h>

#include <stdexcept>

#include "twintilt/real/episode_judge.hpp"

namespace {

using twintilt::real::EpisodeJudge;
using twintilt::real::EpisodeJudgeConfig;
using twintilt::real::EpisodeOutcome;

EpisodeJudgeConfig RealExit() {
  EpisodeJudgeConfig c;
  c.exit_m = {-0.124, -0.1125};  // configs/mazes/real.yaml
  return c;
}

// 60 fps로 같은 위치를 seconds 동안 넣고 마지막 Check 결과를 돌려준다
EpisodeOutcome Hold(EpisodeJudge& j, double& t, const Eigen::Vector2d& p, double seconds) {
  EpisodeOutcome o = EpisodeOutcome::kRunning;
  for (double end = t + seconds; t < end; t += 1.0 / 60.0) {
    j.OnMeasurement(t, p);
    o = j.Check(t, true);
  }
  return o;
}

TEST(EpisodeJudge, SuccessAfterDwellInsideExit) {
  EpisodeJudge j(RealExit());
  double t = 0.0;
  j.Reset(t);
  // 12.21 실측: 구멍에 빠진 공이 출구 중심에서 약 9 mm로 읽힌다
  const Eigen::Vector2d in_hole(-0.115, -0.1146);
  EXPECT_EQ(Hold(j, t, in_hole, 0.15), EpisodeOutcome::kRunning);
  EXPECT_EQ(Hold(j, t, in_hole, 0.1), EpisodeOutcome::kSuccess);
  // 한 번 정해지면 바뀌지 않는다
  EXPECT_EQ(j.Check(t + 1.0, false), EpisodeOutcome::kSuccess);
}

// 출구를 빠르게 지나가거나 튕겨 나온 공은 실패가 아니라 계속이다
TEST(EpisodeJudge, PassingOrBouncingOutKeepsRunning) {
  EpisodeJudge j(RealExit());
  double t = 0.0;
  j.Reset(t);
  const Eigen::Vector2d exit(-0.124, -0.1125);
  for (int k = 0; k < 3; ++k) {  // 원 안 0.1 s, 밖 0.2 s를 세 번
    EXPECT_EQ(Hold(j, t, exit, 0.1), EpisodeOutcome::kRunning);
    EXPECT_EQ(Hold(j, t, exit + Eigen::Vector2d(0.04, 0.0), 0.2), EpisodeOutcome::kRunning);
  }
  // 다시 들어와 머물면 성공
  EXPECT_EQ(Hold(j, t, exit, 0.25), EpisodeOutcome::kSuccess);
}

// 아래 벽에 붙어 출구 근처(28 mm)에 멈춘 공은 성공이 아니다
TEST(EpisodeJudge, BallRestingNearButOutsideExitIsNotSuccess) {
  EpisodeJudge j(RealExit());
  double t = 0.0;
  j.Reset(t);
  EXPECT_EQ(Hold(j, t, {-0.100, -0.1265}, 2.0), EpisodeOutcome::kRunning);
}

TEST(EpisodeJudge, LostNearExitIsSuccessFarIsLost) {
  {
    EpisodeJudge j(RealExit());
    j.Reset(0.0);
    j.OnMeasurement(0.1, {-0.100, -0.105});  // 출구 중심에서 약 25 mm (31 mm 안)
    EXPECT_EQ(j.Check(0.7, false), EpisodeOutcome::kSuccessLost);
  }
  {
    EpisodeJudge j(RealExit());
    j.Reset(0.0);
    j.OnMeasurement(0.1, {0.0, 0.0});
    EXPECT_EQ(j.Check(0.7, false), EpisodeOutcome::kLost);
  }
  {
    EpisodeJudge j(RealExit());  // 한 번도 못 잰 채 놓침
    j.Reset(0.0);
    EXPECT_EQ(j.Check(0.7, false), EpisodeOutcome::kLost);
  }
}

TEST(EpisodeJudge, TimeoutAndReset) {
  EpisodeJudge j(RealExit());
  j.Reset(10.0);
  j.OnMeasurement(10.0, {0.0, 0.0});
  EXPECT_EQ(j.Check(69.9, true), EpisodeOutcome::kRunning);
  EXPECT_EQ(j.Check(70.0, true), EpisodeOutcome::kTimeout);
  j.Reset(100.0);
  EXPECT_EQ(j.Check(100.1, true), EpisodeOutcome::kRunning);
  EXPECT_FALSE(j.last_measurement());
}

TEST(EpisodeJudge, RejectsBadConfig) {
  EpisodeJudgeConfig c = RealExit();
  c.success_radius_m = 0.0;
  EXPECT_THROW(EpisodeJudge{c}, std::invalid_argument);
  c = RealExit();
  c.dwell_sec = -1.0;
  EXPECT_THROW(EpisodeJudge{c}, std::invalid_argument);
}

}  // namespace
