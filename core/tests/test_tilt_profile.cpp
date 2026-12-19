#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

#include "twintilt/control/tilt_profile.hpp"
#include "twintilt/units.hpp"

using namespace twintilt;
using control::BuildTimeline;
using control::ParseTiltProfile;
using control::TiltAxis;
using control::TiltProfilePlayer;

TEST(ParseTiltProfile, ReadsSegments) {
  const auto p = ParseTiltProfile("pitch:5:10,roll:3.5:20");
  ASSERT_EQ(p.size(), 2u);
  EXPECT_EQ(p[0].axis, TiltAxis::kPitch);
  EXPECT_DOUBLE_EQ(p[0].amp_deg, 5.0);
  EXPECT_DOUBLE_EQ(p[0].rate_deg_per_sec, 10.0);
  EXPECT_EQ(p[1].axis, TiltAxis::kRoll);
  EXPECT_DOUBLE_EQ(p[1].amp_deg, 3.5);
  EXPECT_DOUBLE_EQ(p[1].rate_deg_per_sec, 20.0);
}

TEST(ParseTiltProfile, RejectsBadText) {
  for (const char* bad : {"", "pitch", "pitch:5", "yaw:5:10", "pitch:0:10", "pitch:5:0", "pitch:-5:10", "pitch:5x:10",
                          "pitch:5:10x", "pitch:nan:10", "pitch:inf:10", "pitch:5:10,", ",pitch:5:10", "pitch:a:10"}) {
    EXPECT_THROW(ParseTiltProfile(bad), std::invalid_argument) << bad;
  }
}

TEST(BuildTimeline, HasEightStepsPerSegmentAndRightDuration) {
  // pitch ±5° 10°/s: 올리는 구간 4개(0.5초씩) + 쉬는 구간 4개(0.5초씩)
  const auto timeline = BuildTimeline(ParseTiltProfile("pitch:5:10"), 0.5);
  EXPECT_EQ(timeline.size(), 8u);
  EXPECT_DOUBLE_EQ(control::TimelineDuration(timeline), 4.0);
  const auto two = BuildTimeline(ParseTiltProfile("pitch:5:10,roll:5:20"), 0.5);
  EXPECT_EQ(two.size(), 16u);
  EXPECT_DOUBLE_EQ(control::TimelineDuration(two), 4.0 + 3.0);
}

TEST(BuildTimeline, RejectsBadHold) {
  const auto p = ParseTiltProfile("pitch:5:10");
  EXPECT_THROW(BuildTimeline(p, -0.1), std::invalid_argument);
  EXPECT_THROW(BuildTimeline(p, std::nan("")), std::invalid_argument);
  EXPECT_NO_THROW(BuildTimeline(p, 0.0));
}

TEST(TiltProfilePlayer, FollowsTheTriangleWave) {
  const TiltProfilePlayer player(BuildTimeline(ParseTiltProfile("pitch:5:10"), 0.5));
  EXPECT_DOUBLE_EQ(player.Duration(), 4.0);
  const auto at = [&](double t) { return player.At(t); };
  EXPECT_NEAR(at(0.0).tilt_rad[0], 0.0, 1e-12);                 // 처음 쉬는 구간
  EXPECT_NEAR(at(0.75).tilt_rad[0], DegToRad(2.5), 1e-12);      // 올라가는 중간
  EXPECT_NEAR(at(1.2).tilt_rad[0], DegToRad(5.0), 1e-12);       // 꼭대기에서 쉼
  EXPECT_NEAR(at(1.75).tilt_rad[0], DegToRad(2.5), 1e-12);      // 내려오는 중
  EXPECT_NEAR(at(2.25).tilt_rad[0], DegToRad(-2.5), 1e-12);     // 음의 쪽으로
  EXPECT_NEAR(at(2.7).tilt_rad[0], DegToRad(-5.0), 1e-12);
  EXPECT_DOUBLE_EQ(at(2.7).tilt_rad[1], 0.0);                   // 다른 축은 0
  EXPECT_FALSE(at(3.99).done);
  EXPECT_TRUE(at(4.0).done);                                    // 끝 시각에 끝난다
  EXPECT_TRUE(at(100.0).done);
  EXPECT_DOUBLE_EQ(at(100.0).tilt_rad[0], 0.0);
}

TEST(TiltProfilePlayer, UsesTheRollAxisAndChainsSegments) {
  const TiltProfilePlayer player(BuildTimeline(ParseTiltProfile("pitch:5:10,roll:4:8"), 0.5));
  // 첫 항목은 4초, 둘째 항목은 4초 시작: 쉬고(0.5) 올라가는 중간
  const auto t = player.At(4.0 + 0.5 + 0.25);
  EXPECT_DOUBLE_EQ(t.tilt_rad[0], 0.0);
  EXPECT_NEAR(t.tilt_rad[1], DegToRad(2.0), 1e-12);
}

TEST(TiltProfilePlayer, HandlesTimeBeforeTheStartAndZeroHold) {
  const TiltProfilePlayer player(BuildTimeline(ParseTiltProfile("roll:5:10"), 0.0));
  EXPECT_NEAR(player.At(-1.0).tilt_rad[1], 0.0, 1e-12);  // 음수 시각은 처음으로 본다
  EXPECT_DOUBLE_EQ(player.Duration(), 2.0);
  EXPECT_NEAR(player.At(0.5).tilt_rad[1], DegToRad(5.0), 1e-12);  // 쉬는 구간(길이 0)을 건너뛴다
}

TEST(TiltProfilePlayer, RejectsBadStepLength) {
  EXPECT_THROW(TiltProfilePlayer({{TiltAxis::kPitch, -1.0, 0.0, 1.0}}), std::invalid_argument);
}
