#include <gtest/gtest.h>

#include <stdexcept>

#include "twintilt/control/pid_path.hpp"

namespace twintilt::control {
namespace {

obs::Observation Toward(float x, float y) {
  obs::Observation o{};
  o[obs::kWaypointDirIndex] = x;
  o[obs::kWaypointDirIndex + 1] = y;
  o[obs::kPathDistIndex] = 0.5f;
  return o;
}

TEST(PidPath, 경유점_방향으로_기울이고_다른_축은_그대로) {
  PidPathController pid({}, {}, 0.45);
  const auto delta = DeltaTiltFromAction(pid.Act(Toward(1.0f, 0.0f)), {});
  ASSERT_TRUE(delta);
  EXPECT_GT((*delta)[0], 0.0);
  EXPECT_NEAR((*delta)[1], 0.0, 1e-12);
}

TEST(PidPath, 누적_기울기는_한계를_넘지_않고_Reset하면_처음과_같다) {
  const PidPathConfig config;
  PidPathController pid(config, {}, 0.45);
  const TiltAction first = pid.Act(Toward(0.0f, 1.0f));
  double roll_deg = first[1] * 0.45;
  for (int i = 0; i < 500; ++i) roll_deg += pid.Act(Toward(0.0f, 1.0f))[1] * 0.45;
  EXPECT_NEAR(roll_deg, config.tilt_max_deg, 1e-9);
  pid.Reset();
  EXPECT_TRUE(pid.Act(Toward(0.0f, 1.0f)).isApprox(first));
}

TEST(PidPath, 잘못된_크기는_거부) {
  EXPECT_THROW(PidPathController({}, {}, 0.0), std::invalid_argument);
  EXPECT_THROW(PidPathController({}, {}, 1.5), std::invalid_argument);
}

}  // namespace
}  // namespace twintilt::control
