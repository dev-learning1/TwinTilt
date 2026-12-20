#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "twintilt/sensing/imu_tilt.hpp"

using twintilt::sensing::ImuSample;
using twintilt::sensing::ImuTiltConfig;
using twintilt::sensing::ImuTiltFilter;
using twintilt::sensing::ParseImuLine;
using twintilt::sensing::PlateTilt;

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kLsbPerG = 16384.0;
constexpr double kLsbPerDps = 16.384;
constexpr double kDt = 0.01;  // 100 Hz

// 센서 규약의 pitch(atan2(-ax, az))와 roll(atan2(ay, az)) [°]에 해당하는 샘플을 만든다
ImuSample MakeSample(uint32_t board_us, double sensor_pitch_deg, double sensor_roll_deg, double pitch_rate_dps = 0.0,
                     double roll_rate_dps = 0.0) {
  ImuSample s;
  s.board_us = board_us;
  const double p = sensor_pitch_deg * kPi / 180.0;
  const double r = sensor_roll_deg * kPi / 180.0;
  s.ax = static_cast<int32_t>(std::lround(-kLsbPerG * std::sin(p)));
  s.ay = static_cast<int32_t>(std::lround(kLsbPerG * std::sin(r)));
  s.az = static_cast<int32_t>(std::lround(kLsbPerG * std::cos(p) * std::cos(r)));
  s.gy = static_cast<int32_t>(std::lround(pitch_rate_dps * kLsbPerDps));
  s.gx = static_cast<int32_t>(std::lround(roll_rate_dps * kLsbPerDps));
  return s;
}

ImuTiltFilter Calibrated(double sensor_pitch0 = 0.0, double sensor_roll0 = 0.0, double gyro_bias_dps = 0.0) {
  ImuTiltFilter f;
  f.BeginCalibration();
  for (int i = 0; i < 100; ++i) {
    f.Update(MakeSample(static_cast<uint32_t>(i * 10000), sensor_pitch0, sensor_roll0, gyro_bias_dps, gyro_bias_dps));
  }
  f.EndCalibration();
  return f;
}

}  // namespace

TEST(ParseImuLine, ReadsAWellFormedLine) {
  const auto s = ParseImuLine("123456\t-212\t-294\t353\t868\t-627\t16890\t-3\t10\t4\t5001\r");
  ASSERT_TRUE(s.has_value());
  EXPECT_EQ(s->board_us, 123456u);
  EXPECT_DOUBLE_EQ(s->board_roll_deg, -2.12);
  EXPECT_DOUBLE_EQ(s->board_pitch_deg, -2.94);
  EXPECT_DOUBLE_EQ(s->board_yaw_deg, 3.53);
  EXPECT_EQ(s->ax, 868);
  EXPECT_EQ(s->ay, -627);
  EXPECT_EQ(s->az, 16890);
  EXPECT_EQ(s->gx, -3);
  EXPECT_EQ(s->gy, 10);
  EXPECT_EQ(s->gz, 4);
  EXPECT_EQ(s->max_gap_us, 5001u);
}

TEST(ParseImuLine, RejectsBrokenLines) {
  EXPECT_FALSE(ParseImuLine("").has_value());
  EXPECT_FALSE(ParseImuLine("12\t3\t4").has_value());                               // 잘린 줄
  EXPECT_FALSE(ParseImuLine("1\t2\t3\t4\t5\t6\t7\t8\t9\t10").has_value());          // 필드 10개
  EXPECT_FALSE(ParseImuLine("1\t2\t3\t4\t5\t6\t7\t8\t9\t10\t11\t12").has_value());  // 필드 12개
  EXPECT_FALSE(ParseImuLine("1\t2\tabc\t4\t5\t6\t7\t8\t9\t10\t11").has_value());    // 숫자가 아님
  EXPECT_FALSE(ParseImuLine("1\t2\tnan\t4\t5\t6\t7\t8\t9\t10\t11").has_value());    // NaN
  EXPECT_FALSE(ParseImuLine("-5\t2\t3\t4\t5\t6\t7\t8\t9\t10\t11").has_value());     // 시각은 음수가 될 수 없다
}

TEST(ImuTiltConfig, RejectsBadValues) {
  ImuTiltConfig c;
  c.tau_sec = 0.0;
  EXPECT_THROW(ImuTiltFilter{c}, std::invalid_argument);
  c = {};
  c.gyro_lsb_per_dps = std::nan("");
  EXPECT_THROW(ImuTiltFilter{c}, std::invalid_argument);
  c = {};
  c.min_calibration_samples = 0;
  EXPECT_THROW(ImuTiltFilter{c}, std::invalid_argument);
  // 표본이 1개면 앞뒤 절반 비교가 0÷0(NaN)이 되어 정지 검사를 조용히 통과하므로 받지 않는다
  c = {};
  c.min_calibration_samples = 1;
  EXPECT_THROW(ImuTiltFilter{c}, std::invalid_argument);
  c.min_calibration_samples = 2;
  EXPECT_NO_THROW(ImuTiltFilter{c});
}

TEST(ImuTiltFilter, HasNoTiltBeforeCalibration) {
  ImuTiltFilter f;
  f.Update(MakeSample(0, 1.0, 1.0));
  EXPECT_FALSE(f.Calibrated());
  EXPECT_FALSE(f.Tilt().has_value());
}

TEST(ImuTiltFilter, IsZeroRightAfterCalibration) {
  // 영점 직후, 첫 샘플이 오기 전에도 값이 있다 (제어 루프가 첫 주기에 읽어도 된다)
  const ImuTiltFilter f = Calibrated(-2.0, 1.0);
  const auto t = f.Tilt();
  ASSERT_TRUE(t.has_value());
  EXPECT_DOUBLE_EQ(t->pitch_deg, 0.0);
  EXPECT_DOUBLE_EQ(t->roll_deg, 0.0);
}

TEST(ImuTiltFilter, CalibrationNeedsEnoughSamples) {
  ImuTiltFilter f;
  EXPECT_THROW(f.EndCalibration(), std::logic_error);
  f.BeginCalibration();
  for (int i = 0; i < 10; ++i) f.Update(MakeSample(static_cast<uint32_t>(i * 10000), 0.0, 0.0));
  EXPECT_THROW(f.EndCalibration(), std::runtime_error);
  EXPECT_FALSE(f.Calibrated());
}

TEST(ImuTiltFilter, CalibrationRejectsAMovingBoard) {
  // 영점 구간에 판이 흔들리면(자이로가 ±3 dps로 오감) 영점을 만들지 않는다
  ImuTiltFilter f;
  f.BeginCalibration();
  for (int i = 0; i < 200; ++i) {
    const double rate = (i % 2 == 0) ? 3.0 : -3.0;
    f.Update(MakeSample(static_cast<uint32_t>(i * 10000), 0.0, 0.0, rate, rate));
  }
  EXPECT_THROW(f.EndCalibration(), std::runtime_error);
  EXPECT_FALSE(f.Calibrated());
  EXPECT_FALSE(f.Tilt().has_value());
}

TEST(ImuTiltFilter, CalibrationRejectsABoardStillSettling) {
  // 판이 천천히 한쪽으로 기우는 중이면(2초 동안 0.5°) 자이로는 조용해도 영점으로 쓰지 않는다
  ImuTiltFilter f;
  f.BeginCalibration();
  for (int i = 0; i < 200; ++i) f.Update(MakeSample(static_cast<uint32_t>(i * 10000), 0.5 * i / 200.0, 0.0));
  EXPECT_THROW(f.EndCalibration(), std::runtime_error);
  EXPECT_FALSE(f.Calibrated());
}

TEST(ImuTiltFilter, CalibrationAcceptsRealisticSensorNoise) {
  // 12.20 정지 상태 실측 수준의 잡음(가속도 각도 0.1°, 자이로 1.5 LSB)과 편향이 있어도 통과한다
  ImuTiltFilter f;
  f.BeginCalibration();
  unsigned state = 12345;
  const auto noise = [&state]() {  // -1..1 균일, 고정 시드
    state = state * 1664525u + 1013904223u;
    return (static_cast<double>(state >> 8) / static_cast<double>(1u << 24)) * 2.0 - 1.0;
  };
  for (int i = 0; i < 200; ++i) {
    ImuSample s = MakeSample(static_cast<uint32_t>(i * 10000), -2.1 + 0.17 * noise(), 0.7 + 0.17 * noise());
    s.gx += static_cast<int32_t>(std::lround(2.6 * noise())) - 2;  // 편향 -2 LSB
    s.gy += static_cast<int32_t>(std::lround(2.6 * noise())) + 15;
    f.Update(s);
  }
  EXPECT_NO_THROW(f.EndCalibration());
  EXPECT_TRUE(f.Calibrated());
}

TEST(ImuTiltConfig, RejectsBadCalibrationLimits) {
  ImuTiltConfig c;
  c.max_calibration_gyro_std_dps = 0.0;
  EXPECT_THROW(twintilt::sensing::ValidateImuTiltConfig(c), std::invalid_argument);
  c = ImuTiltConfig{};
  c.max_calibration_drift_deg = -1.0;
  EXPECT_THROW(twintilt::sensing::ValidateImuTiltConfig(c), std::invalid_argument);
}

TEST(ImuTiltFilter, RestingAtAnOffsetReadsZero) {
  // 판이 수평이 아니어도(센서가 비스듬히 붙어도) 영점을 잰 자세가 기울기 0이다
  ImuTiltFilter f = Calibrated(-2.1, 0.5);
  for (int i = 0; i < 300; ++i) f.Update(MakeSample(static_cast<uint32_t>((100 + i) * 10000), -2.1, 0.5));
  const auto t = f.Tilt();
  ASSERT_TRUE(t.has_value());
  EXPECT_NEAR(t->pitch_deg, 0.0, 0.02);
  EXPECT_NEAR(t->roll_deg, 0.0, 0.02);
}

TEST(ImuTiltFilter, SignsFollowTheTiltCommandConvention) {
  // 센서 pitch(+)는 판 pitch(+), 센서 roll(+)는 판 roll(-) (12.19 실측)
  ImuTiltFilter f = Calibrated();
  for (int i = 0; i < 600; ++i) f.Update(MakeSample(static_cast<uint32_t>((100 + i) * 10000), 3.0, 2.0));
  const auto t = f.Tilt();
  ASSERT_TRUE(t.has_value());
  EXPECT_NEAR(t->pitch_deg, 3.0, 0.1);
  EXPECT_NEAR(t->roll_deg, -2.0, 0.1);
}

TEST(ImuTiltFilter, RemovesGyroBiasAfterCalibration) {
  // 정지 상태에서 자이로 편향 5 dps가 있어도 영점 뒤에는 흘러가지 않는다
  ImuTiltFilter f = Calibrated(0.0, 0.0, 5.0);
  for (int i = 0; i < 3000; ++i) f.Update(MakeSample(static_cast<uint32_t>((100 + i) * 10000), 0.0, 0.0, 5.0, 5.0));
  const auto t = f.Tilt();
  ASSERT_TRUE(t.has_value());
  EXPECT_NEAR(t->pitch_deg, 0.0, 0.05);
  EXPECT_NEAR(t->roll_deg, 0.0, 0.05);
}

TEST(ImuTiltFilter, BeatsAccelerometerOnlyWhileMoving) {
  // 판을 20°/s로 ±5° 흔들 때 3 Hz, 0.12 g의 가속도 외란(실제 움직임보다 센 값)이 가속도 각도를 약 7° 흔든다.
  // 필터는 자이로로 이를 걸러서 오차가 1° 안이고 가속도만 쓸 때의 1/8 이하여야 한다
  ImuTiltFilter f = Calibrated();
  double worst_filter = 0.0, worst_accel = 0.0;
  const double rate = 20.0;
  double theta = 0.0, dir = 1.0;
  uint32_t us = 100 * 10000;
  for (int i = 0; i < 1000; ++i) {
    theta += dir * rate * kDt;
    if (std::abs(theta) >= 5.0) dir = -dir;
    ImuSample s = MakeSample(us, theta, 0.0, dir * rate, 0.0);
    s.ax += static_cast<int32_t>(2000.0 * std::sin(2.0 * kPi * 3.0 * i * kDt));  // 3 Hz 외란
    f.Update(s);
    us += 10000;
    if (i > 300) {  // 필터가 자리를 잡은 뒤
      const double accel_pitch = std::atan2(-static_cast<double>(s.ax), static_cast<double>(s.az)) * 180.0 / kPi;
      worst_filter = std::max(worst_filter, std::abs(f.Tilt()->pitch_deg - theta));
      worst_accel = std::max(worst_accel, std::abs(accel_pitch - theta));
    }
  }
  EXPECT_GT(worst_accel, 3.0);  // 가속도만 쓰면 크게 틀린다 (시험이 의미 있는지 확인)
  EXPECT_LT(worst_filter, 1.0);
  EXPECT_LT(worst_filter, worst_accel / 8.0);
}

TEST(ImuTiltFilter, SurvivesTheBoardClockWrapping) {
  ImuTiltFilter f = Calibrated();
  uint32_t us = 4294967295u - 20000u;  // 곧 32비트 한 바퀴를 돈다
  double theta = 0.0;
  for (int i = 0; i < 200; ++i) {
    theta += 0.2;
    f.Update(MakeSample(us, theta, 0.0, 0.2 / kDt, 0.0));
    us += 10000u;  // 부호 없는 덧셈이라 넘쳐서 0 근처로 돌아간다
  }
  EXPECT_NEAR(f.Tilt()->pitch_deg, theta, 0.3);
}

TEST(ImuTiltFilter, RestartsFromAccelAfterALongGap) {
  ImuTiltFilter f = Calibrated();
  f.Update(MakeSample(100 * 10000, 0.0, 0.0));
  // 1초 끊긴 사이에 판이 4° 기울었다. 자이로를 1초 적분하지 않고 가속도로 다시 시작한다
  f.Update(MakeSample(100 * 10000 + 1000000, 4.0, 0.0, 0.0, 0.0));
  EXPECT_NEAR(f.Tilt()->pitch_deg, 4.0, 0.05);
}

TEST(ImuTiltFilter, IgnoresARepeatedLine) {
  ImuTiltFilter f = Calibrated();
  f.Update(MakeSample(100 * 10000, 1.0, 0.0));
  const double before = f.Tilt()->pitch_deg;
  f.Update(MakeSample(100 * 10000, 5.0, 0.0));  // 같은 보드 시각: 이미 반영한 줄
  EXPECT_DOUBLE_EQ(f.Tilt()->pitch_deg, before);
}
