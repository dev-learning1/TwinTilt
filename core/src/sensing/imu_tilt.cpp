#include "twintilt/sensing/imu_tilt.hpp"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "twintilt/check.hpp"

namespace twintilt::sensing {

namespace {

constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;

// 가속도에서 구한 센서 규약의 각도 [°]
double AccelPitchDeg(double ax, double az) { return std::atan2(-ax, az) * kRadToDeg; }
double AccelRollDeg(double ay, double az) { return std::atan2(ay, az) * kRadToDeg; }

}  // namespace

std::optional<ImuSample> ParseImuLine(std::string_view line) {
  const std::string text(line);
  double v[11];
  const char* cursor = text.c_str();
  for (int i = 0; i < 11; ++i) {
    char* end = nullptr;
    errno = 0;
    v[i] = std::strtod(cursor, &end);
    if (end == cursor || errno != 0 || !std::isfinite(v[i])) return std::nullopt;
    cursor = end;
  }
  while (*cursor == ' ' || *cursor == '\t' || *cursor == '\r' || *cursor == '\n') ++cursor;
  if (*cursor != '\0') return std::nullopt;  // 필드가 11개보다 많다
  if (v[0] < 0.0 || v[0] > 4294967295.0 || v[10] < 0.0 || v[10] > 4294967295.0) return std::nullopt;

  ImuSample s;
  s.board_us = static_cast<uint32_t>(v[0]);
  s.board_roll_deg = v[1] / 100.0;
  s.board_pitch_deg = v[2] / 100.0;
  s.board_yaw_deg = v[3] / 100.0;
  s.ax = static_cast<int32_t>(v[4]);
  s.ay = static_cast<int32_t>(v[5]);
  s.az = static_cast<int32_t>(v[6]);
  s.gx = static_cast<int32_t>(v[7]);
  s.gy = static_cast<int32_t>(v[8]);
  s.gz = static_cast<int32_t>(v[9]);
  s.max_gap_us = static_cast<uint32_t>(v[10]);
  return s;
}

void ValidateImuTiltConfig(const ImuTiltConfig& config) {
  RequirePositiveFinite("tau_sec", config.tau_sec);
  RequirePositiveFinite("gyro_lsb_per_dps", config.gyro_lsb_per_dps);
  RequirePositiveFinite("max_dt_sec", config.max_dt_sec);
  if (config.min_calibration_samples < 1) {
    throw std::invalid_argument("min_calibration_samples는 1 이상이어야 합니다");
  }
}

ImuTiltFilter::ImuTiltFilter(const ImuTiltConfig& config) : config_(config) { ValidateImuTiltConfig(config_); }

void ImuTiltFilter::BeginCalibration() {
  calibrating_ = true;
  calibrated_ = false;
  has_state_ = false;
  sum_ax_ = sum_ay_ = sum_az_ = sum_gx_ = sum_gy_ = 0.0;
  n_calibration_ = 0;
}

void ImuTiltFilter::EndCalibration() {
  if (!calibrating_) throw std::logic_error("BeginCalibration 없이 EndCalibration을 불렀습니다");
  calibrating_ = false;
  if (n_calibration_ < config_.min_calibration_samples) {
    throw std::runtime_error("IMU 영점 샘플이 모자랍니다: " + std::to_string(n_calibration_) + "개 (최소 " +
                             std::to_string(config_.min_calibration_samples) + "개)");
  }
  const double n = n_calibration_;
  gyro_bias_x_dps_ = sum_gx_ / n / config_.gyro_lsb_per_dps;
  gyro_bias_y_dps_ = sum_gy_ / n / config_.gyro_lsb_per_dps;
  zero_pitch_deg_ = AccelPitchDeg(sum_ax_ / n, sum_az_ / n);
  zero_roll_deg_ = AccelRollDeg(sum_ay_ / n, sum_az_ / n);
  pitch_deg_ = zero_pitch_deg_;
  roll_deg_ = zero_roll_deg_;
  calibrated_ = true;
  has_state_ = false;
}

void ImuTiltFilter::Update(const ImuSample& s) {
  if (calibrating_) {
    sum_ax_ += s.ax;
    sum_ay_ += s.ay;
    sum_az_ += s.az;
    sum_gx_ += s.gx;
    sum_gy_ += s.gy;
    ++n_calibration_;
    return;
  }
  if (!calibrated_) return;

  const double acc_pitch = AccelPitchDeg(s.ax, s.az);
  const double acc_roll = AccelRollDeg(s.ay, s.az);
  // 보드 시계의 차이. 32비트 한 바퀴 돌아도 부호 없는 뺄셈으로 맞는다
  const double dt = static_cast<double>(static_cast<uint32_t>(s.board_us - last_us_)) * 1e-6;
  if (has_state_ && dt > 0.0 && dt <= config_.max_dt_sec) {
    const double a = config_.tau_sec / (config_.tau_sec + dt);
    const double gy_dps = s.gy / config_.gyro_lsb_per_dps - gyro_bias_y_dps_;
    const double gx_dps = s.gx / config_.gyro_lsb_per_dps - gyro_bias_x_dps_;
    pitch_deg_ = a * (pitch_deg_ + gy_dps * dt) + (1.0 - a) * acc_pitch;
    roll_deg_ = a * (roll_deg_ + gx_dps * dt) + (1.0 - a) * acc_roll;
  } else if (!has_state_ || dt > config_.max_dt_sec) {
    // 첫 샘플이거나 오래 끊겼다: 가속도로 다시 시작한다
    pitch_deg_ = acc_pitch;
    roll_deg_ = acc_roll;
  }
  // dt == 0 (같은 줄을 다시 받음)이면 상태를 바꾸지 않는다
  last_us_ = s.board_us;
  has_state_ = true;
}

std::optional<PlateTilt> ImuTiltFilter::Tilt() const noexcept {
  if (!calibrated_) return std::nullopt;
  PlateTilt t;
  t.pitch_deg = pitch_deg_ - zero_pitch_deg_;
  t.roll_deg = -(roll_deg_ - zero_roll_deg_);
  return t;
}

}  // namespace twintilt::sensing
