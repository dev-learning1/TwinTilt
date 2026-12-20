#include "twintilt/vision/ball_kalman.hpp"

#include <Eigen/LU>
#include <cmath>
#include <stdexcept>
#include <string>

namespace twintilt::vision {

namespace {

bool IsPositiveFinite(double v) { return std::isfinite(v) && v > 0.0; }

}  // namespace

void ValidateBallKalmanConfig(const BallKalmanConfig& config) {
  const struct {
    const char* name;
    double value;
  } positives[] = {
      {"meas_noise_m", config.meas_noise_m},
      {"accel_noise_mps2", config.accel_noise_mps2},
      {"init_vel_std_mps", config.init_vel_std_mps},
      {"gate_base_m", config.gate_base_m},
      {"max_speed_mps", config.max_speed_mps},
      {"lost_timeout_sec", config.lost_timeout_sec},
  };
  for (const auto& item : positives) {
    if (!IsPositiveFinite(item.value)) {
      throw std::invalid_argument(std::string("BallKalmanConfig.") + item.name +
                                  "는 유한한 양수여야 합니다: " + std::to_string(item.value));
    }
  }
  if (config.max_consecutive_rejects < 1) {
    throw std::invalid_argument("BallKalmanConfig.max_consecutive_rejects는 1 이상이어야 합니다: " +
                                std::to_string(config.max_consecutive_rejects));
  }
}

BallKalman::BallKalman(const BallKalmanConfig& config) : config_(config) {
  ValidateBallKalmanConfig(config_);
}

void BallKalman::Reset() noexcept {
  has_track_ = false;
  consecutive_rejects_ = 0;
}

void BallKalman::Start(double t_sec, const Eigen::Vector2d& pos_m) noexcept {
  const double r = config_.meas_noise_m * config_.meas_noise_m;
  const double v = config_.init_vel_std_mps * config_.init_vel_std_mps;
  x_ << pos_m, 0.0, 0.0;
  p_.setZero();
  p_.diagonal() << r, r, v, v;
  t_sec_ = t_sec;
  has_track_ = true;
  consecutive_rejects_ = 0;
}

void BallKalman::Predict(double dt, Vector4d& x, Matrix4d& p) const noexcept {
  // 등속 모델 x' = F x, 가속도를 구간마다 일정한 백색 노이즈로 본다:
  // Q = σa² G Gᵀ, G = [dt²/2, dt]ᵀ (축마다)
  Matrix4d f = Matrix4d::Identity();
  f(0, 2) = dt;
  f(1, 3) = dt;
  x = f * x;

  const double a2 = config_.accel_noise_mps2 * config_.accel_noise_mps2;
  const double dt2 = dt * dt;
  const double q_pp = a2 * dt2 * dt2 / 4.0;
  const double q_pv = a2 * dt2 * dt / 2.0;
  const double q_vv = a2 * dt2;
  Matrix4d q = Matrix4d::Zero();
  q(0, 0) = q(1, 1) = q_pp;
  q(0, 2) = q(2, 0) = q(1, 3) = q(3, 1) = q_pv;
  q(2, 2) = q(3, 3) = q_vv;
  p = f * p * f.transpose() + q;
}

UpdateResult BallKalman::Update(double t_sec, const Eigen::Vector2d& pos_m) noexcept {
  if (!std::isfinite(t_sec) || !pos_m.allFinite()) {
    return UpdateResult::kInvalid;
  }
  if (!has_track_ || t_sec - t_sec_ > config_.lost_timeout_sec) {
    // 추적이 없거나 놓친 뒤라면 이 측정으로 새로 시작한다
    Start(t_sec, pos_m);
    return UpdateResult::kInitialized;
  }
  const double dt = t_sec - t_sec_;
  if (dt <= 0.0) {
    return UpdateResult::kStale;
  }

  Vector4d x = x_;
  Matrix4d p = p_;
  Predict(dt, x, p);

  const Eigen::Vector2d innovation = pos_m - x.head<2>();
  const double gate_m = config_.gate_base_m + config_.max_speed_mps * dt;
  if (innovation.norm() > gate_m) {
    ++consecutive_rejects_;
    if (consecutive_rejects_ >= config_.max_consecutive_rejects) {
      // 계속 멀다면 잘못 검출이 아니라 추적이 틀린 것이다
      Start(t_sec, pos_m);
      return UpdateResult::kInitialized;
    }
    return UpdateResult::kRejected;
  }

  // 측정 H = [I 0], R = σ² I
  const double r = config_.meas_noise_m * config_.meas_noise_m;
  const Eigen::Matrix2d s = p.topLeftCorner<2, 2>() + r * Eigen::Matrix2d::Identity();
  const Eigen::Matrix<double, 4, 2> k = p.leftCols<2>() * s.inverse();
  x += k * innovation;
  // Joseph 형태 대신 대칭을 맞춰 수치 오차가 쌓이지 않게 한다
  Matrix4d i_kh = Matrix4d::Identity();
  i_kh.leftCols<2>() -= k;
  p = i_kh * p;
  p = 0.5 * (p + p.transpose());

  x_ = x;
  p_ = p;
  t_sec_ = t_sec;
  consecutive_rejects_ = 0;
  return UpdateResult::kAccepted;
}

std::optional<BallEstimate> BallKalman::Estimate(double t_sec) const noexcept {
  if (!has_track_ || !std::isfinite(t_sec)) {
    return std::nullopt;
  }
  const double since = t_sec - t_sec_;
  if (since > config_.lost_timeout_sec) {
    return std::nullopt;
  }
  Vector4d x = x_;
  Matrix4d p = p_;
  // 제어 루프 시각이 마지막 프레임 시각보다 조금 이를 수도 있다. 그때는 예측하지 않고 그대로 쓴다
  if (since > 0.0) {
    Predict(since, x, p);
  }
  BallEstimate estimate;
  estimate.pos_m = x.head<2>();
  estimate.vel_mps = x.tail<2>();
  estimate.pos_std_m = std::sqrt(0.5 * (p(0, 0) + p(1, 1)));
  estimate.since_measurement_sec = since;
  return estimate;
}

}  // namespace twintilt::vision
