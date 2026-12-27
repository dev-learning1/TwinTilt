#include "twintilt/control/pid_path.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace twintilt::control {

PidPathController::PidPathController(const PidPathConfig& config, const TiltActionConfig& action, double action_scale)
    : config_(config), step_rad_(action.max_step_tilt_rad) {
  if (!(action_scale > 0.0 && action_scale <= 1.0)) throw std::invalid_argument("PidPathController: action_scale은 (0, 1]");
  if (!(step_rad_ > 0.0 && config.tilt_max_deg > 0.0 && config.period_sec > 0.0 && config.alpha > 0.0 && config.alpha <= 1.0)) {
    throw std::invalid_argument("PidPathController: 설정값이 잘못됐습니다");
  }
  step_rad_ *= action_scale;
}

void PidPathController::Reset() noexcept {
  integral_.setZero();
  velocity_.setZero();
  target_.setZero();
}

TiltAction PidPathController::Act(const obs::Observation& observation) noexcept {
  const Eigen::Vector2d velocity(observation[obs::kBallVelIndex], observation[obs::kBallVelIndex + 1]);
  const Eigen::Vector2d direction(observation[obs::kWaypointDirIndex], observation[obs::kWaypointDirIndex + 1]);
  const double dist = observation[obs::kPathDistIndex];
  velocity_ += config_.alpha * (velocity - velocity_);
  const double speed = config_.speed * (dist < config_.slow_dist ? config_.slow : 1.0);
  const Eigen::Vector2d error = speed * direction - velocity_;
  const double limit = DegToRad(config_.tilt_max_deg);
  Eigen::Vector2d delta;
  for (int k = 0; k < 2; ++k) {
    integral_[k] = std::clamp(integral_[k] + config_.ki * error[k] * config_.period_sec, -limit, limit);
    const double want = std::clamp(config_.kp * error[k] + integral_[k], -limit, limit);
    delta[k] = std::clamp((want - target_[k]) / step_rad_, -1.0, 1.0);
    target_[k] += delta[k] * step_rad_;
  }
  // (arm_l 높이, arm_l 손목, arm_r 높이, arm_r 손목): 앞의 둘이 (Δpitch, Δroll)이 된다
  return {delta[0], delta[1], -delta[0], delta[1]};
}

}  // namespace twintilt::control
