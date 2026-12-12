#include "twintilt/control/tilt_action.hpp"

#include <cmath>

#include "twintilt/check.hpp"

namespace twintilt::control {

void ValidateTiltActionConfig(const TiltActionConfig& config) {
  RequirePositiveFinite("TiltActionConfig.max_step_tilt_rad", config.max_step_tilt_rad);
  RequirePositiveFinite("TiltActionConfig.max_tilt_rad", config.max_tilt_rad);
  RequirePositiveFinite("TiltActionConfig.handle_span_m", config.handle_span_m);
}

std::optional<HandleDelta> HandleDeltaFromAction(const TiltAction& action,
                                                 const TiltActionConfig& config) noexcept {
  if (!action.allFinite()) {
    return std::nullopt;
  }
  const TiltAction a = action.cwiseMax(-1.0).cwiseMin(1.0);
  // Δh_i = a_i_높이 × (L/2)·sin(1°), Δφ_i = a_i_손목 × 1° (obs_spec 4절)
  const double height_scale_m = 0.5 * config.handle_span_m * std::sin(config.max_step_tilt_rad);
  HandleDelta delta;
  delta.height_m = Eigen::Vector2d(a[0], a[2]) * height_scale_m;
  delta.wrist_rad = Eigen::Vector2d(a[1], a[3]) * config.max_step_tilt_rad;
  return delta;
}

std::optional<Eigen::Vector2d> DeltaTiltFromAction(const TiltAction& action,
                                                   const TiltActionConfig& config) noexcept {
  const std::optional<HandleDelta> handle = HandleDeltaFromAction(action, config);
  if (!handle) {
    return std::nullopt;
  }
  // Δθx = (Δh_l − Δh_r) / L: 왼쪽이 올라가고 오른쪽이 내려가면 + (pitch)
  // Δθy = (Δφ_l + Δφ_r) / 2: 두 손목이 같은 방향으로 돌면 + (roll)
  const double pitch_rad = (handle->height_m[0] - handle->height_m[1]) / config.handle_span_m;
  const double roll_rad = 0.5 * (handle->wrist_rad[0] + handle->wrist_rad[1]);
  return Eigen::Vector2d(pitch_rad, roll_rad);
}

std::optional<Eigen::Vector2d> AccumulateTiltTarget(const Eigen::Vector2d& target_rad,
                                                    const Eigen::Vector2d& delta_rad,
                                                    const TiltActionConfig& config) noexcept {
  if (!target_rad.allFinite() || !delta_rad.allFinite()) {
    return std::nullopt;
  }
  const double limit = config.max_tilt_rad;
  return Eigen::Vector2d((target_rad + delta_rad).cwiseMax(-limit).cwiseMin(limit));
}

}  // namespace twintilt::control
