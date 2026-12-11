#include "twintilt/obs/obs_builder.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace twintilt::obs {
namespace {

bool IsPositiveFinite(double value) { return std::isfinite(value) && value > 0.0; }

float ClipUnit(double value) { return static_cast<float>(std::clamp(value, -1.0, 1.0)); }

}  // namespace

void ValidateObsConfig(const ObsConfig& config) {
  const std::pair<const char*, double> values[] = {
      {"board_size_m.x", config.board_size_m.x()},
      {"board_size_m.y", config.board_size_m.y()},
      {"ball_vel_scale_mps", config.ball_vel_scale_mps},
      {"max_tilt_rad", config.max_tilt_rad},
      {"tilt_rate_scale_rad_per_sec", config.tilt_rate_scale_rad_per_sec},
      {"control_period_sec", config.control_period_sec},
  };
  for (const auto& [name, value] : values) {
    if (!IsPositiveFinite(value)) {
      throw std::invalid_argument(std::string("ObsConfig.") + name +
                                  "는 유한한 양수여야 합니다: " + std::to_string(value));
    }
  }
}

ObsBuilder::ObsBuilder(const ObsConfig& config, std::shared_ptr<const sim::PathQuery> path_query)
    : config_(config), path_query_(std::move(path_query)) {
  ValidateObsConfig(config_);
  if (!path_query_) {
    throw std::invalid_argument("ObsBuilder: path_query가 비어 있습니다");
  }
  if (!IsPositiveFinite(path_query_->MaxPathDistM())) {
    throw std::invalid_argument("ObsBuilder: 거리맵의 d_max가 유한한 양수가 아닙니다");
  }
}

void ObsBuilder::Reset() noexcept { has_prev_ = false; }

std::optional<Observation> ObsBuilder::Build(const Eigen::Vector2d& ball_pos_m,
                                             const Eigen::Vector2d& tilt_rad) noexcept {
  if (!ball_pos_m.allFinite() || !tilt_rad.allFinite()) {
    return std::nullopt;
  }
  const sim::PathInfo path = path_query_->Query(ball_pos_m);
  if (!std::isfinite(path.path_dist_m) || !path.waypoint_dir.allFinite()) {
    return std::nullopt;
  }

  // 시뮬레이션과 실제 모두 위치 차분으로 속도를 구한다 (obs_spec 3.1절: MuJoCo qvel·자이로를 쓰지
  // 않음)
  Eigen::Vector2d ball_vel_mps = Eigen::Vector2d::Zero();
  Eigen::Vector2d tilt_rate_rad_per_sec = Eigen::Vector2d::Zero();
  if (has_prev_) {
    ball_vel_mps = (ball_pos_m - prev_ball_pos_m_) / config_.control_period_sec;
    tilt_rate_rad_per_sec = (tilt_rad - prev_tilt_rad_) / config_.control_period_sec;
  }

  const Eigen::Vector2d half_size_m = config_.board_size_m / 2.0;
  Observation obs{};
  for (int axis = 0; axis < 2; ++axis) {
    obs[kBallPosIndex + axis] = static_cast<float>(ball_pos_m[axis] / half_size_m[axis]);
    obs[kBallVelIndex + axis] = ClipUnit(ball_vel_mps[axis] / config_.ball_vel_scale_mps);
    obs[kTiltIndex + axis] = static_cast<float>(tilt_rad[axis] / config_.max_tilt_rad);
    obs[kTiltRateIndex + axis] =
        ClipUnit(tilt_rate_rad_per_sec[axis] / config_.tilt_rate_scale_rad_per_sec);
    obs[kWaypointDirIndex + axis] = static_cast<float>(path.waypoint_dir[axis]);
  }
  obs[kPathDistIndex] = static_cast<float>(path.path_dist_m / path_query_->MaxPathDistM());

  prev_ball_pos_m_ = ball_pos_m;
  prev_tilt_rad_ = tilt_rad;
  has_prev_ = true;
  return obs;
}

}  // namespace twintilt::obs
