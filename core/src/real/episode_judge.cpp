#include "twintilt/real/episode_judge.hpp"

#include <cmath>
#include <stdexcept>

namespace twintilt::real {

const char* OutcomeName(EpisodeOutcome o) noexcept {
  switch (o) {
    case EpisodeOutcome::kRunning:
      return "running";
    case EpisodeOutcome::kSuccess:
      return "success";
    case EpisodeOutcome::kSuccessLost:
      return "success_lost";
    case EpisodeOutcome::kLost:
      return "lost";
    case EpisodeOutcome::kTimeout:
      return "timeout";
  }
  return "?";
}

EpisodeJudge::EpisodeJudge(const EpisodeJudgeConfig& config) : config_(config) {
  const bool ok = config.exit_m.allFinite() && std::isfinite(config.success_radius_m) && config.success_radius_m > 0.0 &&
                  std::isfinite(config.dwell_sec) && config.dwell_sec >= 0.0 && std::isfinite(config.lost_exit_radius_m) &&
                  config.lost_exit_radius_m > 0.0 && std::isfinite(config.max_episode_sec) && config.max_episode_sec > 0.0;
  if (!ok) throw std::invalid_argument("EpisodeJudgeConfig: 반경·시간은 유한한 양수(dwell_sec는 0 이상)여야 합니다");
}

void EpisodeJudge::Reset(double start_sec) noexcept {
  start_sec_ = start_sec;
  has_measurement_ = false;
  inside_ = false;
  outcome_ = EpisodeOutcome::kRunning;
}

void EpisodeJudge::OnMeasurement(double t_sec, const Eigen::Vector2d& pos_m) noexcept {
  if (!std::isfinite(t_sec) || !pos_m.allFinite()) return;
  has_measurement_ = true;
  last_pos_m_ = pos_m;
  const bool inside = (pos_m - config_.exit_m).norm() <= config_.success_radius_m;
  if (inside && !inside_) inside_since_sec_ = t_sec;
  if (inside) last_inside_meas_sec_ = t_sec;
  inside_ = inside;
}

EpisodeOutcome EpisodeJudge::Check(double now_sec, bool tracking) noexcept {
  if (outcome_ != EpisodeOutcome::kRunning) return outcome_;
  // 머문 시간은 원 안에서 잰 측정 사이의 시간이다 (측정이 끊겨 예측만 남은 시간은 세지 않는다)
  if (inside_ && last_inside_meas_sec_ - inside_since_sec_ >= config_.dwell_sec) {
    outcome_ = EpisodeOutcome::kSuccess;
  } else if (!tracking) {
    const bool near_exit = has_measurement_ && (last_pos_m_ - config_.exit_m).norm() <= config_.lost_exit_radius_m;
    outcome_ = near_exit ? EpisodeOutcome::kSuccessLost : EpisodeOutcome::kLost;
  } else if (now_sec - start_sec_ >= config_.max_episode_sec) {
    outcome_ = EpisodeOutcome::kTimeout;
  }
  return outcome_;
}

std::optional<Eigen::Vector2d> EpisodeJudge::last_measurement() const noexcept {
  if (!has_measurement_) return std::nullopt;
  return last_pos_m_;
}

double EpisodeJudge::dwell_so_far() const noexcept {
  return inside_ ? last_inside_meas_sec_ - inside_since_sec_ : 0.0;
}

}  // namespace twintilt::real
