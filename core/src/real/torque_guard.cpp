#include "twintilt/real/torque_guard.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace twintilt::real {

TorqueGuard::TorqueGuard(const TorqueGuardConfig& config) : config_(config) {
  const bool limits_ok = std::all_of(config.limit.begin(), config.limit.end(), [](double v) { return std::isfinite(v) && v > 0.0; });
  if (!limits_ok) throw std::invalid_argument("TorqueGuardConfig: 토크 한계는 유한한 양수여야 합니다");
  if (!(std::isfinite(config.hold_sec) && config.hold_sec >= 0.0)) throw std::invalid_argument("TorqueGuardConfig: hold_sec는 0 이상");
}

void TorqueGuard::Reset() noexcept {
  over_since_sec_ = {};
  peak_ratio_ = 0.0;
}

std::optional<TorqueTrip> TorqueGuard::Check(double now_sec, const Torques& command, const Torques& measured) noexcept {
  std::optional<TorqueTrip> trip;
  for (int a = 0; a < 2; ++a) {
    for (int k = 0; k < 6; ++k) {
      const double diff = std::abs(command[a][k] - measured[a][k]);
      const double limit = config_.limit[k];
      if (std::isfinite(diff)) peak_ratio_ = std::max(peak_ratio_, diff / limit);
      std::optional<double>& since = over_since_sec_[a][k];
      if (diff <= limit) {  // NaN이면 거짓이라 넘은 것으로 센다
        since.reset();
        continue;
      }
      if (!since) since = now_sec;
      // 1e-9: 8 ms씩 더한 시각의 반올림 오차로 한 주기 늦지 않게
      if (!trip && now_sec - *since >= config_.hold_sec - 1e-9) trip = TorqueTrip{a, k, diff, limit};
    }
  }
  return trip;
}

}  // namespace twintilt::real
