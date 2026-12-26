#pragma once

#include <optional>

#include "twintilt/real/live_message.hpp"
#include "twintilt/vision/ball_kalman.hpp"

namespace tilt_speed {

// 카메라 추정을 라이브 트윈의 공으로 바꾼다. 마지막 측정이 kMaxAgeSec보다 오래됐으면 비운다:
// 추정은 공을 놓친 뒤에도 0.5초 동안 마지막 속도로 나아가서, 그대로 그리면 출구로 빠진 공이 벽을 넘어간다 (12.26)
inline std::optional<twintilt::real::LiveBall> ToLiveBall(const std::optional<twintilt::vision::BallEstimate>& ball) {
  constexpr double kMaxAgeSec = 0.1;
  if (!ball || ball->since_measurement_sec > kMaxAgeSec) return std::nullopt;
  return twintilt::real::LiveBall{ball->pos_m.x() * 1000.0, ball->pos_m.y() * 1000.0, ball->vel_mps.x() * 1000.0, ball->vel_mps.y() * 1000.0};
}

}  // namespace tilt_speed
