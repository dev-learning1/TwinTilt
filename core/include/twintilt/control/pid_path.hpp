#pragma once

#include <Eigen/Core>

#include "twintilt/control/tilt_action.hpp"
#include "twintilt/obs/obs_builder.hpp"

namespace twintilt::control {

// PID 경로 추종 (RL 정책과 비교하는 기준선). 정책과 같은 관측 11차원을 받아 같은 행동 4차원을 낸다.
// 경유점 방향으로 가는 목표 속도를 두고, 속도 오차에 PI를 걸어 목표 기울기를 정한다 (pitch → +X, roll → +Y).
// 게인은 12.26에 시뮬레이션(랜덤화 켬, 행동 크기 0.45)에서 무작위 탐색으로 정한 값이다.
// speed와 slow_dist는 관측의 정규화된 단위(속도, 경로 거리)다
struct PidPathConfig {
  double speed = 0.122515;      // 목표 속도
  double kp = 0.145824;
  double ki = 1.350765;
  double alpha = 0.176516;      // 속도 저역 통과 계수 (0, 1]
  double tilt_max_deg = 1.932345;
  double slow = 0.298835;       // 출구 근처에서 목표 속도에 곱하는 값
  double slow_dist = 0.023045;  // 이 경로 거리보다 가까우면 감속
  double period_sec = 0.05;     // Act를 부르는 주기
};

class PidPathController {
 public:
  // action_scale은 행동에 곱해 쓰는 크기 (run_real --action-scale). 목표 기울기가 이 크기로 따라가므로,
  // 내는 행동은 1 ↔ action_scale × 1°다. (0, 1] 밖이거나 설정이 잘못되면 std::invalid_argument
  PidPathController(const PidPathConfig& config, const TiltActionConfig& action, double action_scale);

  void Reset() noexcept;  // 에피소드마다 처음에 부른다
  TiltAction Act(const obs::Observation& observation) noexcept;

 private:
  PidPathConfig config_;
  double step_rad_;  // 행동 1이 한 스텝에 바꾸는 기울기
  Eigen::Vector2d integral_ = Eigen::Vector2d::Zero();
  Eigen::Vector2d velocity_ = Eigen::Vector2d::Zero();
  Eigen::Vector2d target_ = Eigen::Vector2d::Zero();
};

}  // namespace twintilt::control
