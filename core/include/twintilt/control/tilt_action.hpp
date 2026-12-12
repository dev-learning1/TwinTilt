#pragma once

#include <Eigen/Core>
#include <optional>

namespace twintilt::control {

// 정책 행동 4차원 → 판 기울기 변화량 변환 설정 (docs/obs_spec.md 4절).
// 값은 configs/env.yaml의 action·max_tilt_deg에서 온다. 아래 기본값은 그 파일과 같게 둔다
// (CONVENTIONS.md 9.3절)
struct TiltActionConfig {
  // 한 스텝에 축마다 낼 수 있는 최대 기울기 변화 [rad]. 1°
  double max_step_tilt_rad = 1.0 * 3.14159265358979323846 / 180.0;
  // 누적 목표 기울기 한계 [rad]. ±15°
  double max_tilt_rad = 15.0 * 3.14159265358979323846 / 180.0;
  // 두 손잡이 중심 사이 거리 L [m]. Δθ에서는 약분되고, 손잡이 높이 변화(Δh)에만 쓴다
  double handle_span_m = 0.343;
};

// 설정값이 유한한 양수인지 확인한다. 아니면 std::invalid_argument를 던진다 (초기화 때만 부른다)
void ValidateTiltActionConfig(const TiltActionConfig& config);

// 정책 행동 4차원. 순서는 (arm_l 높이, arm_l 손목, arm_r 높이, arm_r 손목), 각 [-1, 1]
using TiltAction = Eigen::Vector4d;

// 각 손잡이의 변화량 (obs_spec 4절의 Δh_i, Δφ_i). 성분 순서는 (arm_l, arm_r)
struct HandleDelta {
  Eigen::Vector2d height_m = Eigen::Vector2d::Zero();   // 손잡이 높이 변화 [m]
  Eigen::Vector2d wrist_rad = Eigen::Vector2d::Zero();  // 손목 회전 변화 [rad]
};

// 행동을 손잡이 변화량으로 바꾼다. 행동은 성분마다 [-1, 1]로 자른다.
// 행동에 NaN·inf가 있으면 std::nullopt. 메모리 할당과 예외 없이 끝난다
std::optional<HandleDelta> HandleDeltaFromAction(const TiltAction& action,
                                                 const TiltActionConfig& config) noexcept;

// 행동을 축별 기울기 변화량 (Δθx, Δθy) [rad]로 바꾼다. ±15°로 자르기 전 값이며 보상의 부드러움
// 감점에도 이 값을 쓴다. 판에 영향 없는 두 방향(높이 합, 손목 차)은 버린다.
// 행동에 NaN·inf가 있으면 std::nullopt. 메모리 할당과 예외 없이 끝난다
std::optional<Eigen::Vector2d> DeltaTiltFromAction(const TiltAction& action,
                                                   const TiltActionConfig& config) noexcept;

// 누적 목표 기울기: clip(target + delta, -max_tilt, +max_tilt) [rad]. 성분 순서는 (pitch, roll).
// 입력에 NaN·inf가 있으면 std::nullopt. 메모리 할당과 예외 없이 끝난다
std::optional<Eigen::Vector2d> AccumulateTiltTarget(const Eigen::Vector2d& target_rad,
                                                    const Eigen::Vector2d& delta_rad,
                                                    const TiltActionConfig& config) noexcept;

}  // namespace twintilt::control
