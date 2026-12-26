#pragma once

#include <array>
#include <optional>

namespace twintilt::real {

// 두 팔의 관절 토크 한계 (run_real). 두 팔이 단단한 판을 함께 잡아 서로 밀거나 판이 걸리면,
// 명령 토크와 측정 토크의 차이가 커진다 (docs/obs_spec.md 9절 11번).
struct TorqueGuardConfig {
  // 관절 J1~J6의 |명령 − 측정| 한계. 컨트롤러가 주는 값 그대로이며 단위는 확인하지 못했다.
  // 12.23에 A·B가 정했다: 정상 실물 시험에서 잰 최대 차이의 약 2배
  std::array<double, 6> limit = {0.3, 0.4, 0.45, 0.1, 0.1, 0.15};
  // 같은 관절이 이 시간 동안 계속 넘으면 정지 [s]. 값이 잠깐 튀는 것으로는 멈추지 않는다.
  // 12.23 기록 23판: 한계의 0.4배를 넘은 상태도 5주기(0.04 s)보다 길게 이어지지 않았다
  double hold_sec = 0.04;
};

// 정지 이유: 어느 팔(0 arm_l, 1 arm_r)의 몇 번째 관절(0~5)이 얼마나 넘었는지
struct TorqueTrip {
  int arm = 0;
  int joint = 0;
  double diff = 0.0;
  double limit = 0.0;
};

// 상태를 읽을 때마다 Check를 부른다. 메모리 할당과 예외 없이 동작한다 (생성자 제외).
class TorqueGuard {
 public:
  using Torques = std::array<std::array<double, 6>, 2>;  // [팔][관절]

  // 한계가 유한한 양수가 아니거나 hold_sec가 음수면 std::invalid_argument
  explicit TorqueGuard(const TorqueGuardConfig& config);

  // 넘은 시간과 최대 비율을 지운다. 움직임을 시작할 때마다 부른다
  void Reset() noexcept;

  // 정지해야 하면 이유를 돌려준다. 유한하지 않은 값은 넘은 것으로 본다
  std::optional<TorqueTrip> Check(double now_sec, const Torques& command, const Torques& measured) noexcept;

  // Reset 뒤 가장 컸던 |명령 − 측정| / 한계 (1이면 한계). 유한하지 않은 값은 빼고 센다
  double peak_ratio() const noexcept { return peak_ratio_; }

 private:
  TorqueGuardConfig config_;
  std::array<std::array<std::optional<double>, 6>, 2> over_since_sec_;  // 넘기 시작한 시각
  double peak_ratio_ = 0.0;
};

}  // namespace twintilt::real
