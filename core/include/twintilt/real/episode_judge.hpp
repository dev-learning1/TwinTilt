#pragma once

#include <Eigen/Core>
#include <optional>

namespace twintilt::real {

// 실제 로봇 에피소드의 끝을 정하는 설정 (run_real). 시뮬레이션 판정(docs/obs_spec.md 6절)과 달리
// 카메라로 본 공 위치만 쓴다.
struct EpisodeJudgeConfig {
  Eigen::Vector2d exit_m = Eigen::Vector2d::Zero();  // 출구 구멍 중심 (미로 파일)
  // 성공: 측정 위치가 출구 중심에서 이 거리 안에 dwell_sec 동안 계속 있으면 [m].
  // 구멍에 빠진 공도 카메라에 보인다 (12.21: 받침 위 판에서 출구 중심 약 9 mm로 읽힘).
  // 출구가 왼쪽 아래 구석이라 아래 벽에 붙은 공도 출구 중심에서 약 28 mm까지 오므로, 기본은 구멍 반지름(21 mm)과 같게 둔다
  double success_radius_m = 0.021;
  // 빠르게 지나가는 공(구멍을 넘어가는 공)을 성공으로 세지 않도록 머물러야 하는 시간 [s]
  double dwell_sec = 0.2;
  // 공을 놓쳤을 때(칼만 추정이 끊김) 마지막 측정 위치가 출구 중심에서 이 거리 안이면 구멍으로 빠진 것으로 보고 성공 [m]
  double lost_exit_radius_m = 0.031;
  // 에피소드 시간 한계 [s]. 60 s = 1200 스텝 (obs_spec 5절)
  double max_episode_sec = 60.0;
};

enum class EpisodeOutcome {
  kRunning,         // 계속한다. 출구 근처에서 들어가지 않았거나 튕겨 나와도 계속한다
  kSuccess,         // 출구 원 안에 dwell_sec 동안 머묾
  kSuccessLost,     // 출구 근처에서 공을 놓침 (구멍 아래로 빠짐)
  kLost,            // 출구에서 먼 곳에서 공을 놓침 (obs_spec 9절 7번: 판을 수평으로 멈춤)
  kTimeout,         // max_episode_sec 초과
};

// 성공이면 true
inline bool IsSuccess(EpisodeOutcome o) { return o == EpisodeOutcome::kSuccess || o == EpisodeOutcome::kSuccessLost; }
const char* OutcomeName(EpisodeOutcome o) noexcept;

// 측정과 추정 상태를 받아 에피소드 결과를 정한다. 메모리 할당과 예외 없이 동작한다 (생성자 제외).
// 실패로 끝내는 경우는 공을 먼 곳에서 놓쳤을 때와 시간 초과뿐이다: 출구 근처를 지나가거나 벽에 튕겨 나와도
// kRunning을 돌려주고 정책이 계속 판을 움직인다.
class EpisodeJudge {
 public:
  // 설정값이 잘못되면 std::invalid_argument
  explicit EpisodeJudge(const EpisodeJudgeConfig& config);

  // 에피소드 시작 시각 [s]
  void Reset(double start_sec) noexcept;

  // 카메라 프레임마다 측정 위치를 넣는다 (공을 잰 프레임만). t_sec는 프레임 시각
  void OnMeasurement(double t_sec, const Eigen::Vector2d& pos_m) noexcept;

  // 지금 결과. tracking: 칼만 추정이 살아 있는지 (BallKalman::Estimate가 값을 줬는지).
  // 한 번 kRunning이 아닌 값을 돌려주면 Reset 전까지 같은 값을 돌려준다
  EpisodeOutcome Check(double now_sec, bool tracking) noexcept;

  // 마지막 측정 위치 (없으면 std::nullopt)
  std::optional<Eigen::Vector2d> last_measurement() const noexcept;
  // 마지막 측정까지 출구 원 안에 연속으로 머문 시간 [s]. 원 밖이면 0
  double dwell_so_far() const noexcept;
  const EpisodeJudgeConfig& config() const noexcept { return config_; }

 private:
  EpisodeJudgeConfig config_;
  double start_sec_ = 0.0;
  bool has_measurement_ = false;
  Eigen::Vector2d last_pos_m_ = Eigen::Vector2d::Zero();
  bool inside_ = false;
  double inside_since_sec_ = 0.0;
  double last_inside_meas_sec_ = 0.0;
  EpisodeOutcome outcome_ = EpisodeOutcome::kRunning;
};

}  // namespace twintilt::real
