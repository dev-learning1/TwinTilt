#pragma once

#include <Eigen/Core>
#include <array>

#include "twintilt/control/ik_controller.hpp"
#include "twintilt/units.hpp"

namespace twintilt::control {

// 실제 로봇에 보내는 관절 명령이 지나가는 유일한 통로 (계획서 기능 17, CONVENTIONS.md 7.6절).
// 목표 기울기를 받아 한계를 걸고, IK를 풀고, 관절 속도를 확인해 명령을 낸다.
// 소프트웨어 제한이다. 로봇의 비상정지 버튼을 대신하지 않는다.

// 값은 configs/safety.yaml과 같게 둔다
struct SafetyConfig {
  double control_period_sec = 0.05;
  double max_tilt_rad = DegToRad(15.0);
  double max_tilt_rate_rad_per_sec = DegToRad(20.0);
  double max_hand_speed_mps = 0.10;
  double max_joint_speed_rad_per_sec = DegToRad(60.0);
  double feedback_timeout_sec = 0.2;
  double start_tolerance_rad = DegToRad(1.0);
};

enum class StopReason {
  kNone,          // 정지 아님
  kNotStarted,    // Start를 부르기 전
  kEmergency,     // 비상정지 요청
  kCommTimeout,   // 팔 상태가 오래 끊김
  kInvalidInput,  // 입력·시각에 NaN·inf, 시각이 뒤로 감
  kStartPose,     // 시작 자세가 기울기와 맞지 않음
  kIkFailed,      // IK가 풀리지 않음
  kSpeedLimit,    // 줄여도 속도 한계를 넘음 (관절이 튀는 해)
};

struct SafetyCommand {
  StopReason stop;           // kNone이 아니면 두 팔을 정지한다. 관절 명령을 흘려보내지 않는다
  bool limited;              // 요청한 기울기를 줄였는가
  Eigen::Vector2d tilt_rad;  // 실제로 명령한 (pitch, roll)
  DualJoints joints_rad;     // 정지 상태면 마지막으로 명령한 값
};

// 메모리 할당과 예외 없이 동작한다 (생성자 제외). 한 스레드에서 쓴다
class SafetyFilter {
 public:
  // 설정값이 잘못되면 std::invalid_argument
  SafetyFilter(const SafetyConfig& config, const IkControllerConfig& ik_config);

  // 팔의 측정 관절각을 받은 때를 기록한다. arm: 0 = arm_l, 1 = arm_r
  void OnFeedback(int arm, const JointVector& joints_rad, double now_sec) noexcept;

  // 정지를 풀고 시작한다. tilt_rad는 지금 판 기울기(IMU)다. 두 팔 상태가 최신이고, 측정 관절각이
  // 그 기울기의 IK 해와 맞아야 한다. 아니면 정지 상태로 남고 그 이유를 돌려준다
  StopReason Start(const Eigen::Vector2d& tilt_rad, double now_sec) noexcept;

  // 제어 주기마다 부른다. 정지는 Start를 다시 부를 때까지 유지된다
  SafetyCommand Step(const Eigen::Vector2d& target_tilt_rad, double now_sec) noexcept;

  void EmergencyStop() noexcept { stop_ = StopReason::kEmergency; }

  StopReason stop_reason() const noexcept { return stop_; }
  const SafetyConfig& config() const noexcept { return config_; }

 private:
  SafetyCommand Stopped(StopReason reason) noexcept;
  bool FeedbackFresh(double now_sec) const noexcept;
  // 속도 한계에 대한 비율. 1 이하면 한계 안이다
  double SpeedRatio(const DualJoints& next) const noexcept;

  SafetyConfig config_;
  IkController ik_;
  StopReason stop_ = StopReason::kNotStarted;
  Eigen::Vector2d tilt_rad_ = Eigen::Vector2d::Zero();
  DualJoints command_rad_;
  DualJoints measured_rad_;
  std::array<double, kArmCount> feedback_sec_;
  std::array<bool, kArmCount> has_feedback_ = {false, false};
  double last_step_sec_ = 0.0;
};

}  // namespace twintilt::control
