#include "twintilt/control/safety.hpp"

#include <algorithm>
#include <cmath>

#include "twintilt/check.hpp"

namespace twintilt::control {

SafetyFilter::SafetyFilter(const SafetyConfig& config, const IkControllerConfig& ik_config)
    : config_(config), ik_(ik_config) {
  RequirePositiveFinite("SafetyConfig.control_period_sec", config.control_period_sec);
  RequirePositiveFinite("SafetyConfig.max_tilt_rad", config.max_tilt_rad);
  RequirePositiveFinite("SafetyConfig.max_tilt_rate_rad_per_sec", config.max_tilt_rate_rad_per_sec);
  RequirePositiveFinite("SafetyConfig.max_hand_speed_mps", config.max_hand_speed_mps);
  RequirePositiveFinite("SafetyConfig.max_joint_speed_rad_per_sec",
                        config.max_joint_speed_rad_per_sec);
  RequirePositiveFinite("SafetyConfig.feedback_timeout_sec", config.feedback_timeout_sec);
  RequirePositiveFinite("SafetyConfig.start_tolerance_rad", config.start_tolerance_rad);
  for (int a = 0; a < kArmCount; ++a) {
    command_rad_[a].setZero();
    measured_rad_[a].setZero();
    feedback_sec_[a] = 0.0;
  }
}

void SafetyFilter::OnFeedback(int arm, const JointVector& joints_rad, double now_sec) noexcept {
  // 잘못된 값은 버린다. 최신 상태가 끊기면 시간 초과로 정지한다
  if (arm < 0 || arm >= kArmCount || !joints_rad.allFinite() || !std::isfinite(now_sec)) {
    return;
  }
  measured_rad_[arm] = joints_rad;
  feedback_sec_[arm] = now_sec;
  has_feedback_[arm] = true;
}

bool SafetyFilter::FeedbackFresh(double now_sec) const noexcept {
  for (int a = 0; a < kArmCount; ++a) {
    if (!has_feedback_[a] || now_sec - feedback_sec_[a] > config_.feedback_timeout_sec) {
      return false;
    }
  }
  return true;
}

StopReason SafetyFilter::Start(const Eigen::Vector2d& tilt_rad, double now_sec) noexcept {
  if (!tilt_rad.allFinite() || !std::isfinite(now_sec) ||
      tilt_rad.cwiseAbs().maxCoeff() > config_.max_tilt_rad) {
    stop_ = StopReason::kInvalidInput;
    return stop_;
  }
  if (!FeedbackFresh(now_sec)) {
    stop_ = StopReason::kCommTimeout;
    return stop_;
  }
  const DualIkResult solution = ik_.Solve(tilt_rad, measured_rad_);
  if (solution.status != IkStatus::kOk) {
    stop_ = StopReason::kIkFailed;
    return stop_;
  }
  for (int a = 0; a < kArmCount; ++a) {
    if ((solution.joints_rad[a] - measured_rad_[a]).cwiseAbs().maxCoeff() >
        config_.start_tolerance_rad) {
      stop_ = StopReason::kStartPose;
      return stop_;
    }
  }
  tilt_rad_ = tilt_rad;
  command_rad_ = measured_rad_;
  last_step_sec_ = now_sec;
  stop_ = StopReason::kNone;
  return stop_;
}

double SafetyFilter::SpeedRatio(const DualJoints& next) const noexcept {
  const double joint_limit = config_.max_joint_speed_rad_per_sec * config_.control_period_sec;
  const double hand_limit = config_.max_hand_speed_mps * config_.control_period_sec;
  const ArmKinematics& arm = ik_.config().arm;
  double ratio = 0.0;
  for (int a = 0; a < kArmCount; ++a) {
    const double joint = (next[a] - command_rad_[a]).cwiseAbs().maxCoeff();
    const double hand = (ForwardKinematics(arm, next[a]).translation() -
                         ForwardKinematics(arm, command_rad_[a]).translation())
                            .norm();
    ratio = std::max({ratio, joint / joint_limit, hand / hand_limit});
  }
  return ratio;
}

SafetyCommand SafetyFilter::Stopped(StopReason reason) noexcept {
  stop_ = reason;
  return {stop_, false, tilt_rad_, command_rad_};
}

SafetyCommand SafetyFilter::Step(const Eigen::Vector2d& target_tilt_rad, double now_sec) noexcept {
  if (stop_ != StopReason::kNone) {
    return Stopped(stop_);
  }
  if (!target_tilt_rad.allFinite() || !std::isfinite(now_sec) || now_sec < last_step_sec_) {
    return Stopped(StopReason::kInvalidInput);
  }
  if (!FeedbackFresh(now_sec)) {
    return Stopped(StopReason::kCommTimeout);
  }
  last_step_sec_ = now_sec;

  // 1) 기울기 한계 2) 기울기 속도 한계
  const double max_tilt = config_.max_tilt_rad;
  const double max_step = config_.max_tilt_rate_rad_per_sec * config_.control_period_sec;
  const Eigen::Vector2d clipped = target_tilt_rad.cwiseMax(-max_tilt).cwiseMin(max_tilt);
  const Eigen::Vector2d step = (clipped - tilt_rad_).cwiseMax(-max_step).cwiseMin(max_step);
  Eigen::Vector2d next_tilt = tilt_rad_ + step;

  // 3) 관절·끝점 속도 한계. 넘으면 기울기 변화를 줄여 한 번 다시 푼다
  DualIkResult solution = ik_.Solve(next_tilt, command_rad_);
  if (solution.status != IkStatus::kOk) {
    return Stopped(StopReason::kIkFailed);
  }
  const double ratio = SpeedRatio(solution.joints_rad);
  if (ratio > 1.0) {
    constexpr double kMargin = 0.99;  // IK가 선형이 아니라 조금 더 줄인다
    next_tilt = tilt_rad_ + (next_tilt - tilt_rad_) * (kMargin / ratio);
    solution = ik_.Solve(next_tilt, command_rad_);
    if (solution.status != IkStatus::kOk) {
      return Stopped(StopReason::kIkFailed);
    }
    if (SpeedRatio(solution.joints_rad) > 1.0) {
      return Stopped(StopReason::kSpeedLimit);
    }
  }

  tilt_rad_ = next_tilt;
  command_rad_ = solution.joints_rad;
  // 반올림 차이는 줄인 것으로 치지 않는다
  const bool limited = (tilt_rad_ - target_tilt_rad).cwiseAbs().maxCoeff() > 1e-9;
  return {StopReason::kNone, limited, tilt_rad_, command_rad_};
}

}  // namespace twintilt::control
