#pragma once

#include <Eigen/Core>
#include <string_view>
#include <vector>

namespace twintilt::control {

enum class TiltAxis {
  kPitch = 0,
  kRoll = 1
};

// 기울기 시험 한 항목: 한 축을 0 → +진폭 → 0 → -진폭 → 0으로 일정한 속도로 움직인다
struct ProfileSegment {
  TiltAxis axis = TiltAxis::kPitch;
  double amp_deg = 0.0;
  double rate_deg_per_sec = 0.0;
};

// "pitch:5:10,roll:5:20"처럼 쉼표로 이은 항목(축:진폭[°]:속도[°/s])을 읽는다.
// 형식이 틀리거나 진폭·속도가 유한한 양수가 아니거나 비어 있으면 std::invalid_argument
std::vector<ProfileSegment> ParseTiltProfile(std::string_view text);

// 시간순으로 펼친 한 구간: dur_sec 동안 해당 축의 목표를 from_deg에서 to_deg로 직선으로 바꾼다 (다른 축은 0)
struct TimelineStep {
  TiltAxis axis = TiltAxis::kPitch;
  double dur_sec = 0.0;
  double from_deg = 0.0;
  double to_deg = 0.0;
};

// 항목마다 처음과 끝, 양 끝점(+진폭, -진폭)에서 hold_sec씩 쉬는 구간으로 펼친다. hold_sec이 음수거나 NaN이면 std::invalid_argument
std::vector<TimelineStep> BuildTimeline(const std::vector<ProfileSegment>& profile, double hold_sec);

double TimelineDuration(const std::vector<TimelineStep>& timeline);

// 시각에 따른 목표 기울기. 상태가 없어서 어떤 시각을 물어도 같은 답을 준다
class TiltProfilePlayer {
 public:
  struct Target {
    Eigen::Vector2d tilt_rad = Eigen::Vector2d::Zero();  // (pitch, roll)
    bool done = false;                                   // 끝까지 갔다 (목표는 0)
  };

  explicit TiltProfilePlayer(std::vector<TimelineStep> timeline);
  Target At(double elapsed_sec) const;
  double Duration() const noexcept { return duration_sec_; }

 private:
  std::vector<TimelineStep> timeline_;
  std::vector<double> end_times_;  // 각 구간이 끝나는 시각 (누적)
  double duration_sec_ = 0.0;
};

}  // namespace twintilt::control
