#include "twintilt/control/tilt_profile.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <stdexcept>
#include <string>

#include "twintilt/check.hpp"
#include "twintilt/units.hpp"

namespace twintilt::control {

namespace {

double ParseNumber(const std::string& text, const std::string& item) {
  size_t used = 0;
  double value = 0.0;
  try {
    value = std::stod(text, &used);
  } catch (const std::exception&) {
    throw std::invalid_argument("숫자가 아닙니다 (" + item + "): " + text);
  }
  if (used != text.size()) throw std::invalid_argument("숫자 뒤에 글자가 더 있습니다 (" + item + "): " + text);
  return value;
}

}  // namespace

std::vector<ProfileSegment> ParseTiltProfile(std::string_view text) {
  std::vector<ProfileSegment> out;
  size_t begin = 0;
  const std::string all(text);
  while (begin <= all.size()) {
    size_t end = all.find(',', begin);
    if (end == std::string::npos) end = all.size();
    const std::string item = all.substr(begin, end - begin);
    begin = end + 1;
    if (item.empty() && out.empty() && end == all.size()) break;  // 빈 문자열
    const auto c1 = item.find(':');
    const auto c2 = c1 == std::string::npos ? std::string::npos : item.find(':', c1 + 1);
    if (c1 == std::string::npos || c2 == std::string::npos) {
      throw std::invalid_argument("profile 항목은 축:진폭:속도여야 합니다: " + item);
    }
    const std::string axis = item.substr(0, c1);
    if (axis != "pitch" && axis != "roll") throw std::invalid_argument("축은 pitch 또는 roll이어야 합니다: " + axis);
    ProfileSegment s;
    s.axis = axis == "pitch" ? TiltAxis::kPitch : TiltAxis::kRoll;
    s.amp_deg = ParseNumber(item.substr(c1 + 1, c2 - c1 - 1), item);
    s.rate_deg_per_sec = ParseNumber(item.substr(c2 + 1), item);
    if (!IsPositiveFinite(s.amp_deg) || !IsPositiveFinite(s.rate_deg_per_sec)) {
      throw std::invalid_argument("진폭과 속도는 유한한 양수여야 합니다: " + item);
    }
    out.push_back(s);
  }
  if (out.empty()) throw std::invalid_argument("profile이 비었습니다");
  return out;
}

std::vector<TimelineStep> BuildTimeline(const std::vector<ProfileSegment>& profile, double hold_sec) {
  if (!(hold_sec >= 0.0) || !std::isfinite(hold_sec)) throw std::invalid_argument("hold_sec은 0 이상의 유한한 값이어야 합니다");
  std::vector<TimelineStep> out;
  for (const auto& s : profile) {
    const double a = s.amp_deg;
    const double ramp = a / s.rate_deg_per_sec;
    const TiltAxis x = s.axis;
    const TimelineStep steps[] = {
        {x, hold_sec, 0, 0},
        {x, ramp, 0, a},
        {x, hold_sec, a, a},
        {x, ramp, a, 0},
        {x, ramp, 0, -a},
        {x, hold_sec, -a, -a},
        {x, ramp, -a, 0},
        {x, hold_sec, 0, 0},
    };
    out.insert(out.end(), std::begin(steps), std::end(steps));
  }
  return out;
}

double TimelineDuration(const std::vector<TimelineStep>& timeline) {
  double total = 0.0;
  for (const auto& step : timeline) total += step.dur_sec;
  return total;
}

TiltProfilePlayer::TiltProfilePlayer(std::vector<TimelineStep> timeline) : timeline_(std::move(timeline)) {
  double t = 0.0;
  for (const auto& step : timeline_) {
    if (!(step.dur_sec >= 0.0) || !std::isfinite(step.dur_sec)) throw std::invalid_argument("구간 길이가 올바르지 않습니다");
    t += step.dur_sec;
    end_times_.push_back(t);
  }
  duration_sec_ = t;
}

TiltProfilePlayer::Target TiltProfilePlayer::At(double elapsed_sec) const {
  Target target;
  // elapsed가 어떤 구간의 끝 시각과 같으면 다음 구간으로 넘어간다 (upper_bound)
  const auto it = std::upper_bound(end_times_.begin(), end_times_.end(), elapsed_sec);
  if (it == end_times_.end()) {
    target.done = true;
    return target;
  }
  const size_t i = static_cast<size_t>(it - end_times_.begin());
  const TimelineStep& step = timeline_[i];
  const double start = i == 0 ? 0.0 : end_times_[i - 1];
  const double u = step.dur_sec > 0.0 ? std::clamp((elapsed_sec - start) / step.dur_sec, 0.0, 1.0) : 1.0;
  target.tilt_rad[static_cast<int>(step.axis)] = DegToRad(step.from_deg + (step.to_deg - step.from_deg) * u);
  return target;
}

}  // namespace twintilt::control
