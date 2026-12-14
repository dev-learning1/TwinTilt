#pragma once

#include "twintilt/control/ik_controller.hpp"

namespace twintilt::testing {

// 시험 전용. assets/mjcf/fr5_dual.xml의 keyframe "home" (판이 수평, 두 팔 같은 값)
inline control::DualJoints Fr5HomeJoints() {
  control::JointVector q;
  q << 0.316045, -1.127391, -2.125570, -1.459424, 1.570792, 0.316049;
  return {q, q};
}

}  // namespace twintilt::testing
