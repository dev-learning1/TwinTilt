#pragma once

#include "robot.h"
#include "twintilt/control/ik_controller.hpp"
#include "twintilt/units.hpp"

namespace tilt_speed {

// Fairino 팔 하나 (C++ SDK의 FRRobot 래퍼). 두 팔을 한 프로세스에서 동시에 연결해도 된다
struct Arm {
  FRRobot robot;
  ROBOT_STATE_PKG state{};

  bool Connect(const char* ip) { return robot.RPC(ip) == 0; }
  // 실시간 상태를 읽는다. 실패하면 false
  bool Read() { return robot.GetRobotRealTimeState(&state) == 0; }
  // 오류 코드, 비상정지, 충돌 중 하나라도 있으면 true
  bool Bad() const { return state.main_code || state.sub_code || state.EmergencyStop || state.collisionState; }
  bool HoldingPlate() const { return state.gripper_motiondone == 2; }
  twintilt::control::JointVector JointsRad() const {
    twintilt::control::JointVector j;
    for (int k = 0; k < 6; ++k) j[k] = twintilt::DegToRad(state.jt_cur_pos[k]);
    return j;
  }
  // 관절각 [rad]을 ServoJ로 보낸다. 성공하면 true
  bool ServoJoints(const twintilt::control::JointVector& rad, double period_sec, int comm_type) {
    constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;
    JointPos jp(rad[0] * kRadToDeg, rad[1] * kRadToDeg, rad[2] * kRadToDeg, rad[3] * kRadToDeg, rad[4] * kRadToDeg,
                rad[5] * kRadToDeg);
    ExaxisPos ext(0, 0, 0, 0);
    return robot.ServoJ(&jp, &ext, 0, 0, static_cast<float>(period_sec), 0, 0, 0, comm_type) == 0;
  }
};

}  // namespace tilt_speed
