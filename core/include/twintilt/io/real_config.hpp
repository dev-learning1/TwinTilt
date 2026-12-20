#pragma once

#include <array>
#include <string>

namespace twintilt::io {

// 실제 로봇 설정 파일(configs/real.yaml)의 fr5 항목 중 C++ 실행 파일이 쓰는 값.
// CONVENTIONS.md 6.2절: IP는 소스에 쓰지 않고 설정 파일에 둔다
struct Fr5Network {
  // 배열 순서는 control::kArmCount와 같은 (arm_l, arm_r)
  std::array<std::string, 2> ns;  // 로봇 이름 (robot1, robot2). ROS 2 드라이버의 namespace와 같다
  std::array<std::string, 2> ip;
};

// configs/local/real.yaml(PC별)이 있으면 그 경로를, 없으면 configs/real.yaml을 돌려준다.
// ROS 2 launch(ros/twintilt_bringup/launch/fr5_dual.launch.py)와 같은 규칙이다
std::string DefaultRealConfigPath(const std::string& root = ".");

// fr5.robots(namespace·ip 목록)와 fr5.arm_l·arm_r를 읽어 (arm_l, arm_r) 순서로 돌려준다.
// 파일·항목이 없거나, arm_l·arm_r가 robots에 없거나 같은 로봇이면 std::runtime_error
Fr5Network LoadFr5Network(const std::string& path);

}  // namespace twintilt::io
