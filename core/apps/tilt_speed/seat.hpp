#pragma once

#include <array>
#include <stdexcept>
#include <string>

#include <yaml-cpp/yaml.h>

namespace tilt_speed {

// 판을 받침에 내려놓았을 때의 TCP z [mm] (arm_l, arm_r 순서). saved_poses.yaml의 start 자세에서 읽는다.
// plate_ctl(받침 높이일 때만 그리퍼를 연다)과 tilt_speed(판을 든 높이일 때만 IMU 영점을 잰다)가 같이 쓴다
inline std::array<double, 2> LoadSeatHeights(const std::string& poses_path, const std::string& ip_l, const std::string& ip_r) {
  const YAML::Node start = YAML::LoadFile(poses_path)["start"];
  const std::string ips[2] = {ip_l, ip_r};
  std::array<double, 2> z{};
  for (int a = 0; a < 2; ++a) {
    const YAML::Node node = start[ips[a]];
    if (!node || !node["tcp"] || node["tcp"].size() < 3) throw std::runtime_error("start에 TCP가 없습니다: " + ips[a]);
    z[a] = node["tcp"][2].as<double>();
  }
  return z;
}

}  // namespace tilt_speed
