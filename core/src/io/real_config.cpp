#include "twintilt/io/real_config.hpp"

#include <yaml-cpp/yaml.h>

#include <filesystem>
#include <map>
#include <stdexcept>

namespace twintilt::io {

std::string DefaultRealConfigPath(const std::string& root) {
  const std::filesystem::path base(root);
  const std::filesystem::path local = base / "configs" / "local" / "real.yaml";
  const std::filesystem::path shared = base / "configs" / "real.yaml";
  return (std::filesystem::is_regular_file(local) ? local : shared).string();
}

Fr5Network LoadFr5Network(const std::string& path) {
  YAML::Node root;
  try {
    root = YAML::LoadFile(path);
  } catch (const YAML::Exception& e) {
    throw std::runtime_error("실제 로봇 설정을 읽지 못했습니다: " + path + " (" + e.what() + ")");
  }
  const YAML::Node fr5 = root["fr5"];
  if (!fr5 || !fr5["robots"] || !fr5["arm_l"] || !fr5["arm_r"]) {
    throw std::runtime_error(path + ": fr5.robots, fr5.arm_l, fr5.arm_r가 필요합니다");
  }
  std::map<std::string, std::string> ip_of;
  for (const auto& robot : fr5["robots"]) {
    const auto ns = robot["namespace"].as<std::string>();
    const auto ip = robot["ip"].as<std::string>();
    if (ns.empty() || ip.empty()) {
      throw std::runtime_error(path + ": robots의 namespace·ip가 비어 있습니다");
    }
    if (!ip_of.emplace(ns, ip).second) {
      throw std::runtime_error(path + ": robots에 같은 namespace가 두 번 있습니다: " + ns);
    }
  }
  Fr5Network net;
  const char* const keys[2] = {"arm_l", "arm_r"};
  for (int a = 0; a < 2; ++a) {
    net.ns[a] = fr5[keys[a]].as<std::string>();
    const auto it = ip_of.find(net.ns[a]);
    if (it == ip_of.end()) {
      throw std::runtime_error(path + ": robots에 없는 " + keys[a] + " 로봇: " + net.ns[a]);
    }
    net.ip[a] = it->second;
  }
  if (net.ns[0] == net.ns[1]) throw std::runtime_error(path + ": arm_l과 arm_r가 같은 로봇입니다");
  return net;
}

}  // namespace twintilt::io
