#include "twintilt/vision/vision_config.hpp"

#include <yaml-cpp/yaml.h>

#include <stdexcept>
#include <vector>

namespace twintilt::vision {

namespace {

YAML::Node LoadYaml(const std::string& path, const char* what) {
  try {
    return YAML::LoadFile(path);
  } catch (const YAML::Exception& e) {
    throw std::runtime_error(std::string(what) + " 파일을 읽지 못했습니다: " + path + " (" + e.what() + ")");
  }
}

// 키가 있으면 value에 읽어 넣는다
template <typename T>
void Read(const YAML::Node& node, const char* key, T& value) {
  if (node && node[key]) value = node[key].as<T>();
}

}  // namespace

BallTrackerConfig LoadBallTrackerConfig(const std::string& vision_yaml, const std::string& maze_yaml) {
  BallTrackerConfig config;
  const YAML::Node vision = LoadYaml(vision_yaml, "영상 설정");
  try {
    Read(vision, "search_half_size_px", config.search_half_size_px);
    const YAML::Node d = vision["detector"];
    BallDetectorConfig& det = config.detector;
    Read(d, "hue_min", det.hue_min);
    Read(d, "hue_max", det.hue_max);
    Read(d, "sat_min", det.sat_min);
    Read(d, "val_min", det.val_min);
    Read(d, "morph_kernel_px", det.morph_kernel_px);
    Read(d, "min_radius_px", det.min_radius_px);
    Read(d, "max_radius_px", det.max_radius_px);
    Read(d, "min_fill_ratio", det.min_fill_ratio);
    Read(d, "min_aspect_ratio", det.min_aspect_ratio);
    const YAML::Node k = vision["kalman"];
    BallKalmanConfig& kal = config.kalman;
    Read(k, "meas_noise_m", kal.meas_noise_m);
    Read(k, "accel_noise_mps2", kal.accel_noise_mps2);
    Read(k, "init_vel_std_mps", kal.init_vel_std_mps);
    Read(k, "gate_base_m", kal.gate_base_m);
    Read(k, "max_speed_mps", kal.max_speed_mps);
    Read(k, "max_consecutive_rejects", kal.max_consecutive_rejects);
    Read(k, "lost_timeout_sec", kal.lost_timeout_sec);
  } catch (const YAML::Exception& e) {
    throw std::runtime_error("공 추적 설정 값이 잘못됐습니다: " + vision_yaml + " (" + e.what() + ")");
  }

  const YAML::Node maze = LoadYaml(maze_yaml, "미로");
  try {
    const auto size = maze["board_size_m"].as<std::vector<double>>();
    if (size.size() != 2) throw std::runtime_error("board_size_m은 [X, Y]여야 합니다: " + maze_yaml);
    config.board_size_m = {size[0], size[1]};
    config.ball_radius_m = maze["ball_radius_m"].as<double>();
  } catch (const YAML::Exception& e) {
    throw std::runtime_error("미로 파일에 board_size_m·ball_radius_m이 없거나 잘못됐습니다: " + maze_yaml + " (" + e.what() + ")");
  }
  if (!(config.board_size_m.x() > 0.0 && config.board_size_m.y() > 0.0 && config.ball_radius_m > 0.0)) {
    throw std::runtime_error("판 크기와 공 반지름은 양수여야 합니다: " + maze_yaml);
  }

  // 범위 검사는 BallTracker 생성자(검출기·칼만 필터 설정 검사 포함)가 한다. 파일 이름을 붙여 다시 던진다
  try {
    const BallTracker check(config);
  } catch (const std::invalid_argument& e) {
    throw std::runtime_error(std::string(e.what()) + " (" + vision_yaml + ")");
  }
  return config;
}

}  // namespace twintilt::vision
