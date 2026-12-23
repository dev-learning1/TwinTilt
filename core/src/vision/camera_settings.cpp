#include "twintilt/vision/camera_settings.hpp"

#include <yaml-cpp/yaml.h>

#include <cmath>
#include <sstream>
#include <stdexcept>

namespace twintilt::vision {

namespace {

// V4L2의 자동 노출 값: 1 수동, 3 자동 (조리개 우선)
constexpr double kExposureManual = 1.0;
constexpr double kExposureAuto = 3.0;

// 숫자 또는 auto(0). 키가 없으면 std::nullopt
std::optional<int> AutoOrInt(const YAML::Node& node, const char* key, int lo, int hi) {
  const YAML::Node value = node[key];
  if (!value) return std::nullopt;
  if (value.as<std::string>() == "auto") return 0;
  const int v = value.as<int>();
  if (v < lo || v > hi) throw std::runtime_error(std::string("camera.") + key + "는 auto 또는 " + std::to_string(lo) + "~" + std::to_string(hi) + "여야 합니다: " + std::to_string(v));
  return v;
}

}  // namespace

CameraSettings LoadCameraSettings(const std::string& vision_yaml) {
  YAML::Node root;
  try {
    root = YAML::LoadFile(vision_yaml);
  } catch (const YAML::Exception& e) {
    throw std::runtime_error("영상 설정 파일을 읽지 못했습니다: " + vision_yaml + " (" + e.what() + ")");
  }
  CameraSettings settings;
  const YAML::Node camera = root["camera"];
  if (!camera) return settings;
  try {
    if (camera["width"]) settings.width = camera["width"].as<int>();
    if (camera["height"]) settings.height = camera["height"].as<int>();
    if (camera["fps"]) settings.fps = camera["fps"].as<double>();
    settings.white_balance_k = AutoOrInt(camera, "white_balance_k", 2800, 6500);
    settings.exposure = AutoOrInt(camera, "exposure", 1, 10000);
    if (camera["gain"]) settings.gain = camera["gain"].as<int>();
  } catch (const YAML::Exception& e) {
    throw std::runtime_error("camera 값이 잘못됐습니다: " + vision_yaml + " (" + e.what() + ")");
  }
  if (settings.width <= 0 || settings.height <= 0) throw std::runtime_error("camera.width·height는 양수여야 합니다: " + vision_yaml);
  if (settings.fps && !(std::isfinite(*settings.fps) && *settings.fps > 0.0)) throw std::runtime_error("camera.fps는 양수여야 합니다: " + vision_yaml);
  if (settings.gain && *settings.gain < 0) throw std::runtime_error("camera.gain은 0 이상이어야 합니다: " + vision_yaml);
  return settings;
}

cv::VideoCapture OpenCamera(const std::string& device, const CameraSettings& settings) {
  cv::VideoCapture camera(device, cv::CAP_V4L2);
  camera.set(cv::CAP_PROP_FRAME_WIDTH, settings.width);
  camera.set(cv::CAP_PROP_FRAME_HEIGHT, settings.height);
  if (settings.fps) camera.set(cv::CAP_PROP_FPS, *settings.fps);
  // 수동 값은 자동을 끈 뒤에 넣어야 적용된다
  if (settings.white_balance_k) {
    const bool manual = *settings.white_balance_k > 0;
    camera.set(cv::CAP_PROP_AUTO_WB, manual ? 0.0 : 1.0);
    if (manual) camera.set(cv::CAP_PROP_WB_TEMPERATURE, *settings.white_balance_k);
  }
  if (settings.exposure) {
    const bool manual = *settings.exposure > 0;
    camera.set(cv::CAP_PROP_AUTO_EXPOSURE, manual ? kExposureManual : kExposureAuto);
    if (manual) camera.set(cv::CAP_PROP_EXPOSURE, *settings.exposure);
  }
  if (settings.gain) camera.set(cv::CAP_PROP_GAIN, *settings.gain);

  cv::Mat frame;
  if (!camera.isOpened() || !camera.read(frame) || frame.type() != CV_8UC3) throw std::runtime_error("컬러 영상을 읽지 못했습니다: " + device);
  if (frame.cols != settings.width || frame.rows != settings.height) {
    throw std::runtime_error("카메라가 " + std::to_string(settings.width) + "x" + std::to_string(settings.height) + "을 지원하지 않습니다: " + device);
  }
  return camera;
}

std::string DescribeCamera(cv::VideoCapture& camera) {
  std::ostringstream out;
  out << camera.get(cv::CAP_PROP_FRAME_WIDTH) << "x" << camera.get(cv::CAP_PROP_FRAME_HEIGHT) << " " << camera.get(cv::CAP_PROP_FPS) << "fps";
  if (camera.get(cv::CAP_PROP_AUTO_WB) != 0.0) {
    out << " wb auto";
  } else {
    out << " wb " << camera.get(cv::CAP_PROP_WB_TEMPERATURE) << "K";
  }
  if (camera.get(cv::CAP_PROP_AUTO_EXPOSURE) == kExposureManual) {
    out << " exp " << camera.get(cv::CAP_PROP_EXPOSURE) << " gain " << camera.get(cv::CAP_PROP_GAIN);
  } else {
    out << " exp auto";
  }
  return out.str();
}

}  // namespace twintilt::vision
