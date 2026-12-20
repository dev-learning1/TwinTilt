#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include "twintilt/vision/camera_settings.hpp"

namespace {

using twintilt::vision::CameraSettings;
using twintilt::vision::LoadCameraSettings;

std::string WriteYaml(const std::string& name, const std::string& text) {
  const auto path = std::filesystem::temp_directory_path() / ("twintilt_camera_settings_" + name + ".yaml");
  std::ofstream(path) << text;
  return path.string();
}

// 리포의 configs/vision.yaml은 불 켠 상태의 수동 값이다
TEST(CameraSettings, RepoConfigIsManual) {
  const CameraSettings s = LoadCameraSettings(TWINTILT_VISION_YAML);
  EXPECT_EQ(s.width, 848);
  EXPECT_EQ(s.height, 480);
  ASSERT_TRUE(s.fps && s.white_balance_k && s.exposure && s.gain);
  EXPECT_DOUBLE_EQ(*s.fps, 60.0);
  EXPECT_GT(*s.white_balance_k, 0);
  EXPECT_GT(*s.exposure, 0);
}

TEST(CameraSettings, AutoAndMissingKeys) {
  const CameraSettings s = LoadCameraSettings(WriteYaml("auto", "camera:\n  white_balance_k: auto\n  exposure: auto\n"));
  EXPECT_EQ(s.white_balance_k, 0);
  EXPECT_EQ(s.exposure, 0);
  EXPECT_FALSE(s.fps.has_value());
  EXPECT_FALSE(s.gain.has_value());
  // camera 절이 없으면 해상도만 설정한다 (드라이버 값을 건드리지 않음)
  const CameraSettings none = LoadCameraSettings(WriteYaml("none", "search_half_size_px: 80\n"));
  EXPECT_EQ(none.width, 848);
  EXPECT_FALSE(none.white_balance_k.has_value());
  EXPECT_FALSE(none.exposure.has_value());
}

TEST(CameraSettings, RejectsBadValues) {
  EXPECT_THROW(LoadCameraSettings("/nonexistent/vision.yaml"), std::runtime_error);
  EXPECT_THROW(LoadCameraSettings(WriteYaml("wb", "camera:\n  white_balance_k: 9000\n")), std::runtime_error);
  EXPECT_THROW(LoadCameraSettings(WriteYaml("exp", "camera:\n  exposure: fast\n")), std::runtime_error);
  EXPECT_THROW(LoadCameraSettings(WriteYaml("fps", "camera:\n  fps: -1\n")), std::runtime_error);
}

}  // namespace
