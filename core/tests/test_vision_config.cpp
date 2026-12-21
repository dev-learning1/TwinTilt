#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include "twintilt/vision/vision_config.hpp"

namespace {

using twintilt::vision::BallTrackerConfig;
using twintilt::vision::LoadBallTrackerConfig;

std::string WriteYaml(const std::string& name, const std::string& text) {
  const auto path = std::filesystem::temp_directory_path() / ("twintilt_vision_config_" + name + ".yaml");
  std::ofstream(path) << text;
  return path.string();
}

// configs/vision.yaml은 C++ 기본값과 같게 둔다 (파일 머리말의 약속). 판 크기와 공 반지름은 실제 미로 파일 값이다
TEST(VisionConfig, RepoConfigMatchesCppDefaults) {
  const BallTrackerConfig c = LoadBallTrackerConfig(TWINTILT_VISION_YAML, TWINTILT_REAL_MAZE_YAML);
  const BallTrackerConfig d;
  EXPECT_EQ(c.search_half_size_px, d.search_half_size_px);
  EXPECT_EQ(c.detector.hue_min, d.detector.hue_min);
  EXPECT_EQ(c.detector.hue_max, d.detector.hue_max);
  EXPECT_EQ(c.detector.sat_min, d.detector.sat_min);
  EXPECT_EQ(c.detector.val_min, d.detector.val_min);
  EXPECT_EQ(c.detector.morph_kernel_px, d.detector.morph_kernel_px);
  EXPECT_DOUBLE_EQ(c.detector.min_radius_px, d.detector.min_radius_px);
  EXPECT_DOUBLE_EQ(c.detector.max_radius_px, d.detector.max_radius_px);
  EXPECT_DOUBLE_EQ(c.detector.min_fill_ratio, d.detector.min_fill_ratio);
  EXPECT_DOUBLE_EQ(c.detector.min_aspect_ratio, d.detector.min_aspect_ratio);
  EXPECT_DOUBLE_EQ(c.kalman.meas_noise_m, d.kalman.meas_noise_m);
  EXPECT_DOUBLE_EQ(c.kalman.accel_noise_mps2, d.kalman.accel_noise_mps2);
  EXPECT_DOUBLE_EQ(c.kalman.init_vel_std_mps, d.kalman.init_vel_std_mps);
  EXPECT_DOUBLE_EQ(c.kalman.gate_base_m, d.kalman.gate_base_m);
  EXPECT_DOUBLE_EQ(c.kalman.max_speed_mps, d.kalman.max_speed_mps);
  EXPECT_EQ(c.kalman.max_consecutive_rejects, d.kalman.max_consecutive_rejects);
  EXPECT_DOUBLE_EQ(c.kalman.lost_timeout_sec, d.kalman.lost_timeout_sec);
  EXPECT_DOUBLE_EQ(c.board_size_m.x(), 0.300);
  EXPECT_DOUBLE_EQ(c.board_size_m.y(), 0.293);
  EXPECT_DOUBLE_EQ(c.ball_radius_m, 0.020);
}

TEST(VisionConfig, ReadsValuesAndKeepsDefaultsForMissingKeys) {
  const std::string vision = WriteYaml("override", "search_half_size_px: 50\ndetector:\n  hue_min: 8\nkalman:\n  lost_timeout_sec: 0.3\n");
  const std::string maze = WriteYaml("maze", "board_size_m: [0.25, 0.20]\nball_radius_m: 0.015\n");
  const BallTrackerConfig c = LoadBallTrackerConfig(vision, maze);
  EXPECT_EQ(c.search_half_size_px, 50);
  EXPECT_EQ(c.detector.hue_min, 8);
  EXPECT_EQ(c.detector.hue_max, BallTrackerConfig{}.detector.hue_max);
  EXPECT_DOUBLE_EQ(c.kalman.lost_timeout_sec, 0.3);
  EXPECT_DOUBLE_EQ(c.board_size_m.x(), 0.25);
  EXPECT_DOUBLE_EQ(c.board_size_m.y(), 0.20);
  EXPECT_DOUBLE_EQ(c.ball_radius_m, 0.015);
}

TEST(VisionConfig, RejectsOutOfRangeValue) {
  const std::string maze = WriteYaml("maze_ok", "board_size_m: [0.3, 0.3]\nball_radius_m: 0.02\n");
  EXPECT_THROW(LoadBallTrackerConfig(WriteYaml("bad_hue", "detector:\n  hue_min: 200\n"), maze), std::runtime_error);
  EXPECT_THROW(LoadBallTrackerConfig(WriteYaml("bad_type", "kalman:\n  meas_noise_m: abc\n"), maze), std::runtime_error);
  EXPECT_THROW(LoadBallTrackerConfig(WriteYaml("bad_search", "search_half_size_px: 0\n"), maze), std::runtime_error);
}

TEST(VisionConfig, RejectsBadMazeOrMissingFile) {
  const std::string vision = WriteYaml("empty", "{}\n");
  EXPECT_THROW(LoadBallTrackerConfig(vision, WriteYaml("no_size", "ball_radius_m: 0.02\n")), std::runtime_error);
  EXPECT_THROW(LoadBallTrackerConfig(vision, WriteYaml("three", "board_size_m: [0.3, 0.3, 0.1]\nball_radius_m: 0.02\n")), std::runtime_error);
  EXPECT_THROW(LoadBallTrackerConfig(vision, WriteYaml("neg", "board_size_m: [0.3, 0.3]\nball_radius_m: -0.02\n")), std::runtime_error);
  EXPECT_THROW(LoadBallTrackerConfig("/nonexistent/vision.yaml", WriteYaml("maze_ok2", "board_size_m: [0.3, 0.3]\nball_radius_m: 0.02\n")), std::runtime_error);
}

}  // namespace
