#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include "twintilt/io/maze_file.hpp"

namespace {

using twintilt::io::LoadMazeFile;

std::string WriteYaml(const std::string& name, const std::string& text) {
  const auto path = std::filesystem::temp_directory_path() / ("twintilt_maze_file_" + name + ".yaml");
  std::ofstream(path) << text;
  return path.string();
}

std::string Base(const std::string& exit = "[-0.1, -0.05]") {
  return "name: t\nboard_size_m: [0.3, 0.2]\nwall_thickness_m: 0.003\nball_radius_m: 0.02\n"
         "start_m: [0.1, 0.05]\nexit_m: " + exit + "\nexit_radius_m: 0.021\n";
}

TEST(MazeFile, ReadsRepoRealMaze) {
  const auto m = LoadMazeFile(TWINTILT_REAL_MAZE_YAML);
  EXPECT_EQ(m.name, "real");
  EXPECT_DOUBLE_EQ(m.geometry.board_size_m.x(), 0.300);
  EXPECT_DOUBLE_EQ(m.geometry.board_size_m.y(), 0.293);
  EXPECT_DOUBLE_EQ(m.geometry.exit_m.x(), -0.124);
  EXPECT_DOUBLE_EQ(m.geometry.exit_m.y(), -0.1125);
  EXPECT_DOUBLE_EQ(m.exit_radius_m, 0.021);
  EXPECT_DOUBLE_EQ(m.geometry.ball_radius_m, 0.020);
  EXPECT_EQ(m.geometry.walls_m.size(), 16u);
}

TEST(MazeFile, EmptyMazeHasNoWalls) {
  const auto m = LoadMazeFile(WriteYaml("empty", Base()));
  EXPECT_TRUE(m.geometry.walls_m.empty());
  EXPECT_DOUBLE_EQ(m.start_m.x(), 0.1);
}

TEST(MazeFile, RejectsBadFiles) {
  EXPECT_THROW(LoadMazeFile("/nonexistent/maze.yaml"), std::runtime_error);
  EXPECT_THROW(LoadMazeFile(WriteYaml("no_exit", "name: t\nboard_size_m: [0.3, 0.2]\n")), std::runtime_error);
  EXPECT_THROW(LoadMazeFile(WriteYaml("bad_wall", Base() + "walls_m:\n  - [0, 0, 0.1]\n")), std::runtime_error);
  EXPECT_THROW(LoadMazeFile(WriteYaml("exit_out", Base("[0.5, 0]"))), std::runtime_error);
}

}  // namespace
