#include "twintilt/io/maze_file.hpp"

#include <yaml-cpp/yaml.h>

#include <cmath>
#include <stdexcept>
#include <vector>

namespace twintilt::io {

namespace {

Eigen::Vector2d ReadXy(const YAML::Node& root, const char* key) {
  const auto v = root[key].as<std::vector<double>>();
  if (v.size() != 2) throw std::runtime_error(std::string(key) + "은 [x, y]여야 합니다");
  return {v[0], v[1]};
}

bool Inside(const Eigen::Vector2d& p, const Eigen::Vector2d& half) {
  return p.allFinite() && std::abs(p.x()) <= half.x() && std::abs(p.y()) <= half.y();
}

}  // namespace

MazeFile LoadMazeFile(const std::string& path) {
  YAML::Node root;
  try {
    root = YAML::LoadFile(path);
  } catch (const YAML::Exception& e) {
    throw std::runtime_error("미로 파일을 읽지 못했습니다: " + path + " (" + e.what() + ")");
  }
  MazeFile maze;
  try {
    maze.name = root["name"].as<std::string>();
    maze.geometry.board_size_m = ReadXy(root, "board_size_m");
    maze.geometry.wall_thickness_m = root["wall_thickness_m"].as<double>();
    maze.geometry.ball_radius_m = root["ball_radius_m"].as<double>();
    maze.geometry.exit_m = ReadXy(root, "exit_m");
    maze.start_m = ReadXy(root, "start_m");
    maze.exit_radius_m = root["exit_radius_m"].as<double>();
    if (const YAML::Node walls = root["walls_m"]) {
      for (const auto& w : walls) {
        const auto v = w.as<std::vector<double>>();
        if (v.size() != 4) throw std::runtime_error("walls_m의 벽은 [x1, y1, x2, y2]여야 합니다");
        maze.geometry.walls_m.emplace_back(v[0], v[1], v[2], v[3]);
      }
    }
  } catch (const YAML::Exception& e) {
    throw std::runtime_error("미로 파일 값이 없거나 잘못됐습니다: " + path + " (" + e.what() + ")");
  } catch (const std::runtime_error& e) {
    throw std::runtime_error(std::string(e.what()) + ": " + path);
  }

  const sim::MazeGeometry& g = maze.geometry;
  const Eigen::Vector2d half = g.board_size_m / 2.0;
  if (!(g.board_size_m.allFinite() && g.board_size_m.minCoeff() > 0.0)) throw std::runtime_error("board_size_m은 양수여야 합니다: " + path);
  if (!(g.wall_thickness_m > 0.0 && g.ball_radius_m > 0.0 && maze.exit_radius_m > 0.0)) {
    throw std::runtime_error("wall_thickness_m·ball_radius_m·exit_radius_m은 양수여야 합니다: " + path);
  }
  if (!Inside(g.exit_m, half) || !Inside(maze.start_m, half)) throw std::runtime_error("start_m·exit_m이 판 밖입니다: " + path);
  for (const auto& w : g.walls_m) {
    if (!w.allFinite()) throw std::runtime_error("walls_m에 숫자가 아닌 값이 있습니다: " + path);
  }
  return maze;
}

}  // namespace twintilt::io
