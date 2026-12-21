#pragma once

#include <Eigen/Core>
#include <string>

#include "twintilt/sim/distance_map.hpp"

namespace twintilt::io {

// 미로 파일(configs/mazes/*.yaml, docs/obs_spec.md 2절) 중 C++ 실행 파일(run_real)이 쓰는 값.
// Python의 twintilt.sim.maze_model.load_maze와 같은 파일을 읽는다
struct MazeFile {
  std::string name;
  sim::MazeGeometry geometry;  // 거리맵(DistanceMap)에 그대로 넣는다
  Eigen::Vector2d start_m = Eigen::Vector2d::Zero();
  double exit_radius_m = 0.0;
};

// 파일을 읽고 값이 판 안에 있는지 확인한다. 파일·항목이 없거나 값이 잘못되면 std::runtime_error
MazeFile LoadMazeFile(const std::string& path);

}  // namespace twintilt::io
