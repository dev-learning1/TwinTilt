#include <gtest/gtest.h>

#include <Eigen/Core>
#include <cmath>
#include <stdexcept>

#include "twintilt/sim/distance_map.hpp"

namespace {

using twintilt::sim::DistanceMap;
using twintilt::sim::DistanceMapConfig;
using twintilt::sim::MazeGeometry;

const double kSqrt2 = std::sqrt(2.0);

// 격자 10mm짜리 작은 판. 벽 한계(두께/2 + 공 반지름 = 2mm)가 작아 칸 하나만 골라 막을 수 있다
constexpr double kCell = 0.01;

Eigen::Vector2d Center(int cells, int ix, int iy) {
  const double half = cells * kCell / 2.0;
  return Eigen::Vector2d((ix + 0.5) * kCell - half, (iy + 0.5) * kCell - half);
}

MazeGeometry SmallBoard(int cells, int exit_x, int exit_y) {
  MazeGeometry maze;
  maze.board_size_m = Eigen::Vector2d::Constant(cells * kCell);
  maze.exit_m = Center(cells, exit_x, exit_y);
  maze.wall_thickness_m = 0.002;
  maze.ball_radius_m = 0.001;
  return maze;
}

void BlockCell(MazeGeometry& maze, int cells, int ix, int iy) {
  const Eigen::Vector2d c = Center(cells, ix, iy);
  maze.walls_m.emplace_back(c.x() - 1e-4, c.y(), c.x() + 1e-4, c.y());
}

DistanceMapConfig CoarseConfig() {
  DistanceMapConfig config;
  config.grid_m = kCell;
  return config;
}

// 실제 판 크기의 벽 없는 판
MazeGeometry EmptyBoard() {
  MazeGeometry maze;
  maze.board_size_m = Eigen::Vector2d(0.300, 0.293);
  maze.exit_m = Eigen::Vector2d(-0.12375, -0.11225);  // 0.5mm 칸 중심
  maze.wall_thickness_m = 0.003;
  maze.ball_radius_m = 0.020;
  return maze;
}

TEST(DistanceMap, EmptyBoardDiagonalDistance) {
  const MazeGeometry maze = EmptyBoard();
  const DistanceMap map(maze);
  for (const int n : {1, 10, 100, 400}) {
    const Eigen::Vector2d pos = maze.exit_m + Eigen::Vector2d::Constant(n * 0.0005);
    EXPECT_NEAR(map.Query(pos).path_dist_m, kSqrt2 * n * 0.0005, 1e-9) << n;
  }
}

TEST(DistanceMap, DoesNotSqueezeThroughTouchingCorners) {
  // (0,0) 칸은 (1,0)·(0,1)이 막혀 대각선으로만 (1,1)에 닿는다
  MazeGeometry maze = SmallBoard(3, 2, 2);
  BlockCell(maze, 3, 1, 0);
  BlockCell(maze, 3, 0, 1);
  const DistanceMap map(maze, CoarseConfig());
  // 새면 (0,0)의 2√2칸이 d_max가 된다
  EXPECT_NEAR(map.MaxPathDistM(), 2.0 * kCell, 1e-12);
}

TEST(DistanceMap, CutsConvexCornerDiagonally) {
  MazeGeometry maze = SmallBoard(2, 0, 0);
  BlockCell(maze, 2, 1, 0);
  const DistanceMap map(maze, CoarseConfig());
  EXPECT_NEAR(map.Query(Center(2, 1, 1)).path_dist_m, kSqrt2 * kCell, 1e-12);
}

TEST(DistanceMap, ZeroAtExitAndPointsToExitNearby) {
  const MazeGeometry maze = EmptyBoard();
  const DistanceMap map(maze);

  const auto at_exit = map.Query(maze.exit_m);
  EXPECT_NEAR(at_exit.path_dist_m, 0.0, 1e-12);
  EXPECT_TRUE(at_exit.waypoint_dir.isZero());

  for (const Eigen::Vector2d& offset :
       {Eigen::Vector2d(0.02, 0.01), Eigen::Vector2d(-0.003, 0.0), Eigen::Vector2d(0.0, -0.025)}) {
    const Eigen::Vector2d pos = maze.exit_m + offset;
    const Eigen::Vector2d expected = -offset.normalized();
    EXPECT_NEAR((map.Query(pos).waypoint_dir - expected).norm(), 0.0, 1e-9);
  }
}

TEST(DistanceMap, BallInObstacleGetsFiniteValue) {
  MazeGeometry maze = EmptyBoard();
  maze.walls_m.emplace_back(-0.05, 0.0, 0.15, 0.0);
  const DistanceMap map(maze);
  // 벽 중심, 벽에 붙은 위치, 판 밖
  for (const Eigen::Vector2d& pos : {Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(0.0, 0.021),
                                     Eigen::Vector2d(0.5, 0.5), Eigen::Vector2d(-1e300, 0.0)}) {
    const auto info = map.Query(pos);
    EXPECT_TRUE(std::isfinite(info.path_dist_m));
    EXPECT_GE(info.path_dist_m, 0.0);
    EXPECT_LE(info.path_dist_m, map.MaxPathDistM());
    EXPECT_NEAR(info.waypoint_dir.norm(), 1.0, 1e-9);
  }
}

TEST(DistanceMap, WaypointGoesAroundWallEnd) {
  // 출구는 벽 아래, 공은 벽 위: 벽(아래)이 아니라 열려 있는 왼쪽 끝을 향한다
  MazeGeometry maze = EmptyBoard();
  maze.walls_m.emplace_back(-0.05, 0.0, 0.15, 0.0);
  maze.exit_m = Eigen::Vector2d(0.10, -0.10);
  const DistanceMap map(maze);
  const auto info = map.Query(Eigen::Vector2d(0.10, 0.03));
  EXPECT_LT(info.waypoint_dir.x(), -0.9);
}

TEST(DistanceMap, RejectsInvalidInput) {
  MazeGeometry maze = EmptyBoard();
  maze.ball_radius_m = 0.0;
  EXPECT_THROW(DistanceMap{maze}, std::invalid_argument);

  maze = EmptyBoard();
  maze.ball_radius_m = 0.2;  // 갈 수 있는 칸이 없다
  EXPECT_THROW(DistanceMap{maze}, std::invalid_argument);

  maze = EmptyBoard();
  maze.exit_m = Eigen::Vector2d(0.2, 0.0);
  EXPECT_THROW(DistanceMap{maze}, std::invalid_argument);

  DistanceMapConfig config;
  config.lookahead_m = 10.0;
  EXPECT_THROW(DistanceMap(EmptyBoard(), config), std::invalid_argument);
}

}  // namespace
