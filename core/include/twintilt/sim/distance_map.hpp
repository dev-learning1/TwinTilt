#pragma once

#include <Eigen/Core>
#include <cstdint>
#include <vector>

#include "twintilt/sim/path_query.hpp"

namespace twintilt::sim {

// 거리맵을 만들 미로 형상. 값은 미로 yaml(docs/obs_spec.md 2절)에서 온다. 좌표는 판 좌표계 [m]
struct MazeGeometry {
  // 판 안쪽 크기 [X, Y] [m]
  Eigen::Vector2d board_size_m = Eigen::Vector2d::Zero();
  // 내벽 중심선 [x1, y1, x2, y2] [m]. 외벽 4개는 board_size_m으로 안에서 추가한다
  std::vector<Eigen::Vector4d> walls_m;
  // 출구 구멍 중심 [m]
  Eigen::Vector2d exit_m = Eigen::Vector2d::Zero();
  double wall_thickness_m = 0.0;
  double ball_radius_m = 0.0;
};

// 거리맵 설정 (docs/obs_spec.md 3.2절)
struct DistanceMapConfig {
  // 격자 간격 [m]
  double grid_m = 0.0005;
  // 시야 제한 앞보기 거리 L [m]
  double lookahead_m = 0.050;
  // 출구까지 남은 경로 거리가 이보다 짧으면 출구 중심을 향한다 [m]
  double exit_direct_radius_m = 0.030;
};

// 8방향 다익스트라 거리맵. 생성자에서 표를 한 번 만들고, Query는 표만 읽는다.
//
// 칸 값은 칸 중심 기준이다. "갈 수 있는 칸"은 장애물이 아니고 출구까지 길이 있는 칸이다.
class DistanceMap final : public PathQuery {
 public:
  // 앞보기 경로 버퍼 크기 [칸]. lookahead_m / grid_m이 이보다 작아야 한다
  static constexpr int kMaxLookaheadCells = 1024;

  // 입력이 잘못되면(크기·두께·반지름이 양수가 아님, 출구로 갈 수 있는 칸이 없음 등)
  // std::invalid_argument를 던진다
  explicit DistanceMap(const MazeGeometry& maze, const DistanceMapConfig& config = {});

  // ball_pos_m: 판 좌표계 공 중심 위치 [m]. 판 밖이면 가장 가까운 판 안 위치로 자른다.
  // 유한한 값만 넘겨야 한다. 메모리 할당과 예외 없이 끝난다
  PathInfo Query(const Eigen::Vector2d& ball_pos_m) const noexcept override;

  // d_max: 갈 수 있는 칸들의 경로 거리 최댓값 [m]
  double MaxPathDistM() const noexcept override { return max_path_dist_m_; }

  // 시야 제한 앞보기로 정한 경유점 [m] (obs_spec 3.2.2절). 시험·확인용이며, 관측은 Query를 쓴다.
  // 출구 30mm 안에서 출구 중심을 향하는 처리는 Query가 한다
  Eigen::Vector2d WaypointM(const Eigen::Vector2d& ball_pos_m) const noexcept;

 private:
  void BuildDistances(const std::vector<std::uint8_t>& blocked);
  void BuildNearestCells();

  int Index(int ix, int iy) const noexcept { return iy * nx_ + ix; }
  bool Reachable(int ix, int iy) const noexcept;
  // 위치가 속한 칸 (판 밖이면 가장자리 칸)
  int CellAt(const Eigen::Vector2d& pos_m) const noexcept;
  Eigen::Vector2d CellCenterM(int index) const noexcept;
  // 쌍선형 보간 경로 거리 [m]
  double InterpolatedDistM(const Eigen::Vector2d& pos_m) const noexcept;
  // 두 점을 잇는 선분이 갈 수 있는 칸만 지나는지
  bool IsVisible(const Eigen::Vector2d& from_m, const Eigen::Vector2d& to_m) const noexcept;
  // 최단 경로의 다음 칸. 여러 개면 line_start_m에서 출구로 그은 직선에 가까운 칸. 없으면 자기 자신
  int NextCell(int cell, const Eigen::Vector2d& line_start_m) const noexcept;
  Eigen::Vector2d ClampToBoard(const Eigen::Vector2d& pos_m) const noexcept;

  DistanceMapConfig config_;
  Eigen::Vector2d half_size_m_;
  Eigen::Vector2d exit_m_;
  int nx_ = 0;
  int ny_ = 0;
  double max_path_dist_m_ = 0.0;
  std::vector<double> dist_m_;         // 칸에서 출구까지 거리. 갈 수 없는 칸은 inf
  std::vector<std::int32_t> nearest_;  // 가장 가까운 갈 수 있는 칸
};

}  // namespace twintilt::sim
