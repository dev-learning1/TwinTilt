#include "twintilt/sim/distance_map.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>

#include "twintilt/check.hpp"

namespace twintilt::sim {
namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kSqrt2 = 1.41421356237309504880;
constexpr double kMaxCells = 1e7;  // 잘못된 입력으로 메모리를 다 쓰지 않게 하는 상한

// 이웃 8칸. 거리가 같으면 앞에 있는 상하좌우를 고른다
struct Step {
  int dx;
  int dy;
};
constexpr std::array<Step, 8> kSteps{
    {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}}};

void Validate(const MazeGeometry& maze, const DistanceMapConfig& config) {
  RequirePositiveFinite("DistanceMap: board_size_m.x", maze.board_size_m.x());
  RequirePositiveFinite("DistanceMap: board_size_m.y", maze.board_size_m.y());
  RequirePositiveFinite("DistanceMap: wall_thickness_m", maze.wall_thickness_m);
  RequirePositiveFinite("DistanceMap: ball_radius_m", maze.ball_radius_m);
  RequirePositiveFinite("DistanceMap: grid_m", config.grid_m);
  RequirePositiveFinite("DistanceMap: lookahead_m", config.lookahead_m);
  RequirePositiveFinite("DistanceMap: exit_direct_radius_m", config.exit_direct_radius_m);
  for (const Eigen::Vector4d& wall : maze.walls_m) {
    if (!wall.allFinite()) {
      throw std::invalid_argument("DistanceMap: walls_m에 NaN·inf가 있습니다");
    }
  }
  if (!maze.exit_m.allFinite() ||
      (maze.exit_m.cwiseAbs().array() > maze.board_size_m.array() / 2.0).any()) {
    throw std::invalid_argument("DistanceMap: exit_m이 판 안에 있지 않습니다");
  }
  const double nx = maze.board_size_m.x() / config.grid_m;
  const double ny = maze.board_size_m.y() / config.grid_m;
  if (nx < 0.5 || ny < 0.5 || nx * ny > kMaxCells) {
    throw std::invalid_argument("DistanceMap: grid_m이 판 크기에 비해 너무 크거나 작습니다");
  }
  if (config.lookahead_m / config.grid_m >= DistanceMap::kMaxLookaheadCells - 1) {
    throw std::invalid_argument("DistanceMap: lookahead_m / grid_m이 경로 버퍼보다 큽니다");
  }
}

// 대각선 이동 규칙 (obs_spec 3.2.1절): (x, y)에서 (dx, dy) 대각선으로 갈 때, 그 대각선을 끼고 있는
// 두 칸이 모두 막혔으면 갈 수 없다. passable(ix, iy)는 그 칸을 지날 수 있는지 알려 준다
template <typename Passable>
bool CanCrossDiagonal(int x, int y, int dx, int dy, const Passable& passable) {
  return passable(x + dx, y) || passable(x, y + dy);
}

// (x, y)에서 갈 수 있는 이웃마다 visit(ix, iy, diagonal)을 부른다
template <typename Passable, typename Visit>
void ForEachNeighbor(int x, int y, int nx, int ny, const Passable& passable, const Visit& visit) {
  for (const Step& step : kSteps) {
    const int xx = x + step.dx;
    const int yy = y + step.dy;
    if (xx < 0 || xx >= nx || yy < 0 || yy >= ny || !passable(xx, yy)) {
      continue;
    }
    const bool diagonal = step.dx != 0 && step.dy != 0;
    if (diagonal && !CanCrossDiagonal(x, y, step.dx, step.dy, passable)) {
      continue;
    }
    visit(xx, yy, diagonal);
  }
}

double DistanceToSegment(const Eigen::Vector2d& p, const Eigen::Vector2d& a,
                         const Eigen::Vector2d& b) {
  const Eigen::Vector2d ab = b - a;
  const double length_sq = ab.squaredNorm();
  const double t = length_sq > 0.0 ? std::clamp((p - a).dot(ab) / length_sq, 0.0, 1.0) : 0.0;
  return (p - (a + t * ab)).norm();
}

}  // namespace

DistanceMap::DistanceMap(const MazeGeometry& maze, const DistanceMapConfig& config)
    : config_(config), half_size_m_(maze.board_size_m / 2.0), exit_m_(maze.exit_m) {
  Validate(maze, config);
  nx_ = static_cast<int>(std::llround(maze.board_size_m.x() / config_.grid_m));
  ny_ = static_cast<int>(std::llround(maze.board_size_m.y() / config_.grid_m));

  // 외벽 중심선은 벽 안쪽 면이 판 안쪽 경계에 오도록 둔다 (Maze.outer_walls_m과 같다)
  const double cx = half_size_m_.x() + maze.wall_thickness_m / 2.0;
  const double cy = half_size_m_.y() + maze.wall_thickness_m / 2.0;
  std::vector<Eigen::Vector4d> walls = maze.walls_m;
  walls.emplace_back(-cx, -cy, cx, -cy);
  walls.emplace_back(cx, -cy, cx, cy);
  walls.emplace_back(cx, cy, -cx, cy);
  walls.emplace_back(-cx, cy, -cx, -cy);

  // 장애물: 벽 중심선까지 거리 < 벽 두께/2 + 공 반지름. 벽마다 둘레 상자 안의 칸만 본다
  const double limit_m = maze.wall_thickness_m / 2.0 + maze.ball_radius_m;
  std::vector<std::uint8_t> blocked(static_cast<std::size_t>(nx_) * ny_, 0);
  for (const Eigen::Vector4d& wall : walls) {
    const Eigen::Vector2d a = wall.head<2>();
    const Eigen::Vector2d b = wall.tail<2>();
    const Eigen::Vector2d margin = Eigen::Vector2d::Constant(limit_m);
    const int first = CellAt(a.cwiseMin(b) - margin);
    const int last = CellAt(a.cwiseMax(b) + margin);
    for (int iy = first / nx_; iy <= last / nx_; ++iy) {
      for (int ix = first % nx_; ix <= last % nx_; ++ix) {
        if (DistanceToSegment(CellCenterM(Index(ix, iy)), a, b) < limit_m) {
          blocked[Index(ix, iy)] = 1;
        }
      }
    }
  }

  BuildDistances(blocked);
  BuildNearestCells();
}

void DistanceMap::BuildDistances(const std::vector<std::uint8_t>& blocked) {
  // 출구 칸이 장애물이면 출구에 가장 가까운 빈 칸에서 시작한다
  int source = CellAt(exit_m_);
  if (blocked[source]) {
    double best_sq = kInf;
    for (int i = 0; i < static_cast<int>(blocked.size()); ++i) {
      const double sq = (CellCenterM(i) - exit_m_).squaredNorm();
      if (!blocked[i] && sq < best_sq) {
        best_sq = sq;
        source = i;
      }
    }
    if (best_sq == kInf) {
      throw std::invalid_argument("DistanceMap: 출구로 갈 수 있는 칸이 없습니다");
    }
  }

  dist_m_.assign(blocked.size(), kInf);
  dist_m_[source] = 0.0;
  using Entry = std::pair<double, int>;
  std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue;
  queue.emplace(0.0, source);
  const auto passable = [&](int x, int y) { return !blocked[Index(x, y)]; };
  while (!queue.empty()) {
    const auto [dist, index] = queue.top();
    queue.pop();
    if (dist > dist_m_[index]) {
      continue;
    }
    max_path_dist_m_ = std::max(max_path_dist_m_, dist);
    ForEachNeighbor(index % nx_, index / nx_, nx_, ny_, passable,
                    [&, dist = dist](int xx, int yy, bool diagonal) {
                      const double next_dist = dist + config_.grid_m * (diagonal ? kSqrt2 : 1.0);
                      if (next_dist < dist_m_[Index(xx, yy)]) {
                        dist_m_[Index(xx, yy)] = next_dist;
                        queue.emplace(next_dist, Index(xx, yy));
                      }
                    });
  }
  if (max_path_dist_m_ <= 0.0) {
    throw std::invalid_argument("DistanceMap: 출구 칸 말고는 출구로 갈 수 있는 칸이 없습니다");
  }
}

// 칸마다 유클리드 거리가 가장 가까운 갈 수 있는 칸을 구한다.
// 열마다 가장 가까운 행을 찾은 뒤, 행마다 포물선 아래 껍질을 훑는다 (Felzenszwalb 거리 변환)
void DistanceMap::BuildNearestCells() {
  std::vector<int> column_row(dist_m_.size(), -1);  // 같은 열에서 가장 가까운 갈 수 있는 행
  for (int x = 0; x < nx_; ++x) {
    int below = -1;
    for (int y = 0; y < ny_; ++y) {
      if (Reachable(x, y)) {
        below = y;
      }
      column_row[Index(x, y)] = below;
    }
    int above = -1;
    for (int y = ny_ - 1; y >= 0; --y) {
      if (Reachable(x, y)) {
        above = y;
      }
      int& row = column_row[Index(x, y)];
      if (above >= 0 && (row < 0 || above - y < y - row)) {
        row = above;
      }
    }
  }

  nearest_.resize(dist_m_.size());
  std::vector<int> hull(nx_);     // 아래 껍질을 이루는 열
  std::vector<double> from(nx_);  // hull[k]가 가장 가까워지기 시작하는 x
  for (int y = 0; y < ny_; ++y) {
    const auto height = [&](int x) {
      const double dy = column_row[Index(x, y)] - y;
      return dy * dy + static_cast<double>(x) * x;
    };
    int size = 0;
    for (int x = 0; x < nx_; ++x) {
      if (column_row[Index(x, y)] < 0) {
        continue;
      }
      double start = -kInf;
      while (size > 0) {
        const int prev = hull[size - 1];
        start = (height(x) - height(prev)) / (2.0 * (x - prev));
        if (start > from[size - 1]) {
          break;
        }
        --size;
      }
      hull[size] = x;
      from[size] = size == 0 ? -kInf : start;
      ++size;
    }
    int k = 0;
    for (int x = 0; x < nx_; ++x) {
      while (k + 1 < size && from[k + 1] < x) {
        ++k;
      }
      nearest_[Index(x, y)] = Index(hull[k], column_row[Index(hull[k], y)]);
    }
  }
}

bool DistanceMap::Reachable(int ix, int iy) const noexcept { return dist_m_[Index(ix, iy)] < kInf; }

int DistanceMap::CellAt(const Eigen::Vector2d& pos_m) const noexcept {
  const auto axis = [&](int i, int count) {
    const double cell = std::floor((pos_m[i] + half_size_m_[i]) / config_.grid_m);
    return static_cast<int>(std::clamp(cell, 0.0, count - 1.0));
  };
  return Index(axis(0, nx_), axis(1, ny_));
}

Eigen::Vector2d DistanceMap::CellCenterM(int index) const noexcept {
  return Eigen::Vector2d((index % nx_ + 0.5) * config_.grid_m - half_size_m_.x(),
                         (index / nx_ + 0.5) * config_.grid_m - half_size_m_.y());
}

double DistanceMap::InterpolatedDistM(const Eigen::Vector2d& pos_m) const noexcept {
  const int cell = CellAt(pos_m);
  // 공이 장애물·도달 불가 칸에 있으면 가장 가까운 갈 수 있는 칸의 값
  if (!(dist_m_[cell] < kInf)) {
    return dist_m_[nearest_[cell]];
  }
  const double fx =
      std::clamp((pos_m.x() + half_size_m_.x()) / config_.grid_m - 0.5, 0.0, nx_ - 1.0);
  const double fy =
      std::clamp((pos_m.y() + half_size_m_.y()) / config_.grid_m - 0.5, 0.0, ny_ - 1.0);
  const int x0 = static_cast<int>(fx);
  const int y0 = static_cast<int>(fy);
  const double tx = fx - x0;
  const double ty = fy - y0;

  double sum = 0.0;
  double weight_sum = 0.0;
  for (int j = 0; j < 2; ++j) {
    for (int i = 0; i < 2; ++i) {
      const int x = std::min(x0 + i, nx_ - 1);
      const int y = std::min(y0 + j, ny_ - 1);
      const double weight = (i ? tx : 1.0 - tx) * (j ? ty : 1.0 - ty);
      if (Reachable(x, y)) {
        sum += weight * dist_m_[Index(x, y)];
        weight_sum += weight;
      }
    }
  }
  // 공이 속한 칸이 4칸 중 하나라 weight_sum > 0이다
  return weight_sum > 0.0 ? sum / weight_sum : dist_m_[cell];
}

// 선분이 지나는 칸을 차례로 확인한다 (Amanatides-Woo 격자 순회)
bool DistanceMap::IsVisible(const Eigen::Vector2d& from_m,
                            const Eigen::Vector2d& to_m) const noexcept {
  const int start = CellAt(from_m);
  const int goal = CellAt(to_m);
  int x = start % nx_;
  int y = start / nx_;
  if (!Reachable(x, y)) {
    return false;
  }
  const int gx = goal % nx_;
  const int gy = goal / nx_;
  const int step_x = gx > x ? 1 : -1;
  const int step_y = gy > y ? 1 : -1;

  const Eigen::Vector2d origin = (from_m + half_size_m_) / config_.grid_m;
  const Eigen::Vector2d delta = (to_m - from_m) / config_.grid_m;
  // 선분 매개변수 t(0~1)로 나타낸 다음 세로·가로 격자선까지의 거리와 한 칸 간격
  const double dt_x = delta.x() != 0.0 ? 1.0 / std::abs(delta.x()) : kInf;
  const double dt_y = delta.y() != 0.0 ? 1.0 / std::abs(delta.y()) : kInf;
  double t_x = x != gx ? (x + (step_x > 0 ? 1 : 0) - origin.x()) / delta.x() : kInf;
  double t_y = y != gy ? (y + (step_y > 0 ? 1 : 0) - origin.y()) / delta.y() : kInf;

  while (x != gx || y != gy) {
    constexpr double kCornerEps = 1e-9;
    if (x != gx && y != gy && std::abs(t_x - t_y) < kCornerEps) {
      // 격자 모서리를 정확히 지나면 대각선 이동 규칙을 그대로 쓴다
      const auto passable = [this](int ix, int iy) { return Reachable(ix, iy); };
      if (!CanCrossDiagonal(x, y, step_x, step_y, passable)) {
        return false;
      }
      x += step_x;
      y += step_y;
      t_x += dt_x;
      t_y += dt_y;
    } else if (x != gx && (y == gy || t_x < t_y)) {
      x += step_x;
      t_x += dt_x;
    } else {
      y += step_y;
      t_y += dt_y;
    }
    if (!Reachable(x, y)) {
      return false;
    }
  }
  return true;
}

// 8방향 격자에는 길이가 같은 최단 경로가 여럿이다. 아무거나 고르면 대각선과 직선이 꺾여 경유점
// 방향이 크게 틀어지므로, 출구로 그은 직선에 가장 가까운 경로를 따라간다
int DistanceMap::NextCell(int cell, const Eigen::Vector2d& line_start_m) const noexcept {
  constexpr double kSameLengthEps = 1e-9;  // 더하는 순서에 따른 부동소수점 오차 [m]
  const Eigen::Vector2d line = exit_m_ - line_start_m;
  const auto passable = [this](int x, int y) { return Reachable(x, y); };
  int best = cell;
  double best_offset = kInf;
  ForEachNeighbor(cell % nx_, cell / nx_, nx_, ny_, passable, [&](int x, int y, bool diagonal) {
    const int next = Index(x, y);
    const double step_m = config_.grid_m * (diagonal ? kSqrt2 : 1.0);
    if (dist_m_[next] + step_m > dist_m_[cell] + kSameLengthEps) {
      return;  // 최단 경로가 아니다
    }
    const Eigen::Vector2d rel = CellCenterM(next) - line_start_m;
    const double offset = std::abs(rel.x() * line.y() - rel.y() * line.x());
    if (offset < best_offset) {
      best_offset = offset;
      best = next;
    }
  });
  return best;
}

Eigen::Vector2d DistanceMap::ClampToBoard(const Eigen::Vector2d& pos_m) const noexcept {
  return pos_m.cwiseMax(-half_size_m_).cwiseMin(half_size_m_);
}

Eigen::Vector2d DistanceMap::WaypointM(const Eigen::Vector2d& ball_pos_m) const noexcept {
  const Eigen::Vector2d pos_m = ClampToBoard(ball_pos_m);
  int cell = CellAt(pos_m);
  // 시야를 재는 시작점. 공이 장애물 칸에 있으면 가장 가까운 갈 수 있는 칸 중심에서 잰다
  Eigen::Vector2d eye_m = pos_m;
  if (!(dist_m_[cell] < kInf)) {
    cell = nearest_[cell];
    eye_m = CellCenterM(cell);
  }

  std::array<int, kMaxLookaheadCells> path;
  int size = 0;
  path[size++] = cell;
  double length_m = 0.0;
  while (size < kMaxLookaheadCells) {
    const int next = NextCell(cell, eye_m);
    if (next == cell) {
      break;  // 출구 칸
    }
    const bool diagonal = next % nx_ != cell % nx_ && next / nx_ != cell / nx_;
    length_m += config_.grid_m * (diagonal ? kSqrt2 : 1.0);
    if (length_m > config_.lookahead_m + 1e-12) {
      break;
    }
    cell = next;
    path[size++] = cell;
  }

  for (int i = size - 1; i > 0; --i) {
    const Eigen::Vector2d candidate_m = CellCenterM(path[i]);
    if (IsVisible(eye_m, candidate_m)) {
      return candidate_m;
    }
  }
  // 보이는 점이 없으면 바로 다음 칸
  return CellCenterM(path[size > 1 ? 1 : 0]);
}

PathInfo DistanceMap::Query(const Eigen::Vector2d& ball_pos_m) const noexcept {
  const Eigen::Vector2d pos_m = ClampToBoard(ball_pos_m);
  PathInfo info;
  info.path_dist_m = InterpolatedDistM(pos_m);
  const Eigen::Vector2d target_m =
      info.path_dist_m < config_.exit_direct_radius_m ? exit_m_ : WaypointM(pos_m);
  const Eigen::Vector2d to_target = target_m - pos_m;
  const double norm = to_target.norm();
  if (norm > 0.0) {
    info.waypoint_dir = to_target / norm;
  }
  return info;
}

}  // namespace twintilt::sim
