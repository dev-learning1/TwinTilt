#pragma once

#include <Eigen/Core>

#include "twintilt/sim/path_query.hpp"

namespace twintilt::testing {

// 시험용 거리맵: 벽 없는 판이라 경로 거리 = 출구까지 직선 거리, 경유점 = 출구 중심.
// 실제 거리맵(B)이 나오기 전에 obs_builder 시험(C++ GoogleTest, Python pytest)에 쓴다. 학습에는
// 쓰지 않는다.
class EmptyBoardPathQuery final : public sim::PathQuery {
 public:
  EmptyBoardPathQuery(const Eigen::Vector2d& exit_m, double max_path_dist_m)
      : exit_m_(exit_m), max_path_dist_m_(max_path_dist_m) {}

  sim::PathInfo Query(const Eigen::Vector2d& ball_pos_m) const noexcept override {
    const Eigen::Vector2d to_exit = exit_m_ - ball_pos_m;
    const double dist_m = to_exit.norm();
    sim::PathInfo info;
    info.path_dist_m = dist_m;
    info.waypoint_dir = dist_m > 0.0 ? Eigen::Vector2d(to_exit / dist_m) : Eigen::Vector2d::Zero();
    return info;
  }

  double MaxPathDistM() const noexcept override { return max_path_dist_m_; }

 private:
  Eigen::Vector2d exit_m_;
  double max_path_dist_m_;
};

}  // namespace twintilt::testing
