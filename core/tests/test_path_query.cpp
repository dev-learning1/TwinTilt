#include <gtest/gtest.h>

#include <Eigen/Core>

#include "twintilt/testing/empty_board_path_query.hpp"

namespace {

using twintilt::testing::EmptyBoardPathQuery;

// 인터페이스 약속(단위벡터, 출구에서 0)을 시험용 구현으로 확인한다.
// 실제 거리맵이 들어오면 같은 약속을 그 구현에도 시험한다.
TEST(PathQuery, EmptyBoardPointsToExit) {
  const EmptyBoardPathQuery query(Eigen::Vector2d(0.10, 0.0), 0.35);
  const twintilt::sim::PathQuery& base = query;

  const auto info = base.Query(Eigen::Vector2d(-0.05, 0.0));
  EXPECT_NEAR(info.path_dist_m, 0.15, 1e-12);
  EXPECT_NEAR(info.waypoint_dir.x(), 1.0, 1e-12);
  EXPECT_NEAR(info.waypoint_dir.y(), 0.0, 1e-12);
  EXPECT_NEAR(info.waypoint_dir.norm(), 1.0, 1e-12);
  EXPECT_DOUBLE_EQ(base.MaxPathDistM(), 0.35);
}

TEST(PathQuery, AtExitDirectionIsZero) {
  const EmptyBoardPathQuery query(Eigen::Vector2d(0.10, 0.02), 0.35);
  const auto info = query.Query(Eigen::Vector2d(0.10, 0.02));
  EXPECT_DOUBLE_EQ(info.path_dist_m, 0.0);
  EXPECT_TRUE(info.waypoint_dir.isZero());
}

}  // namespace
