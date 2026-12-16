// 거리맵 조회, IK, 안전 기능, 판 좌표 변환이 메모리를 할당하지 않는지 확인한다
// (CONVENTIONS.md 9.1절: 20Hz 실시간 루프)
#include <gtest/gtest.h>

#include <cstdlib>
#include <new>

#include "twintilt/control/ik_controller.hpp"
#include "twintilt/control/safety.hpp"
#include "twintilt/sim/distance_map.hpp"
#include "twintilt/testing/fr5_home.hpp"
#include "twintilt/vision/pinhole_board_projection.hpp"

namespace {
long g_allocations = 0;
}  // namespace

void* operator new(std::size_t size) {
  ++g_allocations;
  if (void* memory = std::malloc(size)) {
    return memory;
  }
  throw std::bad_alloc();
}
void operator delete(void* memory) noexcept { std::free(memory); }
void operator delete(void* memory, std::size_t) noexcept { std::free(memory); }

namespace {

TEST(DistanceMapRealtime, QueryDoesNotAllocate) {
  twintilt::sim::MazeGeometry maze;
  maze.board_size_m = Eigen::Vector2d(0.300, 0.293);
  maze.walls_m.emplace_back(-0.05, 0.0, 0.15, 0.0);
  maze.exit_m = Eigen::Vector2d(0.10, -0.10);
  maze.wall_thickness_m = 0.003;
  maze.ball_radius_m = 0.020;
  const twintilt::sim::DistanceMap map(maze);

  const long before = g_allocations;
  double sum = 0.0;
  for (int i = 0; i < 100; ++i) {
    for (int j = 0; j < 100; ++j) {
      sum += map.Query(Eigen::Vector2d(-0.16 + i * 0.0032, -0.15 + j * 0.003)).path_dist_m;
    }
  }
  EXPECT_EQ(g_allocations - before, 0);
  EXPECT_GT(sum, 0.0);
}

TEST(IkControllerRealtime, SolveDoesNotAllocate) {
  using namespace twintilt::control;
  const IkController ik(DefaultIkControllerConfig());
  DualJoints q = twintilt::testing::Fr5HomeJoints();

  const long before = g_allocations;
  for (int i = 0; i < 100; ++i) {
    q = ik.Solve(Eigen::Vector2d(0.002 * i, -0.001 * i), q).joints_rad;
  }
  EXPECT_EQ(g_allocations - before, 0);
}

TEST(SafetyRealtime, StepDoesNotAllocate) {
  using namespace twintilt::control;
  SafetyFilter safety(SafetyConfig{}, DefaultIkControllerConfig());
  const DualJoints home = twintilt::testing::Fr5HomeJoints();
  safety.OnFeedback(0, home[0], 0.0);
  safety.OnFeedback(1, home[1], 0.0);
  ASSERT_EQ(safety.Start(Eigen::Vector2d::Zero(), 0.0), StopReason::kNone);

  const long before = g_allocations;
  SafetyCommand command;
  for (int i = 1; i <= 100; ++i) {
    safety.OnFeedback(0, home[0], 0.05 * i);
    safety.OnFeedback(1, home[1], 0.05 * i);
    command = safety.Step(Eigen::Vector2d(0.2, -0.2), 0.05 * i);
  }
  EXPECT_EQ(g_allocations - before, 0);
  EXPECT_EQ(command.stop, StopReason::kNone);
}

TEST(PinholeBoardProjectionRealtime, ConversionsDoNotAllocate) {
  using namespace twintilt::vision;
  CameraIntrinsics k;
  k.fx = k.fy = 615.0;
  k.cx = 423.5;
  k.cy = 239.5;
  k.distortion = {0.10, -0.20, 0.001, -0.0005, 0.05};
  PinholeBoardProjection projection(k, 0.020);
  const Eigen::Vector3d rvec(3.0, 0.1, -0.05);  // 거의 아래를 보는 카메라
  const Eigen::Vector3d tvec(0.0, 0.0, 0.7);

  const long before = g_allocations;
  double sum = 0.0;
  for (int i = 0; i < 100; ++i) {
    projection.SetPose(BoardPose::FromRotationVector(rvec * (1.0 + 0.0001 * i), tvec));
    const auto px = projection.BoardToPixel(Eigen::Vector2d(-0.1 + 0.002 * i, 0.05));
    if (px) {
      const auto board = projection.PixelToBoard(*px);
      if (board) sum += board->x();
    }
  }
  EXPECT_EQ(g_allocations - before, 0);
  EXPECT_NE(sum, 0.0);
}

}  // namespace
