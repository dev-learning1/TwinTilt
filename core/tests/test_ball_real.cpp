// 12.20 실물 영상으로 공 추적 경로(판 자세 → 투영 → BallTracker)를 확인한다 (tests/data/ball_real/README.md)
#include <gtest/gtest.h>
#include <yaml-cpp/yaml.h>

#include <opencv2/imgcodecs.hpp>
#include <string>
#include <vector>

#include "twintilt/vision/ball_tracker.hpp"
#include "twintilt/vision/board_pose.hpp"
#include "twintilt/vision/camera_calibration.hpp"
#include "twintilt/vision/pinhole_board_projection.hpp"

namespace {

using namespace twintilt::vision;  // 시험 파일 안에서만

const std::string kDataDir = TWINTILT_BALL_REAL_DATA_DIR;

struct Maze {
  Eigen::Vector2d board_size_m;
  double ball_radius_m;
  Eigen::Vector2d exit_m;
  double exit_radius_m;
};

Maze LoadMaze() {
  const YAML::Node root = YAML::LoadFile(TWINTILT_REAL_MAZE_YAML);
  const auto size = root["board_size_m"].as<std::vector<double>>();
  const auto exit = root["exit_m"].as<std::vector<double>>();
  return {{size[0], size[1]}, root["ball_radius_m"].as<double>(), {exit[0], exit[1]}, root["exit_radius_m"].as<double>()};
}

// 한 장면: 판 자세를 추정해 투영을 맞추고 공을 찾는다
struct Scene {
  cv::Mat image;
  std::optional<PinholeBoardProjection> projection;
  FrameResult result;
};

Scene Track(const std::string& name) {
  const Maze maze = LoadMaze();
  const CameraCalibration calibration = LoadCalibration(kDataDir + "/intrinsics.json");
  Scene scene;
  scene.image = cv::imread(kDataDir + "/" + name);
  if (scene.image.empty()) return scene;
  BoardPoseEstimator estimator(LoadBoardPoseConfig(TWINTILT_BOARD_MARKERS_YAML), calibration.camera);
  const auto pose = estimator.Update(0.0, scene.image);
  if (!pose) return scene;
  scene.projection.emplace(calibration.camera, maze.ball_radius_m);
  if (!scene.projection->SetPose(pose->pose)) {
    scene.projection.reset();
    return scene;
  }
  BallTrackerConfig config;
  config.board_size_m = maze.board_size_m;
  config.ball_radius_m = maze.ball_radius_m;
  BallTracker tracker(config);
  scene.result = tracker.ProcessFrame(0.0, scene.image, *scene.projection);
  return scene;
}

// 불 끈 방(따뜻한 조명)에서는 판 밖에도 주황 덩어리가 생긴다. 로봇 팔(채움 0.40)은 모양 검사에서 빠지지만,
// 영상 오른쪽 아래의 작은 덩어리(반지름 약 7 px)는 검사를 통과한다. 판 영역 안에서만 찾으므로 후보가 되지 않는다
TEST(BallReal, IgnoresOffBoardOrangeUnderWarmLight) {
  const Maze maze = LoadMaze();
  const Scene scene = Track("center.jpg");
  ASSERT_TRUE(scene.projection.has_value()) << "판 자세를 추정하지 못했다";
  BallDetector detector;
  int off_board = 0;
  for (const BallDetection& c : detector.DetectCandidates(scene.image)) {
    const auto m = scene.projection->PixelToBoard(c.center_px);
    if (!m || !IsBallOnBoard(*m, maze.board_size_m, maze.ball_radius_m)) ++off_board;
  }
  EXPECT_GE(off_board, 1) << "영상 전체에는 판 밖 후보가 있어야 시험이 의미 있다";

  ASSERT_EQ(scene.result.status, FrameResult::Status::kUpdated);
  EXPECT_NEAR(scene.result.board_m->x(), 0.0243, 0.002);
  EXPECT_NEAR(scene.result.board_m->y(), -0.0149, 0.002);
}

TEST(BallReal, CornerMatchesWalls) {
  const Scene scene = Track("corner_tl_lit.jpg");
  ASSERT_EQ(scene.result.status, FrameResult::Status::kUpdated);
  EXPECT_NEAR(scene.result.board_m->x(), -0.1300, 0.003);
  EXPECT_NEAR(scene.result.board_m->y(), 0.1265, 0.003);
}

// 출구 좌표(미로 파일)가 실물 구멍과 맞는지: 공이 구멍 가장자리에 닿아 있으면 중심 거리 = 공 반지름 + 구멍 반지름
TEST(BallReal, ExitHoleMatchesMazeFile) {
  const Maze maze = LoadMaze();
  const Scene scene = Track("exit_near.jpg");
  ASSERT_EQ(scene.result.status, FrameResult::Status::kUpdated);
  EXPECT_NEAR(scene.result.board_m->y(), -maze.board_size_m.y() / 2.0 + maze.ball_radius_m, 0.003);
  EXPECT_NEAR((*scene.result.board_m - maze.exit_m).norm(), maze.ball_radius_m + maze.exit_radius_m, 0.003);
}

// 위쪽 막다른 칸(A 자리)에서 칸막이 "9 가로"에 붙인 공. 미로 파일대로면 y 121.5 mm인데 약 4.5 mm 크게 읽힌다.
// 12.20 재확인 결과 대부분은 칸막이 때문이 아니다: 같은 자리에서 공을 위 외벽에 붙여도 126.5 대신 130.2로 약 3.7 mm 크게 읽힌다.
// 칸막이가 공 아래 앞부분을 가려 생기는 몫은 약 1 mm다 (영상에서 덩어리 반지름 16.1 px, 가려지지 않으면 17.1 px).
// 실물 칸 폭도 미로 파일(45 mm)보다 1~2 mm 넓다 (configs/mazes/real.yaml 머리 주석). 원인을 찾아 보정하면 허용 범위를 줄인다
TEST(BallReal, TopPocketReadingIsBounded) {
  const Scene scene = Track("wall_A_lit.jpg");
  ASSERT_EQ(scene.result.status, FrameResult::Status::kUpdated);
  const double bias = scene.result.board_m->y() - 0.1215;
  EXPECT_GT(bias, 0.0) << "위쪽 가운데에서는 +y로 치우쳐 읽힌다";
  EXPECT_LT(bias, 0.006);
}

// 위쪽 막다른 칸(A 자리)에서 공을 위 외벽에 붙인 사진. 벽으로 정해지는 y는 126.5 mm인데 130.2 mm로 읽힌다 (12.20).
// 판 경계 여유가 5 mm면 경계(131.5)까지 1.3 mm만 남아 판 위의 공을 판 밖으로 버릴 수 있다. 여유를 10 mm로 늘린 이유다
TEST(BallReal, BallAgainstTopWallStaysOnBoard) {
  const Maze maze = LoadMaze();
  const Scene scene = Track("top_wall_A_lit.jpg");
  ASSERT_EQ(scene.result.status, FrameResult::Status::kUpdated) << "벽에 붙은 공을 판 밖으로 버렸다";
  const double expected_y = maze.board_size_m.y() / 2.0 - maze.ball_radius_m;
  EXPECT_NEAR(scene.result.board_m->y(), expected_y, 0.005);
  const double limit_y = expected_y + BallTrackerConfig{}.on_board_margin_m;
  EXPECT_GE(limit_y - scene.result.board_m->y(), 0.005) << "판 경계까지 5 mm 이상 남아야 한다";
}

}  // namespace
