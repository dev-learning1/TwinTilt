#include <gtest/gtest.h>
#include <yaml-cpp/yaml.h>

#include <Eigen/Geometry>
#include <cmath>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#include "twintilt/units.hpp"
#include "twintilt/vision/board_pose.hpp"

namespace {

using namespace twintilt::vision;  // 시험 파일 안에서만
using twintilt::DegToRad;

const CameraIntrinsics kCamera{617.0, 617.0, 423.5, 239.5, {}};  // 848×480, 가로 화각 69°

BoardPoseConfig Config() { return LoadBoardPoseConfig(TWINTILT_BOARD_MARKERS_YAML); }

// 0.7 m 위에서 내려다보는 카메라와 pitch·roll만큼 기운 판 (부호는 obs_spec 1절)
BoardPose Truth(double pitch_deg, double roll_deg) {
  BoardPose pose;
  pose.rotation = Eigen::Vector3d(1.0, -1.0, -1.0).asDiagonal() *
                  (Eigen::AngleAxisd(DegToRad(pitch_deg), Eigen::Vector3d::UnitY()) *
                   Eigen::AngleAxisd(-DegToRad(roll_deg), Eigen::Vector3d::UnitX()))
                      .toRotationMatrix();
  pose.translation_m = Eigen::Vector3d(0.01, -0.02, 0.70);
  return pose;
}

cv::Point2f Project(const BoardPose& pose, const Eigen::Vector3d& board,
                    const CameraIntrinsics& camera = kCamera) {
  const Eigen::Vector3d p = pose.rotation * board + pose.translation_m;
  return {static_cast<float>(camera.fx * p.x() / p.z() + camera.cx),
          static_cast<float>(camera.fy * p.y() / p.z() + camera.cy)};
}

// 흰 여백 5 mm가 있는 마커를 정답 자세로 투영해 그린다. ids에 있는 마커만 그린다
cv::Mat Render(const BoardPoseConfig& config, const BoardPose& pose, const std::vector<int>& ids) {
  cv::Mat image(480, 848, CV_8UC1, cv::Scalar(150));
  const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50);
  for (const auto& m : config.markers) {
    if (std::find(ids.begin(), ids.end(), m.id) == ids.end()) continue;
    constexpr int kSide = 240;
    constexpr int kMargin = 40;  // 5 mm (마커 30 mm = 240 px)
    cv::Mat marker;
    cv::aruco::drawMarker(dictionary, m.id, kSide, marker);
    cv::copyMakeBorder(marker, marker, kMargin, kMargin, kMargin, kMargin, cv::BORDER_CONSTANT,
                       cv::Scalar(255));
    const double h = 0.5 * config.marker_size_m * (kSide + 2 * kMargin) / kSide;
    const float e = static_cast<float>(marker.cols) - 0.5F;
    const std::vector<cv::Point2f> src{{-0.5F, -0.5F}, {e, -0.5F}, {e, e}, {-0.5F, e}};
    std::vector<cv::Point2f> dst;
    for (const auto& [x, y] : {std::pair{-h, h}, {h, h}, {h, -h}, {-h, -h}}) {
      dst.push_back(Project(pose, m.center_m + Eigen::Vector3d(x, y, 0.0)));
    }
    cv::warpPerspective(marker, image, cv::getPerspectiveTransform(src, dst), image.size(),
                        cv::INTER_LINEAR, cv::BORDER_TRANSPARENT);
  }
  return image;
}

// 정답 자세로 그린 공 중심 픽셀을 구한 자세의 PinholeBoardProjection으로 되돌린 최대 오차 [m]
double BallPlaneErrorM(const BoardPose& got, const BoardPose& truth,
                       const CameraIntrinsics& camera = kCamera) {
  PinholeBoardProjection projection(camera, 0.020);
  EXPECT_TRUE(projection.SetPose(got));
  double worst = 0.0;
  for (double x : {-0.13, 0.0, 0.13}) {
    for (double y : {-0.13, 0.0, 0.13}) {
      const cv::Point2f px = Project(truth, Eigen::Vector3d(x, y, 0.020), camera);
      const auto board = projection.PixelToBoard({px.x, px.y});
      EXPECT_TRUE(board.has_value());
      if (board) worst = std::max(worst, (*board - Eigen::Vector2d(x, y)).norm());
    }
  }
  return worst;
}

TEST(BoardPose, RecoversTiltedPose) {
  const BoardPoseConfig config = Config();
  BoardPoseEstimator estimator(config, kCamera);
  double worst_angle = 0.0, worst_ball = 0.0;
  for (double pitch : {-15.0, 0.0, 15.0}) {
    for (double roll : {-15.0, 0.0, 15.0}) {
      const BoardPose truth = Truth(pitch, roll);
      const auto got = estimator.Update(0.0, Render(config, truth, {0, 1, 2, 3}));
      ASSERT_TRUE(got.has_value()) << pitch << " " << roll;
      EXPECT_FALSE(got->held);
      EXPECT_EQ(got->marker_count, 4);
      const double angle =
          Eigen::AngleAxisd(got->pose.rotation * truth.rotation.transpose()).angle();
      worst_angle = std::max(worst_angle, std::abs(angle));
      worst_ball = std::max(worst_ball, BallPlaneErrorM(got->pose, truth));
    }
  }
  RecordProperty("worst_angle_deg", std::to_string(worst_angle / DegToRad(1.0)));
  RecordProperty("worst_ball_mm", std::to_string(worst_ball * 1000.0));
  EXPECT_LT(worst_angle, DegToRad(1.0));
  EXPECT_LT(worst_ball, 0.002);
}

// MuJoCo 천장 카메라 영상과 정답 자세 (tests/data/make_board_pose_data.py)
TEST(BoardPose, RecoversPoseFromMujocoRender) {
  const std::string dir = TWINTILT_BOARD_POSE_DATA_DIR;
  const YAML::Node truth_file = YAML::LoadFile(dir + "/truth.yaml");
  const YAML::Node k = truth_file["camera"];
  const CameraIntrinsics camera{
      k["fx"].as<double>(), k["fy"].as<double>(), k["cx"].as<double>(), k["cy"].as<double>(), {}};
  BoardPoseEstimator estimator(LoadBoardPoseConfig(dir + "/board_markers.yaml"), camera);
  ASSERT_GT(truth_file["cases"].size(), 0U);
  double worst_angle = 0.0, worst_ball = 0.0;
  for (const auto& node : truth_file["cases"]) {
    const auto name = node["image"].as<std::string>();
    const auto r = node["rotation"].as<std::vector<double>>();
    const auto t = node["translation_m"].as<std::vector<double>>();
    ASSERT_EQ(r.size(), 9U);
    ASSERT_EQ(t.size(), 3U);
    BoardPose truth;
    truth.rotation = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(r.data());
    truth.translation_m = Eigen::Vector3d(t[0], t[1], t[2]);

    const cv::Mat image = cv::imread(dir + "/" + name, cv::IMREAD_GRAYSCALE);
    ASSERT_FALSE(image.empty()) << name;
    estimator.Reset();
    const auto got = estimator.Update(0.0, image);
    ASSERT_TRUE(got.has_value()) << name;
    EXPECT_EQ(got->marker_count, 4) << name;
    const double angle = Eigen::AngleAxisd(got->pose.rotation * truth.rotation.transpose()).angle();
    worst_angle = std::max(worst_angle, std::abs(angle));
    worst_ball = std::max(worst_ball, BallPlaneErrorM(got->pose, truth, camera));
  }
  RecordProperty("worst_angle_deg", std::to_string(worst_angle / DegToRad(1.0)));
  RecordProperty("worst_ball_mm", std::to_string(worst_ball * 1000.0));
  EXPECT_LT(worst_angle, DegToRad(1.0));
  EXPECT_LT(worst_ball, 0.002);
}

TEST(BoardPose, WorksWithTwoMarkersButNotOne) {
  const BoardPoseConfig config = Config();
  const BoardPose truth = Truth(8.0, -5.0);
  BoardPoseEstimator estimator(config, kCamera);
  EXPECT_FALSE(estimator.Update(0.0, Render(config, truth, {2})).has_value());
  const auto got = estimator.Update(0.0, Render(config, truth, {0, 2}));
  ASSERT_TRUE(got.has_value());
  EXPECT_EQ(got->marker_count, 2);
  EXPECT_LT(BallPlaneErrorM(got->pose, truth), 0.004);
}

TEST(BoardPose, HoldsLastPoseForLimitedTime) {
  const BoardPoseConfig config = Config();
  BoardPoseEstimator estimator(config, kCamera);
  const cv::Mat empty(480, 848, CV_8UC1, cv::Scalar(150));
  EXPECT_FALSE(estimator.Update(0.0, empty).has_value());
  ASSERT_TRUE(estimator.Update(1.0, Render(config, Truth(0, 0), {0, 1, 2, 3})).has_value());
  const auto held = estimator.Update(1.05, empty);
  ASSERT_TRUE(held.has_value());
  EXPECT_TRUE(held->held);
  EXPECT_DOUBLE_EQ(held->t_sec, 1.0);  // 자세를 구한 프레임의 시각
  EXPECT_FALSE(estimator.Update(1.2, empty).has_value());
  estimator.Reset();
  EXPECT_FALSE(estimator.Update(1.01, empty).has_value());
}

// 설정의 마커 위치가 실제와 크게 다르면 재투영 오차로 버린다
TEST(BoardPose, RejectsLargeReprojectionError) {
  const BoardPoseConfig config = Config();
  BoardPoseConfig wrong = config;
  wrong.markers[0].center_m.x() += 0.04;
  BoardPoseEstimator estimator(wrong, kCamera);
  EXPECT_FALSE(estimator.Update(0.0, Render(config, Truth(0, 0), {0, 1, 2, 3})).has_value());
}

TEST(BoardPose, RejectsBadInput) {
  BoardPoseConfig config = Config();
  EXPECT_THROW(BoardPoseEstimator(config, CameraIntrinsics{}), std::invalid_argument);
  config.markers[1].id = config.markers[0].id;
  EXPECT_THROW(BoardPoseEstimator(config, kCamera), std::invalid_argument);
  BoardPoseEstimator estimator(Config(), kCamera);
  EXPECT_FALSE(estimator.Update(0.0, cv::Mat()).has_value());
}

}  // namespace
