#include <gtest/gtest.h>

#include <Eigen/Geometry>
#include <filesystem>
#include <fstream>
#include <opencv2/imgproc.hpp>

#include "twintilt/units.hpp"
#include "twintilt/vision/camera_calibration.hpp"

namespace twintilt::vision {
namespace {

const CameraIntrinsics kCamera{600.0, 600.0, 440.0, 255.0, {}};

std::string TempFile(const std::string& name) {
  return (std::filesystem::temp_directory_path() / name).string();
}

// 알고 있는 카메라로 기울인 보정판을 그린다. 보정판 좌표는 왼쪽 아래가 원점이고 +y가 위다
cv::Mat Render(const CharucoBoardConfig& config, double pitch_deg, double yaw_deg,
               const Eigen::Vector3d& center_m) {
  constexpr int kPx = 100;  // 칸 하나의 픽셀
  cv::Mat drawn;
  MakeCharucoBoard(config)->draw({config.squares_x * kPx, config.squares_y * kPx}, drawn, 0, 1);
  cv::copyMakeBorder(drawn, drawn, 40, 40, 40, 40, cv::BORDER_CONSTANT, cv::Scalar(255));

  const Eigen::Matrix3d r = (Eigen::AngleAxisd(DegToRad(pitch_deg), Eigen::Vector3d::UnitX()) *
                             Eigen::AngleAxisd(DegToRad(yaw_deg), Eigen::Vector3d::UnitY()))
                                .toRotationMatrix() *
                            Eigen::Vector3d(1.0, -1.0, -1.0).asDiagonal();
  const double w = config.squares_x * config.square_m;
  const double h = config.squares_y * config.square_m;
  std::vector<cv::Point2f> src, dst;
  for (const auto& px :
       {cv::Point2f(0, 0), cv::Point2f(1, 0), cv::Point2f(1, 1), cv::Point2f(0, 1)}) {
    const float u = px.x * static_cast<float>(config.squares_x * kPx);
    const float v = px.y * static_cast<float>(config.squares_y * kPx);
    src.emplace_back(u + 39.5F, v + 39.5F);
    const Eigen::Vector3d p =
        r * Eigen::Vector3d((px.x - 0.5) * w, (0.5 - px.y) * h, 0.0) + center_m;
    dst.emplace_back(static_cast<float>(kCamera.fx * p.x() / p.z() + kCamera.cx),
                     static_cast<float>(kCamera.fy * p.y() / p.z() + kCamera.cy));
  }
  cv::Mat image(480, 848, CV_8UC1, cv::Scalar(150));
  cv::warpPerspective(drawn, image, cv::getPerspectiveTransform(src, dst), image.size(),
                      cv::INTER_LINEAR, cv::BORDER_TRANSPARENT);
  return image;
}

TEST(CameraCalibration, RecoversKnownCamera) {
  const CharucoBoardConfig board;
  std::vector<CharucoView> views;
  for (double pitch : {-30.0, 0.0, 30.0}) {
    for (double yaw : {-30.0, 0.0, 30.0}) {
      for (double x : {-0.12, 0.12}) {
        const auto view = DetectCharuco(Render(board, pitch, yaw, {x, pitch / 600.0, 0.55}), board);
        if (view) views.push_back(*view);
      }
    }
  }
  ASSERT_GE(views.size(), 10U);
  const CameraCalibration c = CalibrateCamera(views, {848, 480}, board);
  EXPECT_NEAR(c.camera.fx, kCamera.fx, 6.0);
  EXPECT_NEAR(c.camera.fy, kCamera.fy, 6.0);
  EXPECT_NEAR(c.camera.cx, kCamera.cx, 4.0);
  EXPECT_NEAR(c.camera.cy, kCamera.cy, 4.0);
  EXPECT_LT(c.rms_px, 0.5);
}

TEST(CameraCalibration, DescribesTilt) {
  const CharucoBoardConfig board;
  const auto flat = DetectCharuco(Render(board, 0.0, 0.0, {0.0, 0.0, 0.6}), board);
  const auto tilted = DetectCharuco(Render(board, 30.0, 0.0, {0.0, 0.0, 0.6}), board);
  ASSERT_TRUE(flat && tilted);
  EXPECT_LT(DescribeView(*flat, {848, 480}, board).tilt_deg, 5.0);
  EXPECT_NEAR(DescribeView(*tilted, {848, 480}, board).tilt_deg, 30.0, 4.0);
}

TEST(CameraCalibration, CoverageNeedsSpreadViews) {
  EXPECT_FALSE(MeasureCoverage({}).complete());
  std::vector<ViewStats> same(40, {0.5, 0.5, 0.3, 0.0});
  EXPECT_DOUBLE_EQ(MeasureCoverage(same).count, 1.0);
  EXPECT_DOUBLE_EQ(MeasureCoverage(same).x, 0.0);
  same.push_back({0.2, 0.3, 0.2, 30.0});
  same.push_back({0.8, 0.7, 0.4, 0.0});
  EXPECT_TRUE(MeasureCoverage(same).complete());
}

TEST(CameraCalibration, RejectsTooFewViews) {
  EXPECT_THROW(CalibrateCamera({}, {848, 480}, {}), std::invalid_argument);
}

TEST(CameraCalibration, FindsNothingInEmptyImage) {
  EXPECT_FALSE(DetectCharuco(cv::Mat(480, 848, CV_8UC1, cv::Scalar(150)), {}).has_value());
}

TEST(CameraCalibration, SavesAndLoads) {
  const CameraCalibration saved{
      {599.3, 599.6, 441.5, 251.0, {0.1262, -0.3307, -0.0007, 0.0087, 0.2495}}, 848, 480, 0.31, 69};
  const std::string path = TempFile("twintilt_calib_test.json");
  SaveCalibration(path, saved);
  const CameraCalibration loaded = LoadCalibration(path);
  EXPECT_DOUBLE_EQ(loaded.camera.fx, saved.camera.fx);
  EXPECT_DOUBLE_EQ(loaded.camera.cy, saved.camera.cy);
  EXPECT_EQ(loaded.camera.distortion, saved.camera.distortion);
  EXPECT_EQ(loaded.width, 848);
  EXPECT_EQ(loaded.views, 69);
  std::filesystem::remove(path);
}

TEST(CameraCalibration, RejectsBrokenFile) {
  const std::string path = TempFile("twintilt_calib_broken.json");
  std::ofstream(path) << "{\"image_width\": 848}";
  EXPECT_ANY_THROW(LoadCalibration(path));
  std::filesystem::remove(path);
}

TEST(CameraCalibration, BoardBounds) {
  EXPECT_TRUE(IsOnBoard({0.135, -0.131}));
  EXPECT_FALSE(IsOnBoard({-0.30, 0.0}));
  EXPECT_FALSE(IsOnBoard({0.0, 0.156}));
}

}  // namespace
}  // namespace twintilt::vision
