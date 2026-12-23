// PinholeBoardProjection의 투영·왜곡이 OpenCV(cv::projectPoints)와 같은지 확인한다. 카메라
// 보정(B)은 OpenCV로 내부 파라미터와 판 자세(solvePnP)를 구하므로, 같은 규약이어야 한다
#include <gtest/gtest.h>

#include <opencv2/calib3d.hpp>
#include <vector>

#include "twintilt/vision/pinhole_board_projection.hpp"

namespace {

using namespace twintilt::vision;  // 시험 파일 안에서만

constexpr double kPlaneM = 0.020;

struct Case {
  CameraIntrinsics k;
  cv::Vec3d rvec;
  cv::Vec3d tvec;
};

std::vector<Case> Cases() {
  CameraIntrinsics plain;
  plain.fx = 615.0;
  plain.fy = 612.0;
  plain.cx = 421.3;
  plain.cy = 243.8;
  CameraIntrinsics distorted = plain;
  distorted.distortion = {0.10, -0.20, 0.001, -0.0005, 0.05};
  CameraIntrinsics barrel = plain;
  barrel.distortion = {-0.08, 0.02, -0.0008, 0.0012, 0.0};
  // 카메라가 판 위 약 0.7 m에서 내려다보고, 판은 여러 방향으로 기운다 (rvec ≈ X축 180° 근처)
  return {
      {plain, {3.14159, 0.0, 0.0}, {0.0, 0.0, 0.7}},
      {distorted, {3.0, 0.2, -0.1}, {0.02, -0.03, 0.68}},
      {barrel, {2.9, -0.25, 0.15}, {-0.04, 0.01, 0.72}},
  };
}

cv::Mat CameraMatrix(const CameraIntrinsics& k) {
  return (cv::Mat_<double>(3, 3) << k.fx, 0.0, k.cx, 0.0, k.fy, k.cy, 0.0, 0.0, 1.0);
}

cv::Mat DistCoeffs(const CameraIntrinsics& k) {
  const auto& d = k.distortion;
  return (cv::Mat_<double>(1, 5) << d[0], d[1], d[2], d[3], d[4]);
}

PinholeBoardProjection Projection(const Case& c) {
  PinholeBoardProjection p(c.k, kPlaneM);
  EXPECT_TRUE(
      p.SetPose(BoardPose::FromRotationVector(Eigen::Vector3d(c.rvec[0], c.rvec[1], c.rvec[2]),
                                              Eigen::Vector3d(c.tvec[0], c.tvec[1], c.tvec[2]))));
  return p;
}

std::vector<cv::Point3d> BoardGrid() {
  std::vector<cv::Point3d> points;
  for (double x = -0.15; x <= 0.15 + 1e-9; x += 0.03) {
    for (double y = -0.145; y <= 0.145 + 1e-9; y += 0.029) {
      points.emplace_back(x, y, kPlaneM);
    }
  }
  return points;
}

TEST(PinholeBoardProjectionOpenCv, BoardToPixelMatchesProjectPoints) {
  for (const Case& c : Cases()) {
    const PinholeBoardProjection p = Projection(c);
    const std::vector<cv::Point3d> points = BoardGrid();
    std::vector<cv::Point2d> expected;
    cv::projectPoints(points, c.rvec, c.tvec, CameraMatrix(c.k), DistCoeffs(c.k), expected);
    for (size_t i = 0; i < points.size(); ++i) {
      const auto px = p.BoardToPixel(Eigen::Vector2d(points[i].x, points[i].y));
      ASSERT_TRUE(px.has_value()) << i;
      EXPECT_NEAR(px->x(), expected[i].x, 1e-6) << i;
      EXPECT_NEAR(px->y(), expected[i].y, 1e-6) << i;
    }
  }
}

TEST(PinholeBoardProjectionOpenCv, PixelToBoardInvertsProjectPoints) {
  for (const Case& c : Cases()) {
    const PinholeBoardProjection p = Projection(c);
    const std::vector<cv::Point3d> points = BoardGrid();
    std::vector<cv::Point2d> pixels;
    cv::projectPoints(points, c.rvec, c.tvec, CameraMatrix(c.k), DistCoeffs(c.k), pixels);
    for (size_t i = 0; i < points.size(); ++i) {
      const auto board = p.PixelToBoard(Eigen::Vector2d(pixels[i].x, pixels[i].y));
      ASSERT_TRUE(board.has_value()) << i;
      // 0.001 mm
      EXPECT_NEAR(board->x(), points[i].x, 1e-6) << i;
      EXPECT_NEAR(board->y(), points[i].y, 1e-6) << i;
    }
  }
}

}  // namespace
