#include <gtest/gtest.h>

#include <opencv2/imgproc.hpp>
#include <stdexcept>

#include "twintilt/vision/ball_detector.hpp"

namespace {

using namespace twintilt::vision;  // 시험 파일 안에서만

// 판 색(연보라에 가까운 흰색)과 주황 공 (BGR)
const cv::Scalar kBoard(235, 222, 232);
const cv::Scalar kOrange(30, 130, 245);
const cv::Scalar kWallShadow(170, 160, 168);

cv::Mat Board(int cols = 848, int rows = 480) { return cv::Mat(rows, cols, CV_8UC3, kBoard); }

// 소수점 중심에 원을 그린다 (cv::circle의 shift로 1/256 px 정밀도)
void DrawBall(cv::Mat& img, const Eigen::Vector2d& center_px, double radius_px,
              const cv::Scalar& color = kOrange) {
  constexpr int kShift = 8;
  constexpr double kScale = 1 << kShift;
  cv::circle(img, cv::Point(cvRound(center_px.x() * kScale), cvRound(center_px.y() * kScale)),
             cvRound(radius_px * kScale), color, cv::FILLED, cv::LINE_AA, kShift);
}

TEST(BallDetector, FindsBallCenterWithSubpixelAccuracy) {
  BallDetector detector;
  for (const Eigen::Vector2d& center :
       {Eigen::Vector2d(424.3, 240.7), Eigen::Vector2d(100.5, 60.25),
        Eigen::Vector2d(700.8, 400.1)}) {
    cv::Mat img = Board();
    DrawBall(img, center, 20.0);
    const auto d = detector.Detect(img);
    ASSERT_TRUE(d.has_value());
    EXPECT_LT((d->center_px - center).norm(), 0.3) << center.transpose();
    EXPECT_NEAR(d->radius_px, 20.0, 1.5);
  }
}

TEST(BallDetector, ToleratesSpecularHighlightAndNoise) {
  BallDetector detector;
  cv::Mat img = Board();
  const Eigen::Vector2d center(300.0, 200.0);
  DrawBall(img, center, 20.0);
  // 천장 조명 반사: 공 위의 흰 점
  DrawBall(img, center + Eigen::Vector2d(-6.0, -6.0), 4.0, cv::Scalar(255, 255, 255));
  cv::Mat noise(img.size(), CV_16SC3);
  cv::randn(noise, 0, 6);
  cv::Mat noisy;
  img.convertTo(noisy, CV_16SC3);
  noisy += noise;
  noisy.convertTo(img, CV_8UC3);
  const auto d = detector.Detect(img);
  ASSERT_TRUE(d.has_value());
  EXPECT_LT((d->center_px - center).norm(), 1.0);
}

TEST(BallDetector, ReturnsNothingWithoutBall) {
  BallDetector detector;
  cv::Mat img = Board();
  // 벽 그림자, 회색 벽은 공이 아니다
  cv::rectangle(img, cv::Rect(100, 100, 300, 8), kWallShadow, cv::FILLED);
  EXPECT_FALSE(detector.Detect(img).has_value());
}

TEST(BallDetector, IgnoresSmallSpecksAndLongStripes) {
  BallDetector detector;
  cv::Mat img = Board();
  DrawBall(img, {50.0, 50.0}, 2.0);                                      // 너무 작음
  cv::rectangle(img, cv::Rect(200, 300, 200, 15), kOrange, cv::FILLED);  // 길쭉함
  EXPECT_FALSE(detector.Detect(img).has_value());
  const Eigen::Vector2d center(600.0, 150.0);
  DrawBall(img, center, 18.0);
  const auto d = detector.Detect(img);
  ASSERT_TRUE(d.has_value());
  EXPECT_LT((d->center_px - center).norm(), 0.5);
}

TEST(BallDetector, UsesHintToChooseAmongCandidates) {
  BallDetector detector;
  cv::Mat img = Board();
  DrawBall(img, {200.0, 200.0}, 22.0);  // 더 크다
  DrawBall(img, {600.0, 200.0}, 18.0);
  const auto largest = detector.Detect(img);
  ASSERT_TRUE(largest.has_value());
  EXPECT_NEAR(largest->center_px.x(), 200.0, 0.5);
  const auto near_hint = detector.Detect(img, {}, Eigen::Vector2d(580.0, 210.0));
  ASSERT_TRUE(near_hint.has_value());
  EXPECT_NEAR(near_hint->center_px.x(), 600.0, 0.5);
}

// 후보 목록에는 크기·모양 검사를 통과한 덩어리가 모두 들어 있다
TEST(BallDetector, ListsAllCandidates) {
  BallDetector detector;
  cv::Mat img = Board();
  DrawBall(img, {200.0, 200.0}, 18.0);
  DrawBall(img, {600.0, 300.0}, 30.0);
  cv::rectangle(img, cv::Rect(300, 400, 200, 15), kOrange, cv::FILLED);  // 길쭉해서 빠진다
  const auto& candidates = detector.DetectCandidates(img);
  ASSERT_EQ(candidates.size(), 2u);
  EXPECT_TRUE(detector.DetectCandidates(cv::Mat()).empty());
}

TEST(BallDetector, RoiLimitsSearchAndKeepsImageCoordinates) {
  BallDetector detector;
  cv::Mat img = Board();
  DrawBall(img, {200.0, 200.0}, 20.0);
  const Eigen::Vector2d inside(600.4, 300.6);
  DrawBall(img, inside, 20.0);
  const auto d = detector.Detect(img, cv::Rect(500, 200, 300, 200));
  ASSERT_TRUE(d.has_value());
  EXPECT_LT((d->center_px - inside).norm(), 0.3);
  // 영상 밖으로 나간 ROI는 잘라서 쓴다
  EXPECT_TRUE(detector.Detect(img, cv::Rect(500, 200, 1000, 1000)).has_value());
  EXPECT_FALSE(detector.Detect(img, cv::Rect(2000, 2000, 10, 10)).has_value());
}

TEST(BallDetector, RejectsWrongImageType) {
  BallDetector detector;
  EXPECT_FALSE(detector.Detect(cv::Mat()).has_value());
  EXPECT_FALSE(detector.Detect(cv::Mat(480, 848, CV_8UC1, cv::Scalar(0))).has_value());
}

TEST(BallDetector, ValidatesConfig) {
  BallDetectorConfig bad;
  bad.hue_min = 30;
  bad.hue_max = 10;
  EXPECT_THROW(BallDetector{bad}, std::invalid_argument);
  bad = {};
  bad.max_radius_px = 1.0;
  EXPECT_THROW(BallDetector{bad}, std::invalid_argument);
  bad = {};
  bad.min_fill_ratio = 1.5;
  EXPECT_THROW(BallDetector{bad}, std::invalid_argument);
}

}  // namespace
