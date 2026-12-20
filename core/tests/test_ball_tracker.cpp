#include <gtest/gtest.h>

#include <opencv2/imgproc.hpp>
#include <stdexcept>

#include "twintilt/vision/ball_tracker.hpp"

namespace {

using namespace twintilt::vision;  // 시험 파일 안에서만

constexpr double kFrameSec = 1.0 / 60.0;
constexpr double kPxPerM = 880.0;  // 0.7m 높이, 848×480, 가로 화각 69°
constexpr double kBallRadiusM = 0.020;
const cv::Scalar kBoard(235, 222, 232);
const cv::Scalar kOrange(30, 130, 245);

// 위에서 똑바로 내려다보는 가짜 변환: 판 중심이 영상 중심, +Y는 영상 위쪽
class TopDownProjection : public BoardProjection {
 public:
  std::optional<Eigen::Vector2d> PixelToBoard(const Eigen::Vector2d& px) const noexcept override {
    if (fail) return std::nullopt;
    return Eigen::Vector2d((px.x() - kCx) / kPxPerM, (kCy - px.y()) / kPxPerM);
  }
  std::optional<Eigen::Vector2d> BoardToPixel(const Eigen::Vector2d& m) const noexcept override {
    if (fail) return std::nullopt;
    return Eigen::Vector2d(kCx + m.x() * kPxPerM, kCy - m.y() * kPxPerM);
  }
  bool fail = false;

 private:
  static constexpr double kCx = 424.0;
  static constexpr double kCy = 240.0;
};

void DrawCircle(cv::Mat& img, const Eigen::Vector2d& center_px, double radius_px) {
  constexpr int kShift = 8;
  constexpr double kScale = 1 << kShift;
  cv::circle(img, cv::Point(cvRound(center_px.x() * kScale), cvRound(center_px.y() * kScale)),
             cvRound(radius_px * kScale), kOrange, cv::FILLED, cv::LINE_AA, kShift);
}

cv::Mat Frame(const TopDownProjection& proj, const std::optional<Eigen::Vector2d>& ball_m) {
  cv::Mat img(480, 848, CV_8UC3, kBoard);
  if (ball_m) DrawCircle(img, *proj.BoardToPixel(*ball_m), kBallRadiusM * kPxPerM);
  return img;
}

TEST(BallTracker, TracksRollingBallInBoardCoordinates) {
  BallTracker tracker;
  TopDownProjection proj;
  const Eigen::Vector2d p0(-0.10, 0.08), v(0.3, -0.15);
  double t = 0.0;
  for (int i = 0; i < 40; ++i, t += kFrameSec) {
    const Eigen::Vector2d truth = p0 + v * t;
    const FrameResult r = tracker.ProcessFrame(t, Frame(proj, truth), proj);
    ASSERT_EQ(r.status, FrameResult::Status::kUpdated) << i;
    EXPECT_EQ(r.searched_full_frame, i == 0) << i;  // 처음만 전체를 찾는다
    ASSERT_TRUE(r.board_m.has_value());
    EXPECT_LT((*r.board_m - truth).norm(), 0.0005) << i;  // 검출 오차 0.5mm 이하
  }
  const double t_last = t - kFrameSec;
  const auto e = tracker.Estimate(t_last + 0.05);
  ASSERT_TRUE(e.has_value());
  EXPECT_LT((e->pos_m - (p0 + v * (t_last + 0.05))).norm(), 0.002);
  EXPECT_LT((e->vel_mps - v).norm(), 0.02);
}

// 예측 영역 밖의 주황 물체(더 커도)는 무시한다
TEST(BallTracker, IgnoresDistractorOutsidePredictedArea) {
  BallTracker tracker;
  TopDownProjection proj;
  double t = 0.0;
  for (int i = 0; i < 20; ++i, t += kFrameSec) {
    cv::Mat img = Frame(proj, Eigen::Vector2d(0.05, 0.0));
    if (i > 0) DrawCircle(img, *proj.BoardToPixel({-0.12, 0.10}), 30.0);
    const FrameResult r = tracker.ProcessFrame(t, img, proj);
    ASSERT_TRUE(r.board_m.has_value());
    EXPECT_NEAR(r.board_m->x(), 0.05, 0.001) << i;
  }
}

// 그리퍼 등에 잠깐 가려도 예측으로 버티고, 0.5초를 넘으면 놓친다
TEST(BallTracker, CoastsThroughOcclusionThenLosesBall) {
  BallTracker tracker;
  TopDownProjection proj;
  double t = 0.0;
  for (int i = 0; i < 10; ++i, t += kFrameSec) {
    tracker.ProcessFrame(t, Frame(proj, Eigen::Vector2d(0.0, 0.0)), proj);
  }
  const double t_seen = t - kFrameSec;
  const cv::Mat empty = Frame(proj, std::nullopt);
  for (; t < t_seen + 0.3; t += kFrameSec) {
    EXPECT_EQ(tracker.ProcessFrame(t, empty, proj).status, FrameResult::Status::kNotFound);
  }
  EXPECT_TRUE(tracker.Estimate(t_seen + 0.3).has_value());
  EXPECT_FALSE(tracker.Estimate(t_seen + 0.6).has_value());
  // 다시 보이면 새로 시작한다
  const FrameResult r =
      tracker.ProcessFrame(t_seen + 0.7, Frame(proj, Eigen::Vector2d(0.1, 0.1)), proj);
  ASSERT_EQ(r.update, UpdateResult::kInitialized);
}

// 공이 예측과 전혀 다른 곳에 나타나면(손으로 옮김) 전체에서 찾고, 몇 프레임 뒤 새 위치로 옮겨 간다
TEST(BallTracker, RecoversWhenBallJumps) {
  BallTracker tracker;  // max_consecutive_rejects = 3
  TopDownProjection proj;
  double t = 0.0;
  for (int i = 0; i < 10; ++i, t += kFrameSec) {
    tracker.ProcessFrame(t, Frame(proj, Eigen::Vector2d(-0.1, -0.1)), proj);
  }
  const Eigen::Vector2d moved(0.1, 0.1);
  FrameResult r;
  for (int i = 0; i < 3; ++i, t += kFrameSec) {
    r = tracker.ProcessFrame(t, Frame(proj, moved), proj);
    EXPECT_TRUE(r.searched_full_frame);
  }
  ASSERT_EQ(r.update, UpdateResult::kInitialized);
  const auto e = tracker.Estimate(t - kFrameSec);
  ASSERT_TRUE(e.has_value());
  EXPECT_LT((e->pos_m - moved).norm(), 0.001);
}

// 판 밖의 큰 주황 물체(조명에 따라 주황으로 보이는 로봇 팔, 12.20 실측)는 처음부터 찾지 않는다
TEST(BallTracker, IgnoresLargeOrangeObjectOutsideBoard) {
  BallTracker tracker;
  TopDownProjection proj;
  cv::Mat img = Frame(proj, Eigen::Vector2d(0.02, 0.0));
  DrawCircle(img, *proj.BoardToPixel({0.32, 0.0}), 45.0);      // 공보다 훨씬 크다
  const FrameResult r = tracker.ProcessFrame(0.0, img, proj);  // 예측이 없어 판 영역 전체에서 찾는다
  ASSERT_EQ(r.status, FrameResult::Status::kUpdated);
  EXPECT_TRUE(r.searched_full_frame);
  EXPECT_NEAR(r.board_m->x(), 0.02, 0.001);
}

// 판 영역 사각형 안이지만 공 중심이 판 경계(벽 + 여유 10 mm) 밖이면 버리고 칼만 필터에 넣지 않는다
TEST(BallTracker, RejectsDetectionOutsideBoardLimit) {
  BallTracker tracker;
  TopDownProjection proj;
  // x 한계: 0.300 / 2 - 0.020 + 0.010 = 0.140 m
  const FrameResult r = tracker.ProcessFrame(0.0, Frame(proj, Eigen::Vector2d(0.147, 0.0)), proj);
  EXPECT_EQ(r.status, FrameResult::Status::kOffBoard);
  ASSERT_TRUE(r.board_m.has_value());
  EXPECT_FALSE(r.update.has_value());
  EXPECT_FALSE(tracker.Estimate(0.0).has_value());
  // 벽에 붙은 공(중심 0.130)은 받아들인다
  EXPECT_EQ(tracker.ProcessFrame(kFrameSec, Frame(proj, Eigen::Vector2d(0.130, 0.0)), proj).status, FrameResult::Status::kUpdated);
}

// 판 영역 사각형 안이지만 판 밖에 있는 더 큰 주황 물체보다, 판 안의 공을 고른다
TEST(BallTracker, PrefersOnBoardBallOverLargerOffBoardBlob) {
  BallTracker tracker;
  TopDownProjection proj;
  cv::Mat img = Frame(proj, Eigen::Vector2d(-0.05, 0.0));
  DrawCircle(img, *proj.BoardToPixel({0.150, 0.0}), 24.0);  // 판 경계(0.140 m) 밖, 공(17.6 px)보다 크다
  const FrameResult r = tracker.ProcessFrame(0.0, img, proj);
  ASSERT_EQ(r.status, FrameResult::Status::kUpdated);
  EXPECT_NEAR(r.board_m->x(), -0.05, 0.001);
}

// 예측이 판 밖으로 나가도(빠르게 벽에 부딪힘) 예측 영역은 판 영역 안으로 잘라서 찾는다
TEST(BallTracker, ClipsPredictedAreaToBoard) {
  BallTracker tracker;
  TopDownProjection proj;
  double t = 0.0;
  // 오른쪽 벽으로 1 m/s로 굴러간다
  for (int i = 0; i < 6; ++i, t += kFrameSec) tracker.ProcessFrame(t, Frame(proj, Eigen::Vector2d(0.03 + i * kFrameSec, 0.0)), proj);
  cv::Mat img = Frame(proj, Eigen::Vector2d(0.12, 0.0));
  DrawCircle(img, *proj.BoardToPixel({0.25, 0.0}), 20.0);  // 예측 영역 쪽 판 밖의 주황 물체
  const FrameResult r = tracker.ProcessFrame(t, img, proj);
  ASSERT_EQ(r.status, FrameResult::Status::kUpdated);
  EXPECT_NEAR(r.board_m->x(), 0.12, 0.001);
}

TEST(BallTracker, ReportsProjectionFailure) {
  BallTracker tracker;
  TopDownProjection proj;
  proj.fail = true;
  const FrameResult r =
      tracker.ProcessFrame(0.0, Frame(TopDownProjection{}, Eigen::Vector2d(0.0, 0.0)), proj);
  EXPECT_EQ(r.status, FrameResult::Status::kProjectionFail);
  EXPECT_TRUE(r.detection.has_value());
  EXPECT_FALSE(tracker.Estimate(0.0).has_value());
}

TEST(BallTracker, ValidatesConfig) {
  BallTrackerConfig bad;
  bad.search_half_size_px = 0;
  EXPECT_THROW(BallTracker{bad}, std::invalid_argument);
  bad = {};
  bad.board_size_m = {0.300, -0.293};
  EXPECT_THROW(BallTracker{bad}, std::invalid_argument);
  bad = {};
  bad.ball_radius_m = 0.2;  // 판보다 큰 공
  EXPECT_THROW(BallTracker{bad}, std::invalid_argument);
  bad = {};
  bad.kalman.meas_noise_m = -1.0;
  EXPECT_THROW(BallTracker{bad}, std::invalid_argument);
}

}  // namespace
