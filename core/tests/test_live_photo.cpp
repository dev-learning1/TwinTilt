#include <gtest/gtest.h>

#include <opencv2/imgcodecs.hpp>

#include "twintilt/vision/live_photo.hpp"

namespace {

using twintilt::vision::EncodeLivePhoto;

TEST(LivePhoto, ShrinksToJpegAndKeepsShape) {
  const auto photo = EncodeLivePhoto(cv::Mat(480, 848, CV_8UC3, cv::Scalar(20, 120, 220)));
  ASSERT_GT(photo.size(), 2u);
  EXPECT_EQ(photo[0], 0xFF);
  EXPECT_EQ(photo[1], 0xD8);
  const cv::Mat back = cv::imdecode(photo, cv::IMREAD_COLOR);
  EXPECT_EQ(back.size(), cv::Size(640, 362));
  EXPECT_NEAR(back.at<cv::Vec3b>(100, 100)[2], 220, 5);
}

TEST(LivePhoto, KeepsSmallFramesAndIgnoresEmpty) {
  EXPECT_EQ(cv::imdecode(EncodeLivePhoto(cv::Mat(48, 64, CV_8UC3, cv::Scalar::all(9))), cv::IMREAD_COLOR).cols, 64);
  EXPECT_TRUE(EncodeLivePhoto(cv::Mat()).empty());
}

}  // namespace
