#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <opencv2/videoio.hpp>
#include <stdexcept>
#include <string>

#include "twintilt/vision/frame_recorder.hpp"

namespace {

using twintilt::vision::BallDetection;
using twintilt::vision::FrameRecorder;

TEST(FrameRecorder, WritesEveryNthFrameWithIndex) {
  const std::string path = (std::filesystem::temp_directory_path() / "twintilt_frame_recorder.avi").string();
  {
    FrameRecorder rec(path, 30.0, 64, 48, 2, 100);
    const cv::Mat frame(48, 64, CV_8UC3, cv::Scalar(40, 40, 40));
    BallDetection ball;
    ball.center_px = {32.0, 24.0};
    ball.radius_px = 5.0;
    for (int i = 1; i <= 10; ++i) rec.Push(frame, 0.1 * i, i, ball, i % 3 == 0);
  }  // 소멸자가 남은 프레임을 다 쓰고 닫는다
  cv::VideoCapture cap(path);
  ASSERT_TRUE(cap.isOpened());
  EXPECT_EQ(static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT)), 5);
  std::ifstream index(path + ".frames.csv");
  std::string line;
  int rows = 0;
  std::getline(index, line);
  EXPECT_EQ(line, "video_index,frame,t");
  while (std::getline(index, line)) ++rows;
  EXPECT_EQ(rows, 5);
}

TEST(FrameRecorder, RejectsBadArguments) {
  EXPECT_THROW(FrameRecorder("/tmp/x.avi", 0.0, 64, 48), std::invalid_argument);
  EXPECT_THROW(FrameRecorder("/nonexistent/dir/x.avi", 30.0, 64, 48), std::runtime_error);
}

}  // namespace
