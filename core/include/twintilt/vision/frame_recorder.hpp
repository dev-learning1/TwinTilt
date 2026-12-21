#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <fstream>
#include <mutex>
#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>
#include <optional>
#include <string>
#include <thread>

#include "twintilt/vision/ball_detector.hpp"

namespace twintilt::vision {

// 카메라 프레임을 영상 파일로 남긴다 (run_real --video). 공 검출 위치와 프레임 번호·시각을 겹쳐 그린다.
//
// Push는 카메라 스레드에서 부르고 프레임을 복사해 큐에 넣기만 한다. 그리기·JPEG 압축·쓰기는 이 객체의 스레드가 한다.
// 큐가 차면 새 프레임을 버린다 (카메라·제어 루프를 늦추지 않는다). 버린 수는 dropped()로 알 수 있다.
//
// 영상은 MJPG .avi다 (이 PC의 OpenCV에는 H.264 인코더가 없다). 영상의 각 프레임이 카메라 몇 번 프레임인지와
// 받은 시각을 <영상>.frames.csv(video_index, frame, t)에 적는다. frame은 BallSample.frame과 같은 번호라
// run_real의 8 ms 기록(ball_frame 열)과 맞춰 볼 수 있다.
class FrameRecorder {
 public:
  // every: Push된 프레임 중 every번에 한 번 쓴다 (60 fps 카메라에 2면 30 fps 영상). 파일을 열지 못하면 std::runtime_error
  FrameRecorder(const std::string& path, double fps, int width, int height, int every = 2, size_t max_queue = 16);
  // 큐에 남은 프레임을 다 쓰고 닫는다
  ~FrameRecorder();
  FrameRecorder(const FrameRecorder&) = delete;
  FrameRecorder& operator=(const FrameRecorder&) = delete;

  // ball: 이 프레임의 공 검출 (없으면 std::nullopt). measured: 칼만 필터에 반영했는지 (초록 원, 아니면 노란 원)
  void Push(const cv::Mat& frame, double t, int64_t frame_no, const std::optional<BallDetection>& ball, bool measured);

  int64_t written() const noexcept { return written_; }
  int64_t dropped() const noexcept { return dropped_; }
  const std::string& path() const noexcept { return path_; }

 private:
  struct Item {
    cv::Mat image;
    double t = 0.0;
    int64_t frame = 0;
    std::optional<BallDetection> ball;
    bool measured = false;
  };
  void Run();

  std::string path_;
  cv::VideoWriter writer_;
  std::ofstream index_;
  const int every_;
  const size_t max_queue_;
  int64_t pushed_ = 0;  // 카메라 스레드만 쓴다
  std::atomic<int64_t> written_{0};
  std::atomic<int64_t> dropped_{0};
  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<Item> queue_;
  bool stop_ = false;
  std::thread thread_;
};

}  // namespace twintilt::vision
