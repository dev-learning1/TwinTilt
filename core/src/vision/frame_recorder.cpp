#include "twintilt/vision/frame_recorder.hpp"

#include <cstdio>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace twintilt::vision {

FrameRecorder::FrameRecorder(const std::string& path, double fps, int width, int height, int every, size_t max_queue)
    : path_(path), every_(every), max_queue_(max_queue) {
  if (!(fps > 0.0) || width <= 0 || height <= 0 || every < 1 || max_queue < 1) throw std::invalid_argument("FrameRecorder: fps·크기·every·max_queue는 양수");
  if (!writer_.open(path, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), fps, cv::Size(width, height))) {
    throw std::runtime_error("영상 파일을 열지 못했습니다: " + path);
  }
  index_.open(path + ".frames.csv");
  if (!index_) throw std::runtime_error("영상 프레임 목록 파일을 열지 못했습니다: " + path + ".frames.csv");
  index_ << "video_index,frame,t\n";
  thread_ = std::thread([this] { Run(); });
}

FrameRecorder::~FrameRecorder() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  cv_.notify_one();
  if (thread_.joinable()) thread_.join();
  writer_.release();
}

void FrameRecorder::Push(const cv::Mat& frame, double t, int64_t frame_no, const std::optional<BallDetection>& ball, bool measured) {
  if (pushed_++ % every_ != 0) return;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (queue_.size() >= max_queue_) {
      ++dropped_;
      return;
    }
    queue_.push_back(Item{frame.clone(), t, frame_no, ball, measured});
  }
  cv_.notify_one();
}

void FrameRecorder::Run() {
  char text[96];
  for (;;) {
    Item item;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_.wait(lock, [this] { return stop_ || !queue_.empty(); });
      if (queue_.empty()) return;  // stop_이고 다 썼다
      item = std::move(queue_.front());
      queue_.pop_front();
    }
    if (item.ball) {
      const cv::Point c(static_cast<int>(item.ball->center_px.x() + 0.5), static_cast<int>(item.ball->center_px.y() + 0.5));
      const cv::Scalar color = item.measured ? cv::Scalar(0, 220, 0) : cv::Scalar(0, 220, 220);
      cv::circle(item.image, c, static_cast<int>(item.ball->radius_px + 3.5), color, 2, cv::LINE_AA);
    }
    std::snprintf(text, sizeof(text), "frame %lld  t %.3f", static_cast<long long>(item.frame), item.t);
    cv::putText(item.image, text, cv::Point(8, 22), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
    cv::putText(item.image, text, cv::Point(8, 22), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    writer_.write(item.image);
    std::snprintf(text, sizeof(text), "%lld,%lld,%.6f\n", static_cast<long long>(written_.load()), static_cast<long long>(item.frame), item.t);
    index_ << text;
    ++written_;
  }
}

}  // namespace twintilt::vision
