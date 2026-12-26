#include "twintilt/vision/board_tilt_camera.hpp"

#include <Eigen/Geometry>
#include <Eigen/SVD>
#include <cmath>
#include <stdexcept>

#include "twintilt/clock.hpp"

namespace twintilt::vision {

namespace {
constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;
}  // namespace

Eigen::Matrix3d AverageRotation(const std::vector<Eigen::Matrix3d>& rotations) {
  if (rotations.empty()) throw std::invalid_argument("평균을 낼 회전이 없습니다");
  Eigen::Matrix3d sum = Eigen::Matrix3d::Zero();
  for (const auto& r : rotations) sum += r;
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(sum, Eigen::ComputeFullU | Eigen::ComputeFullV);
  return svd.matrixU() * svd.matrixV().transpose();
}

BoardTilt TiltFromRotation(const Eigen::Matrix3d& r0, const Eigen::Matrix3d& r) {
  const Eigen::Vector3d n = r0.transpose() * r.col(2);
  BoardTilt tilt;
  tilt.a_deg = -std::atan2(n.y(), n.z()) * kRadToDeg;
  tilt.b_deg = -std::atan2(n.x(), n.z()) * kRadToDeg;
  tilt.nx = n.x();
  tilt.ny = n.y();
  return tilt;
}

BoardTiltCamera::BoardTiltCamera(const std::string& device, const CameraIntrinsics& intrinsics,
                                 const BoardPoseConfig& markers, int reference_frames, const CameraSettings& camera,
                                 const std::optional<BallTrackerConfig>& ball)
    : estimator_(markers, intrinsics), reference_frames_(reference_frames) {
  if (reference_frames < 1) throw std::invalid_argument("reference_frames는 1 이상이어야 합니다");
  if (ball) {
    // 투영 기준 평면은 공 중심 높이 (판 바닥 + 공 반지름)
    projection_ = std::make_unique<PinholeBoardProjection>(intrinsics, ball->ball_radius_m);
    tracker_ = std::make_unique<BallTracker>(*ball);
    ball_kalman_ = tracker_->kalman();
  }
  cap_ = OpenCamera(device, camera);
  description_ = DescribeCamera(cap_);
  thread_ = std::thread([this] { Run(); });
}

BoardTiltCamera::~BoardTiltCamera() {
  stop_ = true;
  if (thread_.joinable()) thread_.join();
}

BoardTilt BoardTiltCamera::Latest() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return latest_;
}

BallSample BoardTiltCamera::LatestBall() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return latest_ball_;
}

void BoardTiltCamera::TrackBall(double t, const cv::Mat& frame, const std::optional<BoardPoseEstimate>& est) {
  BallSample sample;
  sample.t = t;
  sample.frame = ++frames_;
  last_detection_.reset();
  last_measured_ = false;
  // 판 자세가 잠깐 끊겨 이전 자세를 쓰는 프레임(held)도 공은 찾는다 (BallTracker 경로가 run_real과 같다)
  if (est && projection_->SetPose(est->pose)) {
    sample.board_pose = true;
    const FrameResult r = tracker_->ProcessFrame(t, frame, *projection_);
    sample.status = r.status;
    if (r.status == FrameResult::Status::kUpdated) sample.meas_m = r.board_m;
    last_detection_ = r.detection;
    last_measured_ = r.status == FrameResult::Status::kUpdated;
  } else {
    projection_->ClearPose();
  }
  sample.estimate = tracker_->Estimate(t);
  std::lock_guard<std::mutex> lock(mutex_);
  latest_ball_ = sample;
  ball_kalman_ = tracker_->kalman();
}

void BoardTiltCamera::SetRecorder(std::shared_ptr<FrameRecorder> recorder) {
  std::lock_guard<std::mutex> lock(mutex_);
  recorder_ = std::move(recorder);
}

std::optional<BallEstimate> BoardTiltCamera::EstimateBall(double t_sec) const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!tracker_) return std::nullopt;
  return ball_kalman_.Estimate(t_sec);
}

cv::Mat BoardTiltCamera::TakeFrame() {
  cv::Mat frame;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    cv::swap(frame, taken_frame_);
  }
  frame_wanted_ = true;
  return frame;
}

void BoardTiltCamera::Run() {
  cv::Mat frame;
  std::vector<Eigen::Matrix3d> first;
  while (!stop_ && cap_.read(frame)) {
    const double t = MonotonicSec();
    const auto est = estimator_.Update(t, frame);
    if (tracker_) TrackBall(t, frame, est);
    std::shared_ptr<FrameRecorder> recorder;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      recorder = recorder_;
    }
    if (recorder) recorder->Push(frame, t, tracker_ ? frames_ : 0, last_detection_, last_measured_);
    if (frame_wanted_.exchange(false)) {
      cv::Mat copy = frame.clone();
      std::lock_guard<std::mutex> lock(mutex_);
      cv::swap(taken_frame_, copy);
    }
    if (!est || est->held) continue;
    const Eigen::Matrix3d rotation = est->pose.rotation;
    if (!ready_) {
      first.push_back(rotation);
      if (static_cast<int>(first.size()) == reference_frames_) {
        r0_ = AverageRotation(first);
        ready_ = true;
      }
      continue;
    }
    BoardTilt tilt = TiltFromRotation(r0_, rotation);
    tilt.t = t;
    tilt.markers = est->marker_count;
    std::lock_guard<std::mutex> lock(mutex_);
    latest_ = tilt;
  }
}

}  // namespace twintilt::vision
