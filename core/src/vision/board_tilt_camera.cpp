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
                                 const BoardPoseConfig& markers, int reference_frames)
    : estimator_(markers, intrinsics), reference_frames_(reference_frames) {
  if (reference_frames < 1) throw std::invalid_argument("reference_frames는 1 이상이어야 합니다");
  cap_.open(device, cv::CAP_V4L2);
  cap_.set(cv::CAP_PROP_FRAME_WIDTH, 848);
  cap_.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
  cv::Mat probe;
  if (!cap_.isOpened() || !cap_.read(probe) || probe.type() != CV_8UC3) {
    throw std::runtime_error("카메라를 열지 못했습니다: " + device);
  }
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

void BoardTiltCamera::Run() {
  cv::Mat frame;
  std::vector<Eigen::Matrix3d> first;
  while (!stop_ && cap_.read(frame)) {
    const double t = MonotonicSec();
    const auto est = estimator_.Update(t, frame);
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
