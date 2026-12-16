#include "twintilt/vision/board_pose.hpp"

#include <yaml-cpp/yaml.h>

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <set>
#include <stdexcept>

#include "twintilt/check.hpp"
#include "twintilt/units.hpp"

namespace twintilt::vision {

namespace {

constexpr int kDictionarySize = 50;  // DICT_4X4_50

// ArUco가 돌려주는 순서(왼쪽 위, 오른쪽 위, 오른쪽 아래, 왼쪽 아래)의 모서리 판 좌표
void AppendCorners(const BoardMarker& marker, double size_m, std::vector<cv::Point3d>& out) {
  const double h = 0.5 * size_m;
  const double c = std::cos(marker.yaw_rad);
  const double s = std::sin(marker.yaw_rad);
  const double local[4][2] = {{-h, h}, {h, h}, {h, -h}, {-h, -h}};
  for (const auto& p : local) {
    out.emplace_back(marker.center_m.x() + c * p[0] - s * p[1],
                     marker.center_m.y() + s * p[0] + c * p[1], marker.center_m.z());
  }
}

}  // namespace

void ValidateBoardPoseConfig(const BoardPoseConfig& config) {
  RequirePositiveFinite("marker_size_m", config.marker_size_m);
  RequirePositiveFinite("max_reproj_rmse_px", config.max_reproj_rmse_px);
  if (!std::isfinite(config.pose_hold_sec) || config.pose_hold_sec < 0.0) {
    throw std::invalid_argument("pose_hold_sec는 0 이상이어야 합니다");
  }
  if (config.min_markers < 1 || config.min_markers > static_cast<int>(config.markers.size())) {
    throw std::invalid_argument("min_markers는 1 이상이고 마커 수 이하여야 합니다");
  }
  std::set<int> ids;
  for (const auto& m : config.markers) {
    if (m.id < 0 || m.id >= kDictionarySize || !ids.insert(m.id).second) {
      throw std::invalid_argument("마커 id는 0~49이고 겹치지 않아야 합니다");
    }
    if (!m.center_m.allFinite() || !std::isfinite(m.yaw_rad)) {
      throw std::invalid_argument("마커 위치와 각도는 유한해야 합니다");
    }
  }
}

BoardPoseConfig LoadBoardPoseConfig(const std::string& path) {
  const YAML::Node root = YAML::LoadFile(path);
  if (root["dictionary"].as<std::string>() != "DICT_4X4_50") {
    throw std::invalid_argument("지원하는 마커 사전은 DICT_4X4_50뿐입니다");
  }
  BoardPoseConfig config;
  config.marker_size_m = root["marker_size_m"].as<double>();
  config.min_markers = root["min_markers"].as<int>();
  config.max_reproj_rmse_px = root["max_reproj_rmse_px"].as<double>();
  config.pose_hold_sec = root["pose_hold_sec"].as<double>();
  for (const auto& node : root["markers"]) {
    const auto center = node["center_m"].as<std::vector<double>>();
    if (center.size() != 3) throw std::invalid_argument("center_m은 [x, y, z]여야 합니다");
    config.markers.push_back({node["id"].as<int>(),
                              {center[0], center[1], center[2]},
                              DegToRad(node["yaw_deg"].as<double>())});
  }
  ValidateBoardPoseConfig(config);
  return config;
}

BoardPoseEstimator::BoardPoseEstimator(const BoardPoseConfig& config,
                                       const CameraIntrinsics& camera)
    : config_(config),
      camera_matrix_(camera.fx, 0.0, camera.cx, 0.0, camera.fy, camera.cy, 0.0, 0.0, 1.0),
      distortion_(camera.distortion.data()),
      dictionary_(cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50)),
      parameters_(cv::aruco::DetectorParameters::create()) {
  ValidateBoardPoseConfig(config_);
  ValidateCameraIntrinsics(camera);
  parameters_->cornerRefinementMethod = cv::aruco::CORNER_REFINE_SUBPIX;
}

std::optional<BoardPoseEstimate> BoardPoseEstimator::Update(double t_sec, const cv::Mat& image) {
  if (!std::isfinite(t_sec)) return std::nullopt;
  if (auto pose = Solve(t_sec, image)) {
    last_ = pose;
    return pose;
  }
  if (last_ && t_sec >= last_->t_sec && t_sec - last_->t_sec <= config_.pose_hold_sec) {
    BoardPoseEstimate held = *last_;
    held.held = true;
    return held;
  }
  return std::nullopt;
}

std::optional<BoardPoseEstimate> BoardPoseEstimator::Solve(double t_sec, const cv::Mat& image) {
  if (image.empty() || image.depth() != CV_8U) return std::nullopt;
  try {
    cv::Mat gray = image;
    if (image.channels() == 3) cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);

    std::vector<std::vector<cv::Point2f>> corners;
    std::vector<int> ids;
    cv::aruco::detectMarkers(gray, dictionary_, corners, ids, parameters_);

    std::vector<cv::Point3d> object_points;
    std::vector<cv::Point2d> image_points;
    int count = 0;
    for (const auto& marker : config_.markers) {
      // 같은 id가 두 번 보이면 어느 쪽인지 알 수 없어 뺀다
      if (std::count(ids.begin(), ids.end(), marker.id) != 1) continue;
      const auto index = std::find(ids.begin(), ids.end(), marker.id) - ids.begin();
      AppendCorners(marker, config_.marker_size_m, object_points);
      for (const auto& p : corners[index]) image_points.emplace_back(p.x, p.y);
      ++count;
    }
    if (count < config_.min_markers) return std::nullopt;

    cv::Vec3d rvec;
    cv::Vec3d tvec;
    if (!cv::solvePnP(object_points, image_points, camera_matrix_, distortion_, rvec, tvec, false,
                      cv::SOLVEPNP_ITERATIVE)) {
      return std::nullopt;
    }

    std::vector<cv::Point2d> projected;
    cv::projectPoints(object_points, rvec, tvec, camera_matrix_, distortion_, projected);
    double sum = 0.0;
    for (std::size_t i = 0; i < projected.size(); ++i) {
      const cv::Point2d d = projected[i] - image_points[i];
      sum += d.dot(d);
    }
    const double rmse = std::sqrt(sum / static_cast<double>(projected.size()));
    if (!(rmse <= config_.max_reproj_rmse_px)) return std::nullopt;

    BoardPoseEstimate estimate;
    estimate.pose =
        BoardPose::FromRotationVector({rvec[0], rvec[1], rvec[2]}, {tvec[0], tvec[1], tvec[2]});
    // 판이 카메라 앞에 있고 윗면이 카메라를 향해야 한다
    const Eigen::Matrix3d& r = estimate.pose.rotation;
    const Eigen::Vector3d& t = estimate.pose.translation_m;
    if (!r.allFinite() || !t.allFinite() || t.z() <= 0.0 || r.col(2).dot(t) >= 0.0) {
      return std::nullopt;
    }
    estimate.t_sec = t_sec;
    estimate.reproj_rmse_px = rmse;
    estimate.marker_count = count;
    return estimate;
  } catch (const cv::Exception&) {
    return std::nullopt;
  }
}

}  // namespace twintilt::vision
