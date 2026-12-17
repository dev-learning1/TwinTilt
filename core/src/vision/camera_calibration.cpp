#include "twintilt/vision/camera_calibration.hpp"

#include <yaml-cpp/yaml.h>

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#include "twintilt/units.hpp"

namespace twintilt::vision {

namespace {

constexpr int kMinCorners = 8;
constexpr std::size_t kMinViews = 10;
constexpr double kBoardHalfX = 0.150;  // docs/obs_spec.md 1절
constexpr double kBoardHalfY = 0.1465;

// 모서리의 판 위 배치가 거의 한 줄이면 참
bool IsNearlyCollinear(const std::vector<int>& ids, const cv::aruco::CharucoBoard& board) {
  Eigen::Vector2d mean = Eigen::Vector2d::Zero();
  for (int id : ids) {
    mean += Eigen::Vector2d(board.chessboardCorners[id].x, board.chessboardCorners[id].y);
  }
  mean /= static_cast<double>(ids.size());
  Eigen::Matrix2d scatter = Eigen::Matrix2d::Zero();
  for (int id : ids) {
    const Eigen::Vector2d d =
        Eigen::Vector2d(board.chessboardCorners[id].x, board.chessboardCorners[id].y) - mean;
    scatter += d * d.transpose();
  }
  const Eigen::Vector2d values =
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d>(scatter).eigenvalues();  // 작은 값이 앞
  return values(0) <= 0.04 * values(1);  // 퍼진 폭의 비 0.2 이하
}

struct Solution {
  cv::Mat matrix;
  cv::Mat distortion;
  double rms = 0.0;
  std::vector<double> per_view;
};

Solution Solve(const std::vector<CharucoView>& views, const cv::Size& size,
               const cv::Ptr<cv::aruco::CharucoBoard>& board) {
  std::vector<std::vector<cv::Point2f>> corners;
  std::vector<std::vector<int>> ids;
  for (const auto& v : views) {
    corners.push_back(v.corners);
    ids.push_back(v.ids);
  }
  Solution s;
  cv::Mat std_intrinsics, std_extrinsics, per_view;
  std::vector<cv::Mat> rvecs, tvecs;
  s.rms = cv::aruco::calibrateCameraCharuco(corners, ids, board, size, s.matrix, s.distortion,
                                            rvecs, tvecs, std_intrinsics, std_extrinsics, per_view);
  for (int i = 0; i < per_view.rows; ++i) s.per_view.push_back(per_view.at<double>(i));
  return s;
}

}  // namespace

cv::Ptr<cv::aruco::CharucoBoard> MakeCharucoBoard(const CharucoBoardConfig& config) {
  if (config.squares_x < 3 || config.squares_y < 3 || !(config.square_m > 0.0) ||
      !(config.marker_ratio > 0.0 && config.marker_ratio < 1.0)) {
    throw std::invalid_argument("보정판 설정이 잘못됐습니다");
  }
  return cv::aruco::CharucoBoard::create(
      config.squares_x, config.squares_y, static_cast<float>(config.square_m),
      static_cast<float>(config.square_m * config.marker_ratio),
      cv::aruco::getPredefinedDictionary(cv::aruco::DICT_5X5_250));
}

std::optional<CharucoView> DetectCharuco(const cv::Mat& gray, const CharucoBoardConfig& config) {
  if (gray.empty() || gray.type() != CV_8UC1) return std::nullopt;
  const auto board = MakeCharucoBoard(config);
  std::vector<std::vector<cv::Point2f>> marker_corners;
  std::vector<int> marker_ids;
  cv::aruco::detectMarkers(gray, board->dictionary, marker_corners, marker_ids);
  if (marker_ids.empty()) return std::nullopt;
  CharucoView view;
  cv::aruco::interpolateCornersCharuco(marker_corners, marker_ids, gray, board, view.corners,
                                       view.ids);
  if (static_cast<int>(view.ids.size()) < kMinCorners || IsNearlyCollinear(view.ids, *board)) {
    return std::nullopt;
  }
  cv::cornerSubPix(gray, view.corners, cv::Size(3, 3), cv::Size(-1, -1),
                   {cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01});
  return view;
}

ViewStats DescribeView(const CharucoView& view, const cv::Size& image_size,
                       const CharucoBoardConfig& config) {
  const auto board = MakeCharucoBoard(config);
  const cv::Rect box = cv::boundingRect(view.corners);
  ViewStats stats;
  cv::Point2f sum(0.0F, 0.0F);
  std::vector<cv::Point2f> plane;
  cv::Point2f plane_sum(0.0F, 0.0F);
  for (std::size_t i = 0; i < view.ids.size(); ++i) {
    const cv::Point3f& p = board->chessboardCorners[view.ids[i]];
    plane.emplace_back(p.x, p.y);
    plane_sum += plane.back();
    sum += view.corners[i];
  }
  const float n = static_cast<float>(view.ids.size());
  stats.x = sum.x / n / image_size.width;
  stats.y = sum.y / n / image_size.height;
  stats.size = std::sqrt(static_cast<double>(box.area()) / image_size.area());

  // 판 → 영상 호모그래피를 판 중심에서 선형화한다. 두 방향 배율의 비가 cos(기울기)에 가깝다
  const cv::Mat h = cv::findHomography(plane, view.corners);
  if (h.empty()) return stats;
  const cv::Matx33d m(h);
  const double u = plane_sum.x / n;
  const double v = plane_sum.y / n;
  const double w = m(2, 0) * u + m(2, 1) * v + m(2, 2);
  const double px = (m(0, 0) * u + m(0, 1) * v + m(0, 2)) / w;
  const double py = (m(1, 0) * u + m(1, 1) * v + m(1, 2)) / w;
  Eigen::Matrix2d j;
  j << (m(0, 0) - px * m(2, 0)) / w, (m(0, 1) - px * m(2, 1)) / w, (m(1, 0) - py * m(2, 0)) / w,
      (m(1, 1) - py * m(2, 1)) / w;
  const Eigen::Vector2d values =
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d>(j.transpose() * j).eigenvalues();
  if (values(1) > 0.0) {
    const double ratio = std::sqrt(std::clamp(values(0) / values(1), 0.0, 1.0));
    stats.tilt_deg = std::acos(ratio) / DegToRad(1.0);
  }
  return stats;
}

Coverage MeasureCoverage(const std::vector<ViewStats>& saved) noexcept {
  // 채워야 하는 폭. 판이 화면에서 차지하는 크기 때문에 중심은 끝까지 갈 수 없다
  constexpr double kSpanX = 0.45;
  constexpr double kSpanY = 0.35;
  constexpr double kSpanSize = 0.15;
  constexpr double kTiltDeg = 25.0;
  constexpr double kViews = 40.0;
  Coverage coverage;
  if (saved.empty()) return coverage;
  const auto span = [&](double ViewStats::* field) {
    const auto [low, high] = std::minmax_element(
        saved.begin(), saved.end(),
        [field](const ViewStats& a, const ViewStats& b) { return a.*field < b.*field; });
    return (*high).*field - (*low).*field;
  };
  double tilt = 0.0;
  for (const auto& s : saved) tilt = std::max(tilt, s.tilt_deg);
  coverage.x = std::min(1.0, span(&ViewStats::x) / kSpanX);
  coverage.y = std::min(1.0, span(&ViewStats::y) / kSpanY);
  coverage.size = std::min(1.0, span(&ViewStats::size) / kSpanSize);
  coverage.tilt = std::min(1.0, tilt / kTiltDeg);
  coverage.count = std::min(1.0, static_cast<double>(saved.size()) / kViews);
  return coverage;
}

CameraCalibration CalibrateCamera(const std::vector<CharucoView>& views, const cv::Size& image_size,
                                  const CharucoBoardConfig& config) {
  if (views.size() < kMinViews) {
    throw std::invalid_argument("보정하려면 장면이 10개 이상 필요합니다");
  }
  const auto board = MakeCharucoBoard(config);
  Solution solution = Solve(views, image_size, board);
  std::size_t used = views.size();

  std::vector<double> sorted = solution.per_view;
  std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2, sorted.end());
  const double limit = 2.0 * sorted[sorted.size() / 2];
  std::vector<CharucoView> kept;
  for (std::size_t i = 0; i < views.size(); ++i) {
    if (solution.per_view[i] < limit) kept.push_back(views[i]);
  }
  if (kept.size() >= kMinViews && kept.size() < views.size()) {
    solution = Solve(kept, image_size, board);
    used = kept.size();
  }

  CameraCalibration result;
  result.camera.fx = solution.matrix.at<double>(0, 0);
  result.camera.fy = solution.matrix.at<double>(1, 1);
  result.camera.cx = solution.matrix.at<double>(0, 2);
  result.camera.cy = solution.matrix.at<double>(1, 2);
  for (std::size_t i = 0; i < result.camera.distortion.size(); ++i) {
    result.camera.distortion[i] = solution.distortion.at<double>(static_cast<int>(i));
  }
  result.width = image_size.width;
  result.height = image_size.height;
  result.rms_px = solution.rms;
  result.views = static_cast<int>(used);
  ValidateCameraIntrinsics(result.camera);
  return result;
}

void SaveCalibration(const std::string& path, const CameraCalibration& c) {
  std::ofstream out(path);
  out << std::setprecision(std::numeric_limits<double>::max_digits10);
  out << "{\n  \"image_width\": " << c.width << ",\n  \"image_height\": " << c.height
      << ",\n  \"fx\": " << c.camera.fx << ",\n  \"fy\": " << c.camera.fy
      << ",\n  \"cx\": " << c.camera.cx << ",\n  \"cy\": " << c.camera.cy
      << ",\n  \"distortion\": [";
  for (std::size_t i = 0; i < c.camera.distortion.size(); ++i) {
    out << (i ? ", " : "") << c.camera.distortion[i];
  }
  out << "],\n  \"rms_px\": " << c.rms_px << ",\n  \"views\": " << c.views << "\n}\n";
  out.close();
  if (!out) throw std::runtime_error("보정 결과를 저장하지 못했습니다: " + path);
}

CameraCalibration LoadCalibration(const std::string& path) {
  const YAML::Node root = YAML::LoadFile(path);  // JSON은 YAML로 읽을 수 있다
  CameraCalibration c;
  c.width = root["image_width"].as<int>();
  c.height = root["image_height"].as<int>();
  c.camera.fx = root["fx"].as<double>();
  c.camera.fy = root["fy"].as<double>();
  c.camera.cx = root["cx"].as<double>();
  c.camera.cy = root["cy"].as<double>();
  const auto d = root["distortion"].as<std::vector<double>>();
  if (d.size() != c.camera.distortion.size()) {
    throw std::invalid_argument("distortion은 5개여야 합니다");
  }
  std::copy(d.begin(), d.end(), c.camera.distortion.begin());
  c.rms_px = root["rms_px"].as<double>();
  c.views = root["views"].as<int>();
  if (c.width <= 0 || c.height <= 0) throw std::invalid_argument("영상 크기가 잘못됐습니다");
  ValidateCameraIntrinsics(c.camera);
  return c;
}

bool IsOnBoard(const Eigen::Vector2d& board_m) noexcept {
  return std::abs(board_m.x()) <= kBoardHalfX && std::abs(board_m.y()) <= kBoardHalfY;
}

}  // namespace twintilt::vision
