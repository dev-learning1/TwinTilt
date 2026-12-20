// 카메라 보정 도구 (계획서 기능 13).
//   calib capture --device <장치> --out <폴더> [--vision configs/vision.yaml]
//   calib solve   --images <폴더> --out calib_d435.json
//   calib check   --device <장치> --intrinsics calib_d435.json [--markers configs/board_markers.yaml] [--maze configs/mazes/real.yaml] [--vision configs/vision.yaml]
// capture·check 창에서 q를 누르면 끝난다. capture는 s를 누르면 지금 장면을 저장한다.
// 카메라 설정(fps·화이트밸런스·노출)은 --vision 파일의 camera 절을 따른다.
// check는 run_real과 같은 BallTracker로 공을 찾는다 (판 영역 안만 찾고 판 밖 검출은 버림).
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "twintilt/vision/ball_tracker.hpp"
#include "twintilt/vision/board_pose.hpp"
#include "twintilt/vision/camera_calibration.hpp"
#include "twintilt/vision/camera_settings.hpp"

namespace fs = std::filesystem;
using namespace twintilt::vision;

namespace {

constexpr int kWidth = 848;
constexpr int kHeight = 480;

using Args = std::map<std::string, std::string>;

std::string Require(const Args& args, const std::string& key) {
  const auto it = args.find(key);
  if (it == args.end()) throw std::invalid_argument("--" + key + " 인자가 필요합니다");
  return it->second;
}

// 판 크기와 공 반지름은 미로 파일에서 읽는다 (한 곳에서만 관리한다)
struct BoardSpec {
  Eigen::Vector2d size_m;
  double ball_radius_m;
};

BoardSpec LoadBoardSpec(const std::string& maze_path) {
  const YAML::Node root = YAML::LoadFile(maze_path);
  const auto size = root["board_size_m"].as<std::vector<double>>();
  if (size.size() != 2) throw std::invalid_argument("board_size_m은 [X, Y]여야 합니다");
  const double radius = root["ball_radius_m"].as<double>();
  if (!(size[0] > 0.0 && size[1] > 0.0 && radius > 0.0)) {
    throw std::invalid_argument("판 크기와 공 반지름은 양수여야 합니다: " + maze_path);
  }
  return {{size[0], size[1]}, radius};
}

// 장치 번호는 컴퓨터마다 달라 인자로 받는다 (CONVENTIONS.md 6.2절). 카메라 설정은 vision.yaml에서 읽는다
cv::VideoCapture OpenCameraFromArgs(const Args& args) {
  const std::string vision = args.count("vision") ? args.at("vision") : "configs/vision.yaml";
  const CameraSettings settings = LoadCameraSettings(vision);
  if (settings.width != kWidth || settings.height != kHeight) throw std::invalid_argument("camera 해상도는 848x480이어야 합니다: " + vision);
  cv::VideoCapture camera = OpenCamera(Require(args, "device"), settings);
  std::printf("카메라: %s\n", DescribeCamera(camera).c_str());
  std::fflush(stdout);
  return camera;
}

void Label(cv::Mat& image, int line, const std::string& text) {
  const cv::Point at(10, 24 + 24 * line);
  cv::putText(image, text, at, cv::FONT_HERSHEY_SIMPLEX, 0.65, {0, 0, 0}, 4);
  cv::putText(image, text, at, cv::FONT_HERSHEY_SIMPLEX, 0.65, {0, 255, 255}, 1);
}

// 저장한 장면과 충분히 다른 자세만 새로 저장한다. 기울기는 10°를 위치 0.08과 같게 친다
double Difference(const ViewStats& a, const ViewStats& b) {
  return cv::norm(
      cv::Vec4d(a.x - b.x, a.y - b.y, a.size - b.size, (a.tilt_deg - b.tilt_deg) * 0.008));
}

void DrawBar(cv::Mat& image, int line, const char* name, double value) {
  const int left = kWidth - 170;
  const int top = 14 + 26 * line;
  const cv::Scalar color = value >= 1.0 ? cv::Scalar(0, 200, 0) : cv::Scalar(0, 200, 255);
  cv::putText(image, name, {left - 70, top + 12}, cv::FONT_HERSHEY_SIMPLEX, 0.55, color, 2);
  cv::rectangle(image, cv::Rect(left, top, 150, 14), {60, 60, 60}, -1);
  cv::rectangle(image, cv::Rect(left, top, static_cast<int>(150 * value), 14), color, -1);
}

int Capture(const Args& args) {
  const fs::path out = Require(args, "out");
  fs::create_directories(out);
  cv::VideoCapture camera = OpenCameraFromArgs(args);
  const CharucoBoardConfig board;
  std::vector<ViewStats> saved;
  std::optional<ViewStats> previous;
  int index = 0;
  cv::Mat frame, gray;
  while (camera.read(frame)) {
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    const auto view = DetectCharuco(gray, board);
    const int key = cv::waitKey(1) & 0xFF;
    std::optional<ViewStats> now;
    if (view) {
      now = DescribeView(*view, frame.size(), board);
      // 흔들린 장면은 버린다: 직전 프레임에서 거의 움직이지 않았을 때만 자동 저장
      const bool still = previous && Difference(*now, *previous) < 0.012;
      const bool novel = std::all_of(saved.begin(), saved.end(), [&](const ViewStats& s) {
        return Difference(*now, s) > 0.08;
      });
      if ((still && novel) || key == 's') {
        while (fs::exists(out / (std::to_string(index) + ".png"))) ++index;
        const std::string path = (out / (std::to_string(index) + ".png")).string();
        if (!cv::imwrite(path, gray)) throw std::runtime_error("저장하지 못했습니다: " + path);
        saved.push_back(*now);
        std::printf("저장 %zu: x %.2f y %.2f size %.2f tilt %.0f\n", saved.size(), now->x, now->y,
                    now->size, now->tilt_deg);
        std::fflush(stdout);
      }
    }
    previous = now;
    cv::Mat shown = frame.clone();
    for (const auto& s : saved) {
      cv::circle(shown, cv::Point(static_cast<int>(s.x * kWidth), static_cast<int>(s.y * kHeight)),
                 4, {0, 255, 0}, -1);
    }
    if (view) cv::aruco::drawDetectedCornersCharuco(shown, view->corners);
    const Coverage coverage = MeasureCoverage(saved);
    DrawBar(shown, 0, "X", coverage.x);
    DrawBar(shown, 1, "Y", coverage.y);
    DrawBar(shown, 2, "Size", coverage.size);
    DrawBar(shown, 3, "Tilt", coverage.tilt);
    DrawBar(shown, 4, "Count", coverage.count);
    Label(shown, 0, "saved " + std::to_string(saved.size()) + "  (s: save, q: quit)");
    if (coverage.complete()) Label(shown, 1, "enough - press q");
    cv::imshow("calib capture", shown);
    if (key == 'q') break;
  }
  std::printf("%zu장 저장: %s\n", saved.size(), out.string().c_str());
  return 0;
}

int Solve(const Args& args) {
  const fs::path dir = Require(args, "images");
  const std::string out = Require(args, "out");
  std::vector<fs::path> files;
  for (const auto& entry : fs::directory_iterator(dir)) {
    if (entry.path().extension() == ".png") files.push_back(entry.path());
  }
  std::sort(files.begin(), files.end());
  const CharucoBoardConfig board;
  std::vector<CharucoView> views;
  for (const auto& file : files) {
    const cv::Mat gray = cv::imread(file.string(), cv::IMREAD_GRAYSCALE);
    if (gray.cols != kWidth || gray.rows != kHeight) continue;
    if (auto view = DetectCharuco(gray, board)) views.push_back(*view);
  }
  std::printf("영상 %zu장 중 %zu장 사용 가능\n", files.size(), views.size());
  const CameraCalibration c = CalibrateCamera(views, {kWidth, kHeight}, board);
  SaveCalibration(out, c);
  const auto& k = c.camera;
  std::printf("fx %.1f fy %.1f cx %.1f cy %.1f\n", k.fx, k.fy, k.cx, k.cy);
  std::printf("왜곡 [%.4f %.4f %.4f %.4f %.4f]\n", k.distortion[0], k.distortion[1],
              k.distortion[2], k.distortion[3], k.distortion[4]);
  std::printf("장면 %d개, 재투영 오차 %.3f px → %s\n", c.views, c.rms_px, out.c_str());
  return 0;
}

int Check(const Args& args) {
  const CameraCalibration calibration = LoadCalibration(Require(args, "intrinsics"));
  if (calibration.width != kWidth || calibration.height != kHeight) {
    throw std::invalid_argument("보정 결과의 영상 크기가 848x480이 아닙니다");
  }
  const std::string markers =
      args.count("markers") ? args.at("markers") : "configs/board_markers.yaml";
  BoardPoseEstimator estimator(LoadBoardPoseConfig(markers), calibration.camera);
  const BoardSpec board_spec = LoadBoardSpec(
      args.count("maze") ? args.at("maze") : "configs/mazes/real.yaml");
  PinholeBoardProjection projection(calibration.camera, board_spec.ball_radius_m);
  BallTrackerConfig tracker_config;
  tracker_config.board_size_m = board_spec.size_m;
  tracker_config.ball_radius_m = board_spec.ball_radius_m;
  BallTracker tracker(tracker_config);
  cv::VideoCapture camera = OpenCameraFromArgs(args);
  const auto start = std::chrono::steady_clock::now();
  cv::Mat frame;
  int frames = 0;
  while (camera.read(frame)) {
    const double t =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const auto pose = estimator.Update(t, frame);
    cv::Mat shown = frame.clone();
    std::string status = "no board pose";
    std::string ball_text = "ball not found";
    if (pose && projection.SetPose(pose->pose)) {
      char text[96];
      std::snprintf(text, sizeof(text), "markers %d  rmse %.2fpx%s", pose->marker_count,
                    pose->reproj_rmse_px, pose->held ? "  HELD" : "");
      status = text;
      const FrameResult r = tracker.ProcessFrame(t, frame, projection);
      if (r.status == FrameResult::Status::kUpdated) {
        std::snprintf(text, sizeof(text), "ball x %+.1f mm  y %+.1f mm", r.board_m->x() * 1000.0, r.board_m->y() * 1000.0);
        ball_text = text;
        cv::circle(shown, cv::Point(static_cast<int>(r.detection->center_px.x()), static_cast<int>(r.detection->center_px.y())), 4, {0, 0, 0}, -1);
      } else if (r.status == FrameResult::Status::kOffBoard) {
        ball_text = "off board (ignored)";
      }
    }
    Label(shown, 0, status);
    Label(shown, 1, ball_text);
    cv::imshow("calib check", shown);
    if (++frames % 30 == 0) {
      std::printf("%s | %s\n", status.c_str(), ball_text.c_str());
      std::fflush(stdout);
    }
    if ((cv::waitKey(1) & 0xFF) == 'q') break;
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const char* usage =
      "사용법: calib capture --device <장치> --out <폴더> [--vision <yaml>]\n"
      "        calib solve --images <폴더> --out calib_d435.json\n"
      "        calib check --device <장치> --intrinsics <json> [--markers <yaml>] [--maze <yaml>] [--vision <yaml>]\n";
  try {
    if (argc < 2 || argc % 2 != 0) {
      std::fputs(usage, stderr);
      return 2;
    }
    Args args;
    for (int i = 2; i + 1 < argc; i += 2) {
      const std::string key = argv[i];
      if (key.rfind("--", 0) != 0) throw std::invalid_argument("알 수 없는 인자: " + key);
      args[key.substr(2)] = argv[i + 1];
    }
    const std::string command = argv[1];
    if (command == "capture") return Capture(args);
    if (command == "solve") return Solve(args);
    if (command == "check") return Check(args);
    std::fputs(usage, stderr);
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "오류: %s\n", e.what());
    return 1;
  }
}
