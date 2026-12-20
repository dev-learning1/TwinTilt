// 저장한 영상 폴더를 run_real과 같은 경로(ArUco 판 자세 → 투영 → BallTracker)로 처리하고 정답과 비교한다.
//   ball_replay --frames <폴더> --out <결과.csv> [--markers configs/board_markers.yaml] [--maze configs/mazes/real.yaml]
// 폴더에는 frame_NNNN.png, truth.csv(frame, t, x_m, y_m, visible, ...), intrinsics.json(calib 형식)이 있어야 한다.
// scripts/sim_ball_frames.py가 MuJoCo로 만든다. 결과 CSV는 프레임마다 측정·추정 위치와 상태를 적고,
// 표준 출력에 오차 요약을 쓴다.
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <opencv2/imgcodecs.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "twintilt/vision/ball_tracker.hpp"
#include "twintilt/vision/board_pose.hpp"
#include "twintilt/vision/camera_calibration.hpp"
#include "twintilt/vision/pinhole_board_projection.hpp"

using namespace twintilt::vision;

namespace {

using Args = std::map<std::string, std::string>;

std::string Get(const Args& args, const std::string& key, const std::string& fallback = "") {
  const auto it = args.find(key);
  if (it != args.end()) return it->second;
  if (fallback.empty()) throw std::invalid_argument("--" + key + "가 필요합니다");
  return fallback;
}

struct Truth {
  int frame = 0;
  double t = 0.0;
  Eigen::Vector2d pos_m = Eigen::Vector2d::Zero();
  bool visible = true;
};

std::vector<Truth> LoadTruth(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("정답 파일을 열지 못했습니다: " + path);
  std::string line;
  std::getline(in, line);  // 머리줄
  std::vector<Truth> rows;
  while (std::getline(in, line)) {
    std::istringstream cells(line);
    std::string cell;
    std::vector<std::string> v;
    while (std::getline(cells, cell, ',')) v.push_back(cell);
    if (v.size() < 5) throw std::runtime_error("truth.csv 줄이 짧습니다: " + line);
    rows.push_back({std::stoi(v[0]), std::stod(v[1]), {std::stod(v[2]), std::stod(v[3])}, v[4] == "1"});
  }
  return rows;
}

const char* StatusName(FrameResult::Status s) {
  switch (s) {
    case FrameResult::Status::kNotFound:
      return "not_found";
    case FrameResult::Status::kOffBoard:
      return "off_board";
    case FrameResult::Status::kProjectionFail:
      return "projection_fail";
    case FrameResult::Status::kUpdated:
      return "updated";
  }
  return "?";
}

// 오차 목록의 중앙값·95%·최대 [mm]
void PrintErrors(const char* name, std::vector<double> e) {
  if (e.empty()) {
    std::printf("%s: 없음\n", name);
    return;
  }
  std::sort(e.begin(), e.end());
  const auto at = [&](double q) { return e[static_cast<size_t>(q * (e.size() - 1))] * 1000.0; };
  std::printf("%s: %zu개, 중앙 %.2f mm, 95%% %.2f mm, 최대 %.2f mm\n", name, e.size(), at(0.5), at(0.95), e.back() * 1000.0);
}

int Run(const Args& args) {
  const std::string dir = Get(args, "frames");
  const CameraCalibration calibration = LoadCalibration(dir + "/intrinsics.json");
  const YAML::Node maze = YAML::LoadFile(Get(args, "maze", "configs/mazes/real.yaml"));
  const auto size = maze["board_size_m"].as<std::vector<double>>();
  const double radius = maze["ball_radius_m"].as<double>();

  BoardPoseEstimator estimator(LoadBoardPoseConfig(Get(args, "markers", "configs/board_markers.yaml")), calibration.camera);
  PinholeBoardProjection projection(calibration.camera, radius);
  BallTrackerConfig config;
  config.board_size_m = {size.at(0), size.at(1)};
  config.ball_radius_m = radius;
  BallTracker tracker(config);

  std::ofstream out(Get(args, "out"));
  out << "frame,t,truth_x,truth_y,visible,pose,status,meas_x,meas_y,est_x,est_y,est_vx,est_vy,since_meas\n";
  std::vector<double> meas_err, est_err;
  std::map<std::string, int> counts;
  int no_pose = 0;
  double hidden_at = -1.0, lost_after = -1.0;
  for (const Truth& truth : LoadTruth(dir + "/truth.csv")) {
    char name[32];
    std::snprintf(name, sizeof(name), "/frame_%04d.png", truth.frame);
    const cv::Mat image = cv::imread(dir + name);
    if (image.empty()) throw std::runtime_error(std::string("영상을 읽지 못했습니다: ") + dir + name);

    // run_real과 같은 순서: 판 자세 → 투영 → 공 추적
    const auto pose = estimator.Update(truth.t, image);
    FrameResult r;
    if (pose && projection.SetPose(pose->pose)) {
      r = tracker.ProcessFrame(truth.t, image, projection);
    } else {
      projection.ClearPose();
      ++no_pose;
    }
    const auto est = tracker.Estimate(truth.t);
    ++counts[pose ? StatusName(r.status) : "no_pose"];

    if (truth.visible) {
      if (r.status == FrameResult::Status::kUpdated) meas_err.push_back((*r.board_m - truth.pos_m).norm());
      if (est) est_err.push_back((est->pos_m - truth.pos_m).norm());
    } else {
      if (hidden_at < 0.0) hidden_at = truth.t;
      if (!est && lost_after < 0.0) lost_after = truth.t - hidden_at;
    }

    out << truth.frame << ',' << truth.t << ',' << truth.pos_m.x() << ',' << truth.pos_m.y() << ',' << truth.visible << ',' << (pose ? 1 : 0) << ',' << (pose ? StatusName(r.status) : "no_pose") << ',';
    if (r.status == FrameResult::Status::kUpdated) {
      out << r.board_m->x() << ',' << r.board_m->y() << ',';
    } else {
      out << ",,";
    }
    if (est) {
      out << est->pos_m.x() << ',' << est->pos_m.y() << ',' << est->vel_mps.x() << ',' << est->vel_mps.y() << ',' << est->since_measurement_sec << '\n';
    } else {
      out << ",,,,\n";
    }
  }

  std::printf("프레임 상태:");
  for (const auto& [k, v] : counts) std::printf(" %s %d", k.c_str(), v);
  std::printf("\n");
  PrintErrors("측정 오차 (공이 보일 때)", meas_err);
  PrintErrors("추정 오차 (공이 보일 때)", est_err);
  if (hidden_at >= 0.0) std::printf("공이 사라진 뒤 놓침까지: %.3f s\n", lost_after);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc % 2 != 1) throw std::invalid_argument("인자는 --이름 값 쌍이어야 합니다");
    Args args;
    for (int i = 1; i + 1 < argc; i += 2) {
      const std::string key = argv[i];
      if (key.rfind("--", 0) != 0) throw std::invalid_argument("알 수 없는 인자: " + key);
      args[key.substr(2)] = argv[i + 1];
    }
    return Run(args);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "오류: %s\n사용법: ball_replay --frames <폴더> --out <결과.csv> [--markers <yaml>] [--maze <yaml>]\n", e.what());
    return 1;
  }
}
