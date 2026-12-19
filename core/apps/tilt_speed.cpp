// 판 기울기 속도 시험 (12.23 ServoJ 시험, 계획서 기능 16). 두 팔이 판을 잡고 기울기를 일정한 속도로
// 올렸다 내리며 로봇 명령에서 실제 판 움직임까지의 지연과 따라갈 수 있는 최대 속도를 잰다.
//
//   tilt_speed plan --intrinsics calib_d435.json            # 움직이지 않는다: 시작 자세가 IK와 맞는지 확인
//   tilt_speed go --profile pitch:5:10,pitch:5:20 --device /dev/video4 --intrinsics calib_d435.json
//                 --out rows.csv [--udp] [--max-tilt-deg 6] [--max-joint-speed-deg 60] [--max-hand-speed 0.10] [--max-dev-deg 5]
//
// profile 항목은 축:진폭[°]:속도[°/s]다. 축은 pitch 또는 roll. 한 항목은 0 → +A → 0 → -A → 0이다.
// 명령은 SafetyFilter와 IkController를 거쳐 나간다 (CONVENTIONS.md 7.6절). 한계는 시험에 맞게 인자로 정한다.
// 두 팔은 이 프로세스 하나가 함께 제어한다 (FRRobot 두 개를 동시에 연결하면 된다).
// 필요: 판을 두 팔이 잡고 있어야 하고(그리퍼가 물체를 잡은 상태), 카메라가 판 마커를 봐야 한다.
// 비상정지는 사람이 잡는다. 이 도구는 이상이 보이면 StopMotion을 보내지만 비상정지를 대신하지 않는다.
#include <yaml-cpp/yaml.h>

#include <Eigen/Geometry>
#include <Eigen/SVD>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <opencv2/videoio.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "robot.h"
#include "twintilt/control/ik_controller.hpp"
#include "twintilt/control/safety.hpp"
#include "twintilt/units.hpp"
#include "twintilt/vision/board_pose.hpp"
#include "twintilt/vision/camera_calibration.hpp"

using namespace twintilt;
using control::DualJoints;
using control::JointVector;
using Clock = std::chrono::steady_clock;

namespace {

constexpr double kPeriodSec = 0.008;  // ServoJ 주기 (cmdT)
const char* const kIps[2] = {"192.168.57.3", "192.168.57.2"};  // (arm_l, arm_r)
const Clock::time_point kStart = Clock::now();

double NowSec() { return std::chrono::duration<double>(Clock::now() - kStart).count(); }

using Args = std::map<std::string, std::string>;

std::string Get(const Args& a, const std::string& key, const std::string& fallback) {
  const auto it = a.find(key);
  return it == a.end() ? fallback : it->second;
}

struct Segment {
  int axis;        // 0 = pitch, 1 = roll
  double amp_deg;  // 진폭
  double rate;     // 속도 [°/s]
};

std::vector<Segment> ParseProfile(const std::string& text) {
  std::vector<Segment> out;
  std::stringstream ss(text);
  std::string item;
  while (std::getline(ss, item, ',')) {
    const auto c1 = item.find(':');
    const auto c2 = item.find(':', c1 + 1);
    if (c1 == std::string::npos || c2 == std::string::npos) {
      throw std::invalid_argument("profile 항목은 축:진폭:속도여야 합니다: " + item);
    }
    const std::string axis = item.substr(0, c1);
    if (axis != "pitch" && axis != "roll") throw std::invalid_argument("축은 pitch 또는 roll: " + axis);
    Segment s{axis == "pitch" ? 0 : 1, std::stod(item.substr(c1 + 1, c2 - c1 - 1)),
              std::stod(item.substr(c2 + 1))};
    if (!(s.amp_deg > 0.0 && s.rate > 0.0)) throw std::invalid_argument("진폭과 속도는 양수: " + item);
    out.push_back(s);
  }
  if (out.empty()) throw std::invalid_argument("profile이 비었습니다");
  return out;
}

// 한 항목의 시간별 목표 기울기 [°]. 0 → +A → 0 → -A → 0, 끝마다 hold 초 쉰다
struct Piece {
  double dur, from, to;
};
std::vector<Piece> BuildPieces(const Segment& s, double hold) {
  const double ramp = s.amp_deg / s.rate;
  return {{hold, 0, 0}, {ramp, 0, s.amp_deg}, {hold, s.amp_deg, s.amp_deg}, {ramp, s.amp_deg, 0},
          {ramp, 0, -s.amp_deg}, {hold, -s.amp_deg, -s.amp_deg}, {ramp, -s.amp_deg, 0}, {hold, 0, 0}};
}

// ---------------------------------------------------------------- 카메라: 판 기울기 (별도 스레드)
struct CamSample {
  double t = 0.0;
  double a = 0.0, b = 0.0;  // 12.17 tilt.py와 같은 정의: 앞뒤·좌우 [°], 시작 자세 기준
  double nx = 0.0, ny = 0.0;
  int markers = 0;
  bool valid = false;
};

class CameraThread {
 public:
  CameraThread(const std::string& device, const vision::CameraIntrinsics& intr,
               const vision::BoardPoseConfig& markers)
      : estimator_(markers, intr) {
    cap_.open(device, cv::CAP_V4L2);
    cap_.set(cv::CAP_PROP_FRAME_WIDTH, 848);
    cap_.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
    cv::Mat probe;
    if (!cap_.isOpened() || !cap_.read(probe) || probe.type() != CV_8UC3) {
      throw std::runtime_error("카메라를 열지 못했습니다: " + device);
    }
    thread_ = std::thread([this] { Run(); });
  }
  ~CameraThread() {
    stop_ = true;
    if (thread_.joinable()) thread_.join();
  }
  CamSample Latest() {
    std::lock_guard<std::mutex> lock(mutex_);
    return latest_;
  }
  bool Ready() const { return ready_; }

 private:
  void Run() {
    cv::Mat frame;
    std::vector<Eigen::Matrix3d> first;
    while (!stop_ && cap_.read(frame)) {
      const double t = NowSec();
      const auto est = estimator_.Update(t, frame);
      if (!est || est->held) continue;
      const Eigen::Matrix3d m = est->pose.rotation;
      if (!ready_) {
        first.push_back(m);
        if (first.size() == 20) {
          Eigen::Matrix3d sum = Eigen::Matrix3d::Zero();
          for (const auto& r : first) sum += r;
          Eigen::JacobiSVD<Eigen::Matrix3d> svd(sum, Eigen::ComputeFullU | Eigen::ComputeFullV);
          r0_ = svd.matrixU() * svd.matrixV().transpose();
          ready_ = true;
        }
        continue;
      }
      const Eigen::Vector3d n = r0_.transpose() * m.col(2);
      CamSample s;
      s.t = t;
      s.a = -std::atan2(n.y(), n.z()) * 180.0 / M_PI;
      s.b = -std::atan2(n.x(), n.z()) * 180.0 / M_PI;
      s.nx = n.x();
      s.ny = n.y();
      s.markers = est->marker_count;
      s.valid = true;
      std::lock_guard<std::mutex> lock(mutex_);
      latest_ = s;
    }
  }

  cv::VideoCapture cap_;
  vision::BoardPoseEstimator estimator_;
  Eigen::Matrix3d r0_ = Eigen::Matrix3d::Identity();
  std::atomic<bool> stop_{false};
  std::atomic<bool> ready_{false};
  std::mutex mutex_;
  CamSample latest_;
  std::thread thread_;
};

// ---------------------------------------------------------------- 로봇
struct Arm {
  FRRobot robot;
  ROBOT_STATE_PKG state{};
  bool Read() { return robot.GetRobotRealTimeState(&state) == 0; }
  bool Bad() const {
    return state.main_code || state.sub_code || state.EmergencyStop || state.collisionState;
  }
  JointVector JointsRad() const {
    JointVector j;
    for (int k = 0; k < 6; ++k) j[k] = DegToRad(state.jt_cur_pos[k]);
    return j;
  }
};

constexpr double RadToDeg(double r) { return r * 180.0 / M_PI; }

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) throw std::invalid_argument("사용법: tilt_speed plan|go [--인자 값]");
    const std::string mode = argv[1];
    Args args;
    for (int i = 2; i < argc; ++i) {
      std::string k = argv[i];
      if (k.rfind("--", 0) != 0) throw std::invalid_argument("인자 형식 오류: " + k);
      k = k.substr(2);
      if (k == "udp") { args[k] = "1"; continue; }
      if (i + 1 >= argc) throw std::invalid_argument("--" + k + " 값이 없습니다");
      args[k] = argv[++i];
    }
    const bool go = mode == "go";
    if (!go && mode != "plan") throw std::invalid_argument("모드는 plan 또는 go");
    const int comm = args.count("udp") ? 1 : 0;  // 0 = XML-RPC (기본), 1 = UDP

    // 설정
    const double max_tilt_deg = std::stod(Get(args, "max-tilt-deg", "6"));
    const std::vector<Segment> profile = ParseProfile(Get(args, "profile", "pitch:3:5"));
    double need_rate = 0.0, need_amp = 0.0;
    for (const auto& s : profile) { need_rate = std::max(need_rate, s.rate); need_amp = std::max(need_amp, s.amp_deg); }
    if (need_amp > max_tilt_deg) throw std::invalid_argument("진폭이 --max-tilt-deg보다 큽니다");
    const double hold = std::stod(Get(args, "hold-sec", "0.5"));
    // 명령 관절과 측정 관절의 허용 차이. 관절 속도 × 지연(약 70 ms)보다 커야 한다 (속도 40°/s 이상이면 올린다)
    const double max_dev_deg = std::stod(Get(args, "max-dev-deg", "5"));

    control::SafetyConfig safety_cfg;
    safety_cfg.control_period_sec = kPeriodSec;
    safety_cfg.max_tilt_rad = DegToRad(max_tilt_deg);
    safety_cfg.max_tilt_rate_rad_per_sec = DegToRad(need_rate * 1.05);  // 시험 속도를 가리지 않게
    // 20°/s를 넘는 속도를 시험하려면 관절·끝점 속도 한계를 일부러 올려야 한다 (기본 60°/s, 0.10 m/s)
    safety_cfg.max_joint_speed_rad_per_sec = DegToRad(std::stod(Get(args, "max-joint-speed-deg", "60")));
    safety_cfg.max_hand_speed_mps = std::stod(Get(args, "max-hand-speed", "0.10"));
    const control::IkControllerConfig model_cfg = control::RealIkControllerConfig();

    // 로봇 연결 (두 대 동시)
    Arm arm[2];
    for (int a = 0; a < 2; ++a) {
      if (arm[a].robot.RPC(kIps[a]) != 0) throw std::runtime_error(std::string("연결 실패: ") + kIps[a]);
    }
    std::this_thread::sleep_for(std::chrono::seconds(2));
    DualJoints seed;
    for (int a = 0; a < 2; ++a) {
      if (!arm[a].Read()) throw std::runtime_error("상태를 읽지 못했습니다");
      if (arm[a].Bad()) throw std::runtime_error(std::string("로봇 오류: ") + kIps[a]);
      seed[a] = arm[a].JointsRad();
      std::printf("%s tool %d TCP z %.2f 그리퍼 motiondone %d\n", kIps[a], arm[a].state.tool,
                  arm[a].state.tl_cur_pos[2], arm[a].state.gripper_motiondone);
    }

    // 시작 자세가 IK(기울기 0)와 맞는지
    // RealIkControllerConfig는 판을 받침에 내려놓은 자세 기준이다. 시작할 때 측정한 관절로 기울기 0의 손 자세와
    // 회전 중심을 정한다 (판을 든 높이와 잡은 방향이 매번 다르다). 모델과 얼마나 다른지 출력한다
    const control::IkControllerConfig ik_cfg = control::CalibrateGripFromJoints(model_cfg, seed);
    {
      const control::DualPoses model_hand = control::IkController(model_cfg).HandTargets({0.0, 0.0});
      for (int a = 0; a < 2; ++a) {
        const Eigen::Isometry3d world_hand = model_cfg.base[a] * control::ForwardKinematics(model_cfg.arm, seed[a]);
        const Eigen::Vector3d dp = (world_hand.translation() - model_hand[a].translation()) * 1000.0;
        const Eigen::AngleAxisd da(world_hand.linear() * model_hand[a].linear().transpose());
        std::printf("%s 모델과 측정의 손 위치 차 [%.1f %.1f %.1f] mm, 방향 차 %.2f°\n", a == 0 ? "arm_l" : "arm_r", dp.x(),
                    dp.y(), dp.z(), RadToDeg(da.angle()));
      }
      const Eigen::Vector3d pv = (ik_cfg.board_pivot_m - model_cfg.board_pivot_m) * 1000.0;
      std::printf("회전 중심 이동 [%.1f %.1f %.1f] mm\n", pv.x(), pv.y(), pv.z());
    }
    control::IkController ik(ik_cfg);
    control::SafetyFilter safety(safety_cfg, ik_cfg);
    const auto ik0 = ik.Solve({0.0, 0.0}, seed);
    double diff_deg[2] = {0, 0};
    if (ik0.status == control::IkStatus::kOk) {
      for (int a = 0; a < 2; ++a) diff_deg[a] = RadToDeg((ik0.joints_rad[a] - seed[a]).cwiseAbs().maxCoeff());
    }
    std::printf("IK(기울기 0) 상태 %d, 측정 관절과 차이 arm_l %.3f° arm_r %.3f° (허용 %.1f°)\n",
                static_cast<int>(ik0.status), diff_deg[0], diff_deg[1], RadToDeg(safety_cfg.start_tolerance_rad));
    // 시험 범위의 극단에서 IK가 풀리는지, 관절이 얼마나 움직이는지
    for (const auto& s : profile) {
      for (double sign : {1.0, -1.0}) {
        Eigen::Vector2d t = Eigen::Vector2d::Zero();
        t[s.axis] = DegToRad(sign * s.amp_deg);
        const auto r = ik.Solve(t, seed);
        double moved[2] = {0, 0};
        if (r.status == control::IkStatus::kOk) {
          for (int a = 0; a < 2; ++a) moved[a] = RadToDeg((r.joints_rad[a] - seed[a]).cwiseAbs().maxCoeff());
        }
        std::printf("  %s %+.1f°: IK 상태 %d, 관절 최대 변화 arm_l %.2f° arm_r %.2f°\n", s.axis == 0 ? "pitch" : "roll",
                    sign * s.amp_deg, static_cast<int>(r.status), moved[0], moved[1]);
      }
    }
    double total = 0.0;
    for (const auto& s : profile) for (const auto& p : BuildPieces(s, hold)) total += p.dur;
    std::printf("프로필 %zu개, 예상 %.1f초, 전송 %s, 한계: 기울기 ±%.1f° 속도 %.1f°/s\n", profile.size(), total,
                comm ? "UDP" : "XML-RPC", max_tilt_deg, RadToDeg(safety_cfg.max_tilt_rate_rad_per_sec));
    if (!go) {
      std::printf("plan 끝 (로봇은 움직이지 않았습니다)\n");
      std::fflush(stdout);
      std::_Exit(ik0.status == control::IkStatus::kOk && diff_deg[0] <= 1.0 && diff_deg[1] <= 1.0 ? 0 : 3);
    }

    // ----- go: 시작 전 확인
    for (int a = 0; a < 2; ++a) {
      if (arm[a].state.gripper_motiondone != 2) throw std::runtime_error("그리퍼가 판을 잡고 있지 않습니다 (motiondone != 2)");
    }
    const vision::CameraCalibration cal = vision::LoadCalibration(Get(args, "intrinsics", "calib_d435.json"));
    const vision::BoardPoseConfig markers = vision::LoadBoardPoseConfig(Get(args, "markers", "configs/board_markers.yaml"));
    CameraThread camera(Get(args, "device", "/dev/video4"), cal.camera, markers);
    for (int i = 0; i < 100 && !camera.Ready(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    if (!camera.Ready()) throw std::runtime_error("카메라가 판 마커를 보지 못했습니다");

    const double t_start = NowSec();
    for (int a = 0; a < 2; ++a) safety.OnFeedback(a, seed[a], t_start);
    const auto start_reason = safety.Start({0.0, 0.0}, t_start);
    if (start_reason != control::StopReason::kNone) {
      throw std::runtime_error("SafetyFilter 시작 거부: 이유 " + std::to_string(static_cast<int>(start_reason)));
    }

    // 로그
    struct Row {
      double t, cmd_p, cmd_r, a, b, nx, ny, cam_age;
      double cmd[12], meas[12];
      int late;
    };
    std::vector<Row> rows;
    rows.reserve(static_cast<size_t>((total + 4.0) / kPeriodSec) + 100);

    std::string why;
    ExaxisPos ext(0, 0, 0, 0);
    for (int a = 0; a < 2 && why.empty(); ++a) {
      if (arm[a].robot.ServoMoveStart(comm) != 0) why = "ServoMoveStart 실패";
    }
    int late = 0, cycle_late = 0;
    const double t0 = NowSec();
    auto next = Clock::now();
    DualJoints last_cmd = seed;
    // 프로필을 한 줄로 펼친다
    std::vector<std::pair<int, Piece>> timeline;
    for (const auto& s : profile) for (const auto& p : BuildPieces(s, hold)) timeline.push_back({s.axis, p});
    size_t pi = 0;
    double piece_t0 = 0.0;
    while (why.empty()) {
      const double now = NowSec();
      const double el = now - t0;
      while (pi < timeline.size() && el - piece_t0 >= timeline[pi].second.dur) { piece_t0 += timeline[pi].second.dur; ++pi; }
      Eigen::Vector2d target = Eigen::Vector2d::Zero();
      const bool done = pi >= timeline.size();
      if (!done) {
        const auto& [axis, p] = timeline[pi];
        const double u = p.dur > 0 ? (el - piece_t0) / p.dur : 1.0;
        target[axis] = DegToRad(p.from + (p.to - p.from) * std::min(u, 1.0));
      }
      // 상태 읽기·점검
      for (int a = 0; a < 2; ++a) {
        if (!arm[a].Read()) { why = "상태 읽기 실패"; break; }
        if (arm[a].Bad()) { why = std::string("로봇 오류 ") + kIps[a]; break; }
        if (arm[a].state.gripper_motiondone != 2) { why = std::string("파지 풀림 ") + kIps[a]; break; }
        safety.OnFeedback(a, arm[a].JointsRad(), now);
      }
      if (!why.empty()) break;
      const auto cmd = safety.Step(target, now);
      if (cmd.stop != control::StopReason::kNone) { why = "SafetyFilter 정지 이유 " + std::to_string(static_cast<int>(cmd.stop)); break; }
      for (int a = 0; a < 2; ++a) {
        JointPos jp(RadToDeg(cmd.joints_rad[a][0]), RadToDeg(cmd.joints_rad[a][1]), RadToDeg(cmd.joints_rad[a][2]),
                    RadToDeg(cmd.joints_rad[a][3]), RadToDeg(cmd.joints_rad[a][4]), RadToDeg(cmd.joints_rad[a][5]));
        if (arm[a].robot.ServoJ(&jp, &ext, 0, 0, static_cast<float>(kPeriodSec), 0, 0, 0, comm) != 0) { why = "ServoJ 오류"; break; }
        const double dev = RadToDeg((arm[a].JointsRad() - cmd.joints_rad[a]).cwiseAbs().maxCoeff());
        if (dev > max_dev_deg) { why = "측정 관절이 명령에서 " + std::to_string(max_dev_deg) + "° 넘게 벗어남"; break; }
      }
      last_cmd = cmd.joints_rad;
      const CamSample cam = camera.Latest();
      if (now - cam.t > 0.5) why = "카메라에서 판을 놓침";
      else if (std::hypot(cam.a, cam.b) > max_tilt_deg + 2.0) why = "카메라 기울기가 한계를 넘음";
      Row row{};
      row.t = el; row.cmd_p = RadToDeg(cmd.tilt_rad[0]); row.cmd_r = RadToDeg(cmd.tilt_rad[1]);
      row.a = cam.a; row.b = cam.b; row.nx = cam.nx; row.ny = cam.ny; row.cam_age = now - cam.t;
      for (int a = 0; a < 2; ++a) for (int k = 0; k < 6; ++k) {
        row.cmd[a * 6 + k] = RadToDeg(cmd.joints_rad[a][k]);
        row.meas[a * 6 + k] = arm[a].state.jt_cur_pos[k];
      }
      row.late = cycle_late;
      rows.push_back(row);
      cycle_late = 0;
      if (done) break;
      next += std::chrono::microseconds(8000);
      if (next > Clock::now()) std::this_thread::sleep_until(next);
      else { ++late; cycle_late = 1; next = Clock::now(); }
    }
    for (int a = 0; a < 2; ++a) arm[a].robot.ServoMoveEnd(comm);
    if (!why.empty()) for (int a = 0; a < 2; ++a) arm[a].robot.StopMotion();
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    for (int a = 0; a < 2; ++a) arm[a].Read();

    if (FILE* f = std::fopen(Get(args, "out", "tilt_rows.csv").c_str(), "w")) {
      std::fprintf(f, "t,cmd_pitch,cmd_roll,cam_a,cam_b,cam_nx,cam_ny,cam_age,late");
      for (const char* n : {"cmdL", "cmdR", "measL", "measR"}) for (int k = 1; k <= 6; ++k) std::fprintf(f, ",%s%d", n, k);
      std::fprintf(f, "\n");
      for (const auto& r : rows) {
        std::fprintf(f, "%.5f,%.4f,%.4f,%.4f,%.4f,%.6f,%.6f,%.4f,%d", r.t, r.cmd_p, r.cmd_r, r.a, r.b, r.nx, r.ny, r.cam_age, r.late);
        for (int k = 0; k < 6; ++k) std::fprintf(f, ",%.4f", r.cmd[k]);
        for (int k = 0; k < 6; ++k) std::fprintf(f, ",%.4f", r.cmd[6 + k]);
        for (int k = 0; k < 6; ++k) std::fprintf(f, ",%.4f", r.meas[k]);
        for (int k = 0; k < 6; ++k) std::fprintf(f, ",%.4f", r.meas[6 + k]);
        std::fprintf(f, "\n");
      }
      std::fclose(f);
    }
    std::printf("중단 사유: %s | 주기 %zu 늦음 %d | 마지막 TCP z arm_l %.2f arm_r %.2f\n", why.empty() ? "None" : why.c_str(),
                rows.size(), late, arm[0].state.tl_cur_pos[2], arm[1].state.tl_cur_pos[2]);
    std::fflush(stdout);
    std::_Exit(why.empty() ? 0 : 1);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "오류: %s\n", e.what());
    std::fflush(stderr);
    std::_Exit(2);
  }
}
