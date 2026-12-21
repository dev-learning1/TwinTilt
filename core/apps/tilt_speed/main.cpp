// 판 기울기 속도 시험 (12.23 ServoJ 시험, 계획서 기능 16). 두 팔이 판을 잡고 기울기를 일정한 속도로
// 올렸다 내리며 로봇 명령에서 실제 판 움직임까지의 지연과 따라갈 수 있는 최대 속도를 잰다.
//
//   tilt_speed plan [--imu ...]           # 움직이지 않는다: 시작 자세가 IK와 맞는지 확인 (--imu를 주면 영점 높이도 확인)
//   tilt_speed go --profile pitch:5:10,roll:5:20 --out rows.csv [--device /dev/video4] [--intrinsics calib_d435.json]
//                 [--markers configs/board_markers.yaml] [--udp] [--hold-sec 0.5] [--max-tilt-deg 6]
//                 [--max-joint-speed-deg 60] [--max-hand-speed 0.10] [--max-dev-deg 5]
//                 [--imu /dev/ttyACM0 [--imu-settle-sec 1] [--imu-zero-sec 2] [--imu-min-lift-mm 20] [--poses 파일 | --seat-z-l N --seat-z-r N]]
//                 [--ball [--maze configs/mazes/real.yaml]]
//   공통: [--real-config <파일>]  # 두 팔의 IP (기본: configs/local/real.yaml → configs/real.yaml)
//         [--vision configs/vision.yaml]  # 카메라 설정(fps·화이트밸런스·노출)과 공 추적 설정
//
// 카메라는 --vision 파일의 camera 절대로 연다. V4L2 설정은 장치에 남아서, 파일을 따르지 않으면 fps·노출이
// 마지막에 카메라를 연 프로그램을 따라간다 (calib 뒤면 60 fps 수동, 아니면 30 fps 자동). 그래서 늘 파일대로 연다.
// --ball을 주면 같은 카메라 프레임으로 공도 추적해 기록한다 (run_real과 같은 BallTracker, 설정은 --vision과 --maze).
// 판을 기울여 공을 굴리며 공 추적·카메라 기울기·IMU 기울기를 같은 시간축에 남기는 실물 공 추적 시험용이다.
//
// --imu의 영점은 판을 쥐고 받침에서 --imu-min-lift-mm 이상 든 상태에서만 잰다 (아니면 영점을 잡지 않고 거부한다).
// 받침 위 영점은 들었다 내리면 pitch가 0.12~0.16° 달라지고, 30 mm 들면 roll이 0.47° 바뀌기 때문이다 (docs/troubleshooting TS-HW-03).
// 받침 높이는 configs/local/saved_poses.yaml의 start TCP z이고, 영점은 정지 검사(자이로·기울기 변화)를 통과해야 한다.
//
// profile 항목은 축:진폭[°]:속도[°/s]다. 축은 pitch 또는 roll. 한 항목은 0 → +A → 0 → -A → 0이다.
// 명령은 SafetyFilter와 IkController를 거쳐 나간다 (CONVENTIONS.md 7.6절). 한계는 시험에 맞게 인자로 정한다.
// 두 팔은 이 프로세스 하나가 함께 제어한다 (FRRobot 두 개를 동시에 연결하면 된다).
// 필요: 판을 두 팔이 잡고 있어야 하고(그리퍼가 물체를 잡은 상태), 카메라가 판 마커를 봐야 한다.
// 비상정지는 사람이 잡는다. 이 도구는 이상이 보이면 StopMotion을 보내지만 비상정지를 대신하지 않는다.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

#include "arm.hpp"
#include "seat.hpp"
#include "twintilt/clock.hpp"
#include "twintilt/control/ik_controller.hpp"
#include "twintilt/control/safety.hpp"
#include "twintilt/control/tilt_profile.hpp"
#include "twintilt/io/csv_log.hpp"
#include "twintilt/io/real_config.hpp"
#include "twintilt/sensing/imu_serial.hpp"
#include "twintilt/units.hpp"
#include "twintilt/vision/board_tilt_camera.hpp"
#include "twintilt/vision/camera_settings.hpp"
#include "twintilt/vision/vision_config.hpp"

using namespace twintilt;
using tilt_speed::Arm;

namespace {

constexpr double kPeriodSec = 0.008;  // ServoJ 주기 (cmdT)
const char* const kArmNames[2] = {"arm_l", "arm_r"};

constexpr double RadToDeg(double r) { return r * 180.0 / kPi; }

// ---------------------------------------------------------------- 인자와 설정
using Args = std::map<std::string, std::string>;

std::string Get(const Args& a, const std::string& key, const std::string& fallback) {
  const auto it = a.find(key);
  return it == a.end() ? fallback : it->second;
}
double GetNumber(const Args& a, const std::string& key, const std::string& fallback) {
  return std::stod(Get(a, key, fallback));
}

Args ParseArgs(int argc, char** argv) {
  Args args;
  for (int i = 2; i < argc; ++i) {
    std::string k = argv[i];
    if (k.rfind("--", 0) != 0) throw std::invalid_argument("인자 형식 오류: " + k);
    k = k.substr(2);
    if (k == "udp" || k == "ball") {
      args[k] = "1";
      continue;
    }
    if (i + 1 >= argc) throw std::invalid_argument("--" + k + " 값이 없습니다");
    args[k] = argv[++i];
  }
  return args;
}

// 시험 한 번에 필요한 설정 (인자에서 한 번에 만든다)
struct Settings {
  bool go = false;
  int comm = 0;  // 0 = XML-RPC (기본), 1 = UDP
  double max_tilt_deg = 6.0;
  double max_dev_deg = 5.0;  // 명령과 측정 관절의 허용 차이. 관절 속도 × 지연(약 70 ms)보다 커야 한다
  double hold_sec = 0.5;
  std::vector<control::ProfileSegment> profile;
  control::SafetyConfig safety;
  io::Fr5Network net;  // 두 팔의 IP (arm_l, arm_r). 소스에 쓰지 않고 configs/real.yaml에서 읽는다
  vision::CameraSettings camera;               // --vision의 camera 절
  std::optional<vision::BallTrackerConfig> ball;  // --ball일 때만
};

Settings MakeSettings(const std::string& mode, const Args& args) {
  Settings s;
  s.go = mode == "go";
  if (!s.go && mode != "plan") throw std::invalid_argument("모드는 plan 또는 go");
  s.comm = args.count("udp") ? 1 : 0;
  s.net = io::LoadFr5Network(Get(args, "real-config", io::DefaultRealConfigPath()));
  // 카메라·공 추적 설정은 plan에서도 읽어 파일 오류를 로봇을 움직이기 전에 알린다
  const std::string vision_yaml = Get(args, "vision", "configs/vision.yaml");
  s.camera = vision::LoadCameraSettings(vision_yaml);
  if (args.count("ball")) s.ball = vision::LoadBallTrackerConfig(vision_yaml, Get(args, "maze", "configs/mazes/real.yaml"));
  s.max_tilt_deg = GetNumber(args, "max-tilt-deg", "6");
  s.max_dev_deg = GetNumber(args, "max-dev-deg", "5");
  s.hold_sec = GetNumber(args, "hold-sec", "0.5");
  s.profile = control::ParseTiltProfile(Get(args, "profile", "pitch:3:5"));
  double need_rate = 0.0, need_amp = 0.0;
  for (const auto& seg : s.profile) {
    need_rate = std::max(need_rate, seg.rate_deg_per_sec);
    need_amp = std::max(need_amp, seg.amp_deg);
  }
  if (need_amp > s.max_tilt_deg) throw std::invalid_argument("진폭이 --max-tilt-deg보다 큽니다");
  s.safety.control_period_sec = kPeriodSec;
  s.safety.max_tilt_rad = DegToRad(s.max_tilt_deg);
  s.safety.max_tilt_rate_rad_per_sec = DegToRad(need_rate * 1.05);  // 시험 속도를 가리지 않게
  // 20°/s를 넘는 속도를 시험하려면 관절·끝점 속도 한계를 일부러 올려야 한다 (기본 60°/s, 0.10 m/s)
  s.safety.max_joint_speed_rad_per_sec = DegToRad(GetNumber(args, "max-joint-speed-deg", "60"));
  s.safety.max_hand_speed_mps = GetNumber(args, "max-hand-speed", "0.10");
  return s;
}

// ---------------------------------------------------------------- 로봇 연결과 출력
// 두 대를 동시에 연결하고 상태를 읽어 시작 관절을 돌려준다
control::DualJoints ConnectArms(const io::Fr5Network& net, Arm (&arm)[2]) {
  for (int a = 0; a < 2; ++a) {
    if (!arm[a].Connect(net.ip[a].c_str())) throw std::runtime_error("연결 실패: " + net.ip[a]);
  }
  std::this_thread::sleep_for(std::chrono::seconds(2));
  control::DualJoints seed;
  for (int a = 0; a < 2; ++a) {
    if (!arm[a].Read()) throw std::runtime_error("상태를 읽지 못했습니다");
    if (arm[a].Bad()) throw std::runtime_error("로봇 오류: " + net.ip[a]);
    seed[a] = arm[a].JointsRad();
    std::printf("%s %s tool %d TCP z %.2f 그리퍼 motiondone %d\n", kArmNames[a], net.ip[a].c_str(),
                arm[a].state.tool, arm[a].state.tl_cur_pos[2], arm[a].state.gripper_motiondone);
  }
  return seed;
}

// RealIkControllerConfig는 판을 받침에 내려놓은 자세 기준이다. 시작할 때 측정한 관절로 기울기 0의 손 자세와
// 회전 중심을 정하고 (판을 든 높이와 잡은 방향이 매번 다르다), 모델과 얼마나 다른지 출력한다
control::IkControllerConfig CalibrateAndReport(const control::DualJoints& seed) {
  const control::IkControllerConfig model_cfg = control::RealIkControllerConfig();
  const control::IkControllerConfig ik_cfg = control::CalibrateGripFromJoints(model_cfg, seed);
  const control::DualPoses model_hand = control::IkController(model_cfg).HandTargets({0.0, 0.0});
  for (int a = 0; a < 2; ++a) {
    const Eigen::Isometry3d world_hand = model_cfg.base[a] * control::ForwardKinematics(model_cfg.arm, seed[a]);
    const Eigen::Vector3d dp = (world_hand.translation() - model_hand[a].translation()) * 1000.0;
    const Eigen::AngleAxisd da(world_hand.linear() * model_hand[a].linear().transpose());
    std::printf("%s 모델과 측정의 손 위치 차 [%.1f %.1f %.1f] mm, 방향 차 %.2f°\n", kArmNames[a], dp.x(), dp.y(), dp.z(),
                RadToDeg(da.angle()));
  }
  const Eigen::Vector3d pv = (ik_cfg.board_pivot_m - model_cfg.board_pivot_m) * 1000.0;
  std::printf("회전 중심 이동 [%.1f %.1f %.1f] mm\n", pv.x(), pv.y(), pv.z());
  return ik_cfg;
}

// 관절 한 쌍의 최대 변화 [°]. IK가 풀리지 않았으면 0
void MaxJointChange(const control::DualIkResult& r, const control::DualJoints& seed, double out[2]) {
  out[0] = out[1] = 0.0;
  if (r.status != control::IkStatus::kOk) return;
  for (int a = 0; a < 2; ++a) out[a] = RadToDeg((r.joints_rad[a] - seed[a]).cwiseAbs().maxCoeff());
}

// 시작 자세가 IK(기울기 0)와 맞는지, 시험 범위 극단에서 IK가 풀리는지 출력한다. 시작이 맞으면 true
bool CheckIkPlan(const Settings& s, const control::IkController& ik, const control::DualJoints& seed) {
  const auto ik0 = ik.Solve({0.0, 0.0}, seed);
  double diff_deg[2];
  MaxJointChange(ik0, seed, diff_deg);
  std::printf("IK(기울기 0) 상태 %d, 측정 관절과 차이 arm_l %.3f° arm_r %.3f° (허용 %.1f°)\n",
              static_cast<int>(ik0.status), diff_deg[0], diff_deg[1], RadToDeg(s.safety.start_tolerance_rad));
  for (const auto& seg : s.profile) {
    for (double sign : {1.0, -1.0}) {
      Eigen::Vector2d tilt = Eigen::Vector2d::Zero();
      tilt[static_cast<int>(seg.axis)] = DegToRad(sign * seg.amp_deg);
      const auto r = ik.Solve(tilt, seed);
      double moved[2];
      MaxJointChange(r, seed, moved);
      std::printf("  %s %+.1f°: IK 상태 %d, 관절 최대 변화 arm_l %.2f° arm_r %.2f°\n",
                  seg.axis == control::TiltAxis::kPitch ? "pitch" : "roll", sign * seg.amp_deg,
                  static_cast<int>(r.status), moved[0], moved[1]);
    }
  }
  return ik0.status == control::IkStatus::kOk && diff_deg[0] <= 1.0 && diff_deg[1] <= 1.0;
}

// ---------------------------------------------------------------- 센서
std::unique_ptr<vision::BoardTiltCamera> OpenCamera(const Settings& s, const Args& args) {
  const vision::CameraCalibration cal = vision::LoadCalibration(Get(args, "intrinsics", "calib_d435.json"));
  if (cal.width != s.camera.width || cal.height != s.camera.height) {
    throw std::runtime_error("카메라 보정 영상 크기(" + std::to_string(cal.width) + "x" + std::to_string(cal.height) + ")가 --vision의 camera 해상도와 다릅니다");
  }
  const vision::BoardPoseConfig markers = vision::LoadBoardPoseConfig(Get(args, "markers", "configs/board_markers.yaml"));
  auto camera = std::make_unique<vision::BoardTiltCamera>(Get(args, "device", "/dev/video4"), cal.camera, markers, 20, s.camera, s.ball);
  std::printf("카메라: %s%s\n", camera->Description().c_str(), s.ball ? " (공 추적 켬)" : "");
  for (int i = 0; i < 100 && !camera->Ready(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
  if (!camera->Ready()) throw std::runtime_error("카메라가 판 마커를 보지 못했습니다");
  if (s.ball) {
    const vision::BallSample ball = camera->LatestBall();
    std::printf("공: %s\n", ball.estimate ? "보임" : "안 보임 (시험은 계속한다)");
  }
  std::fflush(stdout);
  return camera;
}

// 영점은 판을 든 높이에서만 잰다. 받침에서 min_lift_mm 이상 올라와 있지 않으면 std::runtime_error.
// 받침 높이는 --seat-z-l/--seat-z-r로 직접 주거나, 아니면 --poses(기본 configs/local/saved_poses.yaml)의 start에서 읽는다
void RequireLifted(const Args& args, const io::Fr5Network& net, Arm (&arm)[2], double min_lift_mm) {
  std::array<double, 2> seat{};
  const bool has_l = args.count("seat-z-l"), has_r = args.count("seat-z-r");
  if (has_l != has_r) throw std::invalid_argument("--seat-z-l과 --seat-z-r은 함께 줘야 합니다");
  if (has_l) {
    seat = {GetNumber(args, "seat-z-l", "0"), GetNumber(args, "seat-z-r", "0")};
  } else {
    const std::string poses = Get(args, "poses", "configs/local/saved_poses.yaml");
    try {
      seat = tilt_speed::LoadSeatHeights(poses, net.ip[0], net.ip[1]);
    } catch (const std::exception& e) {
      throw std::runtime_error("받침 높이를 읽지 못했습니다 (" + poses + "): " + e.what() + ". --seat-z-l/--seat-z-r로 직접 주세요");
    }
  }
  double lift[2];
  for (int a = 0; a < 2; ++a) {
    if (!arm[a].Read()) throw std::runtime_error("상태 읽기 실패");
    lift[a] = arm[a].state.tl_cur_pos[2] - seat[a];
  }
  std::printf("IMU 영점 높이: 받침 대비 arm_l %+.2f mm, arm_r %+.2f mm (최소 %.0f mm)\n", lift[0], lift[1], min_lift_mm);
  if (lift[0] < min_lift_mm || lift[1] < min_lift_mm) {
    throw std::runtime_error("IMU 영점은 판을 든 상태에서 잡아야 합니다. 받침 대비 높이가 모자랍니다 (먼저 plate_ctl move --dz-mm 30으로 든다)");
  }
}

// --imu가 없으면 nullptr. 있으면 열고, 판을 든 채 로봇이 서 있는 동안 영점을 잰다
std::unique_ptr<sensing::ImuSerialReader> OpenImu(const Args& args, const io::Fr5Network& net, Arm (&arm)[2]) {
  if (!args.count("imu")) return nullptr;
  RequireLifted(args, net, arm, GetNumber(args, "imu-min-lift-mm", "20"));
  auto imu = std::make_unique<sensing::ImuSerialReader>(Get(args, "imu", "/dev/ttyACM0"));
  std::this_thread::sleep_for(std::chrono::milliseconds(1500));
  if (imu->Latest().lines < 20) throw std::runtime_error("IMU 값이 들어오지 않습니다 (--imu 포트 확인, 시리얼 모니터는 닫을 것)");
  // 방금 움직였으면 판이 흔들리니 먼저 잠깐 기다린 뒤 잰다
  std::this_thread::sleep_for(std::chrono::duration<double>(GetNumber(args, "imu-settle-sec", "1")));
  imu->Calibrate(GetNumber(args, "imu-zero-sec", "2"));  // 가만하지 않았으면 여기서 예외 (ImuTiltConfig의 영점 검사)
  std::printf("IMU 영점 완료\n");
  return imu;
}

// ---------------------------------------------------------------- 제어 루프
struct LoopResult {
  std::string why;  // 비어 있으면 끝까지 갔다
  int late = 0;     // 8 ms 주기를 놓친 횟수
  // 공 추적 (--ball): 기록 중 처리한 카메라 프레임 수와 그중 공 위치를 잰 프레임 수
  int64_t ball_frames = 0;
  int64_t ball_measured = 0;
};

// 공 추적 열. 프레임(30~60 Hz)보다 기록 주기(125 Hz)가 빨라 같은 프레임이 여러 행에 이어진다: ball_frame으로 구분한다.
// 값이 없으면 nan으로 적는다
void LogBall(io::CsvLog& log, const vision::BallSample& ball, double now) {
  constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
  log.Add("ball_frame", static_cast<double>(ball.frame), 0);
  log.Add("ball_age", ball.frame > 0 ? now - ball.t : kNan);
  log.Add("ball_pose", ball.board_pose ? 1 : 0, 0);
  log.Add("ball_status", static_cast<int>(ball.status), 0);  // 0 못 찾음, 1 판 밖, 2 변환 실패, 3 반영
  log.Add("ball_meas_x", ball.meas_m ? ball.meas_m->x() * 1000.0 : kNan, 2);  // [mm]
  log.Add("ball_meas_y", ball.meas_m ? ball.meas_m->y() * 1000.0 : kNan, 2);
  const auto& e = ball.estimate;
  log.Add("ball_est_x", e ? e->pos_m.x() * 1000.0 : kNan, 2);
  log.Add("ball_est_y", e ? e->pos_m.y() * 1000.0 : kNan, 2);
  log.Add("ball_est_vx", e ? e->vel_mps.x() * 1000.0 : kNan, 1);  // [mm/s]
  log.Add("ball_est_vy", e ? e->vel_mps.y() * 1000.0 : kNan, 1);
  log.Add("ball_since_meas", e ? e->since_measurement_sec : kNan);
}

// 한 주기 기록. 열은 이 함수에서만 정한다 (io::CsvLog가 머리글과 값을 함께 만든다)
void LogCycle(io::CsvLog& log, double elapsed, const control::SafetyCommand& cmd, const vision::BoardTilt& cam, double now,
              const sensing::ImuSerialReader::Reading* imu, const vision::BallSample* ball, const Arm (&arm)[2], int cycle_late) {
  log.Add("t", elapsed, 5);
  log.Add("cmd_pitch", RadToDeg(cmd.tilt_rad[0]));
  log.Add("cmd_roll", RadToDeg(cmd.tilt_rad[1]));
  log.Add("cam_a", cam.a_deg);
  log.Add("cam_b", cam.b_deg);
  log.Add("cam_nx", cam.nx, 6);
  log.Add("cam_ny", cam.ny, 6);
  log.Add("cam_age", now - cam.t);
  log.Add("late", cycle_late, 0);
  if (imu) {
    log.Add("imu_pitch_f", imu->tilt.pitch_deg, 3);
    log.Add("imu_roll_f", imu->tilt.roll_deg, 3);
    log.Add("imu_board_pitch", imu->sample.board_pitch_deg, 2);
    log.Add("imu_board_roll", imu->sample.board_roll_deg, 2);
    const char* raw_names[6] = {"imu_ax", "imu_ay", "imu_az", "imu_gx", "imu_gy", "imu_gz"};
    const int32_t raw[6] = {imu->sample.ax, imu->sample.ay, imu->sample.az, imu->sample.gx, imu->sample.gy, imu->sample.gz};
    for (int k = 0; k < 6; ++k) log.Add(raw_names[k], raw[k], 0);
    log.Add("imu_age", imu->age_sec);
  }
  if (ball) LogBall(log, *ball, now);
  const char* const cmd_names[2][6] = {{"cmdL1", "cmdL2", "cmdL3", "cmdL4", "cmdL5", "cmdL6"},
                                       {"cmdR1", "cmdR2", "cmdR3", "cmdR4", "cmdR5", "cmdR6"}};
  const char* const meas_names[2][6] = {{"measL1", "measL2", "measL3", "measL4", "measL5", "measL6"},
                                        {"measR1", "measR2", "measR3", "measR4", "measR5", "measR6"}};
  for (int a = 0; a < 2; ++a)
    for (int k = 0; k < 6; ++k) log.Add(cmd_names[a][k], RadToDeg(cmd.joints_rad[a][k]));
  for (int a = 0; a < 2; ++a)
    for (int k = 0; k < 6; ++k) log.Add(meas_names[a][k], arm[a].state.jt_cur_pos[k]);
  log.EndRow();
}

// 프로필을 다 돌거나 이상이 생길 때까지 8 ms마다 명령을 보낸다. 이상이 있으면 why에 이유를 적고 멈춘다
LoopResult RunLoop(const Settings& s, Arm (&arm)[2], control::SafetyFilter& safety, const control::TiltProfilePlayer& player,
                   vision::BoardTiltCamera& camera, sensing::ImuSerialReader* imu, io::CsvLog& log) {
  using Clock = std::chrono::steady_clock;
  LoopResult result;
  std::string& why = result.why;
  for (int a = 0; a < 2 && why.empty(); ++a) {
    if (arm[a].robot.ServoMoveStart(s.comm) != 0) why = "ServoMoveStart 실패";
  }
  int cycle_late = 0;
  int64_t last_ball_frame = camera.LatestBall().frame;
  const double t0 = MonotonicSec();
  auto next = Clock::now();
  while (why.empty()) {
    const double now = MonotonicSec();
    const double elapsed = now - t0;
    const auto target = player.At(elapsed);
    // 상태 읽기·점검
    for (int a = 0; a < 2 && why.empty(); ++a) {
      if (!arm[a].Read()) why = "상태 읽기 실패";
      else if (arm[a].Bad()) why = "로봇 오류 " + s.net.ip[a];
      else if (!arm[a].HoldingPlate()) why = "파지 풀림 " + s.net.ip[a];
      else safety.OnFeedback(a, arm[a].JointsRad(), now);
    }
    if (!why.empty()) break;
    const auto cmd = safety.Step(target.tilt_rad, now);
    if (cmd.stop != control::StopReason::kNone) {
      why = "SafetyFilter 정지 이유 " + std::to_string(static_cast<int>(cmd.stop));
      break;
    }
    for (int a = 0; a < 2 && why.empty(); ++a) {
      if (!arm[a].ServoJoints(cmd.joints_rad[a], kPeriodSec, s.comm)) why = "ServoJ 오류";
      else if (RadToDeg((arm[a].JointsRad() - cmd.joints_rad[a]).cwiseAbs().maxCoeff()) > s.max_dev_deg) {
        why = "측정 관절이 명령에서 " + std::to_string(s.max_dev_deg) + "° 넘게 벗어남";
      }
    }
    // 센서 점검 (이상이 있어도 이 주기는 기록하고 다음 주기에서 멈춘다)
    const vision::BoardTilt cam = camera.Latest();
    if (now - cam.t > 0.5) why = "카메라에서 판을 놓침";
    else if (std::hypot(cam.a_deg, cam.b_deg) > s.max_tilt_deg + 2.0) why = "카메라 기울기가 한계를 넘음";
    sensing::ImuSerialReader::Reading imu_reading;
    if (imu) {
      imu_reading = imu->Latest();
      if (!imu_reading.tilt_valid) why = "IMU 기울기가 아직 없음";
      else if (imu_reading.age_sec > 0.5) why = "IMU 값이 끊김";
    }
    vision::BallSample ball;
    if (s.ball) {
      ball = camera.LatestBall();
      if (ball.frame != last_ball_frame) {
        ++result.ball_frames;
        if (ball.meas_m) ++result.ball_measured;
        last_ball_frame = ball.frame;
      }
    }
    LogCycle(log, elapsed, cmd, cam, now, imu ? &imu_reading : nullptr, s.ball ? &ball : nullptr, arm, cycle_late);
    cycle_late = 0;
    if (target.done) break;
    next += std::chrono::microseconds(8000);
    if (next > Clock::now()) {
      std::this_thread::sleep_until(next);
    } else {
      ++result.late;
      cycle_late = 1;
      next = Clock::now();
    }
  }
  for (int a = 0; a < 2; ++a) arm[a].robot.ServoMoveEnd(s.comm);
  if (!why.empty())
    for (int a = 0; a < 2; ++a) arm[a].robot.StopMotion();
  return result;
}

int Run(int argc, char** argv) {
  if (argc < 2) throw std::invalid_argument("사용법: tilt_speed plan|go [--인자 값]");
  const Args args = ParseArgs(argc, argv);
  const Settings s = MakeSettings(argv[1], args);

  Arm arm[2];
  const control::DualJoints seed = ConnectArms(s.net, arm);
  const control::IkControllerConfig ik_cfg = CalibrateAndReport(seed);
  const bool start_ok = CheckIkPlan(s, control::IkController(ik_cfg), seed);

  const auto timeline = control::BuildTimeline(s.profile, s.hold_sec);
  const control::TiltProfilePlayer player(timeline);
  std::printf("프로필 %zu개, 예상 %.1f초, 전송 %s, 한계: 기울기 ±%.1f° 속도 %.1f°/s\n", s.profile.size(), player.Duration(),
              s.comm ? "UDP" : "XML-RPC", s.max_tilt_deg, RadToDeg(s.safety.max_tilt_rate_rad_per_sec));
  if (!s.go) {
    // --imu를 주면 go가 영점을 잴 수 있는 높이인지 미리 확인한다 (움직이지 않는다)
    if (args.count("imu")) RequireLifted(args, s.net, arm, GetNumber(args, "imu-min-lift-mm", "20"));
    std::printf("plan 끝 (로봇은 움직이지 않았습니다)\n");
    std::fflush(stdout);
    return start_ok ? 0 : 3;
  }

  // ----- go: 시작 전 확인
  for (int a = 0; a < 2; ++a) {
    if (!arm[a].HoldingPlate()) throw std::runtime_error("그리퍼가 판을 잡고 있지 않습니다 (motiondone != 2)");
  }
  const auto camera = OpenCamera(s, args);
  const auto imu = OpenImu(args, s.net, arm);
  control::SafetyFilter safety(s.safety, ik_cfg);
  const double t_start = MonotonicSec();
  for (int a = 0; a < 2; ++a) safety.OnFeedback(a, seed[a], t_start);
  const auto start_reason = safety.Start({0.0, 0.0}, t_start);
  if (start_reason != control::StopReason::kNone) {
    throw std::runtime_error("SafetyFilter 시작 거부: 이유 " + std::to_string(static_cast<int>(start_reason)));
  }

  io::CsvLog log;
  log.Reserve(static_cast<size_t>((player.Duration() + 4.0) / kPeriodSec) + 100, (imu ? 80 : 64) + (s.ball ? 11 : 0));
  const LoopResult result = RunLoop(s, arm, safety, player, *camera, imu.get(), log);

  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  for (int a = 0; a < 2; ++a) arm[a].Read();
  if (log.Rows() > 0) log.Write(Get(args, "out", "tilt_rows.csv"));
  std::printf("중단 사유: %s | 주기 %zu 늦음 %d | 마지막 TCP z arm_l %.2f arm_r %.2f\n",
              result.why.empty() ? "None" : result.why.c_str(), log.Rows(), result.late, arm[0].state.tl_cur_pos[2],
              arm[1].state.tl_cur_pos[2]);
  if (s.ball) {
    std::printf("공 추적: 카메라 프레임 %lld개 중 공 위치를 잰 프레임 %lld개\n", static_cast<long long>(result.ball_frames),
                static_cast<long long>(result.ball_measured));
  }
  std::fflush(stdout);
  return result.why.empty() ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    // FRRobot의 CloseRPC가 종료 때 가끔 비정상 종료해서 _Exit로 끝낸다
    std::_Exit(Run(argc, argv));
  } catch (const std::exception& e) {
    std::fflush(stdout);  // _Exit는 버퍼를 비우지 않아, 출력을 파일·파이프로 보내면 오류 앞의 출력이 사라진다
    std::fprintf(stderr, "오류: %s\n", e.what());
    std::fflush(stderr);
    std::_Exit(2);
  }
}
