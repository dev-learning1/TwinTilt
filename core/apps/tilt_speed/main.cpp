// 판 기울기 속도 시험 (12.23 ServoJ 시험, 계획서 기능 16). 두 팔이 판을 잡고 기울기를 일정한 속도로
// 올렸다 내리며 로봇 명령에서 실제 판 움직임까지의 지연과 따라갈 수 있는 최대 속도를 잰다.
//
//   tilt_speed plan [--imu ...]           # 움직이지 않는다: 시작 자세가 IK와 맞는지 확인 (--imu를 주면 영점 높이도 확인)
//   tilt_speed go --profile pitch:5:10,roll:5:20 --out rows.csv [--device /dev/video4] [--intrinsics calib_d435.json]
//                 [--markers configs/board_markers.yaml] [--udp] [--hold-sec 0.5] [--max-tilt-deg 6]
//                 [--max-joint-speed-deg 60] [--max-hand-speed 0.10] [--max-dev-deg 5]
//                 [--imu /dev/ttyACM0 [--imu-settle-sec 1] [--imu-zero-sec 2] [--imu-min-lift-mm 20] [--poses 파일 | --seat-z-l N --seat-z-r N]]
//                 [--ball [--maze configs/mazes/real.yaml]] [--video 파일.avi]
//                 [--level-pitch-deg 1.0 --level-roll-deg 1.3 [--level-rate-deg 2]] [--wait-ball]
//   공통: [--real-config <파일>]  # 두 팔의 IP (기본: configs/local/real.yaml → configs/real.yaml)
//         [--vision configs/vision.yaml]  # 카메라 설정(fps·화이트밸런스·노출)과 공 추적 설정
//
// 카메라는 --vision 파일의 camera 절대로 연다. V4L2 설정은 장치에 남아서, 파일을 따르지 않으면 fps·노출이
// 마지막에 카메라를 연 프로그램을 따라간다 (calib 뒤면 60 fps 수동, 아니면 30 fps 자동). 그래서 늘 파일대로 연다.
// --ball을 주면 같은 카메라 프레임으로 공도 추적해 기록한다 (run_real과 같은 BallTracker, 설정은 --vision과 --maze).
// 판을 기울여 공을 굴리며 공 추적·카메라 기울기·IMU 기울기를 같은 시간축에 남기는 실물 공 추적 시험용이다.
// --video를 주면 카메라 영상(MJPG, 60 fps 전부, 공 검출 원 표시)과 프레임 목록(<파일>.frames.csv)도 남긴다.
//
// 수평 보정 (--level-pitch-deg, --level-roll-deg, 축마다 ±3°): 명령 0°가 중력 기준 수평이 아닐 때 수평이 되는 명령 기울기
// (run_real과 같은 값, 12.21 실측 1.0 / 1.3). 주면 프로필 앞에 판을 이 자세까지 --level-rate-deg(기본 2°/s)로 옮겨 1초 쉬고,
// 프로필은 이 자세를 0으로 삼아 돌고, 끝나면 1초 쉰 뒤 같은 속도로 명령 0°로 돌아온다. --max-tilt-deg는 이 자세 기준이다.
// --wait-ball(--ball 필요): 판을 보정 자세(없으면 명령 0°)로 옮긴 뒤 멈춰 기다린다. 사람이 공을 놓고 Enter를 누르면
// 공이 보이고 0.5초 멈춰 있을 때 프로필을 시작한다 (q를 넣으면 프로필 없이 명령 0°로 돌아온다). 기록은 프로필부터 남긴다.
// IMU 영점은 그대로 명령 0°에서 잡는다 (기록하는 IMU 기울기는 명령 0° 기준). 기록의 cmd_pitch·cmd_roll은 보정을 더한 실제 명령이다.
//
// --imu의 영점은 판을 쥐고 받침에서 --imu-min-lift-mm 이상 든 상태에서만 잰다 (아니면 영점을 잡지 않고 거부한다).
// 받침 위 영점은 들었다 내리면 pitch가 0.12~0.16° 달라지고, 30 mm 들면 roll이 0.47° 바뀌기 때문이다 (docs/troubleshooting TS-HW-03).
// 받침 높이는 configs/local/saved_poses.yaml의 start TCP z이고, 영점은 정지 검사(자이로·기울기 변화)를 통과해야 한다.
//
// 수평 보정 자세로 가는 구간(--wait-ball이면 기다린 뒤 프로필)도 같은 SafetyFilter를 거친다. 보정을 주면 끝에 명령 0°에서 1초 머문 뒤 서보를 끝낸다.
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
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

#include "arm.hpp"
#include "real_setup.hpp"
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
#include "twintilt/vision/frame_recorder.hpp"
#include "twintilt/vision/vision_config.hpp"

using namespace twintilt;
using namespace tilt_speed;

namespace {

constexpr double kPeriodSec = 0.008;  // ServoJ 주기 (cmdT)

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
  Eigen::Vector2d level_rad = Eigen::Vector2d::Zero();  // 수평 보정 (pitch, roll)
  double level_rate_deg = 2.0;                          // 수평 보정 자세로 가고 올 때 속도 [°/s]
};

// 프로필 앞뒤에 수평 보정 자세로 가고 오는 구간을 붙인 목표. 보정이 0이면 프로필과 같다
class LeveledPlayer {
 public:
  static constexpr double kSettleSec = 1.0;  // 보정 자세에 닿은 뒤·프로필이 끝난 뒤 쉬는 시간

  // lead_in: 명령 0°에서 보정 자세로 가는 구간으로 시작한다 (false면 보정 자세에서 시작).
  // lead_out: 끝에 명령 0°로 돌아온다 (false면 보정 자세에서 끝낸다)
  LeveledPlayer(const control::TiltProfilePlayer& profile, const Eigen::Vector2d& level_rad, double rate_deg, bool lead_in = true,
                bool lead_out = true)
      : profile_(profile), level_(level_rad), lead_in_(lead_in), lead_out_(lead_out) {
    const double span_deg = RadToDeg(level_rad.cwiseAbs().maxCoeff());
    if (span_deg > 0.0) {
      ramp_sec_ = span_deg / rate_deg;
      settle_sec_ = kSettleSec;
    }
  }
  // 끝에 명령 0°에서 settle만큼 더 머문다: 마지막 명령을 보내자마자 서보를 끝내면 팔이 지연(관절 0.3~0.5°)만큼 덜 간 채 멈춘다
  double Duration() const { return profile_.Duration() + (lead_in_ + lead_out_) * (ramp_sec_ + settle_sec_) + lead_out_ * settle_sec_; }

  control::TiltProfilePlayer::Target At(double t) const {
    control::TiltProfilePlayer::Target out;
    if (!lead_in_) t += ramp_sec_ + settle_sec_;
    const double lead = ramp_sec_ + settle_sec_;
    if (t < ramp_sec_) {
      out.tilt_rad = level_ * (t / ramp_sec_);
    } else if (t < lead) {
      out.tilt_rad = level_;
    } else if (t - lead < profile_.Duration()) {
      out.tilt_rad = level_ + profile_.At(t - lead).tilt_rad;
    } else if (!lead_out_) {
      out.tilt_rad = level_;  // 보정 자세에 머문 채 끝낸다
      out.done = true;
    } else {
      const double tail = t - lead - profile_.Duration();
      if (tail < settle_sec_) {
        out.tilt_rad = level_;
      } else if (tail - settle_sec_ < ramp_sec_) {
        out.tilt_rad = level_ * (1.0 - (tail - settle_sec_) / ramp_sec_);
      } else if (tail - settle_sec_ - ramp_sec_ < settle_sec_) {
        out.tilt_rad.setZero();  // 명령 0°에서 머물러 팔이 따라오게 한다
      } else {
        out.done = true;  // 목표는 명령 0°
      }
    }
    return out;
  }

 private:
  const control::TiltProfilePlayer& profile_;
  Eigen::Vector2d level_;
  bool lead_in_ = true;
  bool lead_out_ = true;
  double ramp_sec_ = 0.0;
  double settle_sec_ = 0.0;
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
  s.level_rad = {DegToRad(GetNumber(args, "level-pitch-deg", "0")), DegToRad(GetNumber(args, "level-roll-deg", "0"))};
  if (!(s.level_rad.allFinite() && s.level_rad.cwiseAbs().maxCoeff() <= DegToRad(3.0))) throw std::invalid_argument("수평 보정은 축마다 ±3° 안");
  s.level_rate_deg = GetNumber(args, "level-rate-deg", "2");
  if (!(s.level_rate_deg > 0.0 && s.level_rate_deg <= 20.0)) throw std::invalid_argument("--level-rate-deg는 (0, 20]");
  s.safety.control_period_sec = kPeriodSec;
  s.safety.max_tilt_rad = DegToRad(s.max_tilt_deg) + s.level_rad.cwiseAbs().maxCoeff();
  s.safety.max_tilt_rate_rad_per_sec = DegToRad(std::max(need_rate, s.level_rate_deg) * 1.05);  // 시험 속도를 가리지 않게
  // 20°/s를 넘는 속도를 시험하려면 관절·끝점 속도 한계를 일부러 올려야 한다 (기본 60°/s, 0.10 m/s)
  s.safety.max_joint_speed_rad_per_sec = DegToRad(GetNumber(args, "max-joint-speed-deg", "60"));
  s.safety.max_hand_speed_mps = GetNumber(args, "max-hand-speed", "0.10");
  return s;
}


// 시작 자세가 IK(기울기 0)와 맞는지, 시험 범위 극단에서 IK가 풀리는지 출력한다. 시작이 맞으면 true
bool CheckIkPlan(const Settings& s, const control::IkController& ik, const control::DualJoints& seed) {
  const auto ik0 = ik.Solve({0.0, 0.0}, seed);
  double diff_deg[2];
  MaxJointChange(ik0, seed, diff_deg);
  std::printf("IK(기울기 0) 상태 %d, 측정 관절과 차이 arm_l %.3f° arm_r %.3f° (허용 %.1f°)\n",
              static_cast<int>(ik0.status), diff_deg[0], diff_deg[1], RadToDeg(s.safety.start_tolerance_rad));
  bool level_ok = true;
  if (s.level_rad.cwiseAbs().maxCoeff() > 0.0) {
    const auto r = ik.Solve(s.level_rad, seed);
    level_ok = r.status == control::IkStatus::kOk;
    std::printf("수평 보정 pitch %+.2f° roll %+.2f°: IK 상태 %d (프로필은 이 자세 기준)\n", RadToDeg(s.level_rad[0]),
                RadToDeg(s.level_rad[1]), static_cast<int>(r.status));
  }
  for (const auto& seg : s.profile) {
    for (double sign : {1.0, -1.0}) {
      Eigen::Vector2d tilt = s.level_rad;
      tilt[static_cast<int>(seg.axis)] += DegToRad(sign * seg.amp_deg);
      const auto r = ik.Solve(tilt, seed);
      double moved[2];
      MaxJointChange(r, seed, moved);
      std::printf("  %s %+.1f°: IK 상태 %d, 관절 최대 변화 arm_l %.2f° arm_r %.2f°\n",
                  seg.axis == control::TiltAxis::kPitch ? "pitch" : "roll", sign * seg.amp_deg,
                  static_cast<int>(r.status), moved[0], moved[1]);
    }
  }
  return ik0.status == control::IkStatus::kOk && level_ok && diff_deg[0] <= 1.0 && diff_deg[1] <= 1.0;
}


// ---------------------------------------------------------------- 제어 루프
struct LoopResult {
  std::string why;  // 비어 있으면 끝까지 갔다
  int late = 0;     // 8 ms 주기를 놓친 횟수
  // 공 추적 (--ball): 기록 중 처리한 카메라 프레임 수와 그중 공 위치를 잰 프레임 수
  int64_t ball_frames = 0;
  int64_t ball_measured = 0;
};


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
  LogLoad(log, arm);
  log.EndRow();
}

// 프로필을 다 돌거나 이상이 생길 때까지 8 ms마다 명령을 보낸다. 이상이 있으면 why에 이유를 적고 멈춘다
LoopResult RunLoop(const Settings& s, Arm (&arm)[2], control::SafetyFilter& safety, const LeveledPlayer& player,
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
    else if (std::hypot(cam.a_deg, cam.b_deg) > RadToDeg(s.safety.max_tilt_rad) + 2.0) why = "카메라 기울기가 한계를 넘음";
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

// SafetyFilter를 지금 측정 관절로 tilt(명령 0° 기준)에서 시작한다
void StartSafety(Arm (&arm)[2], control::SafetyFilter& safety, const Eigen::Vector2d& tilt) {
  const double now = MonotonicSec();
  for (int a = 0; a < 2; ++a) {
    if (!arm[a].Read()) throw std::runtime_error("상태 읽기 실패");
    safety.OnFeedback(a, arm[a].JointsRad(), now);
  }
  const auto reason = safety.Start(tilt, now);
  if (reason != control::StopReason::kNone) throw std::runtime_error("SafetyFilter 시작 거부: 이유 " + std::to_string(static_cast<int>(reason)));
}

// --wait-ball: 사람이 공을 놓고 Enter를 누르면 공이 보이고 0.5초 멈출 때까지(15초 안) 기다린다. q·입력 끝이면 false
bool WaitForBall(vision::BoardTiltCamera& camera) {
  constexpr double kStillSpeedMps = 0.03, kStillSec = 0.5, kWaitSec = 15.0;
  for (;;) {
    std::printf("\n판이 멈췄습니다. 공을 입구 통로에 놓고 멈추면 Enter (그만두려면 q): ");
    std::fflush(stdout);
    std::string line;
    if (!std::getline(std::cin, line) || line == "q") return false;
    const double t_end = MonotonicSec() + kWaitSec;
    double still_since = -1.0;
    while (MonotonicSec() < t_end) {
      const double now = MonotonicSec();
      const auto est = camera.EstimateBall(now);
      if (est && est->since_measurement_sec < 0.1 && est->vel_mps.norm() < kStillSpeedMps) {
        if (still_since < 0.0) still_since = now;
        if (now - still_since >= kStillSec) {
          std::printf("공 (%.1f, %.1f) mm에서 멈춤. 시작합니다\n", est->pos_m.x() * 1000.0, est->pos_m.y() * 1000.0);
          std::fflush(stdout);
          return true;
        }
      } else {
        still_since = -1.0;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    std::printf("공이 보이지 않거나 멈추지 않았습니다 (%.0f초). 다시 놓아 주세요\n", kWaitSec);
  }
}

int Run(int argc, char** argv) {
  if (argc < 2) throw std::invalid_argument("사용법: tilt_speed plan|go [--인자 값]");
  const Args args = ParseArgs(argc, argv, 2, {"udp", "ball", "wait-ball"});
  if (args.count("video") && !args.count("ball")) throw std::invalid_argument("--video는 --ball과 같이 준다");
  const bool wait_ball = args.count("wait-ball") > 0;
  if (wait_ball && !args.count("ball")) throw std::invalid_argument("--wait-ball은 --ball과 같이 준다");
  const Settings s = MakeSettings(argv[1], args);

  // FRRobot 소멸자는 RPC가 띄운 상태 수신 스레드를 멈추지 않고 메모리만 해제한다. 스레드가 해제된 메모리를 계속 써서 비정상 종료하거나 출력이 깨진다 (12.26, TS-CONTROL-02).
  // 정적 저장소에 두어 소멸자를 부르지 않는다 (main이 _Exit로 끝낸다. run_real과 같음)
  static Arm arm[2];
  const control::DualJoints seed = ConnectArms(s.net, arm);
  const control::IkControllerConfig ik_cfg = CalibrateAndReport(seed);
  const bool start_ok = CheckIkPlan(s, control::IkController(ik_cfg), seed);

  const auto timeline = control::BuildTimeline(s.profile, s.hold_sec);
  const control::TiltProfilePlayer profile_player(timeline);
  const LeveledPlayer player(profile_player, s.level_rad, s.level_rate_deg, !wait_ball);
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
  const auto camera = OpenCamera(args, s.camera, s.ball);
  const auto imu = OpenImu(args, s.net, arm);
  control::SafetyFilter safety(s.safety, ik_cfg);
  const double t_start = MonotonicSec();
  for (int a = 0; a < 2; ++a) safety.OnFeedback(a, seed[a], t_start);
  const auto start_reason = safety.Start({0.0, 0.0}, t_start);
  if (start_reason != control::StopReason::kNone) {
    throw std::runtime_error("SafetyFilter 시작 거부: 이유 " + std::to_string(static_cast<int>(start_reason)));
  }

  if (wait_ball) {
    // 보정 자세로 옮겨 멈춘 뒤(기록하지 않음) 공을 기다린다. 서보를 끝낸 동안 팔은 그 자세에 머문다
    const control::TiltProfilePlayer none({});
    if (s.level_rad.cwiseAbs().maxCoeff() > 0.0) {
      std::printf("수평 보정 자세로 이동: pitch %+.2f° roll %+.2f° (%.1f°/s)\n", RadToDeg(s.level_rad[0]), RadToDeg(s.level_rad[1]), s.level_rate_deg);
      std::fflush(stdout);
      io::CsvLog lead_log;
      const LoopResult lead = RunLoop(s, arm, safety, LeveledPlayer(none, s.level_rad, s.level_rate_deg, true, false), *camera, imu.get(), lead_log);
      if (!lead.why.empty()) throw std::runtime_error("수평 보정 자세로 가다 멈춤: " + lead.why);
    }
    if (!WaitForBall(*camera)) {
      if (s.level_rad.cwiseAbs().maxCoeff() > 0.0) {
        StartSafety(arm, safety, s.level_rad);
        io::CsvLog back_log;
        const LoopResult back = RunLoop(s, arm, safety, LeveledPlayer(none, s.level_rad, s.level_rate_deg, false, true), *camera, imu.get(), back_log);
        std::printf("그만둠: 명령 0°로 돌아옴%s\n", back.why.empty() ? "" : (" (멈춤: " + back.why + ")").c_str());
      }
      return 0;
    }
    StartSafety(arm, safety, s.level_rad);
  }

  io::CsvLog log;
  log.Reserve(static_cast<size_t>((player.Duration() + 4.0) / kPeriodSec) + 100, (imu ? 80 : 64) + (s.ball ? 11 : 0) + kLoadColumns);
  std::shared_ptr<vision::FrameRecorder> recorder;
  if (args.count("video")) {
    // 벽 반발처럼 빠른 장면을 보려고 60 fps 프레임을 모두 쓴다
    const double fps = s.camera.fps.value_or(60.0);
    recorder = std::make_shared<vision::FrameRecorder>(Get(args, "video", "tilt.avi"), fps, s.camera.width, s.camera.height, 1);
    camera->SetRecorder(recorder);
  }
  const LoopResult result = RunLoop(s, arm, safety, player, *camera, imu.get(), log);
  if (recorder) {
    camera->SetRecorder(nullptr);
    const int64_t dropped = recorder->dropped();
    const std::string video_path = recorder->path();
    recorder.reset();
    std::printf("영상: %s (버린 프레임 %lld)\n", video_path.c_str(), static_cast<long long>(dropped));
  }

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
