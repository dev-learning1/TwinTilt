// run_real: 학습한 정책(ONNX)으로 실제 미로판의 공을 출구까지 굴린다 (계획서 기능 18, 관문 3).
//
//   run_real plan --policy <정책>.onnx        # 로봇을 움직이지 않는다: 정책·미로·설정을 읽고 IK 범위와 판 든 높이를 확인
//   run_real go --policy <정책>.onnx [--episodes N]
//   run_real go --pid --action-scale 0.45 ...   # 정책 대신 PID 경로 추종 (비교 기준선, control/pid_path.hpp). 게인은 0.45에서 정했다
//
// 준비: plate_ctl로 판을 잡고(grip) 50 mm 든다(move --dz-mm 50, 12.23에 A·B가 정한 높이). IMU 영점은 든 상태에서 잡는다.
//
// 수평 보정 (--level-pitch-deg, --level-roll-deg): 명령 0°가 중력 기준 수평이 아닐 때 수평이 되는 명령 기울기.
// 12.21 실측: 명령 0°에서 판의 왼쪽 아래(−x, −y)가 약 1° 낮다 → --level-pitch-deg 1.0 --level-roll-deg 1.3 (판을 30 mm 든 시험에 쓴 값).
// (공이 출발한 명령 각도의 치우침 + 휴대폰 수평계를 180° 돌려 두 번 잼. 공이 멈춘 자리는 근거가 안 된다: 실물 공은 약 2°를 넘어야 출발한다)
// 12.24 실측: 판을 50 mm 들고 다시 잼 → --level-pitch-deg 1.2 --level-roll-deg 1.6. 관문 3 시험과 100회는 이 값을 쓴다.
// go는 판을 이 자세로 돌린 뒤 IMU 영점을 다시 잡는다. 그래서 정책이 받는 기울기와 정책의 목표 기울기는 모두 수평 기준이다
// (명령 = 수평 보정 + 정책 목표). 세션이 끝나면 명령 0°로 되돌린다 (plate_ctl로 내려놓을 수 있게).
// 행동 크기 (--action-scale, 기본 1.0): 정책이 한 스텝에 낼 수 있는 최대 기울기(1°)에 곱한다. 판이 자주 흔들리면 줄인다 (예: 0.6).
// --max-tilt-rate-deg와 다르다: 그 값은 누적 목표는 그대로 두고 따라가는 속도만 늦춰 지연이 커진다.
// PPO와 MAPPO를 비교할 때는 같은 값을 쓴다. 값은 episodes.csv의 action_scale 열에 남는다.
//
// 에피소드마다 사람이 공을 출발점에 놓고 Enter를 누른다. 공이 보이고 멈추면 시작한다 (q를 넣으면 끝낸다).
// 공이 출발점에서 30 mm 넘게 떨어져 있으면 알리고, 다시 놓을지(Enter) 그대로 시작할지(g) 묻는다.
// 출구 구멍에 공이 남은 채 시작하면 바로 성공으로 기록된다 (12.23). 시작 위치는 episodes.csv의 start_ball_* 열에 남는다.
//
// 판 roll 확인 (--roll-warn-deg, 기본 0.3): 판은 그리퍼 안에서 roll로 조금씩 밀린다 (12.23: 10회에 0.2~0.4°).
// 에피소드마다 IMU 영점 대비 roll을 출력하고 기준을 넘으면 경고한다. 시작은 막지 않는다.
// 공이 출발점에 가만히 있지 못할 만큼 밀리면 q로 끝내고 판을 내려놓아 다시 잡는다.
// 다시 잡지 않고 실행만 다시 하면 IMU 영점이 새로 잡혀 밀린 만큼이 안 보인다. 값은 episodes.csv의 start_imu_roll_deg 열에 남는다.
//
// 루프 (tilt_speed와 같은 8 ms ServoJ):
//   8 ms마다  팔 상태 읽기 → SafetyFilter.Step(목표 기울기) → 두 팔 ServoJ
//   50 ms마다 공 위치(칼만으로 지금 시각까지 예측) + 판 기울기(IMU) → ObsBuilder → 정책 → 목표 기울기에 누적
//             (docs/obs_spec.md 3·4절. 정책 출력 변환과 관측은 학습과 같은 C++ 코드다)
//
// 끝내기 (real/episode_judge.hpp):
//   성공       공 측정 위치가 출구 원 안에 0.2초 머묾, 또는 출구 근처에서 공을 놓침 (구멍 아래로 빠짐)
//   놓침       출구에서 먼 곳에서 0.5초 넘게 공을 놓침 (obs_spec 9절 7번)
//   시간 초과  60초
//   출구 근처에서 들어가지 않거나 튕겨 나와도 끝내지 않는다: 정책이 계속 판을 움직인다.
//   어느 경우든 끝나면 판을 수평으로 되돌린 뒤 다음 에피소드를 기다린다.
//
// 기록: --out-dir(기본 captures/run_real/<시각>)에 에피소드마다 8 ms 주기 기록(epNNN_cycles.csv),
// 정책 스텝 기록(epNNN_steps.csv)과 전체 요약(episodes.csv)을 남긴다.
// 8 ms 기록에는 두 팔의 관절 토크도 들어 있다.
// --video를 주면 에피소드마다 카메라 영상(epNNN.avi, MJPG 30 fps, 공 검출 원 표시)과 프레임 목록(epNNN.avi.frames.csv)도 남긴다.
// 이상(로봇 오류, 파지 풀림, 센서 끊김, SafetyFilter 정지, 토크 한계)이 보이면 StopMotion을 보내고 끝낸다.
// 토크 한계 (real/torque_guard.hpp): 어느 관절이든 명령 토크와 측정 토크의 차이가 0.04초 동안 계속 한계를 넘으면 멈춘다.
// 두 팔이 판을 서로 밀거나 판이 걸린 것이므로, 멈춘 뒤에는 원인을 확인하고 다시 시작한다. 수평으로 되돌리지 않는다.
// --torque-limit-scale(기본 1, (0, 1])은 한계에 곱한다. 정말 멈추는지 확인할 때 줄여서 쓴다 (예: 0.3).
// 에피소드의 최대 차이(한계 대비 비율)는 episodes.csv의 max_torque_ratio 열에 남는다.
// 라이브 트윈 (--live-port, 기본 8766, 0이면 보내지 않는다): 카메라를 연 뒤부터 두 팔, IMU 기울기, 공, 에피소드 시간, 카메라 화면을 대시보드로 보낸다.
// 별도 스레드가 이미 읽어 둔 값을 복사해 보내기만 하고, 보내지 못해도 로봇은 그대로 움직인다.
// 다른 PC의 대시보드로 보내려면 --live-host <그 PC의 IP>를 준다 (받는 PC의 설정은 dashboard/README.md).
// 비상정지는 사람이 잡는다. Ctrl+C를 누르면 판을 수평으로 되돌린 뒤 끝낸다.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

#include "arm.hpp"
#include "live_arms.hpp"
#include "live_ball.hpp"
#include "real_setup.hpp"
#include "twintilt/clock.hpp"
#include "twintilt/control/ik_controller.hpp"
#include "twintilt/control/pid_path.hpp"
#include "twintilt/control/safety.hpp"
#include "twintilt/control/tilt_action.hpp"
#include "twintilt/io/csv_log.hpp"
#include "twintilt/io/maze_file.hpp"
#include "twintilt/io/real_config.hpp"
#include "twintilt/obs/obs_builder.hpp"
#include "twintilt/policy/onnx_policy.hpp"
#include "twintilt/real/episode_judge.hpp"
#include "twintilt/real/torque_guard.hpp"
#include "twintilt/sensing/imu_serial.hpp"
#include "twintilt/sim/distance_map.hpp"
#include "twintilt/units.hpp"
#include "twintilt/vision/board_tilt_camera.hpp"
#include "twintilt/vision/camera_settings.hpp"
#include "twintilt/vision/live_photo.hpp"
#include "twintilt/vision/vision_config.hpp"

using namespace twintilt;
using namespace tilt_speed;

namespace {

constexpr double kPeriodSec = 0.008;  // ServoJ 주기 (cmdT)
constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

std::atomic<bool> g_interrupt{false};
void OnSigint(int) { g_interrupt = true; }

// ---------------------------------------------------------------- 설정
struct Settings {
  bool go = false;
  bool video = false;
  int comm = 0;  // 0 = XML-RPC (기본), 1 = UDP
  int episodes = 1;
  double max_tilt_deg = 10.0;     // 수평 기준 정책 목표의 한계
  Eigen::Vector2d level_rad = Eigen::Vector2d::Zero();  // 수평 보정 (pitch, roll)
  double action_scale = 1.0;      // 정책 행동에 곱하는 크기 (0, 1]
  double level_rate_deg = 2.0;    // 수평 보정 자세로 가고 올 때 속도 [°/s] (정책 속도와 따로)
  double max_dev_deg = 5.0;      // 명령과 측정 관절의 허용 차이 (tilt_speed와 같음)
  double still_speed_mps = 0.03;  // 시작 전 공이 멈췄다고 보는 속도
  double start_wait_sec = 15.0;   // Enter 뒤 공이 보이고 멈추기를 기다리는 시간
  int live_port = real::LiveSender::kDefaultPort;  // 라이브 트윈 신호를 보낼 곳. 0이면 보내지 않는다
  std::string live_host;
  std::string policy_path;  // 비어 있으면 PID
  std::string out_dir;
  control::SafetyConfig safety;
  control::TiltActionConfig action;
  obs::ObsConfig obs;
  real::EpisodeJudgeConfig judge;
  real::TorqueGuardConfig torque;
  double roll_warn_deg = 0.3;  // 시작 전 판 roll이 이 값을 넘게 밀렸으면 경고 [°]
  io::Fr5Network net;
  io::MazeFile maze;
  vision::CameraSettings camera;
  vision::BallTrackerConfig ball;
};

std::string NowStamp() {
  const std::time_t t = std::time(nullptr);
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y%m%d-%H%M%S", std::localtime(&t));
  return buf;
}

Settings MakeSettings(const std::string& mode, const Args& args) {
  Settings s;
  s.go = mode == "go";
  if (!s.go && mode != "plan") throw std::invalid_argument("모드는 plan 또는 go");
  if (args.count("policy") == args.count("pid")) throw std::invalid_argument("--policy <정책>.onnx와 --pid 중 하나가 필요합니다");
  s.policy_path = Get(args, "policy", "");
  s.comm = args.count("udp") ? 1 : 0;
  s.video = args.count("video") > 0;
  s.episodes = static_cast<int>(GetNumber(args, "episodes", "1"));
  if (s.episodes < 1) throw std::invalid_argument("--episodes는 1 이상");
  s.net = io::LoadFr5Network(Get(args, "real-config", io::DefaultRealConfigPath()));
  const std::string maze_yaml = Get(args, "maze", "configs/mazes/real.yaml");
  const std::string vision_yaml = Get(args, "vision", "configs/vision.yaml");
  s.maze = io::LoadMazeFile(maze_yaml);
  s.camera = vision::LoadCameraSettings(vision_yaml);
  s.ball = vision::LoadBallTrackerConfig(vision_yaml, maze_yaml);

  // 기울기 한계: 정책은 ±15°로 학습했지만 실물 첫 시험은 더 좁게 둔다. 누적 목표도 같은 한계로 자른다
  s.max_tilt_deg = GetNumber(args, "max-tilt-deg", "10");
  if (!(s.max_tilt_deg > 0.0 && s.max_tilt_deg <= 15.0)) throw std::invalid_argument("--max-tilt-deg는 (0, 15]");
  s.level_rad = {DegToRad(GetNumber(args, "level-pitch-deg", "0")), DegToRad(GetNumber(args, "level-roll-deg", "0"))};
  if (!(s.level_rad.allFinite() && s.level_rad.cwiseAbs().maxCoeff() <= DegToRad(3.0))) throw std::invalid_argument("수평 보정은 축마다 ±3° 안");
  s.max_dev_deg = GetNumber(args, "max-dev-deg", "5");
  s.level_rate_deg = GetNumber(args, "level-rate-deg", "2");
  if (!(s.level_rate_deg > 0.0 && s.level_rate_deg <= 20.0)) throw std::invalid_argument("--level-rate-deg는 (0, 20]");
  s.safety.control_period_sec = kPeriodSec;
  // SafetyFilter는 명령 0° 기준이라 보정만큼 넓힌다 (정책 목표는 아래 action 한계로 수평 기준 ±max_tilt_deg)
  s.safety.max_tilt_rad = DegToRad(s.max_tilt_deg) + s.level_rad.cwiseAbs().maxCoeff();
  if (s.safety.max_tilt_rad > DegToRad(15.0)) throw std::invalid_argument("--max-tilt-deg + 수평 보정이 15°를 넘습니다");
  s.safety.max_tilt_rate_rad_per_sec = DegToRad(GetNumber(args, "max-tilt-rate-deg", "20"));  // 정책 최대 행동과 같음
  s.action.max_tilt_rad = DegToRad(s.max_tilt_deg);
  s.action_scale = GetNumber(args, "action-scale", "1");
  if (!(s.action_scale > 0.0 && s.action_scale <= 1.0)) throw std::invalid_argument("--action-scale은 (0, 1]");
  s.action.max_step_tilt_rad *= s.action_scale;
  control::ValidateTiltActionConfig(s.action);
  // 관측 정규화는 학습과 같아야 한다 (기울기 15°, 20°/s는 ObsConfig 기본값). 판 크기만 미로 파일에서 온다
  s.obs.board_size_m = s.maze.geometry.board_size_m;
  obs::ValidateObsConfig(s.obs);

  s.judge.exit_m = s.maze.geometry.exit_m;
  s.judge.success_radius_m = GetNumber(args, "success-radius-mm", "21") / 1000.0;
  s.judge.dwell_sec = GetNumber(args, "dwell-sec", "0.2");
  s.judge.lost_exit_radius_m = GetNumber(args, "lost-exit-radius-mm", "31") / 1000.0;
  s.judge.max_episode_sec = GetNumber(args, "max-episode-sec", "60");
  const real::EpisodeJudge check(s.judge);  // 값 검사
  (void)check;
  s.roll_warn_deg = GetNumber(args, "roll-warn-deg", "0.3");
  if (!(s.roll_warn_deg > 0.0)) throw std::invalid_argument("--roll-warn-deg는 0보다 커야 합니다");

  // 한계는 줄일 수만 있다
  const double torque_scale = GetNumber(args, "torque-limit-scale", "1");
  if (!(torque_scale > 0.0 && torque_scale <= 1.0)) throw std::invalid_argument("--torque-limit-scale은 (0, 1]");
  for (double& limit : s.torque.limit) limit *= torque_scale;

  s.live_port = std::stoi(Get(args, "live-port", std::to_string(real::LiveSender::kDefaultPort)));
  s.live_host = Get(args, "live-host", real::LiveSender::kDefaultHost);
  if (s.live_port != 0) const real::LiveSender check_live(s.live_port, s.live_host);  // 값 검사

  s.out_dir = Get(args, "out-dir", "captures/run_real/" + NowStamp());
  return s;
}

// ---------------------------------------------------------------- 시작 전 확인
// 기울기 0과 한계 모서리에서 IK가 풀리는지 출력한다. 시작 자세가 IK(0)와 맞으면 true
bool CheckIkRange(const Settings& s, const control::IkController& ik, const control::DualJoints& seed) {
  const auto ik0 = ik.Solve({0.0, 0.0}, seed);
  const auto ik_level = ik.Solve(s.level_rad, seed);
  std::printf("수평 보정 pitch %+.2f° roll %+.2f°: IK 상태 %d\n", RadToDeg(s.level_rad[0]), RadToDeg(s.level_rad[1]), static_cast<int>(ik_level.status));
  double diff_deg[2];
  MaxJointChange(ik0, seed, diff_deg);
  std::printf("IK(기울기 0) 상태 %d, 측정 관절과 차이 arm_l %.3f° arm_r %.3f°\n", static_cast<int>(ik0.status), diff_deg[0], diff_deg[1]);
  bool range_ok = true;
  const double m = DegToRad(s.max_tilt_deg);
  const Eigen::Vector2d corners[] = {{m, 0}, {-m, 0}, {0, m}, {0, -m}, {m, m}, {m, -m}, {-m, m}, {-m, -m}};
  for (const auto& corner : corners) {
    const Eigen::Vector2d tilt = s.level_rad + corner;
    const auto r = ik.Solve(tilt, seed);
    double moved[2];
    MaxJointChange(r, seed, moved);
    std::printf("  pitch %+5.1f° roll %+5.1f°: IK 상태 %d, 관절 최대 변화 arm_l %.2f° arm_r %.2f°\n", RadToDeg(tilt[0]), RadToDeg(tilt[1]),
                static_cast<int>(r.status), moved[0], moved[1]);
    range_ok = range_ok && r.status == control::IkStatus::kOk;
  }
  if (!range_ok) std::printf("경고: 한계 모서리에서 IK가 풀리지 않습니다. --max-tilt-deg를 줄이세요\n");
  return ik0.status == control::IkStatus::kOk && ik_level.status == control::IkStatus::kOk && diff_deg[0] <= 1.0 && diff_deg[1] <= 1.0 && range_ok;
}

// 관측을 받아 행동을 내는 것: ONNX 정책 또는 PID 기준선 (둘 중 하나만 만든다)
struct Controller {
  std::optional<policy::OnnxPolicy> onnx;
  std::optional<control::PidPathController> pid;
  void Reset() {
    if (pid) pid->Reset();
  }
  std::optional<control::TiltAction> Act(const obs::Observation& o) { return onnx ? onnx->Act(o) : std::optional<control::TiltAction>(pid->Act(o)); }
};

void PrintPolicy(const Settings& s, obs::ObsBuilder& builder, Controller& policy) {
  if (policy.onnx) {
    std::printf("정책: %s\n", s.policy_path.c_str());
    for (const auto& [k, v] : policy.onnx->metadata()) std::printf("  %s = %s\n", k.c_str(), v.c_str());
  } else {
    std::printf("정책: PID 경로 추종 (행동 크기 %.2f)\n", s.action_scale);
  }
  // 출발점에 공이 멈춰 있고 판이 수평일 때의 행동 (로드·추론 확인용)
  builder.Reset();
  const auto o = builder.Build(s.maze.start_m, {0.0, 0.0});
  const auto a = o ? policy.Act(*o) : std::nullopt;
  if (!a) throw std::runtime_error("출발점 관측으로 정책을 실행하지 못했습니다");
  std::printf("  출발점 행동 (L높이, L손목, R높이, R손목) = (%+.3f, %+.3f, %+.3f, %+.3f)\n", (*a)[0], (*a)[1], (*a)[2], (*a)[3]);
}

// 토크 차이가 한계를 넘은 상태가 이어지면 정지 이유, 아니면 빈 문자열
std::string CheckTorque(real::TorqueGuard& guard, const Arm (&arm)[2], const io::Fr5Network& net, double now) {
  real::TorqueGuard::Torques command, measured;
  for (int a = 0; a < 2; ++a) {
    for (int k = 0; k < 6; ++k) {
      command[a][k] = arm[a].state.jt_tgt_tor[k];
      measured[a][k] = arm[a].state.jt_cur_tor[k];
    }
  }
  const auto trip = guard.Check(now, command, measured);
  if (!trip) return "";
  char buf[160];
  std::snprintf(buf, sizeof(buf), "토크 한계 초과 %s %s J%d: 명령과 측정의 차이 %.3f (한계 %.3f)", trip->arm == 0 ? "arm_l" : "arm_r", net.ip[trip->arm].c_str(), trip->joint + 1,
                trip->diff, trip->limit);
  return buf;
}

// ---------------------------------------------------------------- 라이브 트윈
// 팔 말고 화면에 보낼 값. Fill은 LivePublisher의 스레드가, 나머지는 제어하는 스레드가 부른다
class LiveSensors {
 public:
  // imu_zero_deg는 지금 IMU 영점을 잡은 자세의 기울기 (중력 기준 수평에서 pitch, roll) [°]
  LiveSensors(vision::BoardTiltCamera& camera, const sensing::ImuSerialReader& imu, const Eigen::Vector2d& imu_zero_deg) : camera_(camera), imu_(imu), imu_zero_deg_(imu_zero_deg) {}

  // IMU 영점을 다시 잡는 동안에는 마지막 기울기를 그대로 보낸다 (영점이 바뀌는 순간 화면의 판이 튀지 않게)
  void HoldTilt() { SetImuZero(std::nullopt); }
  void SetImuZero(const std::optional<Eigen::Vector2d>& deg) {
    const std::lock_guard<std::mutex> lock(mutex_);
    imu_zero_deg_ = deg;
  }
  // 정책이 푸는 동안의 시작 시각. 풀고 있지 않으면 NaN. 8 ms 루프에서 불러도 기다리지 않는다
  void SetEpisodeStart(double t) { episode_start_ = t; }

  void Fill(real::LiveState& live) {
    const double now = MonotonicSec();
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      if (imu_zero_deg_) {
        const sensing::ImuSerialReader::Reading r = imu_.Latest();
        live.tilt_deg.reset();
        if (r.tilt_valid && r.age_sec <= 0.5) live.tilt_deg = {r.tilt.pitch_deg + imu_zero_deg_->x(), r.tilt.roll_deg + imu_zero_deg_->y()};
      }
    }
    live.ball = tilt_speed::ToLiveBall(camera_.EstimateBall(now));
    live.episode_sec.reset();
    const double start = episode_start_;
    if (!std::isnan(start)) live.episode_sec = std::max(0.0, now - start);
    live.photo.clear();
    if (++fills_ % kPhotoEvery != 0) return;
    live.photo = vision::EncodeLivePhoto(camera_.TakeFrame());
  }

 private:
  static constexpr int kPhotoEvery = 2;  // 신호 두 번에 화면 한 장 (초당 약 15장)

  vision::BoardTiltCamera& camera_;
  int fills_ = 0;
  const sensing::ImuSerialReader& imu_;
  std::mutex mutex_;
  std::optional<Eigen::Vector2d> imu_zero_deg_;
  std::atomic<double> episode_start_{kNan};
};

// ---------------------------------------------------------------- 에피소드
struct EpisodeResult {
  real::EpisodeOutcome outcome = real::EpisodeOutcome::kRunning;
  std::string why;  // 비어 있지 않으면 이상으로 멈췄다 (세션을 끝낸다)
  bool interrupted = false;
  double duration_sec = 0.0;  // 시작부터 판정까지
  int steps = 0;              // 정책 스텝 수
  int late = 0;
  int limited = 0;  // SafetyFilter가 목표를 줄인 주기 수 (속도·기울기 한계)
  double min_exit_dist_m = kNan;
  double max_torque_ratio = 0.0;  // 명령·측정 토크 차이의 최대 (한계 대비)
  std::optional<Eigen::Vector2d> last_meas_m;
  double start_pitch_deg = kNan, start_roll_deg = kNan;  // 시작 전 수평 자세에서 IMU 영점 대비 기울기
  Eigen::Vector2d start_ball_m{kNan, kNan};              // 시작할 때 공 위치
};

struct Loop {
  const Settings& s;
  Arm (&arm)[2];
  control::SafetyFilter& safety;
  vision::BoardTiltCamera& camera;
  sensing::ImuSerialReader& imu;
  Controller& policy;
  obs::ObsBuilder& builder;
  real::EpisodeJudge& judge;
  real::TorqueGuard& torque;
  LiveSensors& live;
};

void LogStep(io::CsvLog& log, double t, const obs::Observation& o, const control::TiltAction& a, const Eigen::Vector2d& target,
             const Eigen::Vector2d& imu_tilt, const vision::BallEstimate& est, double dwell) {
  log.Add("t", t, 4);
  const char* const obs_names[obs::kObsDim] = {"o_px", "o_py", "o_vx", "o_vy", "o_pitch", "o_roll", "o_dpitch", "o_droll", "o_wx", "o_wy", "o_path"};
  for (int k = 0; k < obs::kObsDim; ++k) log.Add(obs_names[k], o[k], 4);
  const char* const act_names[4] = {"a_lh", "a_lw", "a_rh", "a_rw"};
  for (int k = 0; k < 4; ++k) log.Add(act_names[k], a[k], 4);
  log.Add("target_pitch", RadToDeg(target[0]), 3);
  log.Add("target_roll", RadToDeg(target[1]), 3);
  log.Add("imu_pitch", RadToDeg(imu_tilt[0]), 3);
  log.Add("imu_roll", RadToDeg(imu_tilt[1]), 3);
  log.Add("ball_x", est.pos_m.x() * 1000.0, 2);
  log.Add("ball_y", est.pos_m.y() * 1000.0, 2);
  log.Add("ball_vx", est.vel_mps.x() * 1000.0, 1);
  log.Add("ball_vy", est.vel_mps.y() * 1000.0, 1);
  log.Add("ball_since_meas", est.since_measurement_sec, 3);
  log.Add("dwell", dwell, 3);
  log.EndRow();
}

void LogCycle(io::CsvLog& log, double t, int phase, const Eigen::Vector2d& target, const control::SafetyCommand& cmd, const vision::BoardTilt& cam,
              const sensing::ImuSerialReader::Reading& imu, const vision::BallSample& ball, double now, const Arm (&arm)[2], int late) {
  log.Add("t", t, 5);
  log.Add("phase", phase, 0);  // 0 정책, 1 수평 복귀
  // target은 수평 기준 정책 목표, cmd는 명령 0° 기준 (= 수평 보정 + target, 속도 제한 뒤)
  log.Add("target_pitch", RadToDeg(target[0]));
  log.Add("target_roll", RadToDeg(target[1]));
  log.Add("cmd_pitch", RadToDeg(cmd.tilt_rad[0]));
  log.Add("cmd_roll", RadToDeg(cmd.tilt_rad[1]));
  log.Add("limited", cmd.limited ? 1 : 0, 0);
  log.Add("cam_a", cam.a_deg);
  log.Add("cam_b", cam.b_deg);
  log.Add("imu_pitch_f", imu.tilt.pitch_deg, 3);
  log.Add("imu_roll_f", imu.tilt.roll_deg, 3);
  log.Add("imu_age", imu.age_sec);
  log.Add("late", late, 0);
  LogBall(log, ball, now);
  const char* const cmd_names[2][6] = {{"cmdL1", "cmdL2", "cmdL3", "cmdL4", "cmdL5", "cmdL6"}, {"cmdR1", "cmdR2", "cmdR3", "cmdR4", "cmdR5", "cmdR6"}};
  const char* const meas_names[2][6] = {{"measL1", "measL2", "measL3", "measL4", "measL5", "measL6"}, {"measR1", "measR2", "measR3", "measR4", "measR5", "measR6"}};
  for (int a = 0; a < 2; ++a)
    for (int k = 0; k < 6; ++k) log.Add(cmd_names[a][k], RadToDeg(cmd.joints_rad[a][k]));
  for (int a = 0; a < 2; ++a)
    for (int k = 0; k < 6; ++k) log.Add(meas_names[a][k], arm[a].state.jt_cur_pos[k]);
  LogLoad(log, arm);
  log.EndRow();
}

// 정책으로 판을 움직이다가 판정이 나면(또는 Ctrl+C) 판을 수평으로 되돌리고 끝낸다.
// 이상이 있으면 why에 이유를 적고 바로 멈춘다 (수평 복귀를 하지 않고 StopMotion)
EpisodeResult RunEpisode(Loop& L, io::CsvLog& cycles, io::CsvLog& steps) {
  using Clock = std::chrono::steady_clock;
  const Settings& s = L.s;
  EpisodeResult r;
  std::string& why = r.why;
  for (int a = 0; a < 2 && why.empty(); ++a) {
    if (L.arm[a].robot.ServoMoveStart(s.comm) != 0) why = "ServoMoveStart 실패";
  }
  const double period = s.obs.control_period_sec;
  const double t0 = MonotonicSec();
  L.judge.Reset(t0);
  L.builder.Reset();
  L.policy.Reset();
  L.torque.Reset();
  L.live.SetEpisodeStart(t0);
  Eigen::Vector2d target = Eigen::Vector2d::Zero();
  Eigen::Vector2d last_cmd = Eigen::Vector2d::Zero();
  double next_policy = t0;
  bool leveling = false;
  double level_since = -1.0;  // 명령이 수평에 닿은 시각
  int64_t last_frame = L.camera.LatestBall().frame;
  int cycle_late = 0;
  auto next = Clock::now();
  while (why.empty()) {
    const double now = MonotonicSec();
    for (int a = 0; a < 2 && why.empty(); ++a) {
      if (!L.arm[a].Read()) why = "상태 읽기 실패";
      else if (L.arm[a].Bad()) why = "로봇 오류 " + s.net.ip[a];
      else if (!L.arm[a].HoldingPlate()) why = "파지 풀림 " + s.net.ip[a];
      else L.safety.OnFeedback(a, L.arm[a].JointsRad(), now);
    }
    if (!why.empty()) break;

    // 센서
    const vision::BoardTilt cam = L.camera.Latest();
    if (now - cam.t > 0.5) why = "카메라에서 판을 놓침";
    const sensing::ImuSerialReader::Reading imu = L.imu.Latest();
    if (!imu.tilt_valid) why = "IMU 기울기가 아직 없음";
    else if (imu.age_sec > 0.5) why = "IMU 값이 끊김";
    if (!why.empty()) break;
    const vision::BallSample ball = L.camera.LatestBall();
    if (ball.frame != last_frame) {
      last_frame = ball.frame;
      if (ball.meas_m) {
        L.judge.OnMeasurement(ball.t, *ball.meas_m);
        const double d = (*ball.meas_m - s.judge.exit_m).norm();
        if (!(r.min_exit_dist_m <= d)) r.min_exit_dist_m = d;
      }
    }

    // 판정과 정책 (50 ms마다)
    if (!leveling) {
      const std::optional<vision::BallEstimate> est = L.camera.EstimateBall(now);
      r.outcome = L.judge.Check(now, est.has_value());
      if (g_interrupt) r.interrupted = true;
      if (r.outcome != real::EpisodeOutcome::kRunning || r.interrupted) {
        leveling = true;
        L.live.SetEpisodeStart(kNan);
        r.duration_sec = now - t0;
      } else if (now >= next_policy) {
        const Eigen::Vector2d imu_tilt(DegToRad(imu.tilt.pitch_deg), DegToRad(imu.tilt.roll_deg));
        const auto o = L.builder.Build(est->pos_m, imu_tilt);
        const auto a = o ? L.policy.Act(*o) : std::nullopt;
        const auto delta = a ? control::DeltaTiltFromAction(*a, s.action) : std::nullopt;
        const auto next_target = delta ? control::AccumulateTiltTarget(target, *delta, s.action) : std::nullopt;
        if (!next_target) {
          why = "관측·정책·행동 변환 실패 (NaN 등)";
          break;
        }
        target = *next_target;
        LogStep(steps, now - t0, *o, *a, target, imu_tilt, *est, L.judge.dwell_so_far());
        ++r.steps;
        next_policy += period;
        if (next_policy <= now) next_policy = now + period;  // 늦으면 밀린 스텝을 몰아서 하지 않는다
      }
    }

    if (leveling) {
      // 수평(보정 자세)으로 --level-rate-deg 속도로 천천히 되돌린다
      const double step = DegToRad(s.level_rate_deg) * kPeriodSec;
      for (int k = 0; k < 2; ++k) target[k] -= std::clamp(target[k], -step, step);
    }
    const auto cmd = L.safety.Step(s.level_rad + target, now);
    if (cmd.stop != control::StopReason::kNone) {
      why = "SafetyFilter 정지 이유 " + std::to_string(static_cast<int>(cmd.stop));
      break;
    }
    if (cmd.limited) ++r.limited;
    last_cmd = cmd.tilt_rad - s.level_rad;
    // 넘으면 명령을 보내지 않고, 이 주기를 기록한 뒤 멈춘다
    why = CheckTorque(L.torque, L.arm, s.net, now);
    for (int a = 0; a < 2 && why.empty(); ++a) {
      if (!L.arm[a].ServoJoints(cmd.joints_rad[a], kPeriodSec, s.comm)) why = "ServoJ 오류";
      else if (RadToDeg((L.arm[a].JointsRad() - cmd.joints_rad[a]).cwiseAbs().maxCoeff()) > s.max_dev_deg) {
        why = "측정 관절이 명령에서 " + std::to_string(s.max_dev_deg) + "° 넘게 벗어남";
      }
    }
    // 카메라 기울기는 카메라를 연 자세(명령 0°) 기준이다
    if (why.empty() && std::hypot(cam.a_deg, cam.b_deg) > RadToDeg(s.safety.max_tilt_rad) + 3.0) why = "카메라 기울기가 한계를 넘음";
    LogCycle(cycles, now - t0, leveling ? 1 : 0, target, cmd, cam, imu, ball, now, L.arm, cycle_late);
    cycle_late = 0;

    // 수평 복귀: 명령이 수평(보정 자세)에 닿고 0.3초 기다린 뒤 끝낸다
    if (leveling) {
      if (RadToDeg(last_cmd.cwiseAbs().maxCoeff()) < 0.01) {
        if (level_since < 0.0) level_since = now;
        if (now - level_since >= 0.3) break;
      }
    }
    next += std::chrono::microseconds(8000);
    if (next > Clock::now()) {
      std::this_thread::sleep_until(next);
    } else {
      ++r.late;
      cycle_late = 1;
      next = Clock::now();
    }
  }
  L.live.SetEpisodeStart(kNan);
  for (int a = 0; a < 2; ++a) L.arm[a].robot.ServoMoveEnd(s.comm);
  if (!why.empty())
    for (int a = 0; a < 2; ++a) L.arm[a].robot.StopMotion();
  r.last_meas_m = L.judge.last_measurement();
  r.max_torque_ratio = L.torque.peak_ratio();
  return r;
}

// 판을 명령 기울기 goal(명령 0° 기준)까지 --level-rate-deg 속도로 천천히 돌리고 0.3초 머문다. 이상이 있으면 이유를 돌려준다.
// 부르기 전에 SafetyFilter가 시작된 상태여야 한다
// from은 SafetyFilter를 시작한 기울기(지금 명령)다
std::string RampTilt(const Settings& s, Arm (&arm)[2], control::SafetyFilter& safety, real::TorqueGuard& torque, const Eigen::Vector2d& from, const Eigen::Vector2d& goal) {
  using Clock = std::chrono::steady_clock;
  std::string why;
  for (int a = 0; a < 2 && why.empty(); ++a) {
    if (arm[a].robot.ServoMoveStart(s.comm) != 0) why = "ServoMoveStart 실패";
  }
  torque.Reset();
  double reached = -1.0;
  // 목표를 from에서 goal까지 level_rate_deg로 옮긴다 (SafetyFilter 한계 20°/s보다 느리게)
  const double t_start = MonotonicSec();
  const double rate = DegToRad(s.level_rate_deg);
  const double t_end = t_start + 10.0 + RadToDeg((goal - from).cwiseAbs().maxCoeff()) / s.level_rate_deg;
  auto next = Clock::now();
  while (why.empty()) {
    const double now = MonotonicSec();
    if (now > t_end) {
      why = "수평 보정 자세에 10초 안에 닿지 못함";
      break;
    }
    for (int a = 0; a < 2 && why.empty(); ++a) {
      if (!arm[a].Read()) why = "상태 읽기 실패";
      else if (arm[a].Bad()) why = "로봇 오류 " + s.net.ip[a];
      else if (!arm[a].HoldingPlate()) why = "파지 풀림 " + s.net.ip[a];
      else safety.OnFeedback(a, arm[a].JointsRad(), now);
    }
    if (why.empty()) why = CheckTorque(torque, arm, s.net, now);
    if (!why.empty()) break;
    const Eigen::Vector2d diff = goal - from;
    const double reach = rate * (now - t_start);
    Eigen::Vector2d step_goal;
    for (int k = 0; k < 2; ++k) step_goal[k] = from[k] + std::clamp(diff[k], -reach, reach);
    const auto cmd = safety.Step(step_goal, now);
    if (cmd.stop != control::StopReason::kNone) {
      why = "SafetyFilter 정지 이유 " + std::to_string(static_cast<int>(cmd.stop));
      break;
    }
    for (int a = 0; a < 2 && why.empty(); ++a) {
      if (!arm[a].ServoJoints(cmd.joints_rad[a], kPeriodSec, s.comm)) why = "ServoJ 오류";
      else if (RadToDeg((arm[a].JointsRad() - cmd.joints_rad[a]).cwiseAbs().maxCoeff()) > s.max_dev_deg) why = "측정 관절이 명령에서 벗어남";
    }
    if (RadToDeg((cmd.tilt_rad - goal).cwiseAbs().maxCoeff()) < 0.01) {
      if (reached < 0.0) reached = now;
      if (now - reached >= 0.3) break;
    }
    next += std::chrono::microseconds(8000);
    if (next > Clock::now()) std::this_thread::sleep_until(next);
    else next = Clock::now();
  }
  for (int a = 0; a < 2; ++a) arm[a].robot.ServoMoveEnd(s.comm);
  if (!why.empty())
    for (int a = 0; a < 2; ++a) arm[a].robot.StopMotion();
  std::printf("이동 중 최대 토크 차이: 한계의 %.0f%%\n", 100.0 * torque.peak_ratio());
  return why;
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

// 수평 자세로 서 있는 판의 IMU 기울기 (pitch, roll) [°]를 0.5초 평균한다. IMU 값이 없거나 끊기면 NaN
Eigen::Vector2d MeasureStillTilt(const sensing::ImuSerialReader& imu) {
  constexpr int kSamples = 25;
  Eigen::Vector2d sum = Eigen::Vector2d::Zero();
  for (int i = 0; i < kSamples; ++i) {
    const sensing::ImuSerialReader::Reading r = imu.Latest();
    if (!r.tilt_valid || r.age_sec > 0.5) return {kNan, kNan};
    sum += Eigen::Vector2d(r.tilt.pitch_deg, r.tilt.roll_deg);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  return sum / kSamples;
}

// 사람이 공을 놓고 Enter를 누르면, 공이 보이고 멈출 때까지 기다려 그 위치 [m]를 돌려준다. q·입력 끝·Ctrl+C면 std::nullopt.
// 공이 출발점에서 kStartRadiusM보다 멀면 다시 놓을지, 그대로 시작할지 묻는다
std::optional<Eigen::Vector2d> WaitForBall(const Settings& s, vision::BoardTiltCamera& camera, const sensing::ImuSerialReader& imu, int episode) {
  constexpr double kStartRadiusM = 0.03;
  bool anywhere = false;  // 사람이 지금 위치에서 시작하기로 했다
  std::string line;
  std::printf("\n[에피소드 %d/%d] 공을 출발점(%.1f, %.1f mm)에 놓고 Enter (끝내려면 q): ", episode, s.episodes, s.maze.start_m.x() * 1000.0,
              s.maze.start_m.y() * 1000.0);
  std::fflush(stdout);
  for (;;) {
    if (!std::getline(std::cin, line) || g_interrupt || line == "q") return std::nullopt;
    if (line == "g") anywhere = true;
    const double t_end = MonotonicSec() + s.start_wait_sec;
    double still_since = -1.0;
    std::optional<Eigen::Vector2d> still_pos;
    while (MonotonicSec() < t_end && !g_interrupt && !still_pos) {
      const double now = MonotonicSec();
      const auto est = camera.EstimateBall(now);
      if (est && est->since_measurement_sec < 0.1 && est->vel_mps.norm() < s.still_speed_mps) {
        if (still_since < 0.0) still_since = now;
        if (now - still_since >= 0.5) still_pos = est->pos_m;
      } else {
        still_since = -1.0;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    if (g_interrupt) return std::nullopt;
    if (!still_pos) {
      const Eigen::Vector2d tilt = MeasureStillTilt(imu);
      std::printf("공이 보이지 않거나 멈추지 않았습니다 (%.0f초). 지금 판 roll은 영점에서 %+.2f°입니다\n", s.start_wait_sec, tilt[1]);
      std::printf("다시 놓고 Enter (판이 기울어 공이 가만히 있지 못하면 q로 끝내고, 판을 내려놓아 다시 잡으세요): ");
      std::fflush(stdout);
      anywhere = false;
      continue;
    }
    const double d = (*still_pos - s.maze.start_m).norm();
    std::printf("공 (%.1f, %.1f) mm, 출발점에서 %.1f mm\n", still_pos->x() * 1000.0, still_pos->y() * 1000.0, d * 1000.0);
    if (d <= kStartRadiusM || anywhere) return still_pos;
    std::printf("공이 출발점에서 %.0f mm 넘게 떨어져 있습니다\n", kStartRadiusM * 1000.0);
    if ((*still_pos - s.judge.exit_m).norm() <= s.judge.lost_exit_radius_m) std::printf("주의: 공이 출구에 있습니다. 그대로 시작하면 바로 성공으로 기록됩니다\n");
    std::printf("출발점에 다시 놓고 Enter, 그대로 시작하려면 g + Enter, 끝내려면 q: ");
    std::fflush(stdout);
  }
}

void WriteSummary(const std::string& path, const std::vector<EpisodeResult>& results, double action_scale) {
  std::ofstream f(path);
  f << "episode,outcome,success,duration_sec,steps,late,limited,min_exit_dist_mm,last_meas_x_mm,last_meas_y_mm,action_scale,start_imu_pitch_deg,start_imu_roll_deg,start_ball_x_mm,start_ball_y_mm,max_torque_ratio,why\n";
  char buf[400];
  for (size_t i = 0; i < results.size(); ++i) {
    const auto& r = results[i];
    const double lx = r.last_meas_m ? r.last_meas_m->x() * 1000.0 : kNan, ly = r.last_meas_m ? r.last_meas_m->y() * 1000.0 : kNan;
    std::snprintf(buf, sizeof(buf), "%zu,%s,%d,%.3f,%d,%d,%d,%.1f,%.1f,%.1f,%.2f,%.3f,%.3f,%.1f,%.1f,%.3f,", i + 1, r.interrupted ? "interrupted" : real::OutcomeName(r.outcome),
                  real::IsSuccess(r.outcome) ? 1 : 0, r.duration_sec, r.steps, r.late, r.limited, r.min_exit_dist_m * 1000.0, lx, ly, action_scale, r.start_pitch_deg, r.start_roll_deg,
                  r.start_ball_m.x() * 1000.0, r.start_ball_m.y() * 1000.0, r.max_torque_ratio);
    f << buf << '"' << r.why << "\"\n";
  }
}

int Run(int argc, char** argv) {
  if (argc < 2) throw std::invalid_argument("사용법: run_real plan|go (--policy <정책>.onnx | --pid) [--인자 값]");
  Args args = ParseArgs(argc, argv, 2, {"udp", "video", "pid"});
  const Settings s = MakeSettings(argv[1], args);

  // 정책·거리맵 (로봇에 붙기 전에 파일 오류를 알린다)
  Controller policy;
  if (s.policy_path.empty()) policy.pid.emplace(control::PidPathConfig{}, control::TiltActionConfig{}, s.action_scale);
  else policy.onnx.emplace(s.policy_path);
  auto path = std::make_shared<const sim::DistanceMap>(s.maze.geometry);
  obs::ObsBuilder builder(s.obs, path);
  std::printf("미로: %s, 출발점 (%.1f, %.1f) mm, 출구 (%.1f, %.1f) mm, 성공 반경 %.0f mm·%.2f초, 놓침 성공 반경 %.0f mm, 제한 %.0f초\n", s.maze.name.c_str(),
              s.maze.start_m.x() * 1000.0, s.maze.start_m.y() * 1000.0, s.judge.exit_m.x() * 1000.0, s.judge.exit_m.y() * 1000.0,
              s.judge.success_radius_m * 1000.0, s.judge.dwell_sec, s.judge.lost_exit_radius_m * 1000.0, s.judge.max_episode_sec);
  PrintPolicy(s, builder, policy);

  // 예외로 Run을 빠져나갈 때 FRRobot 소멸자(CloseRPC)가 비정상 종료해 오류 메시지 없이 Segmentation fault가 난다 (12.21).
  // 정적 저장소에 두어 소멸자를 부르지 않는다 (main이 _Exit로 끝낸다)
  static Arm arm[2];
  const control::DualJoints seed = ConnectArms(s.net, arm);
  const control::IkControllerConfig ik_cfg = CalibrateAndReport(seed);
  const bool start_ok = CheckIkRange(s, control::IkController(ik_cfg), seed);
  std::printf("한계: 기울기 수평 기준 ±%.1f° 속도 %.1f°/s, 행동 크기 %.2f (스텝당 최대 %.2f°), 전송 %s\n", s.max_tilt_deg, RadToDeg(s.safety.max_tilt_rate_rad_per_sec), s.action_scale,
              RadToDeg(s.action.max_step_tilt_rad), s.comm ? "UDP" : "XML-RPC");

  const auto& tl = s.torque.limit;
  std::printf("토크 한계 (명령과 측정의 차이) J1~J6 %.3f %.3f %.3f %.3f %.3f %.3f, %.2f초 넘으면 정지\n", tl[0], tl[1], tl[2], tl[3], tl[4], tl[5], s.torque.hold_sec);

  if (!s.go) {
    bool lifted = true;
    try {
      RequireLifted(args, s.net, arm, GetNumber(args, "imu-min-lift-mm", "20"));
    } catch (const std::exception& e) {
      lifted = false;
      std::printf("판 든 높이: %s\n", e.what());
    }
    std::printf("plan 끝 (로봇은 움직이지 않았습니다)\n");
    std::fflush(stdout);
    return start_ok && lifted ? 0 : 3;
  }

  // ----- go
  if (!start_ok) throw std::runtime_error("시작 자세나 IK 범위가 맞지 않습니다 (plan 출력 확인)");
  for (int a = 0; a < 2; ++a) {
    if (!arm[a].HoldingPlate()) throw std::runtime_error("그리퍼가 판을 잡고 있지 않습니다 (motiondone != 2)");
  }
  // 관측의 판 기울기는 IMU다 (obs_spec 9절 9번). 포트 권한 문제를 카메라를 열기 전에 알린다
  if (!args.count("imu")) args["imu"] = "/dev/ttyACM0";
  const std::string imu_port = Get(args, "imu", "");
  if (access(imu_port.c_str(), R_OK | W_OK) != 0) {
    throw std::runtime_error("IMU 포트를 읽고 쓸 수 없습니다: " + imu_port + " (권한: sudo chmod a+rw " + imu_port +
                             ", 계속 쓰려면 sudo usermod -aG dialout $USER 후 다시 로그인)");
  }
  const auto imu = OpenImu(args, s.net, arm);
  const auto camera = OpenCamera(args, s.camera, s.ball);
  // 지금 IMU 영점은 명령 0° 자세에서 잡았고, 그 자세는 수평에서 -(수평 보정)만큼 기울어 있다
  LiveSensors live(*camera, *imu, -s.level_rad * (180.0 / kPi));
  const LivePublisher publisher(arm, "run_real", s.live_port, s.live_host, [&live](real::LiveState& state) { live.Fill(state); });
  control::SafetyFilter safety(s.safety, ik_cfg);
  real::TorqueGuard torque(s.torque);
  const bool has_level = s.level_rad.cwiseAbs().maxCoeff() > 0.0;
  if (has_level) {
    // 수평 보정 자세로 돌리고, 그 자세를 IMU 영점으로 잡는다
    std::printf("수평 보정 자세로 이동: pitch %+.2f° roll %+.2f° (%.1f°/s)\n", RadToDeg(s.level_rad[0]), RadToDeg(s.level_rad[1]), s.level_rate_deg);
    std::fflush(stdout);
    StartSafety(arm, safety, {0.0, 0.0});
    const std::string why = RampTilt(s, arm, safety, torque, {0.0, 0.0}, s.level_rad);
    if (!why.empty()) throw std::runtime_error("수평 보정 이동 실패: " + why);
    std::this_thread::sleep_for(std::chrono::duration<double>(GetNumber(args, "imu-settle-sec", "1")));
    live.HoldTilt();
    imu->Calibrate(GetNumber(args, "imu-zero-sec", "2"));
    live.SetImuZero(Eigen::Vector2d::Zero());
    std::printf("수평 보정 자세에서 IMU 영점 완료\n");
  }
  real::EpisodeJudge judge(s.judge);
  std::filesystem::create_directories(s.out_dir);
  std::printf("기록 폴더: %s\n", s.out_dir.c_str());
  std::signal(SIGINT, OnSigint);

  Loop loop{s, arm, safety, *camera, *imu, policy, builder, judge, torque, live};
  std::vector<EpisodeResult> results;
  bool imu_lost = false;  // 시작 전에 IMU 값이 끊겨 세션을 끝냈다
  for (int ep = 1; ep <= s.episodes && !g_interrupt; ++ep) {
    const std::optional<Eigen::Vector2d> start_ball_m = WaitForBall(s, *camera, *imu, ep);
    if (!start_ball_m) break;
    const Eigen::Vector2d start_tilt_deg = MeasureStillTilt(*imu);
    if (!start_tilt_deg.allFinite()) {
      std::printf("시작하지 않음: IMU 값이 없거나 끊겼습니다\n");
      imu_lost = true;
      break;
    }
    std::printf("판 기울기 (IMU 영점 대비): pitch %+.2f° roll %+.2f°%s\n", start_tilt_deg[0], start_tilt_deg[1],
                std::abs(start_tilt_deg[1]) > s.roll_warn_deg ? "  경고: 판 roll이 밀리고 있습니다" : "");
    // 판이 수평(보정 자세)에 있는지 SafetyFilter가 측정 관절로 확인한다
    StartSafety(arm, safety, s.level_rad);
    io::CsvLog cycles, steps;
    cycles.Reserve(static_cast<size_t>((s.judge.max_episode_sec + 5.0) / kPeriodSec), 64 + kLoadColumns);
    steps.Reserve(static_cast<size_t>((s.judge.max_episode_sec + 5.0) / s.obs.control_period_sec), 32);
    char name[64];
    std::snprintf(name, sizeof(name), "/ep%03d_", ep);
    std::shared_ptr<vision::FrameRecorder> recorder;
    if (s.video) {
      // 카메라 60 fps 중 절반을 쓴다
      char video_name[64];
      std::snprintf(video_name, sizeof(video_name), "/ep%03d.avi", ep);
      const double fps = s.camera.fps.value_or(60.0) / 2.0;
      recorder = std::make_shared<vision::FrameRecorder>(s.out_dir + video_name, fps, s.camera.width, s.camera.height, 2);
      camera->SetRecorder(recorder);
    }
    EpisodeResult r = RunEpisode(loop, cycles, steps);
    r.start_pitch_deg = start_tilt_deg[0];
    r.start_roll_deg = start_tilt_deg[1];
    r.start_ball_m = *start_ball_m;
    results.push_back(r);
    if (recorder) {
      camera->SetRecorder(nullptr);
      const int64_t dropped = recorder->dropped();
      const std::string video_path = recorder->path();
      recorder.reset();  // 남은 프레임을 다 쓰고 닫는다 (카메라 스레드가 잡고 있으면 그쪽에서 마지막에 닫힌다)
      std::printf("영상: %s (버린 프레임 %lld)\n", video_path.c_str(), static_cast<long long>(dropped));
    }
    if (cycles.Rows() > 0) cycles.Write(s.out_dir + name + "cycles.csv");
    if (steps.Rows() > 0) steps.Write(s.out_dir + name + "steps.csv");
    WriteSummary(s.out_dir + "/episodes.csv", results, s.action_scale);

    const char* outcome = r.interrupted ? "interrupted" : real::OutcomeName(r.outcome);
    std::printf("에피소드 %d: %s (%.1f초, 정책 %d스텝, 늦음 %d, 제한 %d, 최대 토크 차이 한계의 %.0f%%)", ep, outcome, r.duration_sec, r.steps, r.late, r.limited, 100.0 * r.max_torque_ratio);
    if (r.last_meas_m) {
      std::printf(" 마지막 측정 (%.1f, %.1f) mm, 출구까지 %.1f mm", r.last_meas_m->x() * 1000.0, r.last_meas_m->y() * 1000.0,
                  (*r.last_meas_m - s.judge.exit_m).norm() * 1000.0);
    }
    std::printf("\n");
    if (!r.why.empty()) {
      std::printf("중단 사유: %s\n", r.why.c_str());
      break;
    }
  }

  // 명령 0°로 되돌린다 (plate_ctl로 내려놓을 수 있게). 이상으로 멈췄으면 움직이지 않는다
  const bool faulted = !results.empty() && !results.back().why.empty();
  if (has_level && !faulted) {
    std::printf("명령 0° 자세로 되돌림\n");
    std::fflush(stdout);
    StartSafety(arm, safety, s.level_rad);
    const std::string why = RampTilt(s, arm, safety, torque, s.level_rad, {0.0, 0.0});
    if (!why.empty()) std::printf("되돌리기 실패: %s\n", why.c_str());
  }

  int success = 0, counted = 0;
  for (const auto& r : results) {
    if (r.interrupted || !r.why.empty()) continue;
    ++counted;
    success += real::IsSuccess(r.outcome) ? 1 : 0;
  }
  std::printf("\n결과: 성공 %d / %d", success, counted);
  if (counted > 0) std::printf(" (%.0f%%)", 100.0 * success / counted);
  std::printf(" | 기록 %s/episodes.csv\n", s.out_dir.c_str());
  for (int a = 0; a < 2; ++a) arm[a].Read();
  std::printf("마지막 TCP z arm_l %.2f arm_r %.2f\n", arm[0].state.tl_cur_pos[2], arm[1].state.tl_cur_pos[2]);
  std::fflush(stdout);
  return faulted || imu_lost ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    // FRRobot의 CloseRPC가 종료 때 가끔 비정상 종료해서 _Exit로 끝낸다 (tilt_speed와 같음)
    std::_Exit(Run(argc, argv));
  } catch (const std::exception& e) {
    std::fflush(stdout);
    std::fprintf(stderr, "오류: %s\n", e.what());
    std::fflush(stderr);
    std::_Exit(2);
  }
}
