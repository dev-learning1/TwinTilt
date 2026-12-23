#pragma once

// 실제 로봇 실행 파일(tilt_speed, run_real)이 함께 쓰는 준비 단계: 인자 읽기, 두 팔 연결과 그립 보정,
// 판을 든 높이 확인, IMU 영점, 카메라(판 기울기·공 추적) 열기, 공 추적 기록 열.
// 두 프로그램이 같은 순서·같은 검사를 쓰게 하려고 한 곳에 둔다.
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

#include "arm.hpp"
#include "seat.hpp"
#include "twintilt/control/ik_controller.hpp"
#include "twintilt/io/csv_log.hpp"
#include "twintilt/io/real_config.hpp"
#include "twintilt/sensing/imu_serial.hpp"
#include "twintilt/units.hpp"
#include "twintilt/vision/board_tilt_camera.hpp"
#include "twintilt/vision/camera_settings.hpp"
#include "twintilt/vision/vision_config.hpp"

namespace tilt_speed {

using namespace twintilt;

inline const char* const kArmNames[2] = {"arm_l", "arm_r"};

constexpr double RadToDeg(double r) { return r * 180.0 / kPi; }

// ---------------------------------------------------------------- 인자
using Args = std::map<std::string, std::string>;

inline std::string Get(const Args& a, const std::string& key, const std::string& fallback) {
  const auto it = a.find(key);
  return it == a.end() ? fallback : it->second;
}
inline double GetNumber(const Args& a, const std::string& key, const std::string& fallback) {
  return std::stod(Get(a, key, fallback));
}

// argv[first]부터 --이름 값 쌍을 읽는다. flags에 든 이름은 값 없이 "1"로 둔다
inline Args ParseArgs(int argc, char** argv, int first, std::initializer_list<const char*> flags) {
  Args args;
  for (int i = first; i < argc; ++i) {
    std::string k = argv[i];
    if (k.rfind("--", 0) != 0) throw std::invalid_argument("인자 형식 오류: " + k);
    k = k.substr(2);
    bool is_flag = false;
    for (const char* f : flags) is_flag = is_flag || k == f;
    if (is_flag) {
      args[k] = "1";
      continue;
    }
    if (i + 1 >= argc) throw std::invalid_argument("--" + k + " 값이 없습니다");
    args[k] = argv[++i];
  }
  return args;
}

// ---------------------------------------------------------------- 로봇 연결
// ---------------------------------------------------------------- 로봇 연결과 출력
// 관절의 현재 토크를 출력한다 (값이 들어오는지 plan에서 확인한다). 단위는 LogLoad 설명을 본다
inline void PrintLoad(const Arm& arm) {
  const double* tau = arm.state.jt_cur_tor;
  std::printf("  관절 토크 [%.3f %.3f %.3f %.3f %.3f %.3f]\n", tau[0], tau[1], tau[2], tau[3], tau[4], tau[5]);
}

// 두 대를 동시에 연결하고 상태를 읽어 시작 관절을 돌려준다
inline control::DualJoints ConnectArms(const io::Fr5Network& net, Arm (&arm)[2]) {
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
    PrintLoad(arm[a]);
  }
  return seed;
}

// RealIkControllerConfig는 판을 받침에 내려놓은 자세 기준이다. 시작할 때 측정한 관절로 기울기 0의 손 자세와
// 회전 중심을 정하고 (판을 든 높이와 잡은 방향이 매번 다르다), 모델과 얼마나 다른지 출력한다
inline control::IkControllerConfig CalibrateAndReport(const control::DualJoints& seed) {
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
inline void MaxJointChange(const control::DualIkResult& r, const control::DualJoints& seed, double out[2]) {
  out[0] = out[1] = 0.0;
  if (r.status != control::IkStatus::kOk) return;
  for (int a = 0; a < 2; ++a) out[a] = RadToDeg((r.joints_rad[a] - seed[a]).cwiseAbs().maxCoeff());
}

// ---------------------------------------------------------------- 센서
// 카메라를 열고 판 마커로 기준 자세를 잡을 때까지 기다린다 (최대 10초). ball을 주면 공도 추적한다.
// 인자: --intrinsics (기본 calib_d435.json), --markers, --device (기본 /dev/video4)
inline std::unique_ptr<vision::BoardTiltCamera> OpenCamera(const Args& args, const vision::CameraSettings& settings,
                                                           const std::optional<vision::BallTrackerConfig>& ball) {
  const vision::CameraCalibration cal = vision::LoadCalibration(Get(args, "intrinsics", "calib_d435.json"));
  if (cal.width != settings.width || cal.height != settings.height) {
    throw std::runtime_error("카메라 보정 영상 크기(" + std::to_string(cal.width) + "x" + std::to_string(cal.height) + ")가 --vision의 camera 해상도와 다릅니다");
  }
  const vision::BoardPoseConfig markers = vision::LoadBoardPoseConfig(Get(args, "markers", "configs/board_markers.yaml"));
  auto camera = std::make_unique<vision::BoardTiltCamera>(Get(args, "device", "/dev/video4"), cal.camera, markers, 20, settings, ball);
  std::printf("카메라: %s%s\n", camera->Description().c_str(), ball ? " (공 추적 켬)" : "");
  for (int i = 0; i < 100 && !camera->Ready(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
  if (!camera->Ready()) throw std::runtime_error("카메라가 판 마커를 보지 못했습니다");
  if (ball) {
    const vision::BallSample sample = camera->LatestBall();
    std::printf("공: %s\n", sample.estimate ? "보임" : "안 보임");
  }
  std::fflush(stdout);
  return camera;
}


// 영점은 판을 든 높이에서만 잰다. 받침에서 min_lift_mm 이상 올라와 있지 않으면 std::runtime_error.
// 받침 높이는 --seat-z-l/--seat-z-r로 직접 주거나, 아니면 --poses(기본 configs/local/saved_poses.yaml)의 start에서 읽는다
inline void RequireLifted(const Args& args, const io::Fr5Network& net, Arm (&arm)[2], double min_lift_mm) {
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
inline std::unique_ptr<sensing::ImuSerialReader> OpenImu(const Args& args, const io::Fr5Network& net, Arm (&arm)[2]) {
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

// ---------------------------------------------------------------- 기록
// 공 추적 열. 프레임(30~60 Hz)보다 기록 주기(125 Hz)가 빨라 같은 프레임이 여러 행에 이어진다: ball_frame으로 구분한다.
// 값이 없으면 nan으로 적는다
inline void LogBall(io::CsvLog& log, const vision::BallSample& ball, double now) {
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

// 두 팔의 관절 토크 열. 컨트롤러가 주는 값을 그대로 적는다. run_real은 두 값의 차이가 한계를 넘으면 멈춘다 (real/torque_guard.hpp).
//   tau*     현재 토크 (SDK jt_cur_tor)
//   tauCmd*  명령 토크 (SDK jt_tgt_tor)
// SDK 주석은 N·m이지만 팔 무게를 버티는 J2가 약 0.2라 관절 토크로는 너무 작다 (12.23 실물). 감속기 앞 모터 토크로 보이나 확인하지 않았다.
// 끝단 힘(actualTCPForce)과 충돌 등급(collisionLevel)은 적지 않는다: 컨트롤러 3.9.33은 기본으로 보내지 않아 0이고,
// AddRobotRealtimeState로 더하면 성공을 돌려주지만 쓰레기 값이 들어온다 (12.23 arm_l에서 확인).
inline constexpr size_t kLoadColumns = 24;
inline void LogLoad(io::CsvLog& log, const Arm (&arm)[2]) {
  static const char* const tau[2][6] = {{"tauL1", "tauL2", "tauL3", "tauL4", "tauL5", "tauL6"}, {"tauR1", "tauR2", "tauR3", "tauR4", "tauR5", "tauR6"}};
  static const char* const tau_cmd[2][6] = {{"tauCmdL1", "tauCmdL2", "tauCmdL3", "tauCmdL4", "tauCmdL5", "tauCmdL6"},
                                            {"tauCmdR1", "tauCmdR2", "tauCmdR3", "tauCmdR4", "tauCmdR5", "tauCmdR6"}};
  for (int a = 0; a < 2; ++a) {
    for (int k = 0; k < 6; ++k) log.Add(tau[a][k], arm[a].state.jt_cur_tor[k]);
    for (int k = 0; k < 6; ++k) log.Add(tau_cmd[a][k], arm[a].state.jt_tgt_tor[k]);
  }
}

}  // namespace tilt_speed
