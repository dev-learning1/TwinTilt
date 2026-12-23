#pragma once

#include <Eigen/Geometry>
#include <array>

namespace twintilt::control {

// 판 기울기 (pitch, roll) → FR5 두 팔의 관절각 (계획서 기능 15). 감쇠 최소제곱 수치 IK.
// ±15° 제한과 속도 제한은 여기서 하지 않는다. safety 모듈이 한다 (CONVENTIONS.md 7.6절)

inline constexpr int kArmCount = 2;  // 순서는 (arm_l, arm_r)
inline constexpr int kJointCount = 6;

using JointVector = Eigen::Matrix<double, kJointCount, 1>;  // J1~J6 [rad]
using DualJoints = std::array<JointVector, kArmCount>;
using DualPoses = std::array<Eigen::Isometry3d, kArmCount>;

// 팔 한 대의 기구학. 모든 관절은 자기 좌표계의 Z축으로 돈다
struct ArmKinematics {
  // joint_frames[i]: 앞 관절 좌표계(첫 관절은 베이스)에서 본 관절 i의 좌표계
  std::array<Eigen::Isometry3d, kJointCount> joint_frames;
  Eigen::Isometry3d tool;  // J6 좌표계에서 본 잡는 점
  JointVector lower_rad;
  JointVector upper_rad;
};

// FR5 + PGEA-100-40-O. 값은 assets/mjcf/fr5_pgea.xml과 같다 (tests/test_ik_controller.py가 확인)
ArmKinematics Fr5GraspKinematics();

struct IkControllerConfig {
  ArmKinematics arm;              // 두 팔은 같은 기종이다
  DualPoses base;                 // 월드에서 본 팔 베이스
  DualPoses grip_in_board;        // 판 좌표계에서 본 손잡이 잡는 자세
  Eigen::Vector3d board_pivot_m;  // 판 회전 중심 = 판 바닥 윗면 중심 (월드) [m]
  int max_iterations = 100;
  double position_tolerance_m = 1e-6;
  double rotation_tolerance_rad = 1e-6;
  double damping = 1e-4;
  double max_iteration_step_rad = 0.2;  // 반복 한 번에 관절이 움직이는 한계
};

// 값은 assets/mjcf/fr5_dual.xml과 같다. 베이스 배치는 [실측 필요] 제안값이다
IkControllerConfig DefaultIkControllerConfig();

// 실제 배치 (2026-12-17 실측). arm_l = 192.168.57.3(robot2), arm_r = 192.168.57.2(robot1)
// 월드: x는 arm_l→arm_r 방향, 원점은 두 손잡이 중점의 판 회전 중심 (z 0.25 m)
// 두 베이스 방향은 같고(yaw ≈ 0) 시뮬레이션처럼 마주 보지 않는다. tool은 로봇 tool 2·1의 150 mm를 반영한다
IkControllerConfig RealIkControllerConfig();

// 시작할 때 측정한 두 팔 관절로 "기울기 0일 때의 손 자세"를 정한 설정을 만든다.
// 판을 놓는 위치와 손잡이를 잡은 방향은 놓을 때마다 달라서, 고정값(RealIkControllerConfig)은 SafetyFilter의
// 시작 허용 오차(1°)를 지키지 못한다. 실제 판 위치에서 판을 든 높이도 이 값으로 정해진다.
// 팔·베이스는 그대로 두고, 판 회전 중심을 두 손의 평균 위치 오차만큼 옮긴 뒤 기울기 0의 두 손이 측정한
// 자세가 되도록 grip_in_board를 고친다. 두 팔이 같은 판을 쥐고 있을 때 부른다.
// 측정값이 유한하지 않으면 std::invalid_argument. 초기화 때만 부른다 (실시간 루프 밖)
IkControllerConfig CalibrateGripFromJoints(const IkControllerConfig& base_config,
                                           const DualJoints& measured_rad);

enum class IkStatus {
  kOk,
  kInvalidInput,  // 입력에 NaN·inf
  kNotConverged,  // 목표에 닿지 못함
  kJointLimit,    // 해가 관절 한계를 넘음
};

struct ArmIkResult {
  IkStatus status;
  JointVector joints_rad;  // kOk가 아니면 시작값 그대로
};

struct DualIkResult {
  IkStatus status;
  DualJoints joints_rad;  // kOk가 아니면 두 팔 모두 시작값 그대로
};

// 베이스에서 본 잡는 점의 자세
Eigen::Isometry3d ForwardKinematics(const ArmKinematics& arm,
                                    const JointVector& joints_rad) noexcept;

// 판 회전. 부호는 docs/obs_spec.md 1절 (pitch: +Y축, roll: -X축). tilt_rad는 (pitch, roll)
Eigen::Matrix3d BoardRotation(const Eigen::Vector2d& tilt_rad) noexcept;

// 두 팔의 IK를 함께 푼다. Solve는 메모리 할당과 예외 없이 끝난다 (실시간 루프)
class IkController {
 public:
  // 설정값이 잘못되면 std::invalid_argument
  explicit IkController(const IkControllerConfig& config);

  // 판을 tilt_rad만큼 기울였을 때 월드에서 본 두 손의 목표
  DualPoses HandTargets(const Eigen::Vector2d& tilt_rad) const noexcept;

  // seed_rad는 지금 관절각이다. 가까운 해를 찾는다
  DualIkResult Solve(const Eigen::Vector2d& tilt_rad, const DualJoints& seed_rad) const noexcept;

  const IkControllerConfig& config() const noexcept { return config_; }

 private:
  ArmIkResult SolveArm(const Eigen::Isometry3d& target_in_base,
                       const JointVector& seed_rad) const noexcept;

  IkControllerConfig config_;
};

}  // namespace twintilt::control
