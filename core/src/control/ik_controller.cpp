#include "twintilt/control/ik_controller.hpp"

#include <Eigen/Cholesky>
#include <cmath>
#include <stdexcept>

#include "twintilt/check.hpp"
#include "twintilt/units.hpp"

namespace twintilt::control {
namespace {

Eigen::Isometry3d Pose(const Eigen::Vector3d& position_m,
                       const Eigen::Quaterniond& rotation = Eigen::Quaterniond::Identity()) {
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  pose.translation() = position_m;
  pose.linear() = rotation.normalized().toRotationMatrix();
  return pose;
}

// 손잡이 잡는 자세: 그리퍼가 위에서 내려온다. x_axis는 손가락이 향하는 방향을 정한다
Eigen::Isometry3d GripPose(double x_m, const Eigen::Vector3d& x_axis) {
  const Eigen::Vector3d z_axis(0.0, 0.0, -1.0);
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  pose.translation() = Eigen::Vector3d(x_m, 0.0, 0.005);
  pose.linear() << x_axis, z_axis.cross(x_axis), z_axis;
  return pose;
}

// 잡는 점의 자세 (베이스 좌표계)와 관절마다의 회전축·위치 (자코비안용)
struct Chain {
  Eigen::Isometry3d grasp;
  std::array<Eigen::Vector3d, kJointCount> axis;
  std::array<Eigen::Vector3d, kJointCount> origin;
};

Chain WalkChain(const ArmKinematics& arm, const JointVector& joints_rad) noexcept {
  Chain chain;
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  for (int i = 0; i < kJointCount; ++i) {
    pose = pose * arm.joint_frames[i];
    chain.axis[i] = pose.linear().col(2);
    chain.origin[i] = pose.translation();
    pose.rotate(Eigen::AngleAxisd(joints_rad[i], Eigen::Vector3d::UnitZ()));
  }
  chain.grasp = pose * arm.tool;
  return chain;
}

}  // namespace

ArmKinematics Fr5GraspKinematics() {
  const Eigen::Quaterniond rx_plus(0.707105, 0.707108, 0.0, 0.0);
  const Eigen::Quaterniond rx_minus(0.707105, -0.707108, 0.0, 0.0);
  ArmKinematics arm;
  arm.joint_frames = {Pose({0.0, 0.0, 0.0}),
                      Pose({0.0, 0.0, 0.152}, rx_plus),
                      Pose({-0.425, 0.0, 0.0}),
                      Pose({-0.39501, 0.0, 0.0}),
                      Pose({0.0, 0.0, 0.1021}, rx_plus),
                      Pose({0.0, 0.0, 0.102}, rx_minus)};
  arm.tool = Pose({0.0, 0.0, 0.1 + 0.137});  // 플랜지 + 잡는 점
  arm.lower_rad << -3.0543, -4.6251, -2.8274, -4.6251, -3.0543, -3.0543;
  arm.upper_rad << 3.0543, 1.4835, 2.8274, 1.4835, 3.0543, 3.0543;
  return arm;
}

IkControllerConfig DefaultIkControllerConfig() {
  IkControllerConfig config;
  config.arm = Fr5GraspKinematics();
  const Eigen::Quaterniond half_turn_z(Eigen::AngleAxisd(kPi, Eigen::Vector3d::UnitZ()));
  config.base = {Pose({-0.5, 0.0, 0.0}), Pose({0.5, 0.0, 0.0}, half_turn_z)};
  config.grip_in_board = {GripPose(-0.1715, {0.0, -1.0, 0.0}), GripPose(0.1715, {0.0, 1.0, 0.0})};
  config.board_pivot_m = Eigen::Vector3d(0.0, 0.0, 0.25);
  return config;
}

IkControllerConfig RealIkControllerConfig() {
  IkControllerConfig config = DefaultIkControllerConfig();
  // J6 좌표계에서 플랜지까지 0.1 m + 로봇 tool 150 mm. 시작 자세 두 팔의 순기구학이 로봇이 알려 준 TCP와 0.3 mm 안에서 맞는다
  config.arm.tool = Pose({0.0, 0.0, 0.1 + 0.150});

  // 손잡이 중심 (판 좌표계). 판 회전 중심은 두 손잡이 중점의 판 윗면이다
  constexpr double kHandleX = 0.1715;
  constexpr double kGripZ = 0.005;
  config.board_pivot_m = Eigen::Vector3d(0.0, 0.0, 0.25);

  // arm_r(.2) 베이스: 시작 자세 TCP (-501.81, -18.94, -25.60) mm가 손잡이 (+kHandleX, 0, 0.25 + kGripZ)에 오도록 놓는다
  const Eigen::Vector3d base_r(kHandleX + 0.50181, 0.01894, 0.25 + kGripZ + 0.02560);
  // arm_l(.3) 베이스: 손목 마커로 구한 회전 R23 (yaw -1.25°, tilt 0.21°)
  // 위치는 시작 자세 TCP가 손잡이 (-kHandleX, 0, 같은 높이)에 오도록 고쳤다. 마커로 구한 위치(1324.3 mm)는 줄자(1312 mm)보다 12 mm 길고,
  // 고친 위치는 1312.07 mm로 줄자와 맞는다. 마커 위치 (-1323.69, -38.19, 8.87) mm에서 (12.49, -9.32, -2.77) mm 옮겼다
  Eigen::Matrix3d rotation_l_in_r;
  rotation_l_in_r << 0.9997618431679468, 0.02179119627479044, 0.001183516093014034,
      -0.021787062988227256, 0.9997568534852379, -0.0033996758144838723, -0.0012573113281449347,
      0.003373080818795779, 0.9999935207260164;
  Eigen::Isometry3d l_in_r = Eigen::Isometry3d::Identity();
  l_in_r.linear() = rotation_l_in_r;
  l_in_r.translation() = Eigen::Vector3d(-1.31119, -0.04751, 0.00611);

  Eigen::Isometry3d r = Eigen::Isometry3d::Identity();
  r.translation() = base_r;
  config.base = {r * l_in_r, r};
  return config;
}

Eigen::Isometry3d ForwardKinematics(const ArmKinematics& arm,
                                    const JointVector& joints_rad) noexcept {
  return WalkChain(arm, joints_rad).grasp;
}

IkControllerConfig CalibrateGripFromJoints(const IkControllerConfig& base_config,
                                           const DualJoints& measured_rad) {
  for (int a = 0; a < kArmCount; ++a) {
    if (!measured_rad[a].allFinite()) {
      throw std::invalid_argument("CalibrateGripFromJoints: 측정 관절에 NaN·inf가 있습니다");
    }
  }
  IkControllerConfig config = base_config;
  DualPoses hand;
  Eigen::Isometry3d board = Eigen::Isometry3d::Identity();
  board.translation() = config.board_pivot_m;
  Eigen::Vector3d shift = Eigen::Vector3d::Zero();
  for (int a = 0; a < kArmCount; ++a) {
    hand[a] = config.base[a] * ForwardKinematics(config.arm, measured_rad[a]);
    shift += (hand[a].translation() - (board * config.grip_in_board[a]).translation()) / kArmCount;
  }
  config.board_pivot_m += shift;
  board.translation() = config.board_pivot_m;
  for (int a = 0; a < kArmCount; ++a) {
    config.grip_in_board[a] = board.inverse() * hand[a];
  }
  return config;
}

Eigen::Matrix3d BoardRotation(const Eigen::Vector2d& tilt_rad) noexcept {
  return (Eigen::AngleAxisd(tilt_rad[0], Eigen::Vector3d::UnitY()) *
          Eigen::AngleAxisd(tilt_rad[1], -Eigen::Vector3d::UnitX()))
      .toRotationMatrix();
}

IkController::IkController(const IkControllerConfig& config) : config_(config) {
  RequirePositiveFinite("IkControllerConfig.max_iterations", config.max_iterations);
  RequirePositiveFinite("IkControllerConfig.position_tolerance_m", config.position_tolerance_m);
  RequirePositiveFinite("IkControllerConfig.rotation_tolerance_rad", config.rotation_tolerance_rad);
  RequirePositiveFinite("IkControllerConfig.damping", config.damping);
  RequirePositiveFinite("IkControllerConfig.max_iteration_step_rad", config.max_iteration_step_rad);
  if (!(config.arm.lower_rad.array() < config.arm.upper_rad.array()).all()) {
    throw std::invalid_argument("IkControllerConfig: 관절 하한은 상한보다 작아야 합니다");
  }
  bool finite = config.board_pivot_m.allFinite() && config.arm.tool.matrix().allFinite();
  for (const auto& frame : config.arm.joint_frames) {
    finite = finite && frame.matrix().allFinite();
  }
  for (int a = 0; a < kArmCount; ++a) {
    finite = finite && config.base[a].matrix().allFinite() &&
             config.grip_in_board[a].matrix().allFinite();
  }
  if (!finite) {
    throw std::invalid_argument("IkControllerConfig: 자세에 NaN·inf가 있습니다");
  }
}

DualPoses IkController::HandTargets(const Eigen::Vector2d& tilt_rad) const noexcept {
  Eigen::Isometry3d board = Eigen::Isometry3d::Identity();
  board.translation() = config_.board_pivot_m;
  board.linear() = BoardRotation(tilt_rad);
  return {board * config_.grip_in_board[0], board * config_.grip_in_board[1]};
}

DualIkResult IkController::Solve(const Eigen::Vector2d& tilt_rad,
                                 const DualJoints& seed_rad) const noexcept {
  if (!tilt_rad.allFinite() || !seed_rad[0].allFinite() || !seed_rad[1].allFinite()) {
    return {IkStatus::kInvalidInput, seed_rad};
  }
  const DualPoses targets = HandTargets(tilt_rad);
  DualJoints joints = seed_rad;
  for (int a = 0; a < kArmCount; ++a) {
    const ArmIkResult arm = SolveArm(config_.base[a].inverse() * targets[a], seed_rad[a]);
    if (arm.status != IkStatus::kOk) {
      // 두 팔은 판으로 묶여 있다. 한쪽만 움직이면 서로 당기므로 둘 다 움직이지 않는다
      return {arm.status, seed_rad};
    }
    joints[a] = arm.joints_rad;
  }
  return {IkStatus::kOk, joints};
}

ArmIkResult IkController::SolveArm(const Eigen::Isometry3d& target_in_base,
                                   const JointVector& seed_rad) const noexcept {
  using Matrix6 = Eigen::Matrix<double, 6, 6>;
  const ArmKinematics& arm = config_.arm;
  JointVector q = seed_rad;

  for (int iteration = 0; iteration <= config_.max_iterations; ++iteration) {
    const Chain chain = WalkChain(arm, q);
    const Eigen::Isometry3d& pose = chain.grasp;

    const Eigen::AngleAxisd turn(target_in_base.linear() * pose.linear().transpose());
    Eigen::Matrix<double, 6, 1> error;
    error.head<3>() = target_in_base.translation() - pose.translation();
    error.tail<3>() = turn.angle() * turn.axis();

    if (error.head<3>().norm() < config_.position_tolerance_m &&
        error.tail<3>().norm() < config_.rotation_tolerance_rad) {
      const bool inside =
          (q.array() > arm.lower_rad.array()).all() && (q.array() < arm.upper_rad.array()).all();
      if (!inside) {
        return {IkStatus::kJointLimit, seed_rad};
      }
      return {IkStatus::kOk, q};
    }
    if (iteration == config_.max_iterations) {
      break;
    }

    Matrix6 jacobian;
    for (int i = 0; i < kJointCount; ++i) {
      jacobian.col(i) << chain.axis[i].cross(pose.translation() - chain.origin[i]), chain.axis[i];
    }
    const Matrix6 damped =
        jacobian * jacobian.transpose() + config_.damping * config_.damping * Matrix6::Identity();
    JointVector step = jacobian.transpose() * damped.ldlt().solve(error);
    const double largest = step.cwiseAbs().maxCoeff();
    if (largest > config_.max_iteration_step_rad) {
      step *= config_.max_iteration_step_rad / largest;
    }
    q += step;
  }
  return {IkStatus::kNotConverged, seed_rad};
}

}  // namespace twintilt::control
