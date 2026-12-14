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

Eigen::Isometry3d ForwardKinematics(const ArmKinematics& arm,
                                    const JointVector& joints_rad) noexcept {
  return WalkChain(arm, joints_rad).grasp;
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
