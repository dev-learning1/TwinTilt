// Python 모듈 twintilt_core (CONVENTIONS.md 1.4절: 바인딩 코드는 core/bindings/에만 둔다)
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <optional>

#include "twintilt/control/ik_controller.hpp"
#include "twintilt/control/safety.hpp"
#include "twintilt/control/tilt_action.hpp"
#include "twintilt/obs/obs_builder.hpp"
#include "twintilt/sim/distance_map.hpp"
#include "twintilt/sim/path_query.hpp"
#include "twintilt/testing/empty_board_path_query.hpp"
#include "twintilt/version.hpp"
#include "twintilt/vision/pinhole_board_projection.hpp"

namespace py = pybind11;
namespace obs = twintilt::obs;
namespace sim = twintilt::sim;
namespace control = twintilt::control;
namespace vision = twintilt::vision;

namespace {

void BindPathQuery(py::module_& m) {
  py::class_<sim::PathInfo>(m, "PathInfo", "거리맵 조회 결과 (docs/obs_spec.md 3.2절)")
      .def_readonly("path_dist_m", &sim::PathInfo::path_dist_m, "출구까지 경로 거리 [m]")
      .def_readonly("waypoint_dir", &sim::PathInfo::waypoint_dir, "(2,) 경유점 방향 단위벡터");

  // 거리맵(B)은 이 클래스를 부모로 바인딩한다: py::class_<DistanceMap, sim::PathQuery,
  // std::shared_ptr<...>>
  py::class_<sim::PathQuery, std::shared_ptr<sim::PathQuery>>(m, "PathQuery",
                                                              "거리맵 조회 인터페이스")
      .def("query", &sim::PathQuery::Query, py::arg("ball_pos_m"),
           "ball_pos_m: (2,) 판 좌표계 공 위치 [m] → PathInfo")
      .def("max_path_dist_m", &sim::PathQuery::MaxPathDistM, "d_max [m]");

  auto testing = m.def_submodule("testing", "시험 전용. 학습에 쓰지 않는다");
  py::class_<twintilt::testing::EmptyBoardPathQuery, sim::PathQuery,
             std::shared_ptr<twintilt::testing::EmptyBoardPathQuery>>(
      testing, "EmptyBoardPathQuery", "벽 없는 판: 경로 거리 = 출구까지 직선 거리")
      .def(py::init<const Eigen::Vector2d&, double>(), py::arg("exit_m"),
           py::arg("max_path_dist_m"));
}

void BindDistanceMap(py::module_& m) {
  py::class_<sim::MazeGeometry>(m, "MazeGeometry", "거리맵을 만들 미로 형상. 판 좌표계 [m]")
      .def(py::init<>())
      .def_readwrite("board_size_m", &sim::MazeGeometry::board_size_m, "(2,) 판 안쪽 [X, Y] [m]")
      .def_readwrite(
          "walls_m", &sim::MazeGeometry::walls_m,
          "내벽 중심선 (4,) [x1, y1, x2, y2] 목록 [m]. 읽으면 복사본이라 통째로 대입한다")
      .def_readwrite("exit_m", &sim::MazeGeometry::exit_m, "(2,) 출구 중심 [m]")
      .def_readwrite("wall_thickness_m", &sim::MazeGeometry::wall_thickness_m)
      .def_readwrite("ball_radius_m", &sim::MazeGeometry::ball_radius_m);

  py::class_<sim::DistanceMapConfig>(m, "DistanceMapConfig", "거리맵 설정 (obs_spec 3.2절)")
      .def(py::init<>())
      .def_readwrite("grid_m", &sim::DistanceMapConfig::grid_m, "격자 간격 [m]")
      .def_readwrite("lookahead_m", &sim::DistanceMapConfig::lookahead_m, "앞보기 거리 [m]")
      .def_readwrite("exit_direct_radius_m", &sim::DistanceMapConfig::exit_direct_radius_m,
                     "이 경로 거리 안에서는 출구 중심을 향한다 [m]");

  py::class_<sim::DistanceMap, sim::PathQuery, std::shared_ptr<sim::DistanceMap>>(
      m, "DistanceMap", "8방향 다익스트라 거리맵")
      .def(py::init<const sim::MazeGeometry&, const sim::DistanceMapConfig&>(), py::arg("maze"),
           py::arg("config") = sim::DistanceMapConfig{});
}

void BindObsBuilder(py::module_& m) {
  m.attr("OBS_DIM") = obs::kObsDim;

  py::class_<obs::ObsConfig>(m, "ObsConfig", "관측 정규화 설정 (docs/obs_spec.md 3절). 단위는 SI")
      .def(py::init<>())
      .def_readwrite("board_size_m", &obs::ObsConfig::board_size_m, "(2,) 판 안쪽 [X, Y] [m]")
      .def_readwrite("ball_vel_scale_mps", &obs::ObsConfig::ball_vel_scale_mps)
      .def_readwrite("max_tilt_rad", &obs::ObsConfig::max_tilt_rad)
      .def_readwrite("tilt_rate_scale_rad_per_sec", &obs::ObsConfig::tilt_rate_scale_rad_per_sec)
      .def_readwrite("control_period_sec", &obs::ObsConfig::control_period_sec);

  py::class_<obs::ObsBuilder>(m, "ObsBuilder", "11차원 관측 계산 (C++ obs_builder)")
      .def(py::init([](const obs::ObsConfig& config, std::shared_ptr<sim::PathQuery> path_query) {
             return std::make_unique<obs::ObsBuilder>(config, std::move(path_query));
           }),
           py::arg("config"), py::arg("path_query"))
      .def("reset", &obs::ObsBuilder::Reset, "에피소드 시작: 다음 build를 첫 스텝으로 본다")
      .def(
          "build",
          [](obs::ObsBuilder& builder, const Eigen::Vector2d& ball_pos_m,
             const Eigen::Vector2d& tilt_rad) {
            const std::optional<obs::Observation> result = builder.Build(ball_pos_m, tilt_rad);
            if (!result) {
              throw py::value_error("관측 입력 또는 거리맵 결과에 NaN·inf가 있습니다");
            }
            py::array_t<float> out(obs::kObsDim);
            std::copy(result->begin(), result->end(), out.mutable_data());
            return out;
          },
          py::arg("ball_pos_m"), py::arg("tilt_rad"),
          "ball_pos_m: (2,) 공 위치 [m], tilt_rad: (2,) (pitch, roll) [rad] → (11,) float32")
      .def_property_readonly("config", &obs::ObsBuilder::config);
}

void BindTiltAction(py::module_& m) {
  py::class_<control::TiltActionConfig>(
      m, "TiltActionConfig", "행동 4차원 → 기울기 변화 설정 (docs/obs_spec.md 4절). 단위는 SI")
      .def(py::init<>())
      .def_readwrite("max_step_tilt_rad", &control::TiltActionConfig::max_step_tilt_rad)
      .def_readwrite("max_tilt_rad", &control::TiltActionConfig::max_tilt_rad)
      .def_readwrite("handle_span_m", &control::TiltActionConfig::handle_span_m);

  m.def("validate_tilt_action_config", &control::ValidateTiltActionConfig, py::arg("config"),
        "설정값이 유한한 양수가 아니면 ValueError");

  m.def(
      "delta_tilt_from_action",
      [](const control::TiltAction& action, const control::TiltActionConfig& config) {
        const auto delta = control::DeltaTiltFromAction(action, config);
        if (!delta) {
          throw py::value_error("행동에 NaN·inf가 있습니다");
        }
        return Eigen::Vector2d(*delta);
      },
      py::arg("action"), py::arg("config"),
      "action: (4,) (arm_l 높이, arm_l 손목, arm_r 높이, arm_r 손목) → (2,) (Δθx, Δθy) [rad]");

  m.def(
      "handle_delta_from_action",
      [](const control::TiltAction& action, const control::TiltActionConfig& config) {
        const auto delta = control::HandleDeltaFromAction(action, config);
        if (!delta) {
          throw py::value_error("행동에 NaN·inf가 있습니다");
        }
        return py::make_tuple(Eigen::Vector2d(delta->height_m), Eigen::Vector2d(delta->wrist_rad));
      },
      py::arg("action"), py::arg("config"),
      "action: (4,) → ((2,) 손잡이 높이 변화 [m], (2,) 손목 회전 변화 [rad]), 순서 (arm_l, arm_r)");

  m.def(
      "accumulate_tilt_target",
      [](const Eigen::Vector2d& target_rad, const Eigen::Vector2d& delta_rad,
         const control::TiltActionConfig& config) {
        const auto next = control::AccumulateTiltTarget(target_rad, delta_rad, config);
        if (!next) {
          throw py::value_error("목표 기울기 또는 변화량에 NaN·inf가 있습니다");
        }
        return Eigen::Vector2d(*next);
      },
      py::arg("target_rad"), py::arg("delta_rad"), py::arg("config"),
      "clip(target + delta, ±max_tilt) [rad], 순서 (pitch, roll)");
}

// 4×4 동차 변환 행렬 ↔ Eigen::Isometry3d
Eigen::Isometry3d ToPose(const Eigen::Matrix4d& matrix) {
  Eigen::Isometry3d pose;
  pose.matrix() = matrix;
  return pose;
}

const char* IkStatusName(control::IkStatus status) {
  switch (status) {
    case control::IkStatus::kOk:
      return "ok";
    case control::IkStatus::kInvalidInput:
      return "invalid_input";
    case control::IkStatus::kNotConverged:
      return "not_converged";
    case control::IkStatus::kJointLimit:
      return "joint_limit";
  }
  return "unknown";
}

// Python의 (2,6) 배열 ↔ DualJoints. 행은 (arm_l, arm_r)
using JointArray = Eigen::Matrix<double, control::kArmCount, control::kJointCount>;

JointArray ToJointArray(const control::DualJoints& joints) {
  JointArray out;
  for (int a = 0; a < control::kArmCount; ++a) {
    out.row(a) = joints[a].transpose();
  }
  return out;
}

control::DualJoints ToDualJoints(const JointArray& array) {
  return {array.row(0).transpose(), array.row(1).transpose()};
}

void BindIkController(py::module_& m) {
  m.def("board_rotation", &control::BoardRotation, py::arg("tilt_rad"),
        "(pitch, roll) [rad] → (3,3) 판 회전 행렬 (obs_spec 1절 부호)");

  py::class_<control::IkControllerConfig>(m, "IkControllerConfig",
                                          "IK 설정. 기본값은 assets/mjcf/fr5_dual.xml의 배치")
      .def(py::init(&control::DefaultIkControllerConfig))
      .def_static("real", &control::RealIkControllerConfig,
                  "실제 배치 (2026-12-17 실측). arm_l=192.168.57.3, arm_r=192.168.57.2")
      .def_readwrite("board_pivot_m", &control::IkControllerConfig::board_pivot_m)
      .def(
          "set_arm",
          [](control::IkControllerConfig& config, int arm, const Eigen::Matrix4d& base,
             const Eigen::Matrix4d& grip_in_board) {
            if (arm < 0 || arm >= control::kArmCount) {
              throw py::index_error("arm은 0(arm_l) 또는 1(arm_r)입니다");
            }
            config.base[arm] = ToPose(base);
            config.grip_in_board[arm] = ToPose(grip_in_board);
          },
          py::arg("arm"), py::arg("base"), py::arg("grip_in_board"),
          "base: (4,4) 월드에서 본 베이스, grip_in_board: (4,4) 판에서 본 잡는 자세");

  py::class_<control::IkController>(m, "IkController", "판 기울기 → 두 팔 관절각 (C++)")
      .def(py::init<const control::IkControllerConfig&>(),
           py::arg("config") = control::DefaultIkControllerConfig())
      .def(
          "forward_kinematics",
          [](const control::IkController& ik, const control::JointVector& joints_rad) {
            return Eigen::Matrix4d(
                control::ForwardKinematics(ik.config().arm, joints_rad).matrix());
          },
          py::arg("joints_rad"), "(6,) 관절각 → (4,4) 베이스에서 본 잡는 점")
      .def(
          "solve",
          [](const control::IkController& ik, const Eigen::Vector2d& tilt_rad,
             const JointArray& seed_rad) {
            const control::DualIkResult result = ik.Solve(tilt_rad, ToDualJoints(seed_rad));
            return py::make_tuple(IkStatusName(result.status), ToJointArray(result.joints_rad));
          },
          py::arg("tilt_rad"), py::arg("seed_rad"),
          "tilt_rad: (pitch, roll), seed_rad: (2,6) 지금 관절각 → (상태, (2,6) 관절각). "
          "상태가 'ok'가 아니면 관절각은 seed_rad 그대로");
}

const char* StopReasonName(control::StopReason reason) {
  switch (reason) {
    case control::StopReason::kNone:
      return "none";
    case control::StopReason::kNotStarted:
      return "not_started";
    case control::StopReason::kEmergency:
      return "emergency";
    case control::StopReason::kCommTimeout:
      return "comm_timeout";
    case control::StopReason::kInvalidInput:
      return "invalid_input";
    case control::StopReason::kStartPose:
      return "start_pose";
    case control::StopReason::kIkFailed:
      return "ik_failed";
    case control::StopReason::kSpeedLimit:
      return "speed_limit";
  }
  return "unknown";
}

void BindSafety(py::module_& m) {
  py::class_<control::SafetyConfig>(m, "SafetyConfig", "안전 한계 (configs/safety.yaml). 단위는 SI")
      .def(py::init<>())
      .def_readwrite("control_period_sec", &control::SafetyConfig::control_period_sec)
      .def_readwrite("max_tilt_rad", &control::SafetyConfig::max_tilt_rad)
      .def_readwrite("max_tilt_rate_rad_per_sec", &control::SafetyConfig::max_tilt_rate_rad_per_sec)
      .def_readwrite("max_hand_speed_mps", &control::SafetyConfig::max_hand_speed_mps)
      .def_readwrite("max_joint_speed_rad_per_sec",
                     &control::SafetyConfig::max_joint_speed_rad_per_sec)
      .def_readwrite("feedback_timeout_sec", &control::SafetyConfig::feedback_timeout_sec)
      .def_readwrite("start_tolerance_rad", &control::SafetyConfig::start_tolerance_rad);

  py::class_<control::SafetyFilter>(m, "SafetyFilter", "로봇 관절 명령의 유일한 통로 (C++)")
      .def(py::init<const control::SafetyConfig&, const control::IkControllerConfig&>(),
           py::arg("config") = control::SafetyConfig{},
           py::arg("ik_config") = control::DefaultIkControllerConfig())
      .def("on_feedback", &control::SafetyFilter::OnFeedback, py::arg("arm"), py::arg("joints_rad"),
           py::arg("now_sec"))
      .def(
          "start",
          [](control::SafetyFilter& safety, const Eigen::Vector2d& tilt_rad, double now_sec) {
            return StopReasonName(safety.Start(tilt_rad, now_sec));
          },
          py::arg("tilt_rad"), py::arg("now_sec"), "→ 정지 이유. 'none'이면 시작됨")
      .def(
          "step",
          [](control::SafetyFilter& safety, const Eigen::Vector2d& target_tilt_rad,
             double now_sec) {
            const control::SafetyCommand command = safety.Step(target_tilt_rad, now_sec);
            return py::make_tuple(StopReasonName(command.stop), command.limited,
                                  Eigen::Vector2d(command.tilt_rad),
                                  ToJointArray(command.joints_rad));
          },
          py::arg("target_tilt_rad"), py::arg("now_sec"),
          "→ (정지 이유, 줄였는가, (2,) 명령 기울기, (2,6) 관절각)")
      .def("emergency_stop", &control::SafetyFilter::EmergencyStop);
}

void BindBoardProjection(py::module_& m) {
  py::class_<vision::CameraIntrinsics>(
      m, "CameraIntrinsics",
      "카메라 내부 파라미터. 픽셀 원점은 왼쪽 위 픽셀의 중심 (OpenCV와 같음)")
      .def(py::init<>())
      .def_readwrite("fx", &vision::CameraIntrinsics::fx, "초점 거리 [px]")
      .def_readwrite("fy", &vision::CameraIntrinsics::fy)
      .def_readwrite("cx", &vision::CameraIntrinsics::cx, "주점 [px]")
      .def_readwrite("cy", &vision::CameraIntrinsics::cy)
      .def_readwrite("distortion", &vision::CameraIntrinsics::distortion,
                     "(k1, k2, p1, p2, k3) Brown-Conrady (OpenCV 순서)");

  py::class_<vision::BoardPose>(
      m, "BoardPose", "판 → 카메라(OpenCV: x 오른쪽, y 아래, z 앞) 변환 p_cam = R p_board + t")
      .def(py::init<>())
      .def_readwrite("rotation", &vision::BoardPose::rotation, "(3,3) R")
      .def_readwrite("translation_m", &vision::BoardPose::translation_m, "(3,) t [m]")
      .def_static("from_rotation_vector", &vision::BoardPose::FromRotationVector, py::arg("rvec"),
                  py::arg("tvec_m"), "solvePnP의 (rvec [rad], tvec [m])로 만든다");

  py::class_<vision::PinholeBoardProjection>(
      m, "PinholeBoardProjection",
      "판 자세를 아는 핀홀 카메라로 픽셀 ↔ 판 좌표 (공 중심 높이 평면 기준, C++)")
      .def(py::init<const vision::CameraIntrinsics&, double>(), py::arg("intrinsics"),
           py::arg("plane_height_m"))
      .def("set_pose", &vision::PinholeBoardProjection::SetPose, py::arg("pose"),
           "→ 받아들였는가. 거절하면 자세가 없는 상태가 된다")
      .def("clear_pose", &vision::PinholeBoardProjection::ClearPose)
      .def_property_readonly("has_pose", &vision::PinholeBoardProjection::has_pose)
      .def("pixel_to_board", &vision::PinholeBoardProjection::PixelToBoard, py::arg("pixel"),
           "(2,) 픽셀 → (2,) 판 좌표 공 중심 [m], 변환할 수 없으면 None")
      .def("board_to_pixel", &vision::PinholeBoardProjection::BoardToPixel, py::arg("board_m"),
           "(2,) 판 좌표 공 중심 [m] → (2,) 픽셀, 변환할 수 없으면 None")
      .def_property_readonly("plane_height_m", &vision::PinholeBoardProjection::plane_height_m);
}

}  // namespace

PYBIND11_MODULE(twintilt_core, m) {
  m.doc() = "TwinTilt C++ 코어 바인딩 (거리맵, 관측 계산, 행동 변환, IK, 안전 기능, 판 좌표 변환)";
  m.attr("__version__") = twintilt::CoreVersion();
  m.attr("ENV_VERSION") = twintilt::kEnvVersion;
  BindPathQuery(m);
  BindDistanceMap(m);
  BindObsBuilder(m);
  BindTiltAction(m);
  BindIkController(m);
  BindSafety(m);
  BindBoardProjection(m);
}
