// Python 모듈 twintilt_core (CONVENTIONS.md 1.4절: 바인딩 코드는 core/bindings/에만 둔다)
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <optional>

#include "twintilt/obs/obs_builder.hpp"
#include "twintilt/sim/distance_map.hpp"
#include "twintilt/sim/path_query.hpp"
#include "twintilt/testing/empty_board_path_query.hpp"
#include "twintilt/version.hpp"

namespace py = pybind11;
namespace obs = twintilt::obs;
namespace sim = twintilt::sim;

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

}  // namespace

PYBIND11_MODULE(twintilt_core, m) {
  m.doc() = "TwinTilt C++ 코어 바인딩 (거리맵, 관측 계산)";
  m.attr("__version__") = twintilt::CoreVersion();
  BindPathQuery(m);
  BindDistanceMap(m);
  BindObsBuilder(m);
}
