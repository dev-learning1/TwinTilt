#pragma once

#include <Eigen/Core>

namespace twintilt::sim {

// 한 위치에서 거리맵을 조회한 결과 (docs/obs_spec.md 3.2절)
struct PathInfo {
  // 출구까지 미로 안 최단 경로 거리 [m]. 정규화하지 않은 값이다
  double path_dist_m = 0.0;
  // 다음 경유점을 향하는 판 좌표계 단위벡터 (x, y). 공이 출구 중심과 같은 점에 있으면 (0, 0)
  Eigen::Vector2d waypoint_dir = Eigen::Vector2d::Zero();
};

// 거리맵 조회 인터페이스. 관측 계산(obs_builder)은 이 인터페이스에만 의존한다.
//
// 구현(거리맵, core/src/sim/distance_map.cpp)이 지킬 약속 (docs/obs_spec.md 3.2절):
//   - 좌표는 판 좌표계 [m]: 원점은 판 중심, +X는 오른쪽 손잡이 방향, +Y는 판 위쪽 변 방향.
//   - path_dist_m: 0.5mm 격자 8방향 다익스트라 거리를 쌍선형 보간한 값.
//     공이 장애물 칸에 있으면 가장 가까운 갈 수 있는 칸의 값을 쓴다.
//   - waypoint_dir: 시야 제한 앞보기(L = 50mm)로 정한 경유점 방향.
//     출구까지 남은 거리가 30mm보다 짧으면 출구 중심을 향한다.
//   - Query는 20Hz 실시간 루프에서 불리므로 메모리 할당과 예외 없이 끝난다 (CONVENTIONS.md 9.1절).
//     호출하는 쪽은 유한한 값만 넘긴다.
class PathQuery {
 public:
  virtual ~PathQuery() = default;

  // 판 좌표계 공 중심 위치 [m]에서 경로 거리와 경유점 방향을 구한다
  virtual PathInfo Query(const Eigen::Vector2d& ball_pos_m) const noexcept = 0;

  // d_max: 이 미로에서 갈 수 있는 칸들의 경로 거리 최댓값 [m]. path_dist 정규화에 쓴다. 0보다 크다
  virtual double MaxPathDistM() const noexcept = 0;
};

}  // namespace twintilt::sim
