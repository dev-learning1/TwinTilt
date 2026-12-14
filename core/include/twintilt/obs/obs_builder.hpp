#pragma once

#include <Eigen/Core>
#include <array>
#include <memory>
#include <optional>

#include "twintilt/sim/path_query.hpp"
#include "twintilt/units.hpp"

namespace twintilt::obs {

// 관측 벡터 크기와 성분 위치 (docs/obs_spec.md 3절). 2차원 성분은 (x, y) / (pitch, roll) 순서다
inline constexpr int kObsDim = 11;
inline constexpr int kBallPosIndex = 0;      // 0, 1: 공 위치
inline constexpr int kBallVelIndex = 2;      // 2, 3: 공 속도
inline constexpr int kTiltIndex = 4;         // 4, 5: 판 기울기
inline constexpr int kTiltRateIndex = 6;     // 6, 7: 판 각속도
inline constexpr int kWaypointDirIndex = 8;  // 8, 9: 다음 경유점 방향
inline constexpr int kPathDistIndex = 10;    // 10: 출구까지 경로 거리

using Observation = std::array<float, kObsDim>;

// 관측 정규화 설정. 값은 configs/env.yaml과 미로 파일의 board_size_m에서 온다.
// 아래 기본값은 그 파일들의 값과 같게 둔다 (CONVENTIONS.md 9.3절)
struct ObsConfig {
  // 판 안쪽 크기 [X, Y] [m]. ball_pos 정규화 = 위치 ÷ (크기 / 2)
  Eigen::Vector2d board_size_m{0.300, 0.293};
  // ball_vel 정규화 = 속도 ÷ 이 값, 이후 [-1, 1]로 자름 [m/s]
  double ball_vel_scale_mps = 1.0;
  // tilt 정규화 = 기울기 ÷ 이 값 (자르지 않음) [rad]. 15°
  double max_tilt_rad = twintilt::DegToRad(15.0);
  // tilt_rate 정규화 = 각속도 ÷ 이 값, 이후 [-1, 1]로 자름 [rad/s]. 20°/s
  double tilt_rate_scale_rad_per_sec = twintilt::DegToRad(20.0);
  // 차분 간격 = 제어 주기 [s]. 20Hz
  double control_period_sec = 0.05;
};

// 설정값이 유한한 양수인지 확인한다. 아니면 std::invalid_argument를 던진다 (초기화 때만 부른다)
void ValidateObsConfig(const ObsConfig& config);

// 11차원 관측을 만든다 (docs/obs_spec.md 3절). 학습(바인딩)과 실제 로봇(run_real)이 같은 코드를
// 쓴다.
//
// 속도·각속도는 이전 호출 값과의 차분 / control_period_sec다. Reset 직후 첫 호출은 이전 값이
// 없으므로 0이다. Build는 20Hz 루프에서 매 스텝 한 번 부르며, 메모리 할당과 예외 없이 끝난다.
class ObsBuilder {
 public:
  // path_query는 null이면 안 되고, 미로가 바뀌면 ObsBuilder를 새로 만든다
  ObsBuilder(const ObsConfig& config, std::shared_ptr<const sim::PathQuery> path_query);

  // 에피소드 시작: 다음 Build를 첫 스텝으로 본다
  void Reset() noexcept;

  // ball_pos_m: 판 좌표계 공 중심 위치 [m], tilt_rad: 판 기울기 (pitch, roll) [rad].
  // 입력이나 거리맵 결과에 NaN·inf가 있으면 std::nullopt를 돌려주고 이전 값을 바꾸지 않는다
  std::optional<Observation> Build(const Eigen::Vector2d& ball_pos_m,
                                   const Eigen::Vector2d& tilt_rad) noexcept;

  const ObsConfig& config() const noexcept { return config_; }

 private:
  ObsConfig config_;
  std::shared_ptr<const sim::PathQuery> path_query_;
  bool has_prev_ = false;
  Eigen::Vector2d prev_ball_pos_m_ = Eigen::Vector2d::Zero();
  Eigen::Vector2d prev_tilt_rad_ = Eigen::Vector2d::Zero();
};

}  // namespace twintilt::obs
