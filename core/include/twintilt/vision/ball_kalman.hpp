#pragma once

#include <Eigen/Core>
#include <optional>

namespace twintilt::vision {

// 공 위치 칼만 필터 설정 (계획서 기능 14). 값은 configs/vision.yaml의 kalman과 같게 둔다.
// 단위는 SI. [결정 필요] 표시 값은 실물 영상으로 다시 잡는다
struct BallKalmanConfig {
  // 측정 위치 노이즈 표준편차 [m]. 랜덤화의 카메라 노이즈(±2mm 균등, 표준편차 약 1.2mm)보다 조금
  // 크게
  double meas_noise_m = 0.002;
  // 가속도 노이즈 표준편차 [m/s²]. 15° 기울기에서 구르는 공의 가속도 g·sin15°·5/7 ≈ 1.8 m/s²보다
  // 크게 둬서 벽에 부딪힌 뒤에도 늦게 따라가지 않게 한다 [결정 필요]
  double accel_noise_mps2 = 3.0;
  // 첫 측정으로 시작할 때 속도 표준편차 [m/s] (속도는 0으로 시작한다)
  double init_vel_std_mps = 0.5;
  // 측정이 예측에서 이 거리 + max_speed_mps × 경과 시간보다 멀면 잘못 검출로 보고 버린다 [m]
  double gate_base_m = 0.02;
  // 판 위 공이 낼 수 있는 최대 속도 [m/s]. 게이트(버리는 거리) 계산에만 쓴다
  double max_speed_mps = 1.5;
  // 연속으로 이만큼 버리면 추적이 틀린 것으로 보고 새 측정에서 다시 시작한다
  int max_consecutive_rejects = 3;
  // 마지막 측정 뒤 이 시간까지는 예측값을 쓰고, 넘으면 공을 놓친 것으로 본다 [s]
  // (docs/obs_spec.md 9절 7번: 0.5초까지 예측, 넘으면 판을 수평으로 멈춤)
  double lost_timeout_sec = 0.5;
};

// 설정값이 올바른지 확인한다. 아니면 std::invalid_argument를 던진다 (초기화 때만 부른다)
void ValidateBallKalmanConfig(const BallKalmanConfig& config);

// Update 결과
enum class UpdateResult {
  kInitialized,  // 추적이 없어서(또는 다시 시작해서) 이 측정으로 시작했다
  kAccepted,     // 측정을 반영했다
  kRejected,     // 예측에서 너무 멀어 버렸다 (잘못 검출로 봄)
  kStale,        // 시각이 마지막 측정보다 이르거나 같아 버렸다
  kInvalid,      // 입력에 NaN·inf가 있다
};

// 어떤 시각의 공 상태 추정 (판 좌표계)
struct BallEstimate {
  Eigen::Vector2d pos_m = Eigen::Vector2d::Zero();
  Eigen::Vector2d vel_mps = Eigen::Vector2d::Zero();
  double pos_std_m = 0.0;              // 위치 표준편차 (두 축 공분산 대각의 평균의 제곱근)
  double since_measurement_sec = 0.0;  // 마지막으로 반영한 측정에서 지난 시간
};

// 판 좌표계의 공 위치를 등속 모델로 거르는 2차원 칼만 필터. 상태는 (x, y, vx, vy)다.
//
// 측정은 카메라 프레임마다(30~60Hz) 시각과 함께 Update로 넣고, 제어 루프(20Hz)는 Estimate로 원하는
// 시각의 예측을 읽는다. Estimate는 상태를 바꾸지 않는다. obs의 ball_vel은 이 위치의 차분으로
// obs_builder가 만든다 (docs/obs_spec.md 3절). 여기의 vel_mps는 예측과 게이트 계산에만 쓴다.
//
// 모든 메서드는 메모리 할당과 예외 없이 끝난다 (생성자 제외).
class BallKalman {
 public:
  explicit BallKalman(const BallKalmanConfig& config = {});

  // 추적을 지운다. 다음 Update가 새로 시작한다
  void Reset() noexcept;

  // t_sec: 측정 시각 = 프레임의 **촬영 시각** (받은 시각이 아님) [s]. 제어 루프의 Estimate와 같은
  // 단조 증가 시계여야 한다. 그래야 촬영→처리 지연만큼 Estimate가 앞으로 예측해 보정한다.
  // pos_m: 판 좌표계 공 중심 [m]
  UpdateResult Update(double t_sec, const Eigen::Vector2d& pos_m) noexcept;

  // t_sec 시각으로 예측한 상태. 추적이 없거나, 마지막 측정에서 lost_timeout_sec보다 오래 지났거나,
  // t_sec가 NaN·inf면 std::nullopt (공을 놓침)
  std::optional<BallEstimate> Estimate(double t_sec) const noexcept;

  bool has_track() const noexcept { return has_track_; }
  const BallKalmanConfig& config() const noexcept { return config_; }

 private:
  using Vector4d = Eigen::Matrix<double, 4, 1>;
  using Matrix4d = Eigen::Matrix<double, 4, 4>;

  void Start(double t_sec, const Eigen::Vector2d& pos_m) noexcept;
  // 상태 x, 공분산 p를 dt만큼 앞으로 보낸다
  void Predict(double dt, Vector4d& x, Matrix4d& p) const noexcept;

  BallKalmanConfig config_;
  bool has_track_ = false;
  double t_sec_ = 0.0;  // 상태 x_의 시각 (마지막으로 반영한 측정 시각)
  Vector4d x_ = Vector4d::Zero();
  Matrix4d p_ = Matrix4d::Identity();
  int consecutive_rejects_ = 0;
};

}  // namespace twintilt::vision
