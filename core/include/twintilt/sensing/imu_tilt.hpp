#pragma once

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

namespace twintilt::sensing {

// OpenCR 보드(firmware/opencr_imu/opencr_imu.ino)가 한 줄에 내보내는 IMU 값 한 개.
// 줄 형식: t_us roll pitch yaw ax ay az gx gy gz max_gap_us (탭 구분, 각도는 0.01° 정수)
struct ImuSample {
  uint32_t board_us = 0;  // 보드 시계 [us]. 32비트라 71분마다 한 바퀴 돈다 (차이는 부호 없는 뺄셈으로 구한다)
  // 보드 안 Madgwick 필터가 낸 각도 [°]. 판이 움직일 때 가속도에 흔들려 쓰지 않는다 (진단용으로만 남긴다)
  double board_roll_deg = 0.0;
  double board_pitch_deg = 0.0;
  double board_yaw_deg = 0.0;  // 6축이라 기준이 없어 흘러간다
  // 가속도·자이로 원값 (정격 ±2 g → 16384 LSB/g, ±2000 dps → 16.384 LSB/dps)
  int32_t ax = 0, ay = 0, az = 0;
  int32_t gx = 0, gy = 0, gz = 0;
  uint32_t max_gap_us = 0;  // 보드가 지난 줄 이후 IMU를 갱신한 가장 긴 간격 [us]
};

// 한 줄을 읽는다. 필드 수가 틀리거나 숫자가 아닌 것이 있으면(전원을 켠 직후 잘린 줄 등) nullopt
std::optional<ImuSample> ParseImuLine(std::string_view line);

struct ImuTiltConfig {
  // 상보 필터 시간 상수 [s]. 이 시간보다 느린 변화는 가속도(중력)를, 빠른 변화는 자이로를 믿는다.
  // 12.19 실측(판을 50 mm 들고 ±5°, 20~40°/s): 0.3초 오차 0.15~0.24°, 1초 0.13~0.18°, 2초 0.12~0.17°
  double tau_sec = 1.0;
  double gyro_lsb_per_dps = 16.384;  // ±2000 dps
  // 샘플 간격이 이보다 길면(시리얼이 끊김) 적분하지 않고 가속도로 다시 시작한다 [s]
  double max_dt_sec = 0.1;
  // 영점 측정에 필요한 최소 샘플 수
  int min_calibration_samples = 50;
  // 영점 구간이 가만했는지 검사하는 한계. 넘으면 EndCalibration이 std::runtime_error를 던진다.
  // 12.20 정지 상태 실측(받침 위·쥠·든 상태 7구간): 자이로 표준편차 1.3~1.8 LSB(0.1 dps),
  // 2초 구간 앞뒤 절반의 가속도 각도 평균 차이 보통 0.04° 안쪽, 판을 든 직후 최대 0.2~0.28°
  double max_calibration_gyro_std_dps = 0.5;
  double max_calibration_drift_deg = 0.15;
};

// 설정값이 올바른지 확인한다. 아니면 std::invalid_argument를 던진다
void ValidateImuTiltConfig(const ImuTiltConfig& config);

// 판 기울기 [°]. 부호는 TiltAction·tilt_speed의 명령과 같다 (양의 pitch 명령 → 양의 pitch)
struct PlateTilt {
  double pitch_deg = 0.0;
  double roll_deg = 0.0;
};

// 가속도·자이로 원값에서 판 기울기를 구하는 상보 필터 (docs/obs_spec.md 9절 9번의 ②).
// 센서가 판에 붙은 방향은 12.19 실측으로 정했다: 판 pitch = atan2(-ax, az) 쪽을 자이로 gy로,
// 판 roll = -atan2(ay, az) 쪽을 자이로 gx로 합친다. 센서를 다른 방향으로 붙이면 다시 정해야 한다.
// 입출력(시리얼)을 하지 않는 순수 계산이라 시험과 재생이 쉽다.
class ImuTiltFilter {
 public:
  explicit ImuTiltFilter(const ImuTiltConfig& config = {});

  // 영점 측정: 판이 가만히 있는 동안 BeginCalibration → Update 여러 번 → EndCalibration.
  // 자이로 편향과 기울기 0의 가속도 방향을 이 구간 평균으로 정한다.
  // 샘플이 모자라거나 구간이 가만하지 않았으면(자이로가 흔들렸거나 구간 앞뒤 가속도 각도가 어긋남) std::runtime_error.
  // 영점은 판을 쥐고 든 상태에서 잰다: 받침 위 영점은 들었다 내리면 pitch 0.12~0.16° 달라지고, 30 mm 들면 roll이 0.47° 바뀐다
  void BeginCalibration();
  void EndCalibration();

  // 샘플 하나를 반영한다. 영점을 재는 중이면 모으기만 하고, 영점이 없으면 무시한다
  void Update(const ImuSample& sample);

  bool Calibrated() const noexcept { return calibrated_; }
  // 영점 대비 판 기울기. 영점을 잰 직후(아직 Update 전)에는 0이다. 영점이 없으면 nullopt
  std::optional<PlateTilt> Tilt() const noexcept;

 private:
  ImuTiltConfig config_;
  bool calibrating_ = false;
  bool calibrated_ = false;
  // 영점 측정 중 합
  double sum_ax_ = 0.0, sum_ay_ = 0.0, sum_az_ = 0.0, sum_gx_ = 0.0, sum_gy_ = 0.0;
  double sum_gx2_ = 0.0, sum_gy2_ = 0.0;           // 자이로 제곱합 (표준편차용)
  std::vector<double> cal_pitch_deg_, cal_roll_deg_;  // 샘플마다의 가속도 각도 (앞뒤 절반 비교용)
  int n_calibration_ = 0;
  // 영점
  double gyro_bias_x_dps_ = 0.0, gyro_bias_y_dps_ = 0.0;
  double zero_pitch_deg_ = 0.0, zero_roll_deg_ = 0.0;
  // 필터 상태 (센서 부호 규약의 각도)
  double pitch_deg_ = 0.0, roll_deg_ = 0.0;
  uint32_t last_us_ = 0;
  bool has_state_ = false;
};

}  // namespace twintilt::sensing
