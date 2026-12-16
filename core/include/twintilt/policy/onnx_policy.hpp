#pragma once

#include <map>
#include <memory>
#include <optional>
#include <string>

#include "twintilt/control/tilt_action.hpp"
#include "twintilt/obs/obs_builder.hpp"
#include "twintilt/version.hpp"

namespace twintilt::policy {

// 행동 차원 (obs_spec 4절): (arm_l 높이, arm_l 손목, arm_r 높이, arm_r 손목)
inline constexpr int kActionDim = 4;

// ONNX 파일의 입력·출력 이름과 메타데이터 키 (twintilt/rl/export.py와 같게 둔다)
inline constexpr const char* kInputName = "obs";
inline constexpr const char* kOutputName = "action";
inline constexpr const char* kEnvVersionKey = "twintilt.env_version";

// scripts/export_onnx.py가 내보낸 정책을 ONNX Runtime(CPU)으로 실행한다 (계획서 기능 18).
//
// 입력 obs (1, 11) float32 → 출력 action (1, 4) ∈ [-1, 1]. PPO·MAPPO 모두 같은 형태라 알고리즘을
// 구분하지 않는다. 메타데이터의 ENV_VERSION이 이 코드의 kEnvVersion과 다르면 만들 때 거부한다
// (CONVENTIONS.md 7.4절).
//
// Act는 20Hz 루프에서 부른다. 입력·출력 버퍼는 만들 때 한 번 잡아 두고 재사용하며 예외를 던지지
// 않는다 (ONNX Runtime 내부의 작은 할당은 막지 않는다). 한 스레드에서만 부른다.
class OnnxPolicy {
 public:
  // 파일을 읽고 입력·출력 이름과 모양, ENV_VERSION을 확인한다.
  // 파일이 없거나 형식이 다르거나 ENV_VERSION이 다르면 std::runtime_error를 던진다
  explicit OnnxPolicy(const std::string& path, int expected_env_version = kEnvVersion);
  ~OnnxPolicy();
  OnnxPolicy(OnnxPolicy&&) noexcept;
  OnnxPolicy& operator=(OnnxPolicy&&) noexcept;
  OnnxPolicy(const OnnxPolicy&) = delete;
  OnnxPolicy& operator=(const OnnxPolicy&) = delete;

  // 관측 하나에 대한 결정적 행동. 관측이나 출력에 NaN·inf가 있거나 추론이 실패하면 std::nullopt
  std::optional<control::TiltAction> Act(const obs::Observation& observation) noexcept;

  // ONNX 메타데이터 (twintilt.env_version, twintilt.randomize, twintilt.algo 등). 모두 문자열
  const std::map<std::string, std::string>& metadata() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace twintilt::policy
