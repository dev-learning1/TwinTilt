#include "twintilt/policy/onnx_policy.hpp"

#include <onnxruntime_cxx_api.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace twintilt::policy {
namespace {

using obs::kObsDim;

[[noreturn]] void Fail(const std::string& path, const std::string& message) {
  throw std::runtime_error("정책 " + path + ": " + message);
}

// (batch, dim) float32 텐서인지 확인한다. batch는 가변(-1) 또는 1
void CheckTensor(const std::string& path, const char* what, const std::string& name,
                 const char* expected_name, const Ort::TypeInfo& type_info, int64_t dim) {
  if (name != expected_name) {
    Fail(path, std::string(what) + " 이름이 " + expected_name + "가 아닙니다: " + name);
  }
  const auto info = type_info.GetTensorTypeAndShapeInfo();
  if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    Fail(path, std::string(what) + "이 float32가 아닙니다");
  }
  const std::vector<int64_t> shape = info.GetShape();
  if (shape.size() != 2 || !(shape[0] == -1 || shape[0] == 1) || shape[1] != dim) {
    Fail(path, std::string(what) + " 모양이 (batch, " + std::to_string(dim) + ")가 아닙니다");
  }
}

}  // namespace

struct OnnxPolicy::Impl {
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "twintilt_policy"};
  Ort::Session session{nullptr};
  Ort::RunOptions run_options;
  std::map<std::string, std::string> metadata;

  // Act가 재사용하는 버퍼. 텐서는 이 배열을 가리킨다 (Impl은 힙에 있어 주소가 바뀌지 않는다)
  std::array<float, kObsDim> input{};
  std::array<float, kActionDim> output{};
  std::array<int64_t, 2> input_shape{1, kObsDim};
  std::array<int64_t, 2> output_shape{1, kActionDim};
  Ort::Value input_tensor{nullptr};
  Ort::Value output_tensor{nullptr};
};

OnnxPolicy::OnnxPolicy(const std::string& path, int expected_env_version)
    : impl_(std::make_unique<Impl>()) {
  Impl& s = *impl_;
  Ort::SessionOptions options;
  // 작은 MLP라 스레드를 늘려도 빨라지지 않고, 제어 루프와 CPU를 다투지 않게 한다
  options.SetIntraOpNumThreads(1);
  options.SetInterOpNumThreads(1);
  options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
  options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  try {
    s.session = Ort::Session(s.env, path.c_str(), options);
  } catch (const Ort::Exception& e) {
    Fail(path, std::string("읽을 수 없습니다: ") + e.what());
  }

  Ort::AllocatorWithDefaultOptions allocator;
  if (s.session.GetInputCount() != 1 || s.session.GetOutputCount() != 1) {
    Fail(path, "입력과 출력이 하나씩이어야 합니다");
  }
  CheckTensor(path, "입력", s.session.GetInputNameAllocated(0, allocator).get(), kInputName,
              s.session.GetInputTypeInfo(0), kObsDim);
  CheckTensor(path, "출력", s.session.GetOutputNameAllocated(0, allocator).get(), kOutputName,
              s.session.GetOutputTypeInfo(0), kActionDim);

  const Ort::ModelMetadata model_metadata = s.session.GetModelMetadata();
  for (const auto& key : model_metadata.GetCustomMetadataMapKeysAllocated(allocator)) {
    s.metadata[key.get()] =
        model_metadata.LookupCustomMetadataMapAllocated(key.get(), allocator).get();
  }
  const auto version = s.metadata.find(kEnvVersionKey);
  if (version == s.metadata.end()) {
    Fail(path, std::string("메타데이터에 ") + kEnvVersionKey + "가 없습니다");
  }
  if (version->second != std::to_string(expected_env_version)) {
    Fail(path, "ENV_VERSION이 다릅니다: 정책 " + version->second + ", 지금 " +
                   std::to_string(expected_env_version) +
                   " (같은 환경으로 학습한 정책만 실행한다)");
  }

  const Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  s.input_tensor = Ort::Value::CreateTensor<float>(memory, s.input.data(), s.input.size(),
                                                   s.input_shape.data(), s.input_shape.size());
  s.output_tensor = Ort::Value::CreateTensor<float>(memory, s.output.data(), s.output.size(),
                                                    s.output_shape.data(), s.output_shape.size());
}

OnnxPolicy::~OnnxPolicy() = default;
OnnxPolicy::OnnxPolicy(OnnxPolicy&&) noexcept = default;
OnnxPolicy& OnnxPolicy::operator=(OnnxPolicy&&) noexcept = default;

std::optional<control::TiltAction> OnnxPolicy::Act(const obs::Observation& observation) noexcept {
  Impl& s = *impl_;
  for (int i = 0; i < kObsDim; ++i) {
    if (!std::isfinite(observation[i])) return std::nullopt;
    s.input[i] = observation[i];
  }
  static constexpr std::array<const char*, 1> kInputs{kInputName};
  static constexpr std::array<const char*, 1> kOutputs{kOutputName};
  try {
    s.session.Run(s.run_options, kInputs.data(), &s.input_tensor, 1, kOutputs.data(),
                  &s.output_tensor, 1);
  } catch (...) {
    return std::nullopt;
  }
  control::TiltAction action;
  for (int i = 0; i < kActionDim; ++i) {
    if (!std::isfinite(s.output[i])) return std::nullopt;
    action[i] = s.output[i];
  }
  return action;
}

const std::map<std::string, std::string>& OnnxPolicy::metadata() const noexcept {
  return impl_->metadata;
}

}  // namespace twintilt::policy
