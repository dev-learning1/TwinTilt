#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "twintilt/policy/onnx_policy.hpp"

namespace twintilt::policy {
namespace {

// tests/data/make_policy_data.py가 만든 시험용 정책과 PyTorch 정답 행동
const std::string kDataDir = TWINTILT_POLICY_DATA_DIR;
const std::string kPolicy = kDataDir + "/policy.onnx";
constexpr double kTolerance = 1e-5;

struct Case {
  obs::Observation observation{};
  control::TiltAction action;
};

std::vector<Case> LoadExpected() {
  std::ifstream file(kDataDir + "/expected.txt");
  EXPECT_TRUE(file.is_open());
  std::vector<Case> cases;
  std::string line;
  while (std::getline(file, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream row(line);
    Case c;
    for (float& v : c.observation) row >> v;
    for (int i = 0; i < kActionDim; ++i) row >> c.action[i];
    EXPECT_FALSE(row.fail()) << line;
    cases.push_back(c);
  }
  return cases;
}

TEST(OnnxPolicy, MatchesPytorchActions) {
  OnnxPolicy policy(kPolicy);
  const auto cases = LoadExpected();
  ASSERT_GE(cases.size(), 30U);
  double worst = 0.0;
  bool clipped = false;
  for (const auto& c : cases) {
    const auto action = policy.Act(c.observation);
    ASSERT_TRUE(action.has_value());
    worst = std::max(worst, (*action - c.action).cwiseAbs().maxCoeff());
    EXPECT_LE(action->cwiseAbs().maxCoeff(), 1.0);
    clipped = clipped || action->cwiseAbs().maxCoeff() == 1.0;
  }
  RecordProperty("worst_diff", std::to_string(worst));
  EXPECT_LT(worst, kTolerance);
  EXPECT_TRUE(clipped) << "시험 정책이 [-1, 1] 자르기를 거치지 않는다";
}

TEST(OnnxPolicy, SameObservationGivesSameAction) {
  OnnxPolicy policy(kPolicy);
  const auto cases = LoadExpected();
  ASSERT_FALSE(cases.empty());
  const auto first = policy.Act(cases.back().observation);
  for (const auto& c : cases) policy.Act(c.observation);  // 상태가 남지 않는다
  const auto again = policy.Act(cases.back().observation);
  ASSERT_TRUE(first && again);
  EXPECT_EQ(*first, *again);
}

TEST(OnnxPolicy, ReadsMetadata) {
  const OnnxPolicy policy(kPolicy);
  const auto& meta = policy.metadata();
  EXPECT_EQ(meta.at(kEnvVersionKey), std::to_string(kEnvVersion));
  EXPECT_EQ(meta.at("twintilt.algo"), "mappo");
  EXPECT_EQ(meta.at("twintilt.randomize"), "null");
  EXPECT_EQ(meta.at("twintilt.obs_dim"), std::to_string(obs::kObsDim));
  EXPECT_EQ(meta.at("twintilt.action_dim"), std::to_string(kActionDim));
}

TEST(OnnxPolicy, RejectsOtherEnvVersion) {
  try {
    OnnxPolicy policy(kDataDir + "/policy_old_env.onnx");
    FAIL() << "다른 ENV_VERSION 정책을 받아들였다";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("ENV_VERSION"), std::string::npos) << e.what();
  }
  // 기대 버전을 바꾸면 반대로 된다
  EXPECT_NO_THROW(OnnxPolicy(kDataDir + "/policy_old_env.onnx", kEnvVersion - 1));
  EXPECT_THROW(OnnxPolicy(kPolicy, kEnvVersion + 1), std::runtime_error);
}

TEST(OnnxPolicy, RejectsMissingOrInvalidFile) {
  EXPECT_THROW(OnnxPolicy(kDataDir + "/없는_파일.onnx"), std::runtime_error);
  EXPECT_THROW(OnnxPolicy(kDataDir + "/expected.txt"), std::runtime_error);
}

TEST(OnnxPolicy, NonFiniteObservationGivesNullopt) {
  OnnxPolicy policy(kPolicy);
  obs::Observation o{};
  o[3] = std::numeric_limits<float>::quiet_NaN();
  EXPECT_FALSE(policy.Act(o).has_value());
  o[3] = std::numeric_limits<float>::infinity();
  EXPECT_FALSE(policy.Act(o).has_value());
  o[3] = 0.0F;
  EXPECT_TRUE(policy.Act(o).has_value());  // 실패 뒤에도 계속 쓸 수 있다
}

TEST(OnnxPolicy, MovedPolicyStillWorks) {
  OnnxPolicy a(kPolicy);
  const auto cases = LoadExpected();
  OnnxPolicy b(std::move(a));
  const auto action = b.Act(cases.back().observation);
  ASSERT_TRUE(action.has_value());
  EXPECT_LT((*action - cases.back().action).cwiseAbs().maxCoeff(), kTolerance);
}

// 20Hz 루프(50 ms)에 비해 충분히 빠른지 본다. 기준은 넉넉하게 1 ms
TEST(OnnxPolicy, ActIsFastEnoughForControlLoop) {
  OnnxPolicy policy(kPolicy);
  const auto cases = LoadExpected();
  constexpr int kRuns = 5000;
  for (int i = 0; i < 100; ++i) policy.Act(cases[i % cases.size()].observation);  // 예열
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < kRuns; ++i) policy.Act(cases[i % cases.size()].observation);
  const double mean_us =
      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() /
      kRuns;
  RecordProperty("mean_act_us", std::to_string(mean_us));
  EXPECT_LT(mean_us, 1000.0);
}

}  // namespace
}  // namespace twintilt::policy
