#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include "twintilt/io/real_config.hpp"

namespace twintilt::io {
namespace {

namespace fs = std::filesystem;

// 시험마다 임시 폴더에 설정 파일을 만든다
class RealConfigTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const std::string name = ::testing::UnitTest::GetInstance()->current_test_info()->name();
    dir_ = fs::temp_directory_path() / ("twintilt_real_config_" + name);
    fs::remove_all(dir_);
    fs::create_directories(dir_ / "configs");
  }
  void TearDown() override { fs::remove_all(dir_); }

  std::string Write(const fs::path& rel, const std::string& text) {
    const fs::path p = dir_ / rel;
    fs::create_directories(p.parent_path());
    std::ofstream(p) << text;
    return p.string();
  }

  fs::path dir_;
};

constexpr const char* kValid = R"(
fr5:
  robots:
    - namespace: robot1
      ip: 10.0.0.2
    - namespace: robot2
      ip: 10.0.0.3
  arm_l: robot2
  arm_r: robot1
)";

TEST_F(RealConfigTest, MapsArmsToIpsInArmOrder) {
  const Fr5Network net = LoadFr5Network(Write("configs/real.yaml", kValid));
  EXPECT_EQ(net.ns[0], "robot2");
  EXPECT_EQ(net.ip[0], "10.0.0.3");
  EXPECT_EQ(net.ns[1], "robot1");
  EXPECT_EQ(net.ip[1], "10.0.0.2");
}

TEST_F(RealConfigTest, RepoConfigLoads) {
  const Fr5Network net = LoadFr5Network(TWINTILT_REAL_YAML);
  EXPECT_FALSE(net.ip[0].empty());
  EXPECT_FALSE(net.ip[1].empty());
  EXPECT_NE(net.ip[0], net.ip[1]);
}

TEST_F(RealConfigTest, LocalFileTakesPrecedence) {
  const std::string shared = Write("configs/real.yaml", kValid);
  EXPECT_EQ(DefaultRealConfigPath(dir_.string()), shared);
  const std::string local = Write("configs/local/real.yaml", kValid);
  EXPECT_EQ(DefaultRealConfigPath(dir_.string()), local);
}

TEST_F(RealConfigTest, RejectsBadFiles) {
  EXPECT_THROW(LoadFr5Network((dir_ / "missing.yaml").string()), std::runtime_error);
  EXPECT_THROW(LoadFr5Network(Write("a.yaml", "fr5:\n  arm_l: robot1\n")), std::runtime_error);
  // arm_r가 robots에 없다
  EXPECT_THROW(LoadFr5Network(Write("b.yaml", R"(
fr5:
  robots:
    - {namespace: robot1, ip: 10.0.0.2}
  arm_l: robot1
  arm_r: robot9
)")),
               std::runtime_error);
  // 두 팔이 같은 로봇
  EXPECT_THROW(LoadFr5Network(Write("c.yaml", R"(
fr5:
  robots:
    - {namespace: robot1, ip: 10.0.0.2}
    - {namespace: robot2, ip: 10.0.0.3}
  arm_l: robot1
  arm_r: robot1
)")),
               std::runtime_error);
}

}  // namespace
}  // namespace twintilt::io
