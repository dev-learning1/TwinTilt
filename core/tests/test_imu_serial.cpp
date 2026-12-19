#include <gtest/gtest.h>

#include <fcntl.h>
#include <stdlib.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>

#include "twintilt/sensing/imu_serial.hpp"

using twintilt::sensing::ImuSerialReader;
using twintilt::sensing::ImuTiltConfig;

namespace {

// 가짜 시리얼 장치: pty의 한쪽(master)에 줄을 써 넣고, 다른 쪽(slave 경로)을 리더가 연다
class FakeBoard {
 public:
  FakeBoard() {
    master_ = posix_openpt(O_RDWR | O_NOCTTY);
    if (master_ < 0 || grantpt(master_) != 0 || unlockpt(master_) != 0) throw std::runtime_error("pty를 열지 못했습니다");
    path_ = ptsname(master_);
  }
  ~FakeBoard() {
    Stop();
    if (master_ >= 0) ::close(master_);
  }
  const std::string& path() const { return path_; }
  void WriteRaw(const std::string& s) { (void)!::write(master_, s.data(), s.size()); }
  // 100 Hz로 정지 상태 줄을 계속 보낸다
  void StartStreaming() {
    running_ = true;
    thread_ = std::thread([this] {
      uint32_t us = 0;
      while (running_) {
        char line[128];
        std::snprintf(line, sizeof(line), "%u\t0\t0\t0\t0\t0\t16384\t0\t0\t0\t5000\r\n", us);
        WriteRaw(line);
        us += 10000;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
    });
  }
  void Stop() {
    running_ = false;
    if (thread_.joinable()) thread_.join();
  }

 private:
  int master_ = -1;
  std::string path_;
  std::atomic<bool> running_{false};
  std::thread thread_;
};

bool WaitFor(const std::function<bool()>& cond, double seconds) {
  const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
  while (std::chrono::steady_clock::now() < end) {
    if (cond()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return cond();
}

}  // namespace

TEST(ImuSerialReader, FailsOnAMissingDevice) {
  EXPECT_THROW(ImuSerialReader("/dev/does_not_exist_imu"), std::runtime_error);
}

TEST(ImuSerialReader, ReadsLinesAndCountsBrokenOnes) {
  FakeBoard board;
  ImuSerialReader reader(board.path());
  board.WriteRaw("garbage without tabs\r\n");
  board.WriteRaw("10000\t0\t0\t0\t1\t2\t16384\t3\t4\t5\t5000\r\n");
  ASSERT_TRUE(WaitFor([&] { return reader.Latest().lines >= 1; }, 2.0));
  const auto r = reader.Latest();
  EXPECT_EQ(r.lines, 1);
  EXPECT_EQ(r.bad_lines, 1);
  EXPECT_EQ(r.sample.board_us, 10000u);
  EXPECT_EQ(r.sample.az, 16384);
  EXPECT_FALSE(r.tilt_valid);  // 영점 전
}

TEST(ImuSerialReader, CalibratesThenReportsZeroTilt) {
  FakeBoard board;
  ImuTiltConfig cfg;
  cfg.min_calibration_samples = 10;
  ImuSerialReader reader(board.path(), cfg);
  board.StartStreaming();
  ASSERT_TRUE(WaitFor([&] { return reader.Latest().lines >= 5; }, 2.0));
  reader.Calibrate(0.5);
  ASSERT_TRUE(WaitFor([&] { return reader.Latest().tilt_valid; }, 2.0));
  const auto r = reader.Latest();
  EXPECT_NEAR(r.tilt.pitch_deg, 0.0, 0.05);
  EXPECT_NEAR(r.tilt.roll_deg, 0.0, 0.05);
  EXPECT_LT(r.age_sec, 0.2);
  board.Stop();
  // 줄이 끊기면 나이가 계속 늘어난다 (호출하는 쪽이 끊김을 알아챌 수 있다)
  const double age0 = reader.Latest().age_sec;
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  EXPECT_GT(reader.Latest().age_sec, age0 + 0.1);
}

TEST(ImuSerialReader, CalibrationFailsWithoutData) {
  FakeBoard board;
  ImuSerialReader reader(board.path());
  EXPECT_THROW(reader.Calibrate(0.2), std::runtime_error);
}
