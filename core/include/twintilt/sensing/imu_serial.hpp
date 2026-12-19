#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>

#include "twintilt/sensing/imu_tilt.hpp"

namespace twintilt::sensing {

// OpenCR IMU 시리얼(115200 8N1)을 별도 스레드로 읽어 판 기울기를 계속 갱신한다.
// 줄을 파싱하는 것은 ParseImuLine, 기울기 계산은 ImuTiltFilter가 맡고, 이 클래스는 입출력과 스레드만 맡는다.
// 시리얼을 열지 못하면 std::runtime_error. Linux(POSIX 터미널)만 지원한다.
class ImuSerialReader {
 public:
  struct Reading {
    ImuSample sample;           // 마지막으로 받은 줄
    double age_sec = 0.0;       // 그 줄을 받은 뒤 지난 시간 (보드 안·USB 지연은 들어 있지 않다)
    PlateTilt tilt;             // 영점 대비 판 기울기 (tilt_valid일 때만 의미가 있다)
    bool tilt_valid = false;
    int64_t lines = 0;          // 지금까지 받은 정상 줄 수
    int64_t bad_lines = 0;      // 파싱에 실패해 버린 줄 수 (처음 한 줄은 잘려 오는 것이 정상이다)
  };

  explicit ImuSerialReader(const std::string& device, const ImuTiltConfig& config = {});
  ~ImuSerialReader();
  ImuSerialReader(const ImuSerialReader&) = delete;
  ImuSerialReader& operator=(const ImuSerialReader&) = delete;

  // 판이 가만히 있는 상태에서 seconds 동안 영점(자이로 편향·기울기 0)을 잰다. 샘플이 모자라면 std::runtime_error
  void Calibrate(double seconds);

  Reading Latest() const;

 private:
  void Run();

  int fd_ = -1;
  std::atomic<bool> stop_{false};
  mutable std::mutex mutex_;
  ImuTiltFilter filter_;
  Reading latest_;
  std::chrono::steady_clock::time_point last_rx_;
  std::thread thread_;
};

}  // namespace twintilt::sensing
