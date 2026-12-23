#include "twintilt/sensing/imu_serial.hpp"

#include <fcntl.h>
#include <sys/select.h>
#include <termios.h>
#include <unistd.h>

#include <stdexcept>

namespace twintilt::sensing {

namespace {
constexpr size_t kMaxLineBytes = 4096;  // 이보다 길면 줄 구분이 깨진 것이니 버린다
}  // namespace

ImuSerialReader::ImuSerialReader(const std::string& device, const ImuTiltConfig& config) : filter_(config) {
  fd_ = ::open(device.c_str(), O_RDONLY | O_NOCTTY | O_NONBLOCK);
  if (fd_ < 0) throw std::runtime_error("IMU 시리얼을 열지 못했습니다: " + device);
  termios tio{};
  if (tcgetattr(fd_, &tio) != 0) {
    ::close(fd_);
    throw std::runtime_error("IMU 시리얼 설정을 읽지 못했습니다: " + device);
  }
  cfmakeraw(&tio);
  cfsetispeed(&tio, B115200);
  cfsetospeed(&tio, B115200);
  tio.c_cflag |= CLOCAL | CREAD;
  tcsetattr(fd_, TCSANOW, &tio);
  last_rx_ = std::chrono::steady_clock::now();
  thread_ = std::thread([this] { Run(); });
}

ImuSerialReader::~ImuSerialReader() {
  stop_ = true;
  if (thread_.joinable()) thread_.join();
  if (fd_ >= 0) ::close(fd_);
}

void ImuSerialReader::Calibrate(double seconds) {
  if (!(seconds > 0.0)) throw std::invalid_argument("영점 측정 시간은 양수여야 합니다");
  {
    std::lock_guard<std::mutex> lock(mutex_);
    filter_.BeginCalibration();
  }
  std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
  std::lock_guard<std::mutex> lock(mutex_);
  filter_.EndCalibration();
}

ImuSerialReader::Reading ImuSerialReader::Latest() const {
  std::lock_guard<std::mutex> lock(mutex_);
  Reading r = latest_;
  r.age_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - last_rx_).count();
  if (const auto tilt = filter_.Tilt()) {
    r.tilt = *tilt;
    r.tilt_valid = true;
  }
  return r;
}

void ImuSerialReader::Run() {
  std::string buffer;
  char chunk[4096];
  while (!stop_) {
    fd_set set;
    FD_ZERO(&set);
    FD_SET(fd_, &set);
    timeval timeout{0, 100000};
    if (select(fd_ + 1, &set, nullptr, nullptr, &timeout) <= 0) continue;
    const ssize_t n = ::read(fd_, chunk, sizeof(chunk));
    if (n <= 0) continue;
    buffer.append(chunk, static_cast<size_t>(n));
    size_t newline;
    while ((newline = buffer.find('\n')) != std::string::npos) {
      const auto sample = ParseImuLine(std::string_view(buffer).substr(0, newline));
      buffer.erase(0, newline + 1);
      std::lock_guard<std::mutex> lock(mutex_);
      if (!sample) {
        ++latest_.bad_lines;
        continue;
      }
      filter_.Update(*sample);
      latest_.sample = *sample;
      ++latest_.lines;
      last_rx_ = std::chrono::steady_clock::now();
    }
    if (buffer.size() > kMaxLineBytes) buffer.clear();
  }
}

}  // namespace twintilt::sensing
