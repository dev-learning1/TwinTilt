#pragma once

#include <netinet/in.h>

#include <array>
#include <optional>
#include <string>
#include <vector>

namespace twintilt::real {

// 대시보드의 라이브 트윈으로 보내는 실물의 지금 상태. 형식은 twintilt/sim/live_twin.py와 같다.
// 배열의 순서는 (arm_l, arm_r)이고, 읽지 못한 값은 비워 둔다
struct LiveArms {
  std::array<std::array<double, 6>, 2> joints_deg{};
  std::array<double, 2> gripper_pct{};  // 100이 완전히 열림
  std::array<bool, 2> holding{};        // 그리퍼가 물체를 물었는지
};

struct LiveBall {
  double x_mm = 0.0, y_mm = 0.0;  // 판 좌표
  double vx_mmps = 0.0, vy_mmps = 0.0;
};

struct LiveState {
  std::string source;  // 보내는 프로그램 이름
  std::optional<LiveArms> arms;
  std::optional<std::array<double, 2>> tilt_deg;  // IMU 기울기 (pitch, roll)
  std::optional<LiveBall> ball;
  std::optional<double> episode_sec;  // 정책이 푸는 중이면 지난 시간
  std::vector<unsigned char> photo;   // 카메라 화면 (JPEG). 비어 있으면 보내지 않는다. JSON에는 넣지 않고 따로 보낸다
};

// JSON 한 줄로 만든다. 유한하지 않은 값이 든 항목은 null로 보낸다 (받는 쪽이 메시지 전체를 버리지 않게)
std::string LiveMessageJson(const LiveState& state);

// UDP로 보낸다. 받는 쪽이 없어도 기다리거나 실패하지 않는다. 기본은 이 PC 안(127.0.0.1)이고,
// host에 다른 PC의 IPv4 주소를 주면 그 PC로 보낸다 (받는 PC는 TWINTILT_LIVE_FROM으로 이 PC를 허용해야 한다)
class LiveSender {
 public:
  static constexpr int kDefaultPort = 8766;
  static constexpr const char* kDefaultHost = "127.0.0.1";

  // 포트가 1~65535가 아니거나 host가 IPv4 주소가 아니면 std::invalid_argument, 소켓을 만들지 못하면 std::runtime_error
  explicit LiveSender(int port = kDefaultPort, const std::string& host = kDefaultHost);
  ~LiveSender();
  LiveSender(const LiveSender&) = delete;
  LiveSender& operator=(const LiveSender&) = delete;

  // JSON 메시지를 보내고, photo가 있으면 이어서 JPEG를 같은 포트로 보낸다 (받는 쪽은 첫 글자로 구분한다).
  // kMaxPhotoBytes보다 큰 화면은 UDP 메시지 하나에 들어가지 않아 버린다
  static constexpr size_t kMaxPhotoBytes = 65000;
  void Send(const LiveState& state) const;

 private:
  void SendBytes(const void* data, size_t size) const;

  int fd_ = -1;
  sockaddr_in to_{};
};

}  // namespace twintilt::real
