#include <arpa/inet.h>
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <limits>
#include <stdexcept>

#include "twintilt/real/live_message.hpp"

namespace {

using namespace twintilt::real;

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

LiveState Full() {
  LiveState s;
  s.source = "live_reader";
  s.arms = LiveArms{{{{16.79, -108.6, -128.79, -31.01, 91.05, 17.29}, {-10.14, -69.59, 123.88, -146.19, -89.01, -12.22}}}, {87.0, 88.0}, {true, true}};
  s.tilt_deg = {1.5, -2.25};
  s.ball = LiveBall{112.0, 132.5, -40.0, 0.5};
  s.episode_sec = 3.2;
  return s;
}

// 받는 쪽 시험(tests/test_live_twin.py의 CPP_MESSAGE)에 같은 글자가 있다. 형식을 바꾸면 두 곳을 함께 고친다
TEST(LiveMessage, MatchesTheFormatThePythonSideReads) {
  EXPECT_EQ(LiveMessageJson(Full()),
            R"({"source":"live_reader","joints_deg":[[16.79,-108.6,-128.79,-31.01,91.05,17.29],[-10.14,-69.59,123.88,-146.19,-89.01,-12.22]],)"
            R"("gripper_pct":[87,88],"holding":[true,true],"tilt_deg":[1.5,-2.25],"ball":{"x":112,"y":132.5,"vx":-40,"vy":0.5},"episode_sec":3.2})");
}

TEST(LiveMessage, MissingValuesAreNull) {
  LiveState s;
  s.source = "a\"b";
  EXPECT_EQ(LiveMessageJson(s), R"({"source":"a\"b","joints_deg":null,"gripper_pct":null,"holding":[false,false],"tilt_deg":null,"ball":null,"episode_sec":null})");
}

TEST(LiveMessage, NonFiniteValuesDropOnlyTheirItem) {
  LiveState s = Full();
  s.arms->joints_deg[1][2] = kNan;
  s.ball->vx_mmps = std::numeric_limits<double>::infinity();
  EXPECT_EQ(LiveMessageJson(s), R"({"source":"live_reader","joints_deg":null,"gripper_pct":null,"holding":[false,false],"tilt_deg":[1.5,-2.25],"ball":null,"episode_sec":3.2})");
}

TEST(LiveSender, SendsToThisPcAndIgnoresAMissingReceiver) {
  const int fd = ::socket(AF_INET, SOCK_DGRAM, 0);
  ASSERT_GE(fd, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  socklen_t len = sizeof(addr);
  ASSERT_EQ(::bind(fd, reinterpret_cast<sockaddr*>(&addr), len), 0);
  ASSERT_EQ(::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len), 0);
  const timeval timeout{1, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));

  const LiveSender sender(ntohs(addr.sin_port));
  sender.Send(Full());
  char body[2048];
  const ssize_t n = ::recv(fd, body, sizeof(body), 0);
  ASSERT_GT(n, 0);
  EXPECT_EQ(std::string(body, static_cast<size_t>(n)), LiveMessageJson(Full()));
  // 카메라 화면은 JSON 뒤에 따로 온다. 너무 크면 JSON만 온다
  LiveState with_photo = Full();
  with_photo.photo = {0xFF, 0xD8, 1, 2, 3};
  sender.Send(with_photo);
  EXPECT_EQ(::recv(fd, body, sizeof(body), 0), static_cast<ssize_t>(LiveMessageJson(Full()).size()));
  ASSERT_EQ(::recv(fd, body, sizeof(body), 0), 5);
  EXPECT_EQ(static_cast<unsigned char>(body[1]), 0xD8);
  with_photo.photo.assign(LiveSender::kMaxPhotoBytes + 1, 0);
  sender.Send(with_photo);
  EXPECT_GT(::recv(fd, body, sizeof(body), 0), 5);
  EXPECT_LT(::recv(fd, body, sizeof(body), MSG_DONTWAIT), 0);
  ::close(fd);
  for (int i = 0; i < 3; ++i) EXPECT_NO_THROW(sender.Send(Full()));
}

TEST(LiveSender, RejectsBadPorts) {
  EXPECT_THROW(LiveSender(0), std::invalid_argument);
  EXPECT_THROW(LiveSender(65536), std::invalid_argument);
}

TEST(LiveSender, TakesOnlyAnIpv4AddressAsHost) {
  EXPECT_NO_THROW(LiveSender(8766, "127.0.0.2"));
  for (const char* host : {"", "localhost", "127.0.0", "127.0.0.1:8766"}) EXPECT_THROW(LiveSender(8766, host), std::invalid_argument) << host;
}

}  // namespace
