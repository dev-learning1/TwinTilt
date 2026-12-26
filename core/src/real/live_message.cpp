#include "twintilt/real/live_message.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <stdexcept>

namespace twintilt::real {

namespace {

template <typename Values>
bool AllFinite(const Values& values) {
  for (double v : values) {
    if (!std::isfinite(v)) return false;
  }
  return true;
}

std::string Number(double v) {
  char text[32];
  std::snprintf(text, sizeof(text), "%.10g", v);
  return text;
}

template <typename Values>
std::string List(const Values& values) {
  std::string out = "[";
  for (double v : values) {
    if (out.size() > 1) out += ",";
    out += Number(v);
  }
  return out + "]";
}

std::string Quoted(const std::string& text) {
  std::string out = "\"";
  for (char c : text) {
    if (c == '"' || c == '\\') out += '\\';
    out += static_cast<unsigned char>(c) < 0x20 ? ' ' : c;
  }
  return out + "\"";
}

}  // namespace

std::string LiveMessageJson(const LiveState& s) {
  const bool arms = s.arms && AllFinite(s.arms->joints_deg[0]) && AllFinite(s.arms->joints_deg[1]) && AllFinite(s.arms->gripper_pct);
  const bool ball = s.ball && AllFinite(std::initializer_list<double>{s.ball->x_mm, s.ball->y_mm, s.ball->vx_mmps, s.ball->vy_mmps});
  std::string out = "{\"source\":" + Quoted(s.source);
  out += ",\"joints_deg\":" + (arms ? "[" + List(s.arms->joints_deg[0]) + "," + List(s.arms->joints_deg[1]) + "]" : "null");
  out += ",\"gripper_pct\":" + (arms ? List(s.arms->gripper_pct) : "null");
  const auto holding = [&](int a) { return arms && s.arms->holding[a] ? "true" : "false"; };
  out += std::string(",\"holding\":[") + holding(0) + "," + holding(1) + "]";
  out += ",\"tilt_deg\":" + (s.tilt_deg && AllFinite(*s.tilt_deg) ? List(*s.tilt_deg) : "null");
  out += ",\"ball\":";
  if (ball) {
    out += "{\"x\":" + Number(s.ball->x_mm) + ",\"y\":" + Number(s.ball->y_mm) + ",\"vx\":" + Number(s.ball->vx_mmps) + ",\"vy\":" + Number(s.ball->vy_mmps) + "}";
  } else {
    out += "null";
  }
  out += ",\"episode_sec\":" + (s.episode_sec && std::isfinite(*s.episode_sec) ? Number(*s.episode_sec) : "null");
  return out + "}";
}

LiveSender::LiveSender(int port, const std::string& host) {
  if (port < 1 || port > 65535) throw std::invalid_argument("라이브 트윈 포트는 1~65535");
  to_.sin_family = AF_INET;
  to_.sin_port = htons(static_cast<uint16_t>(port));
  if (::inet_pton(AF_INET, host.c_str(), &to_.sin_addr) != 1) throw std::invalid_argument("라이브 트윈을 받을 PC는 IPv4 주소로 적습니다: " + host);
  fd_ = ::socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
  if (fd_ < 0) throw std::runtime_error("라이브 트윈 소켓을 만들지 못했습니다");
}

LiveSender::~LiveSender() { ::close(fd_); }

void LiveSender::Send(const LiveState& state) const {
  const std::string body = LiveMessageJson(state);
  SendBytes(body.data(), body.size());
  if (!state.photo.empty() && state.photo.size() <= kMaxPhotoBytes) SendBytes(state.photo.data(), state.photo.size());
}

void LiveSender::SendBytes(const void* data, size_t size) const {
  // 화면은 다음 메시지로 이어지므로 보내지 못한 것은 버린다
  (void)::sendto(fd_, data, size, MSG_DONTWAIT | MSG_NOSIGNAL, reinterpret_cast<const sockaddr*>(&to_), sizeof(to_));
}

}  // namespace twintilt::real
