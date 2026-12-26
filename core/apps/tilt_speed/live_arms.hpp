#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>

#include "arm.hpp"
#include "twintilt/real/live_message.hpp"

namespace tilt_speed {

// 두 팔의 상태를 읽어 라이브 트윈 신호로 바꾼다. 한 팔이라도 읽지 못하면 비워 둔다 (옛 값을 보내지 않는다).
// state는 부르는 쪽의 버퍼다: Arm::state를 쓰는 제어 코드와 섞이지 않는다
// last는 바로 전에 돌려준 값이다: 그리퍼는 움직이기 시작한 뒤 약 0.9초 동안 위치를 0으로 알리므로 (12.26 실측)
// 그동안은 앞의 값을 그대로 둔다. 그대로 그리면 손가락이 손잡이를 뚫고 끝까지 닫힌 것으로 보인다
inline std::optional<twintilt::real::LiveArms> ReadLiveArms(Arm (&arm)[2], ROBOT_STATE_PKG& state, const std::optional<twintilt::real::LiveArms>& last) {
  twintilt::real::LiveArms live;
  for (int a = 0; a < 2; ++a) {
    if (arm[a].robot.GetRobotRealTimeState(&state) != 0) return std::nullopt;
    for (int j = 0; j < 6; ++j) live.joints_deg[a][j] = state.jt_cur_pos[j];
    const bool unknown = state.gripper_motiondone == 0 && state.gripper_position == 0;
    live.gripper_pct[a] = unknown && last ? last->gripper_pct[a] : state.gripper_position;
    live.holding[a] = state.gripper_motiondone == 2;
  }
  return live;
}

// 명령하는 프로그램이 자기 연결로 읽은 상태를 대시보드에도 보낸다. 로봇은 연결을 하나만 받으므로
// (live_reader가 켜져 있으면 plate_ctl이 연결하지 못한다, 12.26 확인) 움직이는 동안의 화면 신호는 이렇게만 볼 수 있다.
// 스레드 하나가 SDK가 받아 둔 상태를 복사해 보낼 뿐 로봇과 통신하지 않는다. 화면 신호의 오류로 로봇 명령을 멈추지 않는다.
// arm보다 뒤에 선언한다: 소멸자가 스레드를 끝낸 뒤에 arm이 사라져야 한다
class LivePublisher {
 public:
  static constexpr int kPeriodMs = 33;

  // 팔 말고 보낼 값(IMU 기울기, 공, 에피소드 시간)을 채우는 함수. 이 클래스의 스레드에서 부르며, 앞에서 채운 값이 남아 있다
  using Fill = std::function<void(twintilt::real::LiveState&)>;

  // port가 0이면 보내지 않는다
  LivePublisher(Arm (&arm)[2], std::string source, int port, const std::string& host = twintilt::real::LiveSender::kDefaultHost, Fill fill = {}) {
    if (port == 0) return;
    try {
      thread_ = std::thread([this, &arm, source = std::move(source), sender = std::make_unique<twintilt::real::LiveSender>(port, host), fill = std::move(fill)] {
        // 스레드에서 새어 나간 예외는 프로그램을 끝내므로 (로봇이 움직이는 중일 수 있다) 여기서 화면 신호만 그만 보낸다
        try {
          Loop(arm, source, *sender, fill);
        } catch (const std::exception& e) {
          std::fprintf(stderr, "라이브 트윈 신호를 그만 보냅니다: %s\n", e.what());
        }
      });
    } catch (const std::exception& e) {
      std::fprintf(stderr, "라이브 트윈 신호를 보내지 않습니다: %s\n", e.what());
    }
  }
  ~LivePublisher() {
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    wake_.notify_all();
    if (thread_.joinable()) thread_.join();
  }
  LivePublisher(const LivePublisher&) = delete;
  LivePublisher& operator=(const LivePublisher&) = delete;

 private:
  void Loop(Arm (&arm)[2], const std::string& source, const twintilt::real::LiveSender& sender, const Fill& fill) {
    ROBOT_STATE_PKG state{};
    twintilt::real::LiveState live;
    live.source = source;
    std::unique_lock<std::mutex> lock(mutex_);
    while (!stop_) {
      live.arms = ReadLiveArms(arm, state, live.arms);
      if (fill) fill(live);
      sender.Send(live);
      wake_.wait_for(lock, std::chrono::milliseconds(kPeriodMs), [this] { return stop_; });
    }
  }

  std::mutex mutex_;
  std::condition_variable wake_;
  bool stop_ = false;
  std::thread thread_;
};

}  // namespace tilt_speed
