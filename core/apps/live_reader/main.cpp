// 두 팔의 지금 상태(관절각, 그리퍼)를 읽어 대시보드의 라이브 트윈으로 보낸다. 읽기만 한다: 로봇을 움직이는 명령은 없다.
//
//   python scripts/mujoco_bridge.py --live 와 대시보드를 켠 뒤
//   live_reader [--hz 30] [--sec 0] [--host 127.0.0.1] [--port 8766] [--real-config <파일>]     # --sec 0이면 Ctrl-C까지
//
// 로봇은 연결을 하나만 받는다: 이 프로그램이 켜져 있으면 plate_ctl·run_real이 연결하지 못하고 멈춘다 (12.26 확인).
// 로봇에 명령할 때는 먼저 끈다. plate_ctl과 run_real은 자기 연결로 같은 신호를 직접 보낸다 (tilt_speed/live_arms.hpp).
// 화면으로 가는 신호는 --host를 주지 않으면 이 PC 안에서만 오간다 (형식은 twintilt/real/live_message.hpp).
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>

#include "arm.hpp"
#include "live_arms.hpp"
#include "twintilt/clock.hpp"
#include "twintilt/io/real_config.hpp"
#include "twintilt/real/live_message.hpp"

using tilt_speed::Arm;

namespace {

const char* const kArmNames[2] = {"arm_l", "arm_r"};

volatile std::sig_atomic_t g_stop = 0;
void OnSignal(int) { g_stop = 1; }

using Args = std::map<std::string, std::string>;

Args ParseArgs(int argc, char** argv) {
  Args args{{"hz", "30"}, {"sec", "0"}, {"host", twintilt::real::LiveSender::kDefaultHost}, {"port", std::to_string(twintilt::real::LiveSender::kDefaultPort)}, {"real-config", ""}};
  for (int i = 1; i < argc; i += 2) {
    const std::string key = argv[i];
    if (key.rfind("--", 0) != 0 || !args.count(key.substr(2))) throw std::invalid_argument("모르는 인자: " + key + " (--hz, --sec, --host, --port, --real-config)");
    if (i + 1 >= argc) throw std::invalid_argument(key + " 값이 없습니다");
    args[key.substr(2)] = argv[i + 1];
  }
  return args;
}

int Run(int argc, char** argv) {
  const Args args = ParseArgs(argc, argv);
  const double hz = std::stod(args.at("hz")), sec = std::stod(args.at("sec"));
  if (!(hz >= 1.0 && hz <= 60.0)) throw std::invalid_argument("--hz는 1~60");
  if (!(sec >= 0.0)) throw std::invalid_argument("--sec는 0 이상");
  const twintilt::real::LiveSender sender(std::stoi(args.at("port")), args.at("host"));
  const std::string config = args.at("real-config").empty() ? twintilt::io::DefaultRealConfigPath() : args.at("real-config");
  const auto net = twintilt::io::LoadFr5Network(config);

  // SDK의 상태 수신 스레드가 FRRobot보다 오래 산다. 정적 저장소에 두어 소멸자를 부르지 않는다 (main이 _Exit로 끝낸다)
  static Arm arm[2];
  for (int a = 0; a < 2; ++a) {
    std::printf("%s %s 연결 중\n", kArmNames[a], net.ip[a].c_str());
    std::fflush(stdout);
    if (!arm[a].Connect(net.ip[a].c_str())) throw std::runtime_error("연결 실패: " + net.ip[a]);
    if (g_stop) return 0;
  }
  std::printf("읽어서 보냅니다 (%.0f Hz, %s:%s). 로봇은 움직이지 않습니다. 끝내기: Ctrl-C\n", hz, args.at("host").c_str(), args.at("port").c_str());
  std::fflush(stdout);

  const auto period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(1.0 / hz));
  const double t0 = twintilt::MonotonicSec();
  auto next = std::chrono::steady_clock::now();
  ROBOT_STATE_PKG state{};
  twintilt::real::LiveState live;
  live.source = "live_reader";
  bool was_ok = true;
  long sent = 0;
  while (!g_stop && (sec == 0.0 || twintilt::MonotonicSec() - t0 < sec)) {
    live.arms = tilt_speed::ReadLiveArms(arm, state, live.arms);
    const bool ok = live.arms.has_value();
    sender.Send(live);
    ++sent;
    if (ok != was_ok) {
      std::fprintf(stderr, ok ? "팔 상태를 다시 읽습니다\n" : "팔 상태를 읽지 못했습니다. 화면에는 팔 신호가 없다고 나옵니다\n");
      was_ok = ok;
    }
    next += period;
    std::this_thread::sleep_until(next);
  }
  std::printf("끝: 메시지 %ld개를 보냈습니다\n", sent);
  return was_ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGINT, OnSignal);
  std::signal(SIGTERM, OnSignal);
  int rc = 2;
  try {
    rc = Run(argc, argv);
  } catch (const std::exception& e) {
    std::fflush(stdout);
    std::fprintf(stderr, "오류: %s\n", e.what());
  }
  std::fflush(stdout);  // _Exit는 버퍼를 비우지 않는다
  std::fflush(stderr);
  std::_Exit(rc);
}
