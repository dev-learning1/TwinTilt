// 카메라 화면과 공 위치만 대시보드의 라이브 트윈으로 보낸다. 로봇에는 연결하지 않는다. 공은 run_real과 같은 코드(BoardTiltCamera)로 찾는다.
//
//   live_camera [--device /dev/video4] [--vision configs/vision.yaml] [--host 127.0.0.1] [--port 8766] [--until-stdin-closes 0]
//               [--intrinsics calib_d435.json] [--markers configs/board_markers.yaml] [--maze configs/mazes/real.yaml]
//
// 판을 잡고 드는 동안에는 run_real이 꺼져 있어 카메라 화면이 없다. plate_ctl session이 이 프로그램을 함께 켜고 끈다.
// 카메라는 한 프로그램만 쓸 수 있다: 이 프로그램이 켜져 있으면 run_real이 카메라를 열지 못한다.
// --until-stdin-closes 1이면 표준 입력이 닫힐 때 끝난다. 켠 프로그램이 갑자기 죽어도 카메라를 놓게 한다.
#include <poll.h>
#include <unistd.h>

#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>

#include "live_ball.hpp"
#include "twintilt/clock.hpp"
#include "twintilt/real/live_message.hpp"
#include "twintilt/vision/board_tilt_camera.hpp"
#include "twintilt/vision/camera_calibration.hpp"
#include "twintilt/vision/live_photo.hpp"
#include "twintilt/vision/vision_config.hpp"

namespace vision = twintilt::vision;

namespace {

constexpr int kPeriodMs = 33;
constexpr int kPhotoEvery = 2;  // 신호 두 번에 화면 한 장 (초당 약 15장)
constexpr double kMaxSilenceSec = 2.0;

volatile std::sig_atomic_t g_stop = 0;
void OnSignal(int) { g_stop = 1; }

using Args = std::map<std::string, std::string>;

Args ParseArgs(int argc, char** argv) {
  Args args{{"device", "/dev/video4"}, {"vision", "configs/vision.yaml"}, {"intrinsics", "calib_d435.json"}, {"markers", "configs/board_markers.yaml"}, {"maze", "configs/mazes/real.yaml"}, {"host", twintilt::real::LiveSender::kDefaultHost}, {"port", std::to_string(twintilt::real::LiveSender::kDefaultPort)}, {"until-stdin-closes", "0"}};
  for (int i = 1; i < argc; i += 2) {
    const std::string key = argv[i];
    if (key.rfind("--", 0) != 0 || !args.count(key.substr(2))) throw std::invalid_argument("모르는 인자: " + key + " (--device, --vision, --intrinsics, --markers, --maze, --host, --port, --until-stdin-closes)");
    if (i + 1 >= argc) throw std::invalid_argument(key + " 값이 없습니다");
    args[key.substr(2)] = argv[i + 1];
  }
  return args;
}

bool StdinClosed() {
  pollfd fd{STDIN_FILENO, POLLIN, 0};
  if (::poll(&fd, 1, 0) <= 0) return false;
  char unused[64];
  return ::read(STDIN_FILENO, unused, sizeof(unused)) <= 0;
}

int Run(int argc, char** argv) {
  const Args args = ParseArgs(argc, argv);
  const bool watch_stdin = args.at("until-stdin-closes") == "1";
  const twintilt::real::LiveSender sender(std::stoi(args.at("port")), args.at("host"));
  const auto settings = vision::LoadCameraSettings(args.at("vision"));
  const auto cal = vision::LoadCalibration(args.at("intrinsics"));
  if (cal.width != settings.width || cal.height != settings.height) throw std::runtime_error("카메라 보정 영상 크기가 --vision의 camera 해상도와 다릅니다");
  vision::BoardTiltCamera camera(args.at("device"), cal.camera, vision::LoadBoardPoseConfig(args.at("markers")), 20, settings, vision::LoadBallTrackerConfig(args.at("vision"), args.at("maze")));
  std::printf("카메라 화면과 공 위치를 보냅니다 (%s, %s)\n", args.at("device").c_str(), camera.Description().c_str());
  std::fflush(stdout);

  twintilt::real::LiveState live;
  live.source = "live_camera";
  int64_t last_frame = 0;
  double last_frame_t = twintilt::MonotonicSec();
  for (long i = 0; !g_stop && !(watch_stdin && StdinClosed()); ++i) {
    const double now = twintilt::MonotonicSec();
    if (const int64_t frame = camera.LatestBall().frame; frame != last_frame) {
      last_frame = frame;
      last_frame_t = now;
    } else if (now - last_frame_t > kMaxSilenceSec) {
      throw std::runtime_error("카메라 프레임이 들어오지 않습니다: " + args.at("device"));
    }
    live.ball = tilt_speed::ToLiveBall(camera.EstimateBall(now));
    live.photo.clear();
    if (i % kPhotoEvery == 0) live.photo = vision::EncodeLivePhoto(camera.TakeFrame());
    sender.Send(live);
    std::this_thread::sleep_for(std::chrono::milliseconds(kPeriodMs));
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGINT, OnSignal);
  std::signal(SIGTERM, OnSignal);
  try {
    return Run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "live_camera 오류: %s\n", e.what());
    return 2;
  }
}
