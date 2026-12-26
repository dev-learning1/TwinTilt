#pragma once

#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

extern char** environ;

namespace plate_ctl {

// 카메라 화면을 보내는 live_camera를 따로 켜 두고, 없어질 때 끈다. 다른 프로세스라서 카메라가 멈추거나 죽어도 로봇 명령에는 영향이 없다.
// 켜지 못해도 알리기만 한다. 로봇에 연결하기 전에 만든다: 로봇 연결(소켓)이 자식 프로세스로 넘어가지 않게.
// 소멸자는 live_camera가 끝날 때까지 기다린다 (이어서 켜는 run_real이 카메라를 열 수 있게)
class LiveCameraProcess {
 public:
  explicit LiveCameraProcess(const std::vector<std::string>& args) {
    int ends[2];
    if (::pipe2(ends, O_CLOEXEC) != 0) {
      std::fprintf(stderr, "카메라 화면을 보내지 않습니다: 파이프를 만들지 못했습니다\n");
      return;
    }
    // live_camera는 표준 입력이 닫히면 끝난다. 이 프로그램이 갑자기 죽어도 닫히므로 카메라를 쥔 채 남지 않는다
    std::error_code ec;
    const std::string path = (std::filesystem::read_symlink("/proc/self/exe", ec).parent_path() / "live_camera").string();
    std::vector<std::string> words{path, "--until-stdin-closes", "1"};
    words.insert(words.end(), args.begin(), args.end());
    std::vector<char*> argv;
    for (std::string& word : words) argv.push_back(word.data());
    argv.push_back(nullptr);
    posix_spawn_file_actions_t actions;
    ::posix_spawn_file_actions_init(&actions);
    ::posix_spawn_file_actions_adddup2(&actions, ends[0], STDIN_FILENO);
    const int error = ::posix_spawn(&pid_, path.c_str(), &actions, nullptr, argv.data(), environ);
    ::posix_spawn_file_actions_destroy(&actions);
    ::close(ends[0]);
    stdin_ = ends[1];
    if (error != 0) {
      pid_ = -1;
      std::fprintf(stderr, "카메라 화면을 보내지 않습니다: %s를 켜지 못했습니다\n", path.c_str());
    }
  }

  ~LiveCameraProcess() {
    if (stdin_ >= 0) ::close(stdin_);
    if (pid_ < 0) return;
    for (int i = 0; i < 30; ++i) {
      if (::waitpid(pid_, nullptr, WNOHANG) != 0) return;
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    ::kill(pid_, SIGKILL);  // 카메라가 응답하지 않아 읽기에서 멈춘 경우
    ::waitpid(pid_, nullptr, 0);
  }
  LiveCameraProcess(const LiveCameraProcess&) = delete;
  LiveCameraProcess& operator=(const LiveCameraProcess&) = delete;

 private:
  pid_t pid_ = -1;
  int stdin_ = -1;
};

}  // namespace plate_ctl
