#pragma once

#include <string>

#include "twintilt/vision/ball_tracker.hpp"

namespace twintilt::vision {

// 공 추적 설정을 파일에서 만든다. configs/vision.yaml의 search_half_size_px·detector·kalman과
// 미로 파일(configs/mazes/*.yaml)의 board_size_m·ball_radius_m을 읽는다 (판 크기와 공 반지름은 미로 파일에서만 관리한다).
// vision.yaml에 없는 키는 C++ 기본값을 쓴다. 파일이 없거나 값이 잘못되면 std::runtime_error
BallTrackerConfig LoadBallTrackerConfig(const std::string& vision_yaml, const std::string& maze_yaml);

}  // namespace twintilt::vision
