#pragma once

#include <Eigen/Core>
#include <opencv2/aruco/charuco.hpp>
#include <opencv2/core.hpp>
#include <optional>
#include <string>
#include <vector>

#include "twintilt/vision/pinhole_board_projection.hpp"

namespace twintilt::vision {

// 내부 파라미터 보정에 쓰는 ChArUco 보정판. 사전은 DICT_5X5_250.
// 내부 파라미터(픽셀 단위)는 칸의 실제 크기와 무관하고 배열과 마커/칸 비율만 맞으면 된다.
struct CharucoBoardConfig {
  int squares_x = 6;
  int squares_y = 9;
  double square_m = 0.030;
  double marker_ratio = 0.7;  // 마커 한 변 ÷ 칸 한 변
};

// 보정판이 보인 장면 하나의 체스 모서리와 번호
struct CharucoView {
  std::vector<cv::Point2f> corners;
  std::vector<int> ids;
};

// 보정 결과. calib_*.json에 저장한다 (git 제외, CONVENTIONS.md 5.1절)
struct CameraCalibration {
  CameraIntrinsics camera;
  int width = 0;
  int height = 0;
  double rms_px = 0.0;  // 재투영 오차
  int views = 0;        // 계산에 쓴 장면 수
};

// 장면 하나에서 보정판이 어디에, 얼마나 크게, 얼마나 기울어 보이는지. 촬영 범위를 보는 데 쓴다
struct ViewStats {
  double x = 0.0;         // 모서리들의 중심 (영상 폭에 대한 비)
  double y = 0.0;         // 〃 (영상 높이에 대한 비)
  double size = 0.0;      // sqrt(모서리를 감싼 사각형 넓이 ÷ 영상 넓이)
  double tilt_deg = 0.0;  // 눌려 보이는 정도로 어림한 기울기. 정면이면 0
};

ViewStats DescribeView(const CharucoView& view, const cv::Size& image_size,
                       const CharucoBoardConfig& config);

// 지금까지 저장한 장면이 채운 범위. 각 값은 0~1이고 1이면 충분하다
struct Coverage {
  double x = 0.0;
  double y = 0.0;
  double size = 0.0;
  double tilt = 0.0;
  double count = 0.0;
  bool complete() const noexcept {
    return x >= 1.0 && y >= 1.0 && size >= 1.0 && tilt >= 1.0 && count >= 1.0;
  }
};

Coverage MeasureCoverage(const std::vector<ViewStats>& saved) noexcept;

cv::Ptr<cv::aruco::CharucoBoard> MakeCharucoBoard(const CharucoBoardConfig& config);

// 8비트 흑백 영상에서 모서리를 찾는다. 8개 미만이거나 거의 한 줄이면 자세를 구할 수 없어
// std::nullopt
std::optional<CharucoView> DetectCharuco(const cv::Mat& gray, const CharucoBoardConfig& config);

// 장면들로 내부 파라미터를 구한다. 장면별 오차가 중앙값의 2배를 넘는 장면은 빼고 다시 구한다.
// 장면이 10개보다 적으면 std::invalid_argument
CameraCalibration CalibrateCamera(const std::vector<CharucoView>& views, const cv::Size& image_size,
                                  const CharucoBoardConfig& config);

// JSON으로 저장하고 읽는다. 쓰지 못하거나 읽지 못하거나 값이 틀리면 예외를 던진다
void SaveCalibration(const std::string& path, const CameraCalibration& calibration);
CameraCalibration LoadCalibration(const std::string& path);

// 공 중심이 판 안쪽(300 × 293 mm) 안에 있는지. 밖이면 잘못 찾은 것이다
bool IsOnBoard(const Eigen::Vector2d& board_m) noexcept;

}  // namespace twintilt::vision
