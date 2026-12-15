#pragma once

#include <Eigen/Core>
#include <opencv2/core.hpp>
#include <optional>

namespace twintilt::vision {

// 색으로 공을 찾는 설정 (계획서 기능 14). 값은 configs/vision.yaml의 detector와 같게 둔다.
// HSV는 OpenCV 범위다 (H 0~179, S·V 0~255). 기본값은 주황 탁구공용 [결정 필요: 실물로 다시 잡음]
struct BallDetectorConfig {
  int hue_min = 5;
  int hue_max = 25;
  int sat_min = 120;
  int val_min = 100;
  // 마스크의 작은 구멍(공 위 반사광)과 점 노이즈를 지우는 닫기·열기 커널 크기 [px]. 0이면 생략
  int morph_kernel_px = 5;
  // 공으로 볼 반지름 범위 [px]. 카메라 높이 0.7m, 848×480(가로 화각 69°)에서 공 반지름 20mm ≈ 18px
  double min_radius_px = 6.0;
  double max_radius_px = 60.0;
  // 덩어리 면적 ÷ 외접 사각형에 내접하는 원 면적. 원이면 1, 길쭉하거나 찌그러지면 작아진다
  double min_fill_ratio = 0.6;
  // 외접 사각형의 짧은 변 ÷ 긴 변. 원이면 1
  double min_aspect_ratio = 0.6;
};

// 설정값이 올바른지 확인한다. 아니면 std::invalid_argument를 던진다 (초기화 때만 부른다)
void ValidateBallDetectorConfig(const BallDetectorConfig& config);

// 영상에서 찾은 공 (픽셀 좌표, 원점은 왼쪽 위 픽셀의 중심)
struct BallDetection {
  Eigen::Vector2d center_px = Eigen::Vector2d::Zero();
  double radius_px = 0.0;  // 면적에서 구한 등가 반지름
  int area_px = 0;
};

// 컬러 영상에서 공 색 덩어리를 찾아 중심을 돌려준다. 판 좌표로 바꾸는 일은 카메라 보정(기능 13)이,
// 시간에 따라 거르는 일은 BallKalman이 한다.
//
// 같은 크기 영상을 계속 넣으면 내부 버퍼를 다시 쓰므로 첫 프레임 뒤에는 메모리를 새로 잡지 않는다.
// OpenCV 예외는 안에서 잡아 std::nullopt로 바꾼다.
class BallDetector {
 public:
  explicit BallDetector(const BallDetectorConfig& config = {});

  // bgr: 8비트 3채널 BGR 영상. roi: 찾을 영역 (비우면 전체, 영상 밖은 잘라냄).
  // hint_px가 있으면 후보 가운데 그 점에 가장 가까운 것을, 없으면 가장 큰 것을 고른다.
  // 후보가 없거나 입력이 잘못되면 std::nullopt
  std::optional<BallDetection> Detect(const cv::Mat& bgr, cv::Rect roi = {},
                                      const std::optional<Eigen::Vector2d>& hint_px = std::nullopt);

  // 마지막 Detect의 이진 마스크 (ROI 크기). 색 범위를 맞출 때 확인용
  const cv::Mat& last_mask() const noexcept { return mask_; }
  const BallDetectorConfig& config() const noexcept { return config_; }

 private:
  BallDetectorConfig config_;
  cv::Mat kernel_;
  // 프레임마다 다시 쓰는 버퍼
  cv::Mat hsv_;
  cv::Mat mask_;
  cv::Mat labels_;
  cv::Mat stats_;
  cv::Mat centroids_;
};

}  // namespace twintilt::vision
