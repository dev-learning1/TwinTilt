#pragma once

#include <opencv2/videoio.hpp>
#include <optional>
#include <string>

namespace twintilt::vision {

// 컬러 카메라 설정 (configs/vision.yaml의 camera). std::nullopt인 항목은 드라이버 값을 건드리지 않는다.
// V4L2 설정은 프로세스가 끝나도 장치에 남으므로, 시험마다 같은 영상을 얻으려면 값을 모두 적는다
struct CameraSettings {
  int width = 848;
  int height = 480;
  std::optional<double> fps;
  // 화이트밸런스 색온도 [K]와 노출 [100 µs 단위, V4L2]. 0이면 자동
  std::optional<int> white_balance_k;
  std::optional<int> exposure;
  std::optional<int> gain;  // 노출이 수동일 때만 의미가 있다
};

// vision.yaml의 camera 절을 읽는다. 절이 없으면 기본값(해상도만 설정). auto는 0으로 읽는다.
// 파일이 없거나 값이 잘못되면 std::runtime_error
CameraSettings LoadCameraSettings(const std::string& vision_yaml);

// 장치를 V4L2로 열어 설정을 적용하고 첫 프레임을 읽어 확인한다.
// 열지 못하거나 컬러 영상이 아니거나 해상도가 다르면 std::runtime_error
cv::VideoCapture OpenCamera(const std::string& device, const CameraSettings& settings = {});

// 장치에 실제로 적용된 값을 한 줄로 (기록용): "848x480 60fps wb 5800K exp 80 gain 64"
std::string DescribeCamera(cv::VideoCapture& camera);

}  // namespace twintilt::vision
