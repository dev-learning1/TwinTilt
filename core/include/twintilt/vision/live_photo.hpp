#pragma once

#include <opencv2/core.hpp>
#include <vector>

namespace twintilt::vision {

// 대시보드에 보여 줄 카메라 화면을 만든다: 폭 640 px로 줄여 JPEG로 바꾼다 (원본은 UDP 메시지 하나를 넘을 수 있다).
// run_real과 live_camera가 같이 쓴다. 비어 있거나 만들지 못하면 빈 벡터
std::vector<unsigned char> EncodeLivePhoto(const cv::Mat& frame);

}  // namespace twintilt::vision
