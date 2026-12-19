#pragma once

#include <chrono>

namespace twintilt {

// 이 프로세스 안에서 같은 기준으로 시각을 비교할 때 쓰는 단조 시계 [s]. 벽시계가 바뀌어도 거꾸로 가지 않는다
inline double MonotonicSec() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace twintilt
