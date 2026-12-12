#pragma once

#include <cmath>
#include <stdexcept>
#include <string>

namespace twintilt {

// 유한한 양수인지 확인한다
inline bool IsPositiveFinite(double value) noexcept { return std::isfinite(value) && value > 0.0; }

// 설정값 검사: 유한한 양수가 아니면 std::invalid_argument를 던진다 (초기화 때만 부른다)
inline void RequirePositiveFinite(const std::string& name, double value) {
  if (!IsPositiveFinite(value)) {
    throw std::invalid_argument(name + "는 유한한 양수여야 합니다: " + std::to_string(value));
  }
}

}  // namespace twintilt
