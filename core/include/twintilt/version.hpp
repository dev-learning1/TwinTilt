#pragma once

namespace twintilt {

// C++ 라이브러리 버전 문자열 (루트 CMakeLists.txt의 project VERSION). ENV_VERSION과는 다르다.
const char* CoreVersion();

// 환경 버전 (CONVENTIONS.md 7.4절). twintilt/envs/__init__.py의 ENV_VERSION과 같게 둔다
// (tests/test_export_onnx.py가 확인). run_real은 ONNX 정책의 ENV_VERSION이 이 값과 다르면 거부한다
inline constexpr int kEnvVersion = 2;

}  // namespace twintilt
