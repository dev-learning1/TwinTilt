// Python 모듈 twintilt_core (CONVENTIONS.md 1.4절: 바인딩 코드는 core/bindings/에만 둔다)
#include <pybind11/pybind11.h>

#include "twintilt/version.hpp"

namespace py = pybind11;

PYBIND11_MODULE(twintilt_core, m) {
  m.doc() = "TwinTilt C++ 코어 바인딩 (거리맵, 관측 계산)";
  m.attr("__version__") = twintilt::CoreVersion();
}
