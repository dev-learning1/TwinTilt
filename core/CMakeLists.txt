# C++ 라이브러리 twintilt_core_cpp, Python 모듈 twintilt_core, 단위 시험

find_package(Eigen3 3.3 REQUIRED NO_MODULE)

# 모든 C++ 대상에 같은 경고 옵션을 건다 (CONVENTIONS.md 9.1절: 경고 없이 빌드)
add_library(twintilt_warnings INTERFACE)
target_compile_options(twintilt_warnings INTERFACE -Wall -Wextra -Wpedantic)
if(TWINTILT_WERROR)
  target_compile_options(twintilt_warnings INTERFACE -Werror)
endif()

# 학습(바인딩)과 실제 로봇(run_real)이 함께 쓰는 C++ 본체.
# 거리맵(sim/distance_map.cpp), 관측 계산(obs/obs_builder.cpp)은 여기에 소스를 추가한다.
add_library(twintilt_core_cpp STATIC
  src/version.cpp
)
target_include_directories(twintilt_core_cpp PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(twintilt_core_cpp
  PUBLIC Eigen3::Eigen
  PRIVATE twintilt_warnings
)
target_compile_definitions(twintilt_core_cpp PRIVATE TWINTILT_VERSION="${PROJECT_VERSION}")
# Python 확장 모듈에 정적 링크하므로 PIC로 빌드한다
set_target_properties(twintilt_core_cpp PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(TWINTILT_BUILD_PYTHON)
  set(PYBIND11_FINDPYTHON ON)
  find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG REQUIRED)
  # NO_EXTRAS: LTO·strip을 끈다 (빌드 결과를 예측 가능하게, lto-wrapper 경고 제거)
  pybind11_add_module(twintilt_core NO_EXTRAS bindings/module.cpp)
  target_link_libraries(twintilt_core PRIVATE twintilt_core_cpp twintilt_warnings)
  if(SKBUILD)
    install(TARGETS twintilt_core LIBRARY DESTINATION .)
  endif()
endif()

if(TWINTILT_BUILD_TESTS)
  add_subdirectory(tests)
endif()
