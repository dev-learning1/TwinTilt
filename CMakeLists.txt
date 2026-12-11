# TwinTilt 루트 CMake (CONVENTIONS.md 1.4절, 2절)
#   cmake -S . -B build && cmake --build build -j && ctest --test-dir build
# Python 모듈 twintilt_core는 `pip install -e .`(scikit-build-core)로도 빌드된다.
cmake_minimum_required(VERSION 3.22)
project(twintilt VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "빌드 종류" FORCE)
endif()

# pip 설치(SKBUILD)에서는 C++ 시험을 빌드하지 않는다
if(SKBUILD)
  set(_twintilt_tests_default OFF)
else()
  set(_twintilt_tests_default ON)
endif()
option(TWINTILT_BUILD_TESTS "GoogleTest 단위 시험 빌드" ${_twintilt_tests_default})
option(TWINTILT_BUILD_PYTHON "pybind11 모듈 twintilt_core 빌드" ON)
option(TWINTILT_WERROR "경고를 오류로 처리 (CI용)" OFF)

if(TWINTILT_BUILD_TESTS)
  enable_testing()  # 루트에서 켜야 build/에서 ctest가 시험을 찾는다
endif()

add_subdirectory(core)
