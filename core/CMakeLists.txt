# C++ 라이브러리 twintilt_core_cpp, Python 모듈 twintilt_core, 단위 시험

find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(Threads REQUIRED)

# 모든 C++ 대상에 같은 경고 옵션을 건다 (CONVENTIONS.md 9.1절: 경고 없이 빌드)
add_library(twintilt_warnings INTERFACE)
target_compile_options(twintilt_warnings INTERFACE -Wall -Wextra -Wpedantic)
if(TWINTILT_WERROR)
  target_compile_options(twintilt_warnings INTERFACE -Werror)
endif()

# 학습(바인딩)과 실제 로봇(run_real)이 함께 쓰는 C++ 본체.
# 거리맵(sim/distance_map.cpp), 관측 계산(obs/obs_builder.cpp), 행동 변환(control/tilt_action.cpp),
# IK 제어기(control/ik_controller.cpp), 안전 기능(control/safety.cpp), 공 위치 칼만 필터(vision/ball_kalman.cpp),
# 판 자세 → 픽셀·판 좌표 변환(vision/pinhole_board_projection.cpp),
# 기울기 시험 프로필(control/tilt_profile.cpp), PID 기준선(control/pid_path.cpp), CSV 기록기(io/csv_log.cpp),
# OpenCR IMU 줄 파싱·판 기울기 상보 필터(sensing/imu_tilt.cpp)와 시리얼 읽기(sensing/imu_serial.cpp),
# 실제 로봇 에피소드 판정(real/episode_judge.cpp)과 관절 토크 한계(real/torque_guard.cpp),
# 대시보드의 라이브 트윈으로 보내는 신호(real/live_message.cpp)
add_library(twintilt_core_cpp STATIC
  src/version.cpp
  src/obs/obs_builder.cpp
  src/sim/distance_map.cpp
  src/control/tilt_action.cpp
  src/control/ik_controller.cpp
  src/control/safety.cpp
  src/control/tilt_profile.cpp
  src/control/pid_path.cpp
  src/io/csv_log.cpp
  src/sensing/imu_tilt.cpp
  src/sensing/imu_serial.cpp
  src/vision/ball_kalman.cpp
  src/vision/pinhole_board_projection.cpp
  src/real/episode_judge.cpp
  src/real/torque_guard.cpp
  src/real/live_message.cpp
)
target_include_directories(twintilt_core_cpp PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(twintilt_core_cpp
  PUBLIC Eigen3::Eigen Threads::Threads
  PRIVATE twintilt_warnings
)
target_compile_definitions(twintilt_core_cpp PRIVATE TWINTILT_VERSION="${PROJECT_VERSION}")
# Python 확장 모듈에 정적 링크하므로 PIC로 빌드한다
set_target_properties(twintilt_core_cpp PROPERTIES POSITION_INDEPENDENT_CODE ON)

# 카메라 영상 처리(공 검출). OpenCV가 필요하고 실제 로봇에서만 쓰므로 Python 모듈과 따로 빌드한다
find_package(OpenCV 4 QUIET COMPONENTS core imgproc)
option(TWINTILT_BUILD_VISION "OpenCV 영상 처리 라이브러리 twintilt_vision 빌드" ${OpenCV_FOUND})
if(TWINTILT_BUILD_VISION)
  find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc)
  add_library(twintilt_vision STATIC
    src/vision/ball_detector.cpp
    src/vision/ball_tracker.cpp
  )
  target_include_directories(twintilt_vision PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(twintilt_vision
    PUBLIC twintilt_core_cpp opencv_core opencv_imgproc
    PRIVATE twintilt_warnings
  )
endif()

# ArUco 판 자세 추정. OpenCV의 aruco(contrib)와 yaml-cpp가 필요하다
find_package(OpenCV 4 QUIET COMPONENTS core imgproc calib3d aruco videoio imgcodecs)
set(_board_pose_default ${OpenCV_FOUND})
find_package(yaml-cpp QUIET)
if(NOT yaml-cpp_FOUND OR NOT TWINTILT_BUILD_VISION)
  set(_board_pose_default OFF)
endif()

# 실제 로봇 설정(configs/real.yaml)과 미로 파일(configs/mazes/*.yaml) 읽기. 로봇에 붙는 실행 파일(tilt_speed, run_real)이 쓴다
if(yaml-cpp_FOUND)
  add_library(twintilt_real_config STATIC src/io/real_config.cpp src/io/maze_file.cpp)
  target_include_directories(twintilt_real_config PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(twintilt_real_config PUBLIC twintilt_core_cpp PRIVATE yaml-cpp twintilt_warnings)
endif()
option(TWINTILT_BUILD_BOARD_POSE "ArUco 판 자세 라이브러리 twintilt_board_pose 빌드" ${_board_pose_default})
if(NOT TWINTILT_BUILD_BOARD_POSE)
  message(STATUS "twintilt_board_pose를 빌드하지 않습니다 (OpenCV aruco(libopencv-contrib-dev)와 libyaml-cpp-dev 필요)")
endif()
if(TWINTILT_BUILD_BOARD_POSE)
  # BoardTiltCamera가 같은 프레임으로 공도 추적하므로 twintilt_vision(BallTracker)이 필요하다
  if(NOT TWINTILT_BUILD_VISION)
    message(FATAL_ERROR "TWINTILT_BUILD_BOARD_POSE에는 TWINTILT_BUILD_VISION이 필요합니다")
  endif()
  find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc calib3d aruco videoio imgcodecs)
  find_package(yaml-cpp REQUIRED)
  add_library(twintilt_board_pose STATIC
    src/vision/board_pose.cpp
    src/vision/board_tilt_camera.cpp
    src/vision/camera_calibration.cpp
    src/vision/camera_settings.cpp
    src/vision/vision_config.cpp
    src/vision/frame_recorder.cpp
    src/vision/live_photo.cpp
  )
  target_include_directories(twintilt_board_pose PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(twintilt_board_pose
    PUBLIC twintilt_core_cpp twintilt_vision opencv_core opencv_aruco opencv_videoio
    PRIVATE opencv_imgproc opencv_imgcodecs opencv_calib3d yaml-cpp twintilt_warnings
  )
endif()


# ONNX 정책 실행 (기능 18, run_real). ONNX Runtime C++ 배포판이 필요하다: 공식 빌드
# (github.com/microsoft/onnxruntime/releases, onnxruntime-linux-x64-<버전>.tgz)를 받아 풀고
# -DONNXRUNTIME_DIR=<폴더>로 넘긴다. 주지 않으면 리포의 third_party/onnxruntime-*를 찾는다.
# (배포판에 든 onnxruntimeConfig.cmake는 lib64 경로를 가리켜 맞지 않으므로 직접 찾는다)
set(ONNXRUNTIME_DIR "" CACHE PATH "ONNX Runtime C++ 배포판 폴더 (include/, lib/)")
if(NOT ONNXRUNTIME_DIR)
  file(GLOB _ort_dirs "${PROJECT_SOURCE_DIR}/third_party/onnxruntime-*")
  if(_ort_dirs)
    list(SORT _ort_dirs)
    list(GET _ort_dirs -1 _ort_dir)
    set(ONNXRUNTIME_DIR "${_ort_dir}" CACHE PATH "ONNX Runtime C++ 배포판 폴더 (include/, lib/)" FORCE)
  endif()
endif()
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
  PATHS "${ONNXRUNTIME_DIR}/include" NO_DEFAULT_PATH)
find_library(ONNXRUNTIME_LIBRARY onnxruntime PATHS "${ONNXRUNTIME_DIR}/lib" NO_DEFAULT_PATH)
if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIBRARY)
  set(_policy_default ON)
else()
  set(_policy_default OFF)
endif()
option(TWINTILT_BUILD_POLICY "ONNX 정책 실행 라이브러리 twintilt_policy 빌드" ${_policy_default})
if(NOT TWINTILT_BUILD_POLICY)
  message(STATUS "twintilt_policy를 빌드하지 않습니다 (ONNX Runtime 필요: -DONNXRUNTIME_DIR=<경로>)")
endif()
if(TWINTILT_BUILD_POLICY)
  if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIBRARY)
    message(FATAL_ERROR "ONNX Runtime을 찾지 못했습니다: ONNXRUNTIME_DIR=${ONNXRUNTIME_DIR}")
  endif()
  message(STATUS "ONNX Runtime: ${ONNXRUNTIME_LIBRARY}")
  add_library(twintilt_onnxruntime SHARED IMPORTED)
  set_target_properties(twintilt_onnxruntime PROPERTIES
    IMPORTED_LOCATION "${ONNXRUNTIME_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${ONNXRUNTIME_INCLUDE_DIR}")
  add_library(twintilt_policy STATIC src/policy/onnx_policy.cpp)
  target_include_directories(twintilt_policy PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(twintilt_policy
    PUBLIC twintilt_core_cpp
    PRIVATE twintilt_onnxruntime twintilt_warnings
  )
endif()

# 실행 파일: calib (카메라 보정 도구), tilt_speed·plate_ctl·run_real (실제 로봇). run_real이 twintilt_policy를 쓰므로 그 뒤에 둔다
if(TWINTILT_BUILD_VISION AND TWINTILT_BUILD_BOARD_POSE)
  add_subdirectory(apps)
endif()

if(TWINTILT_BUILD_PYTHON)
  # Python 3.10 고정 (ROS 2 Humble과 같은 버전). venv를 활성화했으면 venv의 Python을 먼저 찾는다
  set(PYBIND11_FINDPYTHON ON)
  find_package(Python 3.10...<3.11 REQUIRED COMPONENTS Interpreter Development.Module)
  # pybind11은 apt가 아니라 venv에 설치한 것을 쓴다 (pip install -e ".[dev]").
  # pip 빌드(SKBUILD)에서는 scikit-build-core가 빌드용 pybind11 경로를 이미 넘겨준다
  if(NOT SKBUILD)
    execute_process(
      COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
      OUTPUT_VARIABLE _pybind11_cmakedir
      OUTPUT_STRIP_TRAILING_WHITESPACE
      RESULT_VARIABLE _pybind11_found)
    if(NOT _pybind11_found EQUAL 0)
      message(FATAL_ERROR
        "${Python_EXECUTABLE}에 pybind11이 없습니다. venv를 활성화하고 pip install -e \".[dev]\"를 먼저 실행하세요")
    endif()
    set(pybind11_DIR "${_pybind11_cmakedir}")
  endif()
  find_package(pybind11 3.1 CONFIG REQUIRED)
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
