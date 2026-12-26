# C++ 실행 파일. calib는 카메라를 열고 창을 띄우므로 OpenCV의 videoio·highgui가 필요하다
find_package(OpenCV 4 QUIET COMPONENTS videoio highgui imgcodecs)
if(NOT OpenCV_FOUND)
  message(STATUS "calib를 빌드하지 않습니다 (OpenCV videoio·highgui·imgcodecs 필요)")
  return()
endif()

add_executable(calib calib.cpp)
target_link_libraries(calib
  PRIVATE twintilt_vision twintilt_board_pose yaml-cpp
          opencv_videoio opencv_highgui opencv_imgcodecs opencv_imgproc twintilt_warnings
)

# ball_replay: 저장한 영상(시뮬레이션 등)을 run_real과 같은 경로로 처리해 정답과 비교한다
add_executable(ball_replay ball_replay/main.cpp)
target_link_libraries(ball_replay PRIVATE twintilt_vision twintilt_board_pose yaml-cpp opencv_imgcodecs twintilt_warnings)

# live_camera: 카메라 화면만 대시보드의 라이브 트윈으로 보낸다 (로봇에 연결하지 않음). plate_ctl session이 켜고 끈다
add_executable(live_camera live_camera/main.cpp)
target_include_directories(live_camera PRIVATE tilt_speed)
target_link_libraries(live_camera PRIVATE twintilt_core_cpp twintilt_board_pose opencv_videoio twintilt_warnings)

# tilt_speed: 판 기울기 속도 시험 (12.23 ServoJ 시험). Fairino C++ SDK가 있어야 빌드한다.
# -DFAIRINO_SDK_DIR=<폴더>로 넘긴다 (include/robot.h와 lib/libfairino.so.<버전>이 있는 폴더).
# SDK는 리포에 넣지 않는다. 공식 ROS 2 드라이버(frcobot_ros2)의 fairino_hardware_*/libfairino를 쓰면 된다.
set(FAIRINO_SDK_DIR "" CACHE PATH "Fairino C++ SDK 폴더 (include/, lib/)")
if(FAIRINO_SDK_DIR AND EXISTS "${FAIRINO_SDK_DIR}/include/robot.h")
  # 받은 libfairino.so·.so.2가 링크가 아니라 텍스트 파일인 경우가 있어 실제 파일(.so.x.y.z)을 직접 링크한다
  file(GLOB _fairino_lib "${FAIRINO_SDK_DIR}/lib/libfairino.so.*.*.*")
  if(_fairino_lib)
    list(GET _fairino_lib 0 _fairino_lib)
    add_executable(tilt_speed tilt_speed/main.cpp)
    target_include_directories(tilt_speed PRIVATE tilt_speed)
    target_include_directories(tilt_speed SYSTEM PRIVATE "${FAIRINO_SDK_DIR}/include")
    target_link_libraries(tilt_speed
      PRIVATE twintilt_core_cpp twintilt_board_pose twintilt_real_config yaml-cpp opencv_videoio opencv_imgproc
              twintilt_warnings "${_fairino_lib}" pthread
    )
    get_filename_component(_fairino_lib_dir "${_fairino_lib}" DIRECTORY)
    set_target_properties(tilt_speed PROPERTIES BUILD_RPATH "${_fairino_lib_dir}")

    # plate_ctl: 판을 쥐고 들고 내려놓는 도구. 두 팔 높이가 받침 높이일 때만 그리퍼를 연다 (코드로 강제)
    add_executable(plate_ctl plate_ctl/main.cpp)
    target_include_directories(plate_ctl PRIVATE tilt_speed)
    target_include_directories(plate_ctl SYSTEM PRIVATE "${FAIRINO_SDK_DIR}/include")
    target_link_libraries(plate_ctl PRIVATE twintilt_core_cpp twintilt_real_config yaml-cpp twintilt_warnings "${_fairino_lib}" pthread)
    set_target_properties(plate_ctl PROPERTIES BUILD_RPATH "${_fairino_lib_dir}")
    add_dependencies(plate_ctl live_camera)

    # live_reader: 두 팔의 상태를 읽어 대시보드의 라이브 트윈으로 보낸다 (움직이는 명령 없음)
    add_executable(live_reader live_reader/main.cpp)
    target_include_directories(live_reader PRIVATE tilt_speed)
    target_include_directories(live_reader SYSTEM PRIVATE "${FAIRINO_SDK_DIR}/include")
    target_link_libraries(live_reader PRIVATE twintilt_core_cpp twintilt_real_config yaml-cpp twintilt_warnings "${_fairino_lib}" pthread)
    set_target_properties(live_reader PROPERTIES BUILD_RPATH "${_fairino_lib_dir}")

    # run_real: 정책(ONNX)으로 실제 미로판을 기울인다 (기능 18). ONNX Runtime이 있어야 빌드한다
    if(TARGET twintilt_policy)
      add_executable(run_real run_real.cpp)
      target_include_directories(run_real PRIVATE tilt_speed)
      target_include_directories(run_real SYSTEM PRIVATE "${FAIRINO_SDK_DIR}/include")
      target_link_libraries(run_real
        PRIVATE twintilt_core_cpp twintilt_board_pose twintilt_real_config twintilt_policy yaml-cpp opencv_videoio opencv_imgproc
                twintilt_warnings "${_fairino_lib}" pthread
      )
      get_filename_component(_ort_lib_dir "${ONNXRUNTIME_LIBRARY}" DIRECTORY)
      set_target_properties(run_real PROPERTIES BUILD_RPATH "${_fairino_lib_dir};${_ort_lib_dir}")
    else()
      message(STATUS "run_real을 빌드하지 않습니다 (ONNX Runtime 필요: -DONNXRUNTIME_DIR=<경로>)")
    endif()
  else()
    message(STATUS "tilt_speed를 빌드하지 않습니다 (${FAIRINO_SDK_DIR}/lib/libfairino.so.x.y.z 없음)")
  endif()
else()
  message(STATUS "tilt_speed를 빌드하지 않습니다 (-DFAIRINO_SDK_DIR 필요)")
endif()
