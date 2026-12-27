find_package(GTest REQUIRED)
include(GoogleTest)

add_executable(twintilt_core_tests
  test_version.cpp
  test_path_query.cpp
  test_obs_builder.cpp
  test_distance_map.cpp
  test_tilt_action.cpp
  test_ik_controller.cpp
  test_safety.cpp
  test_ball_kalman.cpp
  test_imu_tilt.cpp
  test_imu_serial.cpp
  test_tilt_profile.cpp
  test_pid_path.cpp
  test_csv_log.cpp
  test_pinhole_board_projection.cpp
  test_episode_judge.cpp
  test_torque_guard.cpp
  test_live_message.cpp
)
target_link_libraries(twintilt_core_tests PRIVATE twintilt_core_cpp twintilt_warnings GTest::gtest_main)
gtest_discover_tests(twintilt_core_tests)

# operator new를 바꿔 할당 횟수를 세므로 따로 빌드한다
add_executable(twintilt_alloc_tests test_distance_map_alloc.cpp)
target_link_libraries(twintilt_alloc_tests PRIVATE twintilt_core_cpp twintilt_warnings GTest::gtest_main)
gtest_discover_tests(twintilt_alloc_tests)

# OpenCV가 필요한 영상 처리 시험
if(TWINTILT_BUILD_VISION)
  # calib3d는 OpenCV와 투영 규약이 같은지 확인하는 시험에만 쓴다
  find_package(OpenCV 4 REQUIRED COMPONENTS calib3d)
  add_executable(twintilt_vision_tests
    test_ball_detector.cpp
    test_ball_tracker.cpp
    test_pinhole_board_projection_cv.cpp
  )
  target_link_libraries(twintilt_vision_tests
    PRIVATE twintilt_vision opencv_calib3d twintilt_warnings GTest::gtest_main)
  gtest_discover_tests(twintilt_vision_tests)
endif()

# 실제 로봇 설정 읽기 시험
if(TARGET twintilt_real_config)
  add_executable(twintilt_real_config_tests test_real_config.cpp test_maze_file.cpp)
  target_link_libraries(twintilt_real_config_tests
    PRIVATE twintilt_real_config twintilt_warnings GTest::gtest_main)
  target_compile_definitions(twintilt_real_config_tests
    PRIVATE TWINTILT_REAL_YAML="${PROJECT_SOURCE_DIR}/configs/real.yaml"
            TWINTILT_REAL_MAZE_YAML="${PROJECT_SOURCE_DIR}/configs/mazes/real.yaml")
  gtest_discover_tests(twintilt_real_config_tests)
endif()

# ArUco 판 자세 시험
if(TWINTILT_BUILD_BOARD_POSE)
  # imgcodecs와 yaml-cpp는 저장해 둔 MuJoCo 영상과 정답 자세를 읽는 데 쓴다
  find_package(OpenCV 4 REQUIRED COMPONENTS imgcodecs)
  add_executable(twintilt_board_pose_tests test_board_pose.cpp test_camera_calibration.cpp test_board_tilt.cpp test_camera_settings.cpp test_vision_config.cpp test_frame_recorder.cpp test_live_photo.cpp)
  target_link_libraries(twintilt_board_pose_tests
    PRIVATE twintilt_board_pose opencv_imgproc opencv_imgcodecs opencv_videoio yaml-cpp twintilt_warnings GTest::gtest_main)
  target_compile_definitions(twintilt_board_pose_tests
    PRIVATE TWINTILT_BOARD_MARKERS_YAML="${PROJECT_SOURCE_DIR}/configs/board_markers.yaml"
            TWINTILT_VISION_YAML="${PROJECT_SOURCE_DIR}/configs/vision.yaml"
            TWINTILT_REAL_MAZE_YAML="${PROJECT_SOURCE_DIR}/configs/mazes/real.yaml"
            TWINTILT_BOARD_POSE_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data/board_pose")
  gtest_discover_tests(twintilt_board_pose_tests)
endif()

# 실물 영상으로 공 추적 경로 전체(판 자세 → 투영 → BallTracker)를 확인한다
if(TWINTILT_BUILD_BOARD_POSE AND TWINTILT_BUILD_VISION)
  add_executable(twintilt_ball_real_tests test_ball_real.cpp)
  target_link_libraries(twintilt_ball_real_tests
    PRIVATE twintilt_vision twintilt_board_pose opencv_imgcodecs yaml-cpp twintilt_warnings GTest::gtest_main)
  target_compile_definitions(twintilt_ball_real_tests
    PRIVATE TWINTILT_BOARD_MARKERS_YAML="${PROJECT_SOURCE_DIR}/configs/board_markers.yaml"
            TWINTILT_REAL_MAZE_YAML="${PROJECT_SOURCE_DIR}/configs/mazes/real.yaml"
            TWINTILT_BALL_REAL_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data/ball_real")
  gtest_discover_tests(twintilt_ball_real_tests)
endif()

# ONNX 정책 실행 시험 (ONNX Runtime 필요)
if(TWINTILT_BUILD_POLICY)
  add_executable(twintilt_policy_tests test_onnx_policy.cpp)
  target_link_libraries(twintilt_policy_tests
    PRIVATE twintilt_policy twintilt_warnings GTest::gtest_main)
  target_compile_definitions(twintilt_policy_tests
    PRIVATE TWINTILT_POLICY_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data/policy")
  gtest_discover_tests(twintilt_policy_tests)
endif()
