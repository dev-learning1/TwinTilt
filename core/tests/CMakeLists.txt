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
)
target_link_libraries(twintilt_core_tests PRIVATE twintilt_core_cpp twintilt_warnings GTest::gtest_main)
gtest_discover_tests(twintilt_core_tests)

# operator new를 바꿔 할당 횟수를 세므로 따로 빌드한다
add_executable(twintilt_alloc_tests test_distance_map_alloc.cpp)
target_link_libraries(twintilt_alloc_tests PRIVATE twintilt_core_cpp twintilt_warnings GTest::gtest_main)
gtest_discover_tests(twintilt_alloc_tests)
