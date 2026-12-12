find_package(GTest REQUIRED)
include(GoogleTest)

add_executable(twintilt_core_tests
  test_version.cpp
  test_path_query.cpp
  test_obs_builder.cpp
  test_distance_map.cpp
)
target_link_libraries(twintilt_core_tests PRIVATE twintilt_core_cpp twintilt_warnings GTest::gtest_main)
gtest_discover_tests(twintilt_core_tests)
