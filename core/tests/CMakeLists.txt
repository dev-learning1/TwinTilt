find_package(GTest REQUIRED)
include(GoogleTest)

add_executable(twintilt_core_tests
  test_version.cpp
  test_path_query.cpp
)
target_include_directories(twintilt_core_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(twintilt_core_tests PRIVATE twintilt_core_cpp twintilt_warnings GTest::gtest_main)
gtest_discover_tests(twintilt_core_tests)
