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
