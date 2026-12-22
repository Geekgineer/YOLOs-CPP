cmake_minimum_required(VERSION 3.10)
project(yolo_ort_examples)

# Find required packages
find_package(OpenCV REQUIRED)
# Standalone builds get the library target from the parent directory
if(NOT TARGET yolos::yolos)
    add_subdirectory(.. "${CMAKE_CURRENT_BINARY_DIR}/yolos")
endif()

# ============================================================================
# IMAGE EXAMPLES
# ============================================================================
add_executable(example_image_det example_image_det.cpp)
add_executable(example_image_seg example_image_seg.cpp)
add_executable(example_image_obb example_image_obb.cpp)
add_executable(example_image_class example_image_class.cpp)
add_executable(example_image_pose example_image_pose.cpp)
add_executable(example_image_depth example_image_depth.cpp)
add_executable(example_image_semantic example_image_semantic.cpp)
# ============================================================================
# VIDEO EXAMPLES
# ============================================================================
add_executable(example_video_det example_video_det.cpp)
add_executable(example_video_seg example_video_seg.cpp)
add_executable(example_video_obb example_video_obb.cpp)
add_executable(example_video_class example_video_class.cpp)
add_executable(example_video_pose example_video_pose.cpp)
add_executable(example_video_depth example_video_depth.cpp)
add_executable(example_video_semantic example_video_semantic.cpp)
# ============================================================================
# CAMERA EXAMPLES
# ============================================================================
add_executable(example_camera_det example_camera_det.cpp)
add_executable(example_camera_seg example_camera_seg.cpp)
add_executable(example_camera_obb example_camera_obb.cpp)
add_executable(example_camera_class example_camera_class.cpp)
add_executable(example_camera_pose example_camera_pose.cpp)
add_executable(example_camera_depth example_camera_depth.cpp)
add_executable(example_camera_semantic example_camera_semantic.cpp)

# ============================================================================
# ============================================================================
set(ALL_EXAMPLES
    example_image_det example_image_seg example_image_obb example_image_class example_image_pose example_image_depth example_image_semantic
    example_video_det example_video_seg example_video_obb example_video_class example_video_pose example_video_depth example_video_semantic
    example_camera_det example_camera_seg example_camera_obb example_camera_class example_camera_pose example_camera_depth example_camera_semantic
)

foreach(example ${ALL_EXAMPLES})
    target_link_libraries(${example} yolos::yolos ${OpenCV_LIBS})
endforeach()
