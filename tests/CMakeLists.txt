# ============================================================================
# YOLOs-CPP Test Suite
# ============================================================================
cmake_minimum_required(VERSION 3.16)
project(yolos_cpp_tests VERSION 1.1.0 LANGUAGES CXX)

# ============================================================================
# C++ Standard
# ============================================================================
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ============================================================================
# Base Path Definitions
# ============================================================================
add_compile_definitions("BASE_PATH=${CMAKE_SOURCE_DIR}/")
add_compile_definitions("BASE_PATH_DETECTION=${CMAKE_SOURCE_DIR}/detection/")
add_compile_definitions("BASE_PATH_CLASSIFICATION=${CMAKE_SOURCE_DIR}/classification/")
add_compile_definitions("BASE_PATH_SEGMENTATION=${CMAKE_SOURCE_DIR}/segmentation/")
add_compile_definitions("BASE_PATH_POSE=${CMAKE_SOURCE_DIR}/pose/")
add_compile_definitions("BASE_PATH_OBB=${CMAKE_SOURCE_DIR}/obb/")
add_compile_definitions("BASE_PATH_YOLOE=${CMAKE_SOURCE_DIR}/yoloe/")
add_compile_definitions("BASE_PATH_API=${CMAKE_SOURCE_DIR}/api/")
add_compile_definitions("BASE_PATH_DEPTH=${CMAKE_SOURCE_DIR}/depth/")
add_compile_definitions("BASE_PATH_SEMANTIC=${CMAKE_SOURCE_DIR}/semantic/")

message(STATUS "Test Base Path: ${CMAKE_SOURCE_DIR}")

# ============================================================================
# ONNX Runtime
# ============================================================================
if(NOT DEFINED ONNXRUNTIME_DIR)
    # Platform-specific search paths
    if(WIN32)
        set(ONNXRUNTIME_SEARCH_PATHS
            "${CMAKE_SOURCE_DIR}/onnxruntime-win-x64-1.20.1"
            "${CMAKE_SOURCE_DIR}/onnxruntime-win-x64-gpu-1.20.1"
            "${CMAKE_SOURCE_DIR}/../onnxruntime-win-x64-1.20.1"
            "${CMAKE_SOURCE_DIR}/../onnxruntime-win-x64-gpu-1.20.1"
        )
    elseif(APPLE)
        set(ONNXRUNTIME_SEARCH_PATHS
            "${CMAKE_SOURCE_DIR}/onnxruntime-osx-arm64-1.20.1"
            "${CMAKE_SOURCE_DIR}/onnxruntime-osx-x86_64-1.20.1"
            "${CMAKE_SOURCE_DIR}/../onnxruntime-osx-arm64-1.20.1"
            "${CMAKE_SOURCE_DIR}/../onnxruntime-osx-x86_64-1.20.1"
        )
    else()
        set(ONNXRUNTIME_SEARCH_PATHS
            "${CMAKE_SOURCE_DIR}/onnxruntime-linux-x64-1.20.1"
            "${CMAKE_SOURCE_DIR}/onnxruntime-linux-x64-gpu-1.20.1"
            "${CMAKE_SOURCE_DIR}/../onnxruntime-linux-x64-1.20.1"
            "${CMAKE_SOURCE_DIR}/../onnxruntime-linux-x64-gpu-1.20.1"
        )
    endif()
    
    foreach(path ${ONNXRUNTIME_SEARCH_PATHS})
        if(EXISTS "${path}/include/onnxruntime_cxx_api.h")
            set(ONNXRUNTIME_DIR "${path}")
            break()
        endif()
    endforeach()
endif()

# The NMS suite (testTask 10) is pure geometry and builds without ONNX Runtime
if(NOT testTask STREQUAL "10" AND
   (NOT ONNXRUNTIME_DIR OR NOT EXISTS "${ONNXRUNTIME_DIR}/include"))
    message(FATAL_ERROR "ONNX Runtime not found. Set -DONNXRUNTIME_DIR=/path/to/onnxruntime")
endif()

message(STATUS "ONNX Runtime: ${ONNXRUNTIME_DIR}")

# ============================================================================
# Dependencies
# ============================================================================
find_package(OpenCV REQUIRED)
message(STATUS "OpenCV: ${OpenCV_VERSION}")

# nlohmann_json
include(FetchContent)
FetchContent_Declare(json 
    URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(json)

# GoogleTest
FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

enable_testing()
include(GoogleTest)

# Threading
find_package(Threads REQUIRED)

# ============================================================================
# Include Directories
# ============================================================================
include_directories(
    "${CMAKE_SOURCE_DIR}/../include"
    "${ONNXRUNTIME_DIR}/include"
)

# ============================================================================
# ONNX Runtime Library
# ============================================================================
if(UNIX AND NOT APPLE)
    set(ONNXRUNTIME_LIB "${ONNXRUNTIME_DIR}/lib/libonnxruntime.so")
elseif(APPLE)
    set(ONNXRUNTIME_LIB "${ONNXRUNTIME_DIR}/lib/libonnxruntime.dylib")
elseif(WIN32)
    set(ONNXRUNTIME_LIB "${ONNXRUNTIME_DIR}/lib/onnxruntime.lib")
endif()

# ============================================================================
# Test Task Selection
# ============================================================================
option(testTask "Specify test task: 0=detection, 1=classification, 2=segmentation, 3=pose, 4=obb, 5=all, 6=yoloe, 7=api, 8=depth, 9=semantic, 10=nms" STRING)
message(STATUS "Selected test task: ${testTask}")

set(detection_path "${CMAKE_SOURCE_DIR}/detection")
set(classification_path "${CMAKE_SOURCE_DIR}/classification")
set(segmentation_path "${CMAKE_SOURCE_DIR}/segmentation")
set(pose_path "${CMAKE_SOURCE_DIR}/pose")
set(obb_path "${CMAKE_SOURCE_DIR}/obb")
set(yoloe_path "${CMAKE_SOURCE_DIR}/yoloe")
set(api_path "${CMAKE_SOURCE_DIR}/api")
set(depth_path "${CMAKE_SOURCE_DIR}/depth")
set(semantic_path "${CMAKE_SOURCE_DIR}/semantic")

set(INFERENCE_EXES)
set(TEST_EXES)

# ============================================================================
# Detection Tests
# ============================================================================
if(testTask STREQUAL "0" OR testTask STREQUAL "5")
    add_executable(inference_detection_cpp 
        ${detection_path}/inference_detection_cpp.cpp)
    add_executable(compare_detection_results
        ${detection_path}/compare_results.cpp
        ${detection_path}/test_letterbox_consistency.cpp)
    
    list(APPEND INFERENCE_EXES inference_detection_cpp)
    list(APPEND TEST_EXES compare_detection_results)
endif()

# ============================================================================
# Classification Tests
# ============================================================================
if(testTask STREQUAL "1" OR testTask STREQUAL "5")
    add_executable(inference_classification_cpp 
        ${classification_path}/inference_classification_cpp.cpp)
    add_executable(compare_classification_results
        ${classification_path}/compare_results.cpp
        ${classification_path}/test_preprocessing.cpp)
    
    list(APPEND INFERENCE_EXES inference_classification_cpp)
    list(APPEND TEST_EXES compare_classification_results)
endif()

# ============================================================================
# Segmentation Tests
# ============================================================================
if(testTask STREQUAL "2" OR testTask STREQUAL "5")
    add_executable(inference_segmentation_cpp 
        ${segmentation_path}/inference_segmentation_cpp.cpp)
    add_executable(compare_segmentation_results 
        ${segmentation_path}/compare_results.cpp)

    list(APPEND INFERENCE_EXES inference_segmentation_cpp)
    list(APPEND TEST_EXES compare_segmentation_results)
endif()

# ============================================================================
# Pose Tests
# ============================================================================
if(testTask STREQUAL "3" OR testTask STREQUAL "5")
    add_executable(inference_pose_cpp 
        ${pose_path}/inference_pose_cpp.cpp)
    add_executable(compare_pose_results 
        ${pose_path}/compare_results.cpp)
    
    list(APPEND INFERENCE_EXES inference_pose_cpp)
    list(APPEND TEST_EXES compare_pose_results)
endif()

# ============================================================================
# OBB Tests
# ============================================================================
if(testTask STREQUAL "4" OR testTask STREQUAL "5")
    add_executable(inference_obb_cpp 
        ${obb_path}/inference_obb_cpp.cpp)
    add_executable(compare_obb_results 
        ${obb_path}/compare_obb_results.cpp)
    
    list(APPEND INFERENCE_EXES inference_obb_cpp)
    list(APPEND TEST_EXES compare_obb_results)
endif()

# ============================================================================
# YOLOE (open-vocabulary segmentation parity vs Ultralytics)
# ============================================================================
if(testTask STREQUAL "5" OR testTask STREQUAL "6")
    add_executable(inference_yoloe_cpp ${yoloe_path}/inference_yoloe_cpp.cpp)
    add_executable(compare_yoloe_results ${yoloe_path}/compare_results.cpp)

    list(APPEND INFERENCE_EXES inference_yoloe_cpp)
    list(APPEND TEST_EXES compare_yoloe_results)
endif()

# ============================================================================
# API Tests (batch inference + in-memory model loading)
# Self-contained: runs against tiny synthetic ONNX models, no weights needed.
# ============================================================================
set(API_TEST_EXES)
if(testTask STREQUAL "5" OR testTask STREQUAL "7")
    add_executable(test_api_batch_and_memory
        ${api_path}/test_batch_and_memory.cpp)

    list(APPEND API_TEST_EXES test_api_batch_and_memory)

    add_executable(test_api_yolov7_confidence
        ${api_path}/test_yolov7_confidence.cpp)
    list(APPEND API_TEST_EXES test_api_yolov7_confidence)

    add_executable(test_api_class_labels
        ${api_path}/test_class_labels.cpp)
    list(APPEND API_TEST_EXES test_api_class_labels)
    add_executable(test_api_names_metadata
        ${api_path}/test_names_metadata.cpp)
    list(APPEND API_TEST_EXES test_api_names_metadata)
    add_executable(test_api_agnostic_nms
        ${api_path}/test_agnostic_nms.cpp)
    list(APPEND API_TEST_EXES test_api_agnostic_nms)

    add_executable(test_api_model_io
        ${api_path}/test_model_io.cpp)

    list(APPEND API_TEST_EXES test_api_model_io)

    add_executable(test_api_device_options
        ${api_path}/test_device_options.cpp)
    list(APPEND API_TEST_EXES test_api_device_options)
endif()

# ============================================================================
# NMS Tests
# Self-contained: no models or ONNX Runtime needed.
# ============================================================================
set(NMS_TEST_EXES)
if(testTask STREQUAL "5" OR testTask STREQUAL "10")
    add_executable(test_nms
        ${CMAKE_SOURCE_DIR}/nms/test_nms.cpp)

    list(APPEND NMS_TEST_EXES test_nms)
endif()

# ============================================================================
# Depth Tests
# ============================================================================
set(DEPTH_TEST_EXES)
if(testTask STREQUAL "5" OR testTask STREQUAL "8")
    add_executable(inference_depth_cpp
        ${depth_path}/inference_depth_cpp.cpp)
    add_executable(compare_depth_results
        ${depth_path}/test_postprocessing.cpp
        ${depth_path}/compare_results.cpp)

    list(APPEND INFERENCE_EXES inference_depth_cpp)
    list(APPEND DEPTH_TEST_EXES compare_depth_results)
endif()

# ============================================================================
# Semantic Segmentation Tests
# ============================================================================
set(SEMANTIC_TEST_EXES)
if(testTask STREQUAL "5" OR testTask STREQUAL "9")
    add_executable(inference_semantic_cpp
        ${semantic_path}/inference_semantic_cpp.cpp)
    add_executable(compare_semantic_results
        ${semantic_path}/test_postprocessing.cpp
        ${semantic_path}/compare_results.cpp)

    list(APPEND INFERENCE_EXES inference_semantic_cpp)
    list(APPEND SEMANTIC_TEST_EXES compare_semantic_results)
endif()

# ============================================================================
# Configure Inference Executables
# ============================================================================
foreach(target ${INFERENCE_EXES})
    message(STATUS "Configuring inference target: ${target}")
    
    target_include_directories(${target} PRIVATE 
        "${CMAKE_SOURCE_DIR}/../include"
        "${ONNXRUNTIME_DIR}/include"
    )
    
    target_link_libraries(${target} PRIVATE
        ${OpenCV_LIBS}
        ${ONNXRUNTIME_LIB}
        nlohmann_json::nlohmann_json
        Threads::Threads
    )
    
    # Set RPATH
    if(UNIX AND NOT APPLE)
        set_target_properties(${target} PROPERTIES
            BUILD_RPATH "${ONNXRUNTIME_DIR}/lib"
            INSTALL_RPATH "${ONNXRUNTIME_DIR}/lib"
        )
    endif()
endforeach()

# ============================================================================
# Configure Test Executables
# ============================================================================
foreach(target ${TEST_EXES})
    message(STATUS "Adding test target: ${target}")
    
    target_link_libraries(${target} PRIVATE
        nlohmann_json::nlohmann_json
        GTest::gtest_main
        ${OpenCV_LIBS}
    )
    
    gtest_discover_tests(${target})
endforeach()

# ============================================================================
# Configure API Test Executables (need ONNX Runtime and OpenCV at link time)
# ============================================================================
foreach(target ${API_TEST_EXES})
    message(STATUS "Adding API test target: ${target}")

    target_include_directories(${target} PRIVATE
        "${CMAKE_SOURCE_DIR}/../include"
        "${ONNXRUNTIME_DIR}/include"
    )

    target_link_libraries(${target} PRIVATE
        ${OpenCV_LIBS}
        ${ONNXRUNTIME_LIB}
        GTest::gtest_main
        Threads::Threads
    )

    if(UNIX AND NOT APPLE)
        set_target_properties(${target} PROPERTIES
            BUILD_RPATH "${ONNXRUNTIME_DIR}/lib"
            INSTALL_RPATH "${ONNXRUNTIME_DIR}/lib"
        )
    elseif(APPLE)
        set_target_properties(${target} PROPERTIES
            BUILD_RPATH "@executable_path;${ONNXRUNTIME_DIR}/lib"
            INSTALL_RPATH "@executable_path;${ONNXRUNTIME_DIR}/lib"
        )
    endif()

    # Loading ONNX Runtime makes test enumeration slower than the 5s default
    gtest_discover_tests(${target} DISCOVERY_TIMEOUT 120)
endforeach()

# ============================================================================
# Configure NMS Test Executables
# ============================================================================
foreach(target ${NMS_TEST_EXES})
    message(STATUS "Adding NMS test target: ${target}")

    # Only the modules nms.hpp uses, not all of OpenCV
    target_link_libraries(${target} PRIVATE
        opencv_core
        opencv_imgproc
        GTest::gtest_main
    )

    gtest_discover_tests(${target})
endforeach()

# ============================================================================
# Configure Depth and Semantic Test Executables (need ONNX Runtime)
# ============================================================================
foreach(target ${DEPTH_TEST_EXES} ${SEMANTIC_TEST_EXES})
    message(STATUS "Adding dense-map test target: ${target}")

    target_include_directories(${target} PRIVATE
        "${CMAKE_SOURCE_DIR}/../include"
        "${ONNXRUNTIME_DIR}/include"
    )

    target_link_libraries(${target} PRIVATE
        ${OpenCV_LIBS}
        ${ONNXRUNTIME_LIB}
        nlohmann_json::nlohmann_json
        GTest::gtest_main
        Threads::Threads
    )

    if(UNIX AND NOT APPLE)
        set_target_properties(${target} PROPERTIES
            BUILD_RPATH "${ONNXRUNTIME_DIR}/lib"
            INSTALL_RPATH "${ONNXRUNTIME_DIR}/lib"
        )
    elseif(APPLE)
        set_target_properties(${target} PROPERTIES
            BUILD_RPATH "@executable_path;${ONNXRUNTIME_DIR}/lib"
            INSTALL_RPATH "@executable_path;${ONNXRUNTIME_DIR}/lib"
        )
    endif()

    # Loading ONNX Runtime makes test enumeration slower than the 5s default
    gtest_discover_tests(${target} DISCOVERY_TIMEOUT 120)
endforeach()

# ============================================================================
# Summary
# ============================================================================
message(STATUS "")
message(STATUS "=== Test Suite Configuration ===")
message(STATUS "  Inference executables: ${INFERENCE_EXES}")
message(STATUS "  Test executables: ${TEST_EXES}")
message(STATUS "  API test executables: ${API_TEST_EXES}")
message(STATUS "  NMS test executables: ${NMS_TEST_EXES}")
message(STATUS "  Depth test executables: ${DEPTH_TEST_EXES}")
message(STATUS "  Semantic test executables: ${SEMANTIC_TEST_EXES}")
message(STATUS "")
