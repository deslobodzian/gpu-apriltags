cmake_minimum_required(VERSION 3.20)
project(gpu_apriltags LANGUAGES C CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

if(NOT APPLE)
  message(FATAL_ERROR "gpu-apriltags requires Apple macOS with Metal.framework")
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(GPU_APRILTAGS_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(GPU_APRILTAGS_EMBED_HEADER "${GPU_APRILTAGS_GEN_DIR}/embedded_shaders.hpp")

file(GLOB GPU_APRILTAGS_METAL_SHADERS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.metal")

add_custom_command(
  OUTPUT "${GPU_APRILTAGS_EMBED_HEADER}"
  COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/scripts/embed_shaders.py"
          --root "${CMAKE_CURRENT_SOURCE_DIR}"
          --out "${GPU_APRILTAGS_EMBED_HEADER}"
          --allow-missing
  DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/embed_shaders.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/gpu_apriltags/gpu_types.h"
    ${GPU_APRILTAGS_METAL_SHADERS}
  COMMENT "Embedding Metal shaders into ${GPU_APRILTAGS_EMBED_HEADER}"
)

add_library(gpu_apriltags STATIC
  src/tag_families.cpp
  src/pose_estimator.cpp
  src/metal_context.mm
  src/gpu_workspace.mm
  src/detector_metal.mm
  "${GPU_APRILTAGS_EMBED_HEADER}"
)

target_include_directories(gpu_apriltags
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${GPU_APRILTAGS_GEN_DIR}"
)

target_compile_options(gpu_apriltags PRIVATE
  -Wall -Wextra -Wpedantic
  $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>
)

target_link_libraries(gpu_apriltags PUBLIC
  "-framework Metal"
  "-framework Foundation"
)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/basic_detect.cpp")
  add_executable(basic_detect examples/basic_detect.cpp)
  target_compile_options(basic_detect PRIVATE -Wall -Wextra -Wpedantic)
  target_link_libraries(basic_detect PRIVATE gpu_apriltags)
endif()

option(GPU_APRILTAGS_BUILD_TESTS "Build test suite" ON)
option(GPU_APRILTAGS_BUILD_BENCHMARKS "Build benchmark suite" ON)

if((GPU_APRILTAGS_BUILD_TESTS OR GPU_APRILTAGS_BUILD_BENCHMARKS)
   AND NOT TARGET apriltag
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/apriltag/CMakeLists.txt")
  set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
  set(BUILD_SHARED_LIBS OFF)
  set(BUILD_EXAMPLES OFF)
  set(BUILD_PYTHON_WRAPPER OFF)
  set(BUILD_TESTING OFF)
  add_subdirectory(third_party/apriltag EXCLUDE_FROM_ALL)
endif()

if(GPU_APRILTAGS_BUILD_TESTS)
  enable_testing()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt" AND TARGET apriltag)
    add_subdirectory(tests)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_pose_estimator.cpp")
    add_executable(test_pose_estimator tests/test_pose_estimator.cpp)
    target_compile_features(test_pose_estimator PRIVATE cxx_std_20)
    target_compile_options(test_pose_estimator PRIVATE -Wall -Wextra -Wpedantic)
    target_link_libraries(test_pose_estimator PRIVATE gpu_apriltags)
    add_test(NAME test_pose_estimator COMMAND test_pose_estimator)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_realworld.cpp")
    add_executable(test_realworld tests/test_realworld.cpp)
    target_compile_features(test_realworld PRIVATE cxx_std_20)
    target_compile_definitions(test_realworld PRIVATE REALWORLD_WITH_POSE)
    target_include_directories(test_realworld PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
    target_compile_options(test_realworld PRIVATE -Wall -Wextra -Wpedantic)
    target_link_libraries(test_realworld PRIVATE gpu_apriltags)
    add_test(NAME test_realworld COMMAND test_realworld)
  endif()
endif()

if(GPU_APRILTAGS_BUILD_BENCHMARKS)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/CMakeLists.txt" AND TARGET apriltag AND TARGET apriltag_test_harness)
    add_subdirectory(benchmarks)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/bench_realworld.cpp")
    add_executable(bench_realworld benchmarks/bench_realworld.cpp)
    target_compile_features(bench_realworld PRIVATE cxx_std_20)
    target_compile_definitions(bench_realworld PRIVATE REALWORLD_WITH_POSE)
    target_include_directories(bench_realworld PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
    target_compile_options(bench_realworld PRIVATE -Wall -Wextra -Wpedantic)
    target_link_libraries(bench_realworld PRIVATE gpu_apriltags)
  endif()
endif()
