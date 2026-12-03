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
  target_link_libraries(basic_detect PRIVATE gpu_apriltags)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt")
  option(GPU_APRILTAGS_BUILD_TESTS "Build test suite" ON)
  if(GPU_APRILTAGS_BUILD_TESTS)
    add_subdirectory(tests)
  endif()
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/CMakeLists.txt")
  option(GPU_APRILTAGS_BUILD_BENCHMARKS "Build benchmark suite" ON)
  if(GPU_APRILTAGS_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
  endif()
endif()
