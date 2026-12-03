# Benchmark harness, official CPU AprilTag baseline runner, and Metal GPU benchmark runner.
# Designed to be included via add_subdirectory(benchmarks) from the top-level CMakeLists.txt
# after third_party/apriltag, tests, and (optionally) gpu_apriltags have been added.

add_library(apriltag_bench_common INTERFACE)

target_include_directories(apriltag_bench_common INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(apriltag_bench_common INTERFACE
    apriltag_test_harness
)

target_compile_features(apriltag_bench_common INTERFACE cxx_std_17)

add_executable(bench_cpu_apriltag
    bench_cpu_apriltag.cpp
)

target_link_libraries(bench_cpu_apriltag PRIVATE
    apriltag_bench_common
    apriltag
)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(bench_cpu_apriltag PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(TARGET gpu_apriltags)
    add_executable(bench_gpu_apriltag
        bench_gpu_apriltag.cpp
    )
    target_compile_features(bench_gpu_apriltag PRIVATE cxx_std_20)
    target_link_libraries(bench_gpu_apriltag PRIVATE
        gpu_apriltags
        apriltag_bench_common
        apriltag
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(bench_gpu_apriltag PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endif()
