# Synthetic scene generator, ground-truth metrics, CPU reference & GPU verification tests.
# Designed to be included via add_subdirectory(tests) from the top-level CMakeLists.txt
# after third_party/apriltag (and optionally gpu_apriltags) have been added.

add_library(apriltag_test_harness STATIC
    scene_generator.cpp
)

target_include_directories(apriltag_test_harness PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(apriltag_test_harness PUBLIC
    apriltag
)

target_compile_features(apriltag_test_harness PUBLIC cxx_std_17)

add_executable(test_cpu_reference
    test_cpu_reference.cpp
)

target_link_libraries(test_cpu_reference PRIVATE
    apriltag_test_harness
    apriltag
)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(apriltag_test_harness PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(test_cpu_reference PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_test(NAME test_cpu_reference COMMAND test_cpu_reference)

if(TARGET gpu_apriltags)
    add_executable(test_gpu_apriltag
        test_gpu_apriltag.cpp
    )
    target_compile_features(test_gpu_apriltag PRIVATE cxx_std_20)
    target_link_libraries(test_gpu_apriltag PRIVATE
        gpu_apriltags
        apriltag_test_harness
        apriltag
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(test_gpu_apriltag PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME test_gpu_apriltag COMMAND test_gpu_apriltag)
endif()
