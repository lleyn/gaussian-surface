cmake_minimum_required(VERSION 3.18)
project(gaussian_surface_compact LANGUAGES CXX)

find_package(Threads REQUIRED)
add_library(gaussian_surface INTERFACE)
target_compile_features(gaussian_surface INTERFACE cxx_std_17)
target_link_libraries(gaussian_surface INTERFACE Threads::Threads)
target_include_directories(gaussian_surface INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")

# Итоговые файлы включают статистику и поиск. Eigen и PocketFFT остаются внешними.
set(bundled "${CMAKE_CURRENT_BINARY_DIR}/single_include")
add_custom_command(
    OUTPUT "${bundled}/gaussian_surface/sgs_compact.h" "${bundled}/gaussian_surface/grfs_compact.h"
    COMMAND "${CMAKE_COMMAND}" "-Dsource=${CMAKE_CURRENT_SOURCE_DIR}/include"
            "-Ddestination=${bundled}" -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/pack_headers.cmake"
    DEPENDS cmake/pack_headers.cmake include/gaussian_surface/sgs_compact.h
            include/gaussian_surface/grfs_compact.h include/gaussian_surface/surface_statistics.h
            include/gaussian_surface/neighbor_search.h include/neighbor_search.h
    VERBATIM)
add_custom_target(compact_headers ALL DEPENDS
    "${bundled}/gaussian_surface/sgs_compact.h" "${bundled}/gaussian_surface/grfs_compact.h")

option(COMPACT_TEST_BUNDLES "Run the algorithm tests against the exported headers" OFF)
option(COMPACT_BUILD_BENCHMARKS "Build standalone benchmarks" OFF)
option(COMPACT_EXTENDED_TESTS "Run the full numerical stress test in CTest" OFF)
if(COMPACT_EXTENDED_TESTS OR COMPACT_TEST_BUNDLES)
    option(BUILD_TESTING "Build the external tests" ON)
else()
    option(BUILD_TESTING "Build the external tests" OFF)
endif()
include(CTest)

function(compact_program target)
    add_executable(${target} ${ARGN})
    target_link_libraries(${target} PRIVATE gaussian_surface)
    set_target_properties(${target} PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(${target} PRIVATE /utf-8 /permissive- /bigobj /W4 /fp:precise)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion)
    endif()
    if(COMPACT_TEST_BUNDLES)
        add_dependencies(${target} compact_headers)
        target_include_directories(${target} BEFORE PRIVATE "${bundled}")
    endif()
endfunction()

if(BUILD_TESTING)
    compact_program(compact_regression tests/sgs_regression.cpp tests/grfs_regression.cpp)
    compact_program(ensemble tests/ensemble.cpp)
    compact_program(numerics_regression tests/numerics_regression.cpp)
    compact_program(stability tests/stability.cpp tests/kriging_stress.cpp
                    tests/sgs_stress.cpp tests/grfs_stress.cpp tests/numerics_stress.cpp)
    if(COMPACT_EXTENDED_TESTS)
        add_test(NAME stability_extended COMMAND stability)
        set_tests_properties(stability_extended PROPERTIES TIMEOUT 600)
    else()
        add_test(NAME stability_quick COMMAND stability --quick)
        set_tests_properties(stability_quick PROPERTIES TIMEOUT 120)
    endif()
    foreach(target IN ITEMS compact_regression ensemble numerics_regression)
        add_test(NAME ${target} COMMAND ${target})
    endforeach()
endif()

if(COMPACT_BUILD_BENCHMARKS)
    compact_program(grfs_bench tests/grfs_bench.cpp)
    compact_program(sgs_bench tests/sgs_bench.cpp)
endif()
