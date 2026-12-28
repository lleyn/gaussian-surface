cmake_minimum_required(VERSION 3.18)
project(gaussian_surface_compact LANGUAGES CXX)

add_library(neighbor_search INTERFACE)
target_compile_features(neighbor_search INTERFACE cxx_std_17)
target_include_directories(neighbor_search INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")

find_package(Threads REQUIRED)
add_library(gaussian_surface STATIC
    include/gaussian_surface/search_adapter.h
    src/geometry.h
    src/sgs_compact.cpp
    src/grfs_compact.cpp
    src/surface_statistics.cpp)
add_library(gaussian_surface::gaussian_surface ALIAS gaussian_surface)
target_link_libraries(gaussian_surface PUBLIC neighbor_search Threads::Threads)
target_include_directories(gaussian_surface PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include/gaussian_surface")
# Не объединяем две реализации в один объект даже при CMAKE_UNITY_BUILD=ON.
set_target_properties(gaussian_surface PROPERTIES UNITY_BUILD OFF POSITION_INDEPENDENT_CODE ON)
if(MINGW AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(gaussian_surface PRIVATE -Wa,-mbig-obj)
endif()

option(COMPACT_BUILD_BENCHMARKS "Build standalone benchmarks" OFF)
option(COMPACT_EXTENDED_TESTS "Run the full numerical stress test in CTest" OFF)
option(BUILD_TESTING "Build the external tests" ${COMPACT_EXTENDED_TESTS})

function(compact_compile_options target)
    set_target_properties(${target} PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(${target} PRIVATE /utf-8 /permissive- /bigobj /W4 /fp:precise)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion)
    endif()
endfunction()

compact_compile_options(gaussian_surface)

function(compact_program target)
    add_executable(${target} ${ARGN})
    target_link_libraries(${target} PRIVATE gaussian_surface)
    compact_compile_options(${target})
endfunction()

if(BUILD_TESTING)
    enable_testing()
    add_executable(neighbor_search_test tests/neighbor_search.cpp)
    target_link_libraries(neighbor_search_test PRIVATE neighbor_search)
    compact_compile_options(neighbor_search_test)
    add_test(NAME neighbor_search_test COMMAND neighbor_search_test)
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
