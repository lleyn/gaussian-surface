cmake_minimum_required(VERSION 3.24)
project(gaussian_surface VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(QT NAMES Qt6 Qt5 REQUIRED COMPONENTS Core)
find_package(Qt${QT_VERSION_MAJOR} REQUIRED COMPONENTS Core)
find_package(Threads REQUIRED)

include(cmake/Dependencies.cmake)

add_library(gaussian_surface INTERFACE)
add_library(gaussian_surface::gaussian_surface ALIAS gaussian_surface)
target_include_directories(gaussian_surface INTERFACE include)
target_compile_features(gaussian_surface INTERFACE cxx_std_17)
target_link_libraries(gaussian_surface
    INTERFACE Qt${QT_VERSION_MAJOR}::Core Threads::Threads
              gaussian_surface_eigen gaussian_surface_pocketfft
)

add_library(gaussian_surface_sgs INTERFACE)
add_library(gaussian_surface::sgs ALIAS gaussian_surface_sgs)
target_include_directories(gaussian_surface_sgs INTERFACE include)
target_compile_features(gaussian_surface_sgs INTERFACE cxx_std_17)
target_link_libraries(gaussian_surface_sgs INTERFACE gaussian_surface_eigen)

add_library(gaussian_surface_grfs INTERFACE)
add_library(gaussian_surface::grfs ALIAS gaussian_surface_grfs)
target_include_directories(gaussian_surface_grfs INTERFACE include)
target_compile_features(gaussian_surface_grfs INTERFACE cxx_std_17)
target_link_libraries(gaussian_surface_grfs
    INTERFACE Threads::Threads gaussian_surface_eigen gaussian_surface_pocketfft
)

add_library(gaussian_surface_grfs_clean INTERFACE)
add_library(gaussian_surface::grfs_clean ALIAS gaussian_surface_grfs_clean)
target_link_libraries(gaussian_surface_grfs_clean INTERFACE gaussian_surface_grfs)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(grfs_clean_bench EXCLUDE_FROM_ALL benchmarks/grfs_clean_bench.cpp)
    target_link_libraries(grfs_clean_bench PRIVATE gaussian_surface::grfs_clean)
endif()

add_executable(surface_bench EXCLUDE_FROM_ALL benchmarks/surface_simulation_bench.cpp)
target_link_libraries(surface_bench PRIVATE gaussian_surface gaussian_surface_sgs gaussian_surface_grfs)
if(MSVC)
    target_compile_options(surface_bench PRIVATE /utf-8 /fp:precise)
endif()

include(CTest)
option(GAUSSIAN_SURFACE_BUILD_FORM "Build the Qt Widgets settings dialog" OFF)
if(GAUSSIAN_SURFACE_BUILD_FORM)
    add_subdirectory(ui)
endif()
if(BUILD_TESTING)
    if(GAUSSIAN_SURFACE_BUILD_FORM)
        add_executable(form_tests tests/form_tests.cpp examples/CalcSurface_MainForm_CalculateGauss.cpp)
        target_include_directories(form_tests PRIVATE tests/calcsurface include/gaussian_surface)
        target_link_libraries(form_tests PRIVATE gaussian_surface::form gaussian_surface)
        if(MSVC)
            target_compile_options(form_tests PRIVATE /utf-8 /permissive- /W4)
        endif()
        add_test(NAME form_tests COMMAND form_tests)
        set_tests_properties(form_tests PROPERTIES ENVIRONMENT "QT_QPA_PLATFORM=offscreen")
        if(WIN32)
            set_tests_properties(form_tests PROPERTIES ENVIRONMENT_MODIFICATION
                "PATH=path_list_prepend:$<TARGET_FILE_DIR:Qt${QT_VERSION_MAJOR}::Core>")
        endif()
    endif()
    add_executable(new_simulator_tests tests/new_simulator_tests.cpp tests/header_only_peer.cpp)
    target_link_libraries(new_simulator_tests PRIVATE gaussian_surface)
    if(MSVC)
        target_compile_options(new_simulator_tests PRIVATE /W4 /permissive- /utf-8 /fp:precise)
    else()
        target_compile_options(new_simulator_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME new_simulator_tests COMMAND new_simulator_tests)
    if(WIN32)
        set_tests_properties(new_simulator_tests PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:Qt${QT_VERSION_MAJOR}::Core>")
    endif()
    foreach(target IN ITEMS surface_grfs_tests grfs_clean_tests sgs_tests neighbor_search_tests)
        add_executable(${target} tests/${target}.cpp)
        if(MSVC)
            target_compile_options(${target} PRIVATE /W4 /permissive- /utf-8 /fp:precise)
        else()
            target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
        endif()
        add_test(NAME ${target} COMMAND ${target})
    endforeach()
    target_link_libraries(surface_grfs_tests PRIVATE gaussian_surface::grfs)
    target_link_libraries(grfs_clean_tests PRIVATE gaussian_surface::grfs_clean)
    target_link_libraries(sgs_tests PRIVATE gaussian_surface::sgs)
    target_link_libraries(neighbor_search_tests PRIVATE gaussian_surface::sgs gaussian_surface::grfs)
    target_include_directories(neighbor_search_tests PRIVATE examples)

    add_executable(gaussian_surface_tests
        tests/simulator_tests.cpp
        tests/header_only_peer.cpp
    )
    target_link_libraries(gaussian_surface_tests PRIVATE gaussian_surface)
    if(MSVC)
        target_compile_options(gaussian_surface_tests PRIVATE /W4 /permissive- /utf-8 /fp:precise)
    else()
        target_compile_options(gaussian_surface_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME gaussian_surface_tests COMMAND gaussian_surface_tests)
    if(WIN32)
        set_tests_properties(gaussian_surface_tests PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:Qt${QT_VERSION_MAJOR}::Core>")
    endif()
endif()

