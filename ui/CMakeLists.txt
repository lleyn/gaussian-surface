cmake_minimum_required(VERSION 3.24)

# May be configured on its own or added to a host Widgets application.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(gaussian_surface_form LANGUAGES CXX)
    option(GAUSSIAN_SURFACE_USE_COMPACT_SGS "Use the compact SGS implementation" OFF)
    option(GAUSSIAN_SURFACE_USE_COMPACT_GRFS "Use the compact GRFS implementation" OFF)
endif()
find_package(QT NAMES Qt6 Qt5 REQUIRED COMPONENTS Widgets)
find_package(Qt${QT_VERSION_MAJOR} REQUIRED COMPONENTS Widgets)
find_package(Threads REQUIRED)

add_library(gaussian_surface_form STATIC
    ../include/gaussian_surface/ui/Form.h
    Form.cpp Form.ui FormValidation.h FormValidation.cpp
    ../include/gaussian_surface/ui/OptionGaussForm.h
    OptionGaussForm.cpp OptionGaussForm.ui
    standalone/CalcSurface_OptionForm.h standalone/Simulation.cpp
)
add_library(gaussian_surface::form ALIAS gaussian_surface_form)
set_target_properties(gaussian_surface_form PROPERTIES AUTOMOC ON AUTOUIC ON
    AUTOUIC_SEARCH_PATHS "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_definitions(gaussian_surface_form PUBLIC GAUSSIAN_SURFACE_STANDALONE)
target_include_directories(gaussian_surface_form PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/../include"
    "${CMAKE_CURRENT_SOURCE_DIR}/standalone"
    "${CMAKE_CURRENT_BINARY_DIR}/gaussian_surface_form_autogen/include$<$<BOOL:${CMAKE_CONFIGURATION_TYPES}>:_$<CONFIG>>")
target_compile_features(gaussian_surface_form PUBLIC cxx_std_17)
target_link_libraries(gaussian_surface_form PUBLIC Qt${QT_VERSION_MAJOR}::Widgets Threads::Threads)

# CalcSurface_OptionForm.h открывает типы SGS и GRFS потребителям формы.
if(GAUSSIAN_SURFACE_USE_COMPACT_SGS AND NOT TARGET gaussian_surface::sgs)
    target_compile_definitions(gaussian_surface_form PUBLIC GAUSSIAN_SURFACE_USE_COMPACT_SGS)
endif()
if(TARGET gaussian_surface::sgs)
    target_link_libraries(gaussian_surface_form PUBLIC gaussian_surface::sgs)
elseif(GAUSSIAN_SURFACE_EIGEN_DIR)
    if(NOT EXISTS "${GAUSSIAN_SURFACE_EIGEN_DIR}/Eigen/Core")
        message(FATAL_ERROR "GAUSSIAN_SURFACE_EIGEN_DIR must contain Eigen/Core")
    endif()
    target_include_directories(gaussian_surface_form SYSTEM PUBLIC "${GAUSSIAN_SURFACE_EIGEN_DIR}")
else()
    if(NOT TARGET Eigen3::Eigen)
        find_package(Eigen3 3.4 CONFIG REQUIRED)
    endif()
    target_link_libraries(gaussian_surface_form PUBLIC Eigen3::Eigen)
endif()

if(TARGET gaussian_surface::grfs)
    target_link_libraries(gaussian_surface_form PUBLIC gaussian_surface::grfs)
else()
    if(GAUSSIAN_SURFACE_USE_COMPACT_GRFS)
        target_compile_definitions(gaussian_surface_form PUBLIC GAUSSIAN_SURFACE_USE_COMPACT_GRFS)
    endif()
    include("${CMAKE_CURRENT_LIST_DIR}/../cmake/PocketFFT.cmake")
    if(NOT GAUSSIAN_SURFACE_POCKETFFT_DIR)
        find_path(GAUSSIAN_SURFACE_UI_POCKETFFT_DIR NAMES pocketfft.h pocketfft_hdronly.h REQUIRED)
        set(GAUSSIAN_SURFACE_POCKETFFT_DIR "${GAUSSIAN_SURFACE_UI_POCKETFFT_DIR}")
    endif()
    gaussian_surface_pocketfft_include(pocketfft_include_dir "${GAUSSIAN_SURFACE_POCKETFFT_DIR}")
    target_include_directories(gaussian_surface_form SYSTEM PUBLIC "${pocketfft_include_dir}")
endif()

if(MSVC)
    target_compile_options(gaussian_surface_form PRIVATE /utf-8 /permissive- /W4)
endif()
