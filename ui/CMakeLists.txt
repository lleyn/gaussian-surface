cmake_minimum_required(VERSION 3.24)

# May be configured on its own or added to a host Widgets application.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(gaussian_surface_form LANGUAGES CXX)
endif()
find_package(QT NAMES Qt6 Qt5 REQUIRED COMPONENTS Widgets)
find_package(Qt${QT_VERSION_MAJOR} REQUIRED COMPONENTS Widgets)

add_library(gaussian_surface_form STATIC
    ../include/gaussian_surface/ui/Form.h
    Form.cpp Form.ui FormValidation.h FormValidation.cpp
)
add_library(gaussian_surface::form ALIAS gaussian_surface_form)
set_target_properties(gaussian_surface_form PROPERTIES AUTOMOC ON AUTOUIC ON)
target_include_directories(gaussian_surface_form PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/../include")
target_compile_features(gaussian_surface_form PUBLIC cxx_std_17)
target_link_libraries(gaussian_surface_form PUBLIC Qt${QT_VERSION_MAJOR}::Widgets)
if(MSVC)
    target_compile_options(gaussian_surface_form PRIVATE /utf-8 /permissive- /W4)
endif()
