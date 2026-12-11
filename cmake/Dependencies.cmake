include(FetchContent)

# Optional local source trees permit a completely offline build.
set(GAUSSIAN_SURFACE_EIGEN_DIR "" CACHE PATH "Eigen source directory (contains Eigen/Core)")
set(GAUSSIAN_SURFACE_POCKETFFT_DIR "" CACHE PATH "PocketFFT directory (contains pocketfft_hdronly.h)")

if(NOT GAUSSIAN_SURFACE_EIGEN_DIR)
    FetchContent_Declare(surface_eigen
        URL https://gitlab.com/libeigen/eigen/-/archive/d71c30c47858effcbd39967097a2d99ee48db464/eigen-d71c30c47858effcbd39967097a2d99ee48db464.tar.gz
        URL_HASH SHA256=f1d28c2205d015490a685b1e5a171c434da87f757746724de3cb85e69621dec2
        SOURCE_SUBDIR unused_header_only_subdirectory
    )
    FetchContent_MakeAvailable(surface_eigen)
    set(GAUSSIAN_SURFACE_EIGEN_DIR "${surface_eigen_SOURCE_DIR}")
endif()

if(NOT GAUSSIAN_SURFACE_POCKETFFT_DIR)
    FetchContent_Declare(surface_pocketfft
        URL https://codeload.github.com/mreineck/pocketfft/tar.gz/4d865cba24359b05b37da4e75aee24498c3b78e7
        URL_HASH SHA256=db236e44b1020dd0b415e5040ce10d8be604fefb7ce83ec0b32bc0f78975aa2f
        SOURCE_SUBDIR unused_header_only_subdirectory
    )
    FetchContent_MakeAvailable(surface_pocketfft)
    set(GAUSSIAN_SURFACE_POCKETFFT_DIR "${surface_pocketfft_SOURCE_DIR}")
endif()

if(NOT EXISTS "${GAUSSIAN_SURFACE_EIGEN_DIR}/Eigen/Core")
    message(FATAL_ERROR "GAUSSIAN_SURFACE_EIGEN_DIR must contain Eigen/Core")
endif()
if(NOT EXISTS "${GAUSSIAN_SURFACE_POCKETFFT_DIR}/pocketfft_hdronly.h")
    message(FATAL_ERROR "GAUSSIAN_SURFACE_POCKETFFT_DIR must contain pocketfft_hdronly.h")
endif()

add_library(gaussian_surface_eigen INTERFACE)
target_include_directories(gaussian_surface_eigen SYSTEM INTERFACE "${GAUSSIAN_SURFACE_EIGEN_DIR}")
add_library(gaussian_surface_pocketfft INTERFACE)
target_include_directories(gaussian_surface_pocketfft SYSTEM INTERFACE "${GAUSSIAN_SURFACE_POCKETFFT_DIR}")

