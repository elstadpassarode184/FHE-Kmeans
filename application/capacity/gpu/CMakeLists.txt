# Modified: 2026-10-12 Asia/Shanghai - record dependency identity for layout profiles.
cmake_minimum_required(VERSION 3.25.2)
project(heaan_kmeans_gpu LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(PROJECT_FIDESLIB_PREFIX "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/fideslib_mgpu"
    CACHE PATH "FIDESlib installation prefix for this build")
if(EXISTS "${PROJECT_FIDESLIB_PREFIX}/share/fideslib/cmake/fideslibConfig.cmake")
    list(PREPEND CMAKE_PREFIX_PATH "${PROJECT_FIDESLIB_PREFIX}")
endif()
find_package(fideslib CONFIG REQUIRED)
find_package(OpenMP REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

set(FIDES_OPENFHE_PREFIX "" CACHE PATH
    "Patched OpenFHE installation used to build FIDESlib")
if(NOT FIDES_OPENFHE_PREFIX)
    message(FATAL_ERROR "Set FIDES_OPENFHE_PREFIX to the patched OpenFHE install prefix")
endif()

add_executable(heaan_kmeans_gpu main.cpp kmeans.cpp gpu_metrics.cpp)
target_include_directories(heaan_kmeans_gpu PRIVATE
    "${FIDES_OPENFHE_PREFIX}/include/openfhe/core"
    "${FIDES_OPENFHE_PREFIX}/include/openfhe/pke"
    "${FIDES_OPENFHE_PREFIX}/include/openfhe/binfhe")
target_link_libraries(heaan_kmeans_gpu PRIVATE
    fideslib::fideslib OpenMP::OpenMP_CXX CUDA::cuda_driver Threads::Threads ${CMAKE_DL_LIBS})
target_compile_options(heaan_kmeans_gpu PRIVATE -O2)
target_compile_definitions(heaan_kmeans_gpu PRIVATE
    PROJECT_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../data"
    HE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    HE_FIDES_PREFIX="${PROJECT_FIDESLIB_PREFIX}")
