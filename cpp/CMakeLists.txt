cmake_minimum_required(VERSION 3.25)
project(monocarta_cuda LANGUAGES CXX CUDA)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# A fused multiply-add rounds once instead of twice. Without it, the GPU decides borderline
# pairs exactly like NumPy, so results can be compared for equality.
add_library(hamming_matcher STATIC hamming_matcher.cu)
target_compile_options(hamming_matcher PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_include_directories(hamming_matcher PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(_cuda_matcher bindings.cpp)
target_link_libraries(_cuda_matcher PRIVATE hamming_matcher)
install(TARGETS _cuda_matcher LIBRARY DESTINATION ${CMAKE_CURRENT_SOURCE_DIR}/../src/monocarta)

# Comparison with OpenCV: cmake -DOpenCV_DIR=third_party/opencv-cuda/lib/cmake/opencv5
option(BUILD_BENCHMARK "Compare with OpenCV on the CPU and on CUDA" OFF)
if(BUILD_BENCHMARK)
  add_subdirectory(benchmark)
endif()
