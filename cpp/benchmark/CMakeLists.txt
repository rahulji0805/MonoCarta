find_package(OpenCV REQUIRED COMPONENTS core features cudafeatures2d)
add_executable(benchmark_matching benchmark_matching.cpp)
target_link_libraries(benchmark_matching PRIVATE hamming_matcher ${OpenCV_LIBS})
