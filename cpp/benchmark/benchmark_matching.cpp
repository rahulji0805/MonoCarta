// Compares three ways to do the same job: the two nearest neighbours for every descriptor of
// image a, plus the nearest neighbour for every descriptor of image b (for the mutual check).
// Times include all copies to and from the GPU. Prints JSON.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <functional>
#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>
#include <opencv2/cudafeatures2d.hpp>
#include <opencv2/features.hpp>
#include <stdexcept>
#include <vector>

#include "../hamming_matcher.h"

using Matches = std::vector<std::vector<cv::DMatch>>;

double median_ms(const std::function<void()>& work) {
    for (int i = 0; i < 20; ++i) work();  // let caches, allocations and clocks settle
    std::vector<double> times;
    for (int i = 0; i < 200; ++i) {
        const auto start = std::chrono::steady_clock::now();
        work();
        const std::chrono::duration<double, std::milli> elapsed =
            std::chrono::steady_clock::now() - start;
        times.push_back(elapsed.count());
    }
    std::nth_element(times.begin(), times.begin() + times.size() / 2, times.end());
    return times[times.size() / 2];
}

// Ties may be resolved differently, so compare distances and not indices.
void require_same_distances(const Matches& expected, const std::vector<float>& best,
                            const std::vector<float>& second, const char* name) {
    for (size_t i = 0; i < expected.size(); ++i) {
        if (expected[i][0].distance != best[i] || expected[i][1].distance != second[i]) {
            std::fprintf(stderr, "%s, descriptor %zu of %zu: %g %g instead of %g %g\n", name, i,
                         expected.size(), best[i], second[i], expected[i][0].distance,
                         expected[i][1].distance);
            throw std::runtime_error("distances differ from OpenCV on the CPU");
        }
    }
}

int main() {
    const int sizes[] = {500, 1000, 1500, 3000, 6000};
    auto cpu = cv::BFMatcher::create(cv::NORM_HAMMING);
    auto cuda = cv::cuda::DescriptorMatcher::createBFMatcher(cv::NORM_HAMMING);
    HammingMatcher ours;
    cv::RNG rng(0);

    std::printf("{\"sizes\": [");
    for (const int count : sizes) {
        cv::Mat a(count, 32, CV_8U), b(count, 32, CV_8U);
        rng.fill(a, cv::RNG::UNIFORM, 0, 256);
        rng.fill(b, cv::RNG::UNIFORM, 0, 256);

        Matches cpu_forward, cuda_forward;
        std::vector<cv::DMatch> backward;
        // knnMatch appends to its output, so clear it before every call.
        const double cpu_ms = median_ms([&] {
            cpu_forward.clear();
            cpu->knnMatch(a, b, cpu_forward, 2);
            cpu->match(b, a, backward);
        });

        cv::cuda::GpuMat gpu_a, gpu_b;
        const double cuda_ms = median_ms([&] {
            cuda_forward.clear();
            gpu_a.upload(a);
            gpu_b.upload(b);
            cuda->knnMatch(gpu_a, gpu_b, cuda_forward, 2);
            cuda->match(gpu_b, gpu_a, backward);
        });

        std::vector<int32_t> best(count), best_of_b(count);
        std::vector<float> best_distance(count), second_distance(count);
        std::vector<double> kernel_times;
        const double ours_ms = median_ms([&] {
            ours.match(a.data, count, b.data, count, Gate{}, best.data(), best_distance.data(),
                       second_distance.data(), best_of_b.data());
            kernel_times.push_back(ours.last_kernel_ms());
        });
        std::nth_element(kernel_times.begin(), kernel_times.begin() + kernel_times.size() / 2,
                         kernel_times.end());

        require_same_distances(cpu_forward, best_distance, second_distance, "ours");
        std::vector<float> cuda_best, cuda_second;
        for (const auto& pair : cuda_forward) {
            cuda_best.push_back(pair[0].distance);
            cuda_second.push_back(pair[1].distance);
        }
        require_same_distances(cpu_forward, cuda_best, cuda_second, "OpenCV CUDA");

        std::printf("%s\n  {\"count\": %d, \"opencv_cpu_ms\": %.4f, \"opencv_cuda_ms\": %.4f, "
                    "\"ours_ms\": %.4f, \"ours_kernel_ms\": %.4f}",
                    count == sizes[0] ? "" : ",", count, cpu_ms, cuda_ms, ours_ms,
                    kernel_times[kernel_times.size() / 2]);
    }
    std::printf("\n]}\n");
}
