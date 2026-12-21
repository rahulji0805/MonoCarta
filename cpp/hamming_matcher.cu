#include "hamming_matcher.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace {

constexpr int kWords = 4;  // 256 bits as 64-bit words
constexpr int kBytes = 32;
constexpr int kThreadsPerBlock = 128;
constexpr int kNoDistance = 1 << 20;  // larger than any Hamming distance

void check(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
    }
}

// Device-side view of one image pair. Both kernels test exactly the same pairs.
struct Pairs {
    const uint64_t* a;
    const uint64_t* b;
    int count_a;
    int count_b;
    Gate gate;

    __device__ bool allowed(int i, int j) const {
        if (gate.lines == nullptr) return true;
        if (!gate.is_free_a[i] || !gate.is_free_b[j]) return false;
        const float* line = gate.lines + 3 * i;
        const float* point = gate.points + 2 * j;
        // Compiled without fused multiply-add, so this rounds exactly like NumPy.
        const float distance = line[0] * point[0] + line[1] * point[1] + line[2];
        return fabsf(distance) < gate.max_distances[j];
    }

    __device__ int hamming(int i, int j) const {
        int bits = 0;
        for (int w = 0; w < kWords; ++w) bits += __popcll(a[kWords * i + w] ^ b[kWords * j + w]);
        return bits;
    }
};

// One thread per descriptor of a. Threads never write to shared data, so no atomics are needed.
__global__ void find_best_two(Pairs pairs, int32_t* best, float* best_distance,
                              float* second_distance) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs.count_a) return;
    int index = -1, first = kNoDistance, second = kNoDistance;
    for (int j = 0; j < pairs.count_b; ++j) {
        if (!pairs.allowed(i, j)) continue;
        const int distance = pairs.hamming(i, j);
        if (distance < first) {
            second = first;
            first = distance;
            index = j;
        } else if (distance < second) {
            second = distance;
        }
    }
    best[i] = index;
    best_distance[i] = first == kNoDistance ? INFINITY : static_cast<float>(first);
    second_distance[i] = second == kNoDistance ? INFINITY : static_cast<float>(second);
}

// The reverse direction, for the mutual check. Computing distances twice is cheaper than
// sharing column minima between threads.
__global__ void find_best_of_b(Pairs pairs, int32_t* best_of_b) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= pairs.count_b) return;
    int index = -1, first = kNoDistance;
    for (int i = 0; i < pairs.count_a; ++i) {
        if (!pairs.allowed(i, j)) continue;
        const int distance = pairs.hamming(i, j);
        if (distance < first) {
            first = distance;
            index = i;
        }
    }
    best_of_b[j] = index;
}

int blocks_for(int count) { return (count + kThreadsPerBlock - 1) / kThreadsPerBlock; }

}  // namespace

// All inputs share one buffer and all outputs another, so each call needs two copies only.
// Pinned host memory lets the GPU read and write it directly.
struct HammingMatcher::Buffers {
    uint8_t* host = nullptr;
    uint8_t* device = nullptr;
    size_t capacity = 0;
    cudaStream_t stream = nullptr;
    cudaEvent_t start = nullptr, end = nullptr;
    double kernel_ms = 0.0;

    void reserve(size_t bytes) {
        if (bytes <= capacity) return;
        release_memory();
        check(cudaMallocHost(&host, bytes), "cudaMallocHost");
        check(cudaMalloc(&device, bytes), "cudaMalloc");
        capacity = bytes;
    }

    void release_memory() {
        if (host) cudaFreeHost(host);
        if (device) cudaFree(device);
        host = device = nullptr;
        capacity = 0;
    }
};

HammingMatcher::HammingMatcher() : buffers_(new Buffers) {
    check(cudaStreamCreate(&buffers_->stream), "cudaStreamCreate");
    check(cudaEventCreate(&buffers_->start), "cudaEventCreate");
    check(cudaEventCreate(&buffers_->end), "cudaEventCreate");
}

HammingMatcher::~HammingMatcher() {
    buffers_->release_memory();
    if (buffers_->start) cudaEventDestroy(buffers_->start);
    if (buffers_->end) cudaEventDestroy(buffers_->end);
    if (buffers_->stream) cudaStreamDestroy(buffers_->stream);
}

double HammingMatcher::last_kernel_ms() const { return buffers_->kernel_ms; }

void HammingMatcher::match(const uint8_t* a, int count_a, const uint8_t* b, int count_b,
                           const Gate& gate, int32_t* best, float* best_distance,
                           float* second_distance, int32_t* best_of_b) {
    if (count_a <= 0 || count_b <= 0) return;
    const bool gated = gate.lines != nullptr;
    const size_t na = count_a, nb = count_b;

    // Offsets of the parts. Descriptors come first because they need 8-byte alignment, and
    // the byte flags come last because they need none.
    const size_t at_b = kBytes * na;
    const size_t at_lines = at_b + kBytes * nb;
    const size_t at_points = at_lines + (gated ? 12 * na : 0);
    const size_t at_limits = at_points + (gated ? 8 * nb : 0);
    const size_t at_free_a = at_limits + (gated ? 4 * nb : 0);
    const size_t at_free_b = at_free_a + (gated ? na : 0);
    const size_t input_bytes = at_free_b + (gated ? nb : 0);
    const size_t at_output = (input_bytes + 7) / 8 * 8;
    const size_t output_bytes = 12 * na + 4 * nb;

    Buffers& buf = *buffers_;
    buf.reserve(at_output + output_bytes);
    std::memcpy(buf.host, a, kBytes * na);
    std::memcpy(buf.host + at_b, b, kBytes * nb);
    Pairs pairs{reinterpret_cast<uint64_t*>(buf.device),
                reinterpret_cast<uint64_t*>(buf.device + at_b), count_a, count_b, Gate{}};
    if (gated) {
        std::memcpy(buf.host + at_lines, gate.lines, 12 * na);
        std::memcpy(buf.host + at_points, gate.points, 8 * nb);
        std::memcpy(buf.host + at_limits, gate.max_distances, 4 * nb);
        std::memcpy(buf.host + at_free_a, gate.is_free_a, na);
        std::memcpy(buf.host + at_free_b, gate.is_free_b, nb);
        pairs.gate.lines = reinterpret_cast<float*>(buf.device + at_lines);
        pairs.gate.points = reinterpret_cast<float*>(buf.device + at_points);
        pairs.gate.max_distances = reinterpret_cast<float*>(buf.device + at_limits);
        pairs.gate.is_free_a = buf.device + at_free_a;
        pairs.gate.is_free_b = buf.device + at_free_b;
    }

    uint8_t* out = buf.device + at_output;
    check(cudaMemcpyAsync(buf.device, buf.host, input_bytes, cudaMemcpyHostToDevice, buf.stream),
          "copy to device");
    check(cudaEventRecord(buf.start, buf.stream), "cudaEventRecord");
    find_best_two<<<blocks_for(count_a), kThreadsPerBlock, 0, buf.stream>>>(
        pairs, reinterpret_cast<int32_t*>(out), reinterpret_cast<float*>(out + 4 * na),
        reinterpret_cast<float*>(out + 8 * na));
    find_best_of_b<<<blocks_for(count_b), kThreadsPerBlock, 0, buf.stream>>>(
        pairs, reinterpret_cast<int32_t*>(out + 12 * na));
    check(cudaGetLastError(), "kernel launch");
    check(cudaEventRecord(buf.end, buf.stream), "cudaEventRecord");
    const uint8_t* host_out = buf.host + at_output;
    check(cudaMemcpyAsync(buf.host + at_output, out, output_bytes, cudaMemcpyDeviceToHost,
                          buf.stream),
          "copy from device");
    check(cudaStreamSynchronize(buf.stream), "cudaStreamSynchronize");
    float ms = 0.0f;
    check(cudaEventElapsedTime(&ms, buf.start, buf.end), "cudaEventElapsedTime");
    buf.kernel_ms = ms;

    std::memcpy(best, host_out, 4 * na);
    std::memcpy(best_distance, host_out + 4 * na, 4 * na);
    std::memcpy(second_distance, host_out + 8 * na, 4 * na);
    std::memcpy(best_of_b, host_out + 12 * na, 4 * nb);
}
