// Brute-force matching of 256-bit binary descriptors on the GPU.
#pragma once

#include <cstdint>
#include <memory>

// Optional geometric test. All pointers are null if it is not used.
struct Gate {
    const float* lines = nullptr;          // 3 per descriptor of a: line in image b
    const float* points = nullptr;         // 2 per descriptor of b: pixel
    const float* max_distances = nullptr;  // 1 per descriptor of b
    const uint8_t* is_free_a = nullptr;
    const uint8_t* is_free_b = nullptr;
};

class HammingMatcher {
public:
    HammingMatcher();
    ~HammingMatcher();
    HammingMatcher(const HammingMatcher&) = delete;
    HammingMatcher& operator=(const HammingMatcher&) = delete;

    // For each descriptor of a: index of the closest one in b (-1 if none is allowed), its
    // distance, and the distance of the runner-up (infinity if there is none).
    // For each descriptor of b: index of the closest one in a (-1 if none is allowed).
    // Descriptors have 32 bytes each. Ties go to the lower index, as in NumPy's argmin.
    void match(const uint8_t* a, int count_a, const uint8_t* b, int count_b, const Gate& gate,
               int32_t* best, float* best_distance, float* second_distance, int32_t* best_of_b);

    // Duration of the two kernels in the last call, without copies, in milliseconds.
    double last_kernel_ms() const;

private:
    struct Buffers;
    std::unique_ptr<Buffers> buffers_;
};
