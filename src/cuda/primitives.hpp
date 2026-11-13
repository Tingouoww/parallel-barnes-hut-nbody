// Parallel building blocks on the GPU, written for this project (no Thrust or
// CUB): prefix sum and radix sort. All pointers are device pointers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "device.hpp"

namespace bh::cuda {

// Exclusive prefix sum of 32-bit counts, in place: data[i] becomes the sum of
// the elements before i. Blocks of 1024 elements are scanned in shared
// memory; their totals are scanned recursively and added back.
class Scan {
public:
    void exclusive(std::uint32_t* data, std::size_t n);

private:
    void run(std::uint32_t* data, std::size_t n, std::size_t level);
    std::vector<std::unique_ptr<DeviceBuffer<std::uint32_t>>> levels_;  // block totals per level
};

// Stable least-significant-digit radix sort of (key, value) pairs by a 64-bit
// key, 8 bits per pass. Equal keys keep their order, so with values 0, 1, 2...
// ties are ordered by index. The result is left in `keys` and `values`.
class RadixSort {
public:
    void sort(std::uint64_t* keys, std::uint32_t* values, std::size_t n);

private:
    DeviceBuffer<std::uint64_t> keys_tmp_;
    DeviceBuffer<std::uint32_t> values_tmp_, hist_;
    DeviceBuffer<std::uint16_t> rank_;
    Scan scan_;
};

}  // namespace bh::cuda
