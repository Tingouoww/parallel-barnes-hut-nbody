// Error checking and device memory for the CUDA backend.
#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

#include <cuda_runtime.h>

namespace bh::cuda {

inline void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(status));
}

#define BH_CUDA_CHECK(call) ::bh::cuda::check((call), #call)

// Waits for the launched kernels, so a stage is complete (and its errors
// reported) before the driver stops its timer.
inline void sync(const char* stage) {
    check(cudaGetLastError(), stage);
    check(cudaDeviceSynchronize(), stage);
}

// An array in device memory. It only grows, and growing discards the contents.
template <class T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { cudaFree(ptr_); }

    T* data() const { return ptr_; }
    std::size_t capacity() const { return capacity_; }

    void reserve(std::size_t n) {
        if (n <= capacity_) return;
        cudaFree(ptr_);
        ptr_ = nullptr;
        capacity_ = 0;
        void* p = nullptr;
        BH_CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
        ptr_ = static_cast<T*>(p);
        capacity_ = n;
    }

    // Host to device. Leaves headroom when it has to grow, because the number
    // of tree nodes changes a little every time step.
    void upload(const T* src, std::size_t n) {
        if (n > capacity_) reserve(n + n / 4);
        if (n > 0) BH_CUDA_CHECK(cudaMemcpy(ptr_, src, n * sizeof(T), cudaMemcpyHostToDevice));
    }

    // Device to host. Blocks until the kernels launched before it have finished.
    void download(T* dst, std::size_t n) const {
        if (n > 0) BH_CUDA_CHECK(cudaMemcpy(dst, ptr_, n * sizeof(T), cudaMemcpyDeviceToHost));
    }

    void swap(DeviceBuffer& other) {
        std::swap(ptr_, other.ptr_);
        std::swap(capacity_, other.capacity_);
    }

private:
    T* ptr_ = nullptr;
    std::size_t capacity_ = 0;
};

}  // namespace bh::cuda
