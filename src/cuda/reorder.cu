// Morton keys of the particles and reordering of the particle arrays.
#include "bh/octree.hpp"
#include "kernels.hpp"

namespace bh::cuda {
namespace {

constexpr int kBlock = 256;

// Same as Octree::spread: clamps to MAX_DEPTH bits and moves bit b to bit 3b.
__device__ std::uint64_t spread(double coordinate) {
    const double top = double((1 << Octree::MAX_DEPTH) - 1);
    std::uint64_t v = static_cast<std::uint64_t>(coordinate < 0 ? 0 : coordinate > top ? top : coordinate);
    v = (v | v << 32) & 0x001f00000000ffffULL;
    v = (v | v << 16) & 0x001f0000ff0000ffULL;
    v = (v | v << 8) & 0x100f00f00f00f00fULL;
    v = (v | v << 4) & 0x10c30c30c30c30c3ULL;
    v = (v | v << 2) & 0x1249249249249249ULL;
    return v;
}

// Same arithmetic as Octree::morton_key, so the keys equal the ones the tree build computes.
__global__ void morton_kernel(const real* x, const real* y, const real* z, int n, double x0, double y0,
                              double z0, double scale, std::uint64_t* key, std::uint32_t* index) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    key[i] = spread((x[i] - x0) * scale) | spread((y[i] - y0) * scale) << 1 | spread((z[i] - z0) * scale) << 2;
    index[i] = static_cast<std::uint32_t>(i);
}

template <class T>
__global__ void gather_kernel(const T* src, T* dst, const std::uint32_t* index, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[index[i]];
}

}  // namespace

void morton_keys(const ParticleView& p, const Octree& root, std::uint64_t* key, std::uint32_t* index) {
    const double scale = double(1 << Octree::MAX_DEPTH) / root.root_size;
    morton_kernel<<<(p.n + kBlock - 1) / kBlock, kBlock>>>(p.x, p.y, p.z, p.n, root.x0, root.y0, root.z0,
                                                          scale, key, index);
}

void gather(const real* src, real* dst, const std::uint32_t* index, int n) {
    gather_kernel<<<(n + kBlock - 1) / kBlock, kBlock>>>(src, dst, index, n);
}

void gather(const std::uint32_t* src, std::uint32_t* dst, const std::uint32_t* index, int n) {
    gather_kernel<<<(n + kBlock - 1) / kBlock, kBlock>>>(src, dst, index, n);
}

}  // namespace bh::cuda
