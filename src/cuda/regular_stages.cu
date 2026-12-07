// Bounding box (reduction) and leapfrog integration on the GPU.
#include <limits>

#include "kernels.hpp"

namespace bh::cuda {
namespace {

constexpr int kBlock = 256;       // threads per block; a power of two for the reduction
constexpr int kMaxBlocks = 1024;  // partial results of the first level
constexpr real kInf = std::numeric_limits<real>::infinity();

// Reduces the minima (rows 0-2) and maxima (rows 3-5) held by the threads of
// a block; the results end up in column 0.
__device__ void reduce_block(real (*s)[kBlock], int tid, const real lo[3], const real hi[3]) {
    for (int c = 0; c < 3; ++c) {
        s[c][tid] = lo[c];
        s[3 + c][tid] = hi[c];
    }
    __syncthreads();
    for (int stride = kBlock / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            for (int c = 0; c < 3; ++c) {
                const real a = s[c][tid + stride], b = s[3 + c][tid + stride];
                if (a < s[c][tid]) s[c][tid] = a;
                if (b > s[3 + c][tid]) s[3 + c][tid] = b;
            }
        }
        __syncthreads();
    }
}

// Level 1: the threads stride through the particles, each block writes one
// partial result to partial[c * blocks + block].
__global__ void bbox_partial(const real* x, const real* y, const real* z, int n, real* partial) {
    __shared__ real s[6][kBlock];
    const int tid = threadIdx.x, blocks = gridDim.x;
    real lo[3] = {kInf, kInf, kInf}, hi[3] = {-kInf, -kInf, -kInf};
    const long long stride = static_cast<long long>(blocks) * kBlock;
    for (long long i = static_cast<long long>(blockIdx.x) * kBlock + tid; i < n; i += stride) {
        const real v[3] = {x[i], y[i], z[i]};
        for (int c = 0; c < 3; ++c) {
            if (v[c] < lo[c]) lo[c] = v[c];
            if (v[c] > hi[c]) hi[c] = v[c];
        }
    }
    reduce_block(s, tid, lo, hi);
    if (tid == 0)
        for (int c = 0; c < 6; ++c) partial[c * blocks + blockIdx.x] = s[c][0];
}

// Level 2: one block reduces the partial results to out[0..5].
__global__ void bbox_final(const real* partial, int blocks, real* out) {
    __shared__ real s[6][kBlock];
    const int tid = threadIdx.x;
    real lo[3] = {kInf, kInf, kInf}, hi[3] = {-kInf, -kInf, -kInf};
    for (int b = tid; b < blocks; b += kBlock) {
        for (int c = 0; c < 3; ++c) {
            const real a = partial[c * blocks + b], d = partial[(3 + c) * blocks + b];
            if (a < lo[c]) lo[c] = a;
            if (d > hi[c]) hi[c] = d;
        }
    }
    reduce_block(s, tid, lo, hi);
    if (tid == 0)
        for (int c = 0; c < 6; ++c) out[c] = s[c][0];
}

// Sums the values held by the threads of a block; the result ends up in s[0].
__device__ void sum_block(unsigned long long* s, int tid, unsigned long long v) {
    s[tid] = v;
    __syncthreads();
    for (int stride = kBlock / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }
}

// Level 1: the threads stride through the counts, each block writes one partial sum.
__global__ void cost_partial(const std::uint32_t* cost, int n, unsigned long long* partial) {
    __shared__ unsigned long long s[kBlock];
    const int tid = threadIdx.x;
    unsigned long long sum = 0;
    const long long stride = static_cast<long long>(gridDim.x) * kBlock;
    for (long long i = static_cast<long long>(blockIdx.x) * kBlock + tid; i < n; i += stride) sum += cost[i];
    sum_block(s, tid, sum);
    if (tid == 0) partial[blockIdx.x] = s[0];
}

// Level 2: one block adds the partial sums into out[0].
__global__ void cost_final(const unsigned long long* partial, int blocks, unsigned long long* out) {
    __shared__ unsigned long long s[kBlock];
    const int tid = threadIdx.x;
    unsigned long long sum = 0;
    for (int b = tid; b < blocks; b += kBlock) sum += partial[b];
    sum_block(s, tid, sum);
    if (tid == 0) out[0] = s[0];
}

__global__ void integrate_kernel(ParticleView p, real dt_kick, real dt_drift) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n) return;
    p.vx[i] += p.ax[i] * dt_kick;
    p.vy[i] += p.ay[i] * dt_kick;
    p.vz[i] += p.az[i] * dt_kick;
    p.x[i] += p.vx[i] * dt_drift;
    p.y[i] += p.vy[i] * dt_drift;
    p.z[i] += p.vz[i] * dt_drift;
}

}  // namespace

BBox bbox(const ParticleView& p, DeviceBuffer<real>& scratch) {
    int blocks = (p.n + kBlock - 1) / kBlock;
    if (blocks > kMaxBlocks) blocks = kMaxBlocks;
    scratch.reserve(6 * static_cast<std::size_t>(kMaxBlocks) + 6);
    real* partial = scratch.data();
    real* out = partial + 6 * blocks;

    bbox_partial<<<blocks, kBlock>>>(p.x, p.y, p.z, p.n, partial);
    bbox_final<<<1, kBlock>>>(partial, blocks, out);
    check(cudaGetLastError(), "bounding box");

    real r[6];
    BH_CUDA_CHECK(cudaMemcpy(r, out, sizeof(r), cudaMemcpyDeviceToHost));
    return BBox{{r[0], r[1], r[2]}, {r[3], r[4], r[5]}};
}

std::uint64_t total_cost(const std::uint32_t* cost, int n, DeviceBuffer<unsigned long long>& scratch) {
    int blocks = (n + kBlock - 1) / kBlock;
    if (blocks > kMaxBlocks) blocks = kMaxBlocks;
    if (blocks < 1) blocks = 1;
    scratch.reserve(static_cast<std::size_t>(kMaxBlocks) + 1);
    unsigned long long* partial = scratch.data();
    unsigned long long* out = partial + blocks;

    cost_partial<<<blocks, kBlock>>>(cost, n, partial);
    cost_final<<<1, kBlock>>>(partial, blocks, out);
    check(cudaGetLastError(), "interaction count");

    unsigned long long total = 0;
    BH_CUDA_CHECK(cudaMemcpy(&total, out, sizeof(total), cudaMemcpyDeviceToHost));
    return total;
}

void integrate(const ParticleView& p, real dt_kick, real dt_drift) {
    integrate_kernel<<<(p.n + kBlock - 1) / kBlock, kBlock>>>(p, dt_kick, dt_drift);
}

}  // namespace bh::cuda
