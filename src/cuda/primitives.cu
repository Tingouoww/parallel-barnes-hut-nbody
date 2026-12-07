// Prefix sum and radix sort on the GPU.
#include "primitives.hpp"

namespace bh::cuda {
namespace {

using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

// ---- prefix sum -----------------------------------------------------------

constexpr int kScanThreads = 256;
constexpr int kScanPerThread = 4;
constexpr int kScanBlock = kScanThreads * kScanPerThread;  // elements per block

// Exclusive scan of each block of kScanBlock elements, independently of the
// other blocks. Every thread sums its own kScanPerThread elements, the thread
// sums are scanned in shared memory (Hillis-Steele, log2(threads) steps), and
// each thread then writes the prefixes of its elements. totals[block] gets
// the sum of the block. Works in place: a thread reads its elements before
// it writes them, and no other thread touches them.
__global__ void scan_blocks(u32* data, int n, u32* totals) {
    __shared__ u32 s[2][kScanThreads];
    const int tid = threadIdx.x;
    const long long base = (static_cast<long long>(blockIdx.x) * kScanThreads + tid) * kScanPerThread;

    u32 v[kScanPerThread], sum = 0;
    for (int k = 0; k < kScanPerThread; ++k) {
        v[k] = base + k < n ? data[base + k] : 0;
        sum += v[k];
    }
    s[0][tid] = sum;
    __syncthreads();

    int cur = 0;
    for (int offset = 1; offset < kScanThreads; offset <<= 1) {
        s[1 - cur][tid] = s[cur][tid] + (tid >= offset ? s[cur][tid - offset] : 0);
        cur = 1 - cur;
        __syncthreads();
    }

    u32 run = tid > 0 ? s[cur][tid - 1] : 0;
    for (int k = 0; k < kScanPerThread; ++k) {
        if (base + k < n) data[base + k] = run;
        run += v[k];
    }
    if (totals != nullptr && tid == kScanThreads - 1) totals[blockIdx.x] = s[cur][tid];
}

// Adds to every element the (already scanned) total of the blocks before its own.
__global__ void add_block_offsets(u32* data, int n, const u32* offsets) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) data[i] += offsets[i / kScanBlock];
}

// ---- radix sort -----------------------------------------------------------

constexpr int kDigitBits = 8;
constexpr int kDigits = 1 << kDigitBits;
constexpr int kTile = 1024;  // elements (and threads) per block
constexpr int kWarps = kTile / 32;

// For one digit of the keys: rank[i] is the number of earlier elements of the
// same tile with the same digit, and hist[digit * tiles + tile] the number of
// elements of the tile with that digit.
//
// Inside a warp, a ballot per digit value gives every lane the count of
// equal digits in the lanes before it; the per-warp counts, kept in shared
// memory, extend that to the tile.
__global__ void digit_ranks(const u64* keys, int n, int shift, u16* rank, u32* hist) {
    __shared__ u16 count[kDigits][kWarps];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const long long i = static_cast<long long>(blockIdx.x) * kTile + tid;
    const int digit = i < n ? static_cast<int>((keys[i] >> shift) & (kDigits - 1)) : kDigits;  // kDigits: none

    const u32 before = (1u << lane) - 1;
    int in_warp = 0;
    for (int v = 0; v < kDigits; ++v) {
        const u32 same = __ballot_sync(0xffffffffu, digit == v);
        if (digit == v) in_warp = __popc(same & before);
        if (lane == 0) count[v][warp] = static_cast<u16>(__popc(same));
    }
    __syncthreads();

    if (i < n) {
        int r = in_warp;
        for (int w = 0; w < warp; ++w) r += count[digit][w];
        rank[i] = static_cast<u16>(r);
    }
    if (tid < kDigits) {
        u32 total = 0;
        for (int w = 0; w < kWarps; ++w) total += count[tid][w];
        hist[static_cast<long long>(tid) * gridDim.x + blockIdx.x] = total;
    }
}

// Moves every pair to its place: the start of its (digit, tile) group, from
// the scanned histogram, plus its rank in the tile.
__global__ void scatter(const u64* keys_in, const u32* values_in, u64* keys_out, u32* values_out,
                        const u16* rank, const u32* start, int n, int shift, int tiles) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const u64 key = keys_in[i];
    const long long digit = (key >> shift) & (kDigits - 1);
    const u32 dst = start[digit * tiles + i / kTile] + rank[i];
    keys_out[dst] = key;
    values_out[dst] = values_in[i];
}

}  // namespace

void Scan::exclusive(std::uint32_t* data, std::size_t n) {
    if (n > 0) run(data, n, 0);
}

void Scan::run(std::uint32_t* data, std::size_t n, std::size_t level) {
    const int blocks = static_cast<int>((n + kScanBlock - 1) / kScanBlock);
    if (blocks == 1) {
        scan_blocks<<<1, kScanThreads>>>(data, static_cast<int>(n), nullptr);
        return;
    }
    if (levels_.size() <= level) levels_.push_back(std::make_unique<DeviceBuffer<u32>>());
    levels_[level]->reserve(blocks);
    u32* totals = levels_[level]->data();
    scan_blocks<<<blocks, kScanThreads>>>(data, static_cast<int>(n), totals);
    run(totals, blocks, level + 1);
    add_block_offsets<<<static_cast<int>((n + 255) / 256), 256>>>(data, static_cast<int>(n), totals);
}

void RadixSort::sort(std::uint64_t* keys, std::uint32_t* values, std::size_t n) {
    if (n < 2) return;
    const int count = static_cast<int>(n);
    const int tiles = (count + kTile - 1) / kTile;
    const std::size_t bins = static_cast<std::size_t>(kDigits) * tiles;
    keys_tmp_.reserve(n);
    values_tmp_.reserve(n);
    rank_.reserve(n);
    hist_.reserve(bins);

    u64 *k_in = keys, *k_out = keys_tmp_.data();
    u32 *v_in = values, *v_out = values_tmp_.data();
    // 64 / 8 = 8 passes, an even number: the result ends up in keys / values.
    for (int shift = 0; shift < 64; shift += kDigitBits) {
        digit_ranks<<<tiles, kTile>>>(k_in, count, shift, rank_.data(), hist_.data());
        scan_.exclusive(hist_.data(), bins);
        scatter<<<(count + 255) / 256, 256>>>(k_in, v_in, k_out, v_out, rank_.data(), hist_.data(), count,
                                             shift, tiles);
        u64* k = k_in; k_in = k_out; k_out = k;
        u32* v = v_in; v_in = v_out; v_out = v;
    }
    check(cudaGetLastError(), "radix sort");
}

}  // namespace bh::cuda
