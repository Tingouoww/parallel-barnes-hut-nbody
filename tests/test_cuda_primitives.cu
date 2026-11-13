// Tests and timings of the GPU prefix sum and radix sort against sequential
// references on the host. Built and run by `make test-cuda`.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

#include "../src/cuda/primitives.hpp"

using bh::cuda::DeviceBuffer;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

namespace {

int failures = 0;

void report(bool ok, const char* what, std::size_t n, double gpu_ms) {
    std::printf("%s  %-34s n=%-9zu %8.3f ms\n", ok ? "ok   " : "FAIL ", what, n, gpu_ms);
    if (!ok) ++failures;
}

template <class F>
double time_ms(F&& f) {
    const auto t0 = std::chrono::steady_clock::now();
    f();
    BH_CUDA_CHECK(cudaDeviceSynchronize());
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void test_scan(std::size_t n, u32 max_value, std::mt19937_64& rng) {
    std::vector<u32> in(n), want(n), got(n);
    for (auto& v : in) v = static_cast<u32>(rng() % (max_value + 1ull));
    u32 run = 0;
    for (std::size_t i = 0; i < n; ++i) {
        want[i] = run;
        run += in[i];
    }
    DeviceBuffer<u32> d;
    bh::cuda::Scan scan;
    d.upload(in.data(), n);
    scan.exclusive(d.data(), n);  // first call allocates the scratch levels
    d.upload(in.data(), n);
    BH_CUDA_CHECK(cudaDeviceSynchronize());
    const double ms = time_ms([&] { scan.exclusive(d.data(), n); });
    d.download(got.data(), n);
    report(got == want, "exclusive scan", n, ms);
}

// key_mask limits the distinct keys, so that small masks give many ties.
void test_sort(std::size_t n, u64 key_mask, const char* what, std::mt19937_64& rng) {
    std::vector<u64> keys(n), got_keys(n);
    std::vector<u32> values(n), got_values(n);
    for (auto& k : keys) k = rng() & key_mask;
    std::iota(values.begin(), values.end(), 0u);

    std::vector<u32> want(values);
    std::stable_sort(want.begin(), want.end(), [&](u32 a, u32 b) { return keys[a] < keys[b]; });

    DeviceBuffer<u64> dk;
    DeviceBuffer<u32> dv;
    bh::cuda::RadixSort sorter;
    dk.upload(keys.data(), n);
    dv.upload(values.data(), n);
    sorter.sort(dk.data(), dv.data(), n);  // first call allocates the scratch buffers
    dk.upload(keys.data(), n);
    dv.upload(values.data(), n);
    BH_CUDA_CHECK(cudaDeviceSynchronize());
    const double ms = time_ms([&] { sorter.sort(dk.data(), dv.data(), n); });
    dk.download(got_keys.data(), n);
    dv.download(got_values.data(), n);

    bool ok = got_values == want;
    for (std::size_t i = 0; ok && i < n; ++i) ok = got_keys[i] == keys[want[i]];
    report(ok, what, n, ms);
}

}  // namespace

int main() {
    try {
        std::mt19937_64 rng(12345);
        for (std::size_t n : {1u, 2u, 255u, 256u, 1023u, 1024u, 1025u, 4097u, 1048576u, 1048577u, 1000003u, 10000019u})
            test_scan(n, n > 5000000 ? 400 : 4000, rng);
        test_scan(100000, 0, rng);

        const u64 morton = (1ull << 63) - 1;
        for (std::size_t n : {1u, 2u, 3u, 31u, 32u, 33u, 1023u, 1024u, 1025u, 2049u, 100000u, 1000003u}) {
            test_sort(n, morton, "radix sort, 63-bit keys", rng);
            test_sort(n, ~0ull, "radix sort, 64-bit keys", rng);
            test_sort(n, 0x3ull << 30, "radix sort, 4 distinct keys (ties)", rng);
        }
        test_sort(5000, 0, "radix sort, all keys equal", rng);
        test_sort(10000019, morton, "radix sort, 63-bit keys", rng);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    std::printf("%s\n", failures == 0 ? "all primitive tests passed" : "PRIMITIVE TESTS FAILED");
    return failures == 0 ? 0 : 1;
}
