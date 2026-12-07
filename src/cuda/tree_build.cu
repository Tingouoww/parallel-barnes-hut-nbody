// Tree construction from sorted Morton keys and centre-of-mass calculation
// on the GPU.
//
// The build is the GPU version of build_tree_morton (src/cpu/tree_morton.cpp)
// and gives the same nodes with the same indices: a node of depth d exists
// for every maximal run of two or more sorted keys that share their first d
// octants. Nodes are numbered by the first key `a` of their run: those
// starting at `a` have depths before(a) + 1 .. shared(a), so a prefix sum
// over these counts gives every node its index, and all nodes can then be
// filled independently, one thread per `a`.
#include <cmath>

#include "bh/octree.hpp"
#include "kernels.hpp"

namespace bh::cuda {
namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

constexpr int kBlock = 256;
constexpr int kDeepest = Octree::MAX_DEPTH - 1;  // depth of the deepest internal nodes

// Octants shared by the sorted keys a and a + 1 (0 after the last key).
__device__ int shared_octants(const u64* key, int n, int a) {
    if (a + 1 >= n) return 0;
    const u64 diff = key[a] ^ key[a + 1];
    if (diff == 0) return kDeepest;
    const int octants = (__clzll(static_cast<long long>(diff)) - 1) / 3;
    return octants < kDeepest ? octants : kDeepest;
}

// Octants shared by the keys a - 1 and a (-1 before the first key).
__device__ int octants_before(const u64* key, int n, int a) { return a > 0 ? shared_octants(key, n, a - 1) : -1; }

// Largest e in [s, hi] whose key has the same first `depth` octants as key[s].
__device__ int run_end(const u64* key, int s, int hi, int depth) {
    const int shift = 63 - 3 * depth;
    const u64 ks = key[s];
    long long e = s, step = 1;
    while (e + step <= hi && (key[e + step] ^ ks) >> shift == 0) {
        e += step;
        step *= 2;
    }
    while ((step /= 2) > 0)
        if (e + step <= hi && (key[e + step] ^ ks) >> shift == 0) e += step;
    return static_cast<int>(e);
}

// The particle with the a-th smallest key.
__device__ std::int32_t particle(const u32* order, int a) {
    return order != nullptr ? static_cast<std::int32_t>(order[a]) : a;
}

// count[a]: nodes whose run starts at a. Also links the particles with equal
// keys, which share a leaf at MAX_DEPTH, in sorted order.
__global__ void count_nodes(const u64* key, const u32* order, int n, u32* count, std::int32_t* next) {
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a > n) return;
    if (a == n) {  // extra entry: after the scan it holds the number of nodes
        count[a] = 0;
        return;
    }
    const int c = shared_octants(key, n, a) - octants_before(key, n, a);
    count[a] = c > 0 ? c : 0;
    next[particle(order, a)] = a + 1 < n && key[a + 1] == key[a] ? particle(order, a + 1) : -1;
}

// Fills the nodes whose run starts at a; first[] is the scanned count[].
__global__ void fill_nodes(const u64* key, const u32* order, int n, const u32* first, double root_size,
                           std::int32_t* child_all, real* size, std::uint8_t* depth) {
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= n) return;
    const int above = octants_before(key, n, a), deepest = shared_octants(key, n, a);
    int end = n - 1;
    for (int d = above + 1; d <= deepest; ++d) {
        const std::int32_t node = static_cast<std::int32_t>(first[a]) + d - above - 1;
        std::int32_t* child = child_all + 8 * static_cast<std::size_t>(node);
        for (int k = 0; k < 8; ++k) child[k] = Octree::EMPTY;
        size[node] = static_cast<real>(ldexp(root_size, -d));
        depth[node] = static_cast<std::uint8_t>(d);
        end = run_end(key, a, end, d);

        // One child per run of keys that also share the next octant.
        const int shift = Octree::ROOT_SHIFT - 3 * d;
        for (int s = a, e; s <= end; s = e + 1) {
            e = run_end(key, s, end, d + 1);
            const int slot = static_cast<int>((key[s] >> shift) & 7);
            if (e == s || d == kDeepest) child[slot] = -2 - particle(order, s);  // Octree::make_leaf
            else child[slot] = static_cast<std::int32_t>(first[s]) + d - octants_before(key, n, s);
        }
    }
}

// Total mass and centre of mass of the nodes of one depth; deeper nodes must
// be finished. Same arithmetic as the CPU stage (double sums over the stored
// child values), so the results are the same.
__global__ void com_level(ParticleView p, const std::int32_t* child_all, const std::int32_t* next,
                          const std::uint8_t* depth, int level, int nodes, real* mass, real* comx,
                          real* comy, real* comz) {
    const int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= nodes || depth[node] != level) return;
    const std::int32_t* child = child_all + 8 * static_cast<std::size_t>(node);
    double m = 0, x = 0, y = 0, z = 0;
    for (int k = 0; k < 8; ++k) {
        const std::int32_t c = child[k];
        if (c == Octree::EMPTY) continue;
        if (c >= 0) {
            const double cm = mass[c];
            m += cm;
            x += cm * double(comx[c]);
            y += cm * double(comy[c]);
            z += cm * double(comz[c]);
        } else {
            for (std::int32_t q = -2 - c; q >= 0; q = next[q]) {
                const double pm = p.m[q];
                m += pm;
                x += pm * double(p.x[q]);
                y += pm * double(p.y[q]);
                z += pm * double(p.z[q]);
            }
        }
    }
    const double inv = m > 0 ? 1.0 / m : 0.0;
    mass[node] = static_cast<real>(m);
    comx[node] = static_cast<real>(x * inv);
    comy[node] = static_cast<real>(y * inv);
    comz[node] = static_cast<real>(z * inv);
}

}  // namespace

std::size_t TreeBuilder::build(const std::uint64_t* key, const std::uint32_t* order, std::size_t n,
                               const Octree& root, DeviceTree& tree) {
    const int count = static_cast<int>(n);
    first_.reserve(n + 1);
    tree.next.reserve(n);
    count_nodes<<<count / kBlock + 1, kBlock>>>(key, order, count, first_.data(), tree.next.data());
    scan_.exclusive(first_.data(), n + 1);
    check(cudaGetLastError(), "tree build");

    std::uint32_t nodes = 0;  // also waits for the scan
    BH_CUDA_CHECK(cudaMemcpy(&nodes, first_.data() + n, sizeof(nodes), cudaMemcpyDeviceToHost));

    // Headroom: the number of nodes changes a little every time step.
    if (nodes > tree.size.capacity()) {
        const std::size_t cap = nodes + nodes / 4;
        tree.child.reserve(8 * cap);
        tree.depth.reserve(cap);
        for (DeviceBuffer<real>* a : {&tree.size, &tree.mass, &tree.comx, &tree.comy, &tree.comz}) a->reserve(cap);
    }
    fill_nodes<<<(count + kBlock - 1) / kBlock, kBlock>>>(key, order, count, first_.data(), root.root_size,
                                                         tree.child.data(), tree.size.data(),
                                                         tree.depth.data());
    tree.nodes = nodes;
    return nodes;
}

void centre_of_mass(const ParticleView& p, DeviceTree& tree) {
    const int nodes = static_cast<int>(tree.nodes);
    for (int level = kDeepest; level >= 0; --level)
        com_level<<<(nodes + kBlock - 1) / kBlock, kBlock>>>(p, tree.child.data(), tree.next.data(),
                                                            tree.depth.data(), level, nodes, tree.mass.data(),
                                                            tree.comx.data(), tree.comy.data(),
                                                            tree.comz.data());
}

}  // namespace bh::cuda
