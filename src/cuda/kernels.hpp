// GPU stages. Each function launches its kernels and returns without waiting
// for them, unless it has to copy a result back to the host.
#pragma once

#include <cstdint>

#include "bh/octree.hpp"
#include "bh/types.hpp"
#include "device.hpp"
#include "primitives.hpp"

namespace bh::cuda {

// Device pointers to the particle arrays (structure of arrays).
struct ParticleView {
    real *x, *y, *z, *vx, *vy, *vz, *ax, *ay, *az, *m;
    std::uint32_t* cost;
    int n;
};

// Device pointers to the octree arrays, laid out as in bh::Octree.
struct TreeView {
    const std::int32_t* child;
    const real *size, *mass, *comx, *comy, *comz;
    const std::int32_t* next;
    const std::uint64_t* key;
};

// The octree in device memory, laid out as in bh::Octree, plus the depth of
// every node (set by the GPU build, used by the GPU centre-of-mass stage).
struct DeviceTree {
    DeviceBuffer<std::int32_t> child, next;
    DeviceBuffer<real> size, mass, comx, comy, comz;
    DeviceBuffer<std::uint8_t> depth;
    std::size_t nodes = 0;
};

// Minimum and maximum of the positions, by a two-level reduction. Copies the
// six numbers to the host, so it is complete on return.
BBox bbox(const ParticleView& p, DeviceBuffer<real>& scratch);

// Sum of the per-particle interaction counts, by a two-level reduction like
// bbox. Copies the total (8 bytes) to the host, so it is complete on return.
std::uint64_t total_cost(const std::uint32_t* cost, int n, DeviceBuffer<unsigned long long>& scratch);

// v += a * dt_kick; x += v * dt_drift.
void integrate(const ParticleView& p, real dt_kick, real dt_drift);

// Barnes-Hut tree walk, one thread per particle, same rule and same order of
// interactions as bh::force_on_particle. Writes ax/ay/az and cost.
void forces(const ParticleView& p, const TreeView& tree, const Params& prm);

// Warp-cooperative tree walk: the 32 threads of a warp (32 consecutive
// particles) share one traversal stack and open a node as soon as any of
// them needs it open. More interactions than `forces`, never fewer.
void forces_warp(const ParticleView& p, const TreeView& tree, const Params& prm);

// The same walk on the host, for groups of 32 consecutive particles, with
// the same order of interactions: the reference that forces_warp is checked
// against. Sequential and slow.
void forces_warp_reference(Particles& p, const Octree& tree, const Params& prm);

// key[i] = Morton key of particle i in the root cube of `root` (as
// Octree::morton_key), index[i] = i.
void morton_keys(const ParticleView& p, const Octree& root, std::uint64_t* key, std::uint32_t* index);

// dst[i] = src[index[i]].
void gather(const real* src, real* dst, const std::uint32_t* index, int n);
void gather(const std::uint32_t* src, std::uint32_t* dst, const std::uint32_t* index, int n);

// Tree construction from sorted Morton keys, the GPU version of
// build_tree_morton. `key` holds the n keys in ascending order and order[a]
// the particle with the a-th smallest key (nullptr: the particles are
// already in that order). Fills child, size, depth and next of `tree` and
// returns the number of nodes. Copies that number to the host, but does not
// wait for the kernel that fills the nodes.
class TreeBuilder {
public:
    std::size_t build(const std::uint64_t* key, const std::uint32_t* order, std::size_t n, const Octree& root,
                      DeviceTree& tree);

private:
    DeviceBuffer<std::uint32_t> first_;
    Scan scan_;
};

// Total mass and centre of mass of every node of a tree built on the GPU,
// level by level from the deepest: the nodes of a level are independent.
void centre_of_mass(const ParticleView& p, DeviceTree& tree);

}  // namespace bh::cuda
