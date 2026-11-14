// GPU stages. Each function launches its kernels and returns without waiting
// for them, unless it has to copy a result back to the host.
#pragma once

#include <cstdint>

#include "bh/octree.hpp"
#include "bh/types.hpp"
#include "device.hpp"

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

// Minimum and maximum of the positions, by a two-level reduction. Copies the
// six numbers to the host, so it is complete on return.
BBox bbox(const ParticleView& p, DeviceBuffer<real>& scratch);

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

}  // namespace bh::cuda
