// Force calculation on the GPU, basic version: one thread per particle, each
// with its own traversal stack. This is bh::force_on_particle
// (include/bh/force_kernel.hpp) moved to the device; keep the two in step.
#include "bh/octree.hpp"
#include "kernels.hpp"

namespace bh::cuda {
namespace {

constexpr int kBlock = 256;
constexpr int kStack = 8 * (Octree::MAX_DEPTH + 1);

__global__ void force_kernel(ParticleView p, TreeView t, real theta2, real eps2, real G) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n) return;

    const real xi = p.x[i], yi = p.y[i], zi = p.z[i];
    const std::uint64_t key = t.key[i];
    real ax = 0, ay = 0, az = 0;
    std::uint32_t count = 0;
    std::int32_t stack[kStack];
    int sp = 0;

    auto add = [&](real mass, real dx, real dy, real dz, real d2) {
        const real inv = real(1) / sqrt(d2 + eps2);
        const real f = mass * inv * inv * inv;
        ax += f * dx;
        ay += f * dy;
        az += f * dz;
        ++count;
    };
    // A child that does not contain i: use it, or push it to be opened.
    auto visit = [&](std::int32_t c) {
        if (c == Octree::EMPTY) return;
        if (c >= 0) {
            const real dx = t.comx[c] - xi, dy = t.comy[c] - yi, dz = t.comz[c] - zi;
            const real d2 = dx * dx + dy * dy + dz * dz;
            if (t.size[c] * t.size[c] < theta2 * d2) add(t.mass[c], dx, dy, dz, d2);
            else stack[sp++] = c;
        } else {
            for (std::int32_t q = -2 - c; q >= 0; q = t.next[q]) {
                if (q == i) continue;
                const real dx = p.x[q] - xi, dy = p.y[q] - yi, dz = p.z[q] - zi;
                add(p.m[q], dx, dy, dz, dx * dx + dy * dy + dz * dz);
            }
        }
    };

    // `node` follows the chain of nodes that contain i, from the root down.
    std::int32_t node = 0;
    for (int shift = Octree::ROOT_SHIFT; node >= 0; shift -= 3) {
        const std::int32_t* ch = t.child + 8 * static_cast<std::size_t>(node);
        const int own = static_cast<int>((key >> shift) & 7);
        node = ch[own] >= 0 ? ch[own] : -1;
        for (int k = 0; k < 8; ++k)
            if (k != own || node < 0) visit(ch[k]);
        while (sp > 0) {
            const std::int32_t* sub = t.child + 8 * static_cast<std::size_t>(stack[--sp]);
            for (int k = 0; k < 8; ++k) visit(sub[k]);
        }
    }

    p.ax[i] = G * ax;
    p.ay[i] = G * ay;
    p.az[i] = G * az;
    p.cost[i] = count;
}


// ---- warp-cooperative walk -------------------------------------------------
//
// The 32 threads of a warp walk the tree together with one stack, kept in
// shared memory. A node is opened for the whole warp as soon as one of its
// particles needs it open (the node is too close to it, or contains it);
// only when all of them accept the node do they use its centre of mass. The
// control flow is then the same for every thread of the warp, at the price
// of extra interactions for the threads that could have accepted the node.
//
// A stack entry is a node, the shift that selects the octant of a key at the
// depth of that node, and a mask with one bit per lane: set when the node
// contains the particle of that lane. Every lane computes the same entry, but
// only lane 0 reads and writes the stack: the other lanes get a popped entry
// from lane 0 with a shuffle. Warp votes do not order memory accesses, so
// letting every lane store the entry and read it back would be a data race.
//
// forces_warp_reference (warp_reference.cu) is the same walk on the host.

constexpr int kWarpsPerBlock = kBlock / 32;

__global__ void force_warp_kernel(ParticleView p, TreeView t, real theta2, real eps2, real G) {
    __shared__ std::int32_t s_node[kWarpsPerBlock][kStack];
    __shared__ std::uint32_t s_inside[kWarpsPerBlock][kStack];
    __shared__ std::int32_t s_shift[kWarpsPerBlock][kStack];

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const bool active = i < p.n;  // the last warp may have lanes without a particle
    const std::uint32_t all = 0xffffffffu;

    const real xi = active ? p.x[i] : 0, yi = active ? p.y[i] : 0, zi = active ? p.z[i] : 0;
    const std::uint64_t key = active ? t.key[i] : 0;
    real ax = 0, ay = 0, az = 0;
    std::uint32_t count = 0;

    auto add = [&](real mass, real dx, real dy, real dz, real d2) {
        const real inv = real(1) / sqrt(d2 + eps2);
        const real f = mass * inv * inv * inv;
        ax += f * dx;
        ay += f * dy;
        az += f * dz;
        ++count;
    };

    // sp is the same in every lane: it changes only after a warp vote.
    int sp = 0;
    auto push = [&](std::int32_t node, std::uint32_t inside, int shift) {
        if (lane == 0) {
            s_node[warp][sp] = node;
            s_inside[warp][sp] = inside;
            s_shift[warp][sp] = shift;
        }
        ++sp;
    };
    push(0, __ballot_sync(all, active), Octree::ROOT_SHIFT);

    while (sp > 0) {
        --sp;
        std::int32_t node = 0;
        std::uint32_t inside_mask = 0;
        int shift = 0;
        if (lane == 0) {
            node = s_node[warp][sp];
            inside_mask = s_inside[warp][sp];
            shift = s_shift[warp][sp];
        }
        node = __shfl_sync(all, node, 0);
        inside_mask = __shfl_sync(all, inside_mask, 0);
        shift = __shfl_sync(all, shift, 0);
        const bool inside = (inside_mask >> lane) & 1;
        const int own = inside ? static_cast<int>((key >> shift) & 7) : -1;
        const std::int32_t* ch = t.child + 8 * static_cast<std::size_t>(node);

        for (int k = 0; k < 8; ++k) {
            const std::int32_t c = ch[k];
            if (c == Octree::EMPTY) continue;
            if (c >= 0) {
                const real dx = t.comx[c] - xi, dy = t.comy[c] - yi, dz = t.comz[c] - zi;
                const real d2 = dx * dx + dy * dy + dz * dz;
                const bool mine = k == own;
                const bool open = active && (mine || !(t.size[c] * t.size[c] < theta2 * d2));
                if (__any_sync(all, open)) {
                    push(c, __ballot_sync(all, mine), shift - 3);
                } else if (active) {
                    add(t.mass[c], dx, dy, dz, d2);
                }
            } else {
                for (std::int32_t q = -2 - c; q >= 0; q = t.next[q]) {
                    if (!active || q == i) continue;
                    const real dx = p.x[q] - xi, dy = p.y[q] - yi, dz = p.z[q] - zi;
                    add(p.m[q], dx, dy, dz, dx * dx + dy * dy + dz * dz);
                }
            }
        }
    }

    if (active) {
        p.ax[i] = G * ax;
        p.ay[i] = G * ay;
        p.az[i] = G * az;
        p.cost[i] = count;
    }
}

}  // namespace

void forces(const ParticleView& p, const TreeView& tree, const Params& prm) {
    force_kernel<<<(p.n + kBlock - 1) / kBlock, kBlock>>>(p, tree, prm.theta * prm.theta,
                                                         prm.eps * prm.eps, prm.G);
}

void forces_warp(const ParticleView& p, const TreeView& tree, const Params& prm) {
    force_warp_kernel<<<(p.n + kBlock - 1) / kBlock, kBlock>>>(p, tree, prm.theta * prm.theta,
                                                              prm.eps * prm.eps, prm.G);
}

}  // namespace bh::cuda
