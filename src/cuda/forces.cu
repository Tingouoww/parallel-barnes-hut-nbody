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

}  // namespace

void forces(const ParticleView& p, const TreeView& tree, const Params& prm) {
    force_kernel<<<(p.n + kBlock - 1) / kBlock, kBlock>>>(p, tree, prm.theta * prm.theta,
                                                         prm.eps * prm.eps, prm.G);
}

}  // namespace bh::cuda
