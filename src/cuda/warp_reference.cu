// Host reference for the warp-cooperative tree walk (force_warp_kernel in
// forces.cu): the same rule and the same order of interactions, simulated
// for groups of 32 consecutive particles. Only used to validate the kernel.
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "kernels.hpp"

namespace bh::cuda {

void forces_warp_reference(Particles& p, const Octree& tree, const Params& prm) {
    constexpr int kLanes = 32;
    constexpr int kStack = 8 * (Octree::MAX_DEPTH + 1);
    const real theta2 = prm.theta * prm.theta, eps2 = prm.eps * prm.eps;
    const std::size_t n = p.size();

    for (std::size_t first = 0; first < n; first += kLanes) {
        const int lanes = static_cast<int>(n - first < kLanes ? n - first : kLanes);
        real ax[kLanes] = {}, ay[kLanes] = {}, az[kLanes] = {};
        std::uint32_t count[kLanes] = {};

        auto add = [&](int l, real mass, real dx, real dy, real dz, real d2) {
            const real inv = real(1) / std::sqrt(d2 + eps2);
            const real f = mass * inv * inv * inv;
            ax[l] += f * dx;
            ay[l] += f * dy;
            az[l] += f * dz;
            ++count[l];
        };

        std::int32_t s_node[kStack], s_shift[kStack];
        std::uint32_t s_inside[kStack];
        int sp = 0;
        s_node[sp] = 0;
        s_inside[sp] = lanes == kLanes ? 0xffffffffu : (1u << lanes) - 1;
        s_shift[sp] = Octree::ROOT_SHIFT;
        ++sp;

        while (sp > 0) {
            --sp;
            const std::int32_t node = s_node[sp];
            const int shift = s_shift[sp];
            const std::uint32_t inside = s_inside[sp];
            const std::int32_t* ch = &tree.child[8 * static_cast<std::size_t>(node)];

            for (int k = 0; k < 8; ++k) {
                const std::int32_t c = ch[k];
                if (c == Octree::EMPTY) continue;
                if (Octree::is_node(c)) {
                    real dx[kLanes], dy[kLanes], dz[kLanes], d2[kLanes];
                    std::uint32_t mine = 0;
                    bool open = false;
                    for (int l = 0; l < lanes; ++l) {
                        const std::size_t i = first + l;
                        dx[l] = tree.comx[c] - p.x[i];
                        dy[l] = tree.comy[c] - p.y[i];
                        dz[l] = tree.comz[c] - p.z[i];
                        d2[l] = dx[l] * dx[l] + dy[l] * dy[l] + dz[l] * dz[l];
                        const bool own = (inside >> l & 1) && k == static_cast<int>((tree.key[i] >> shift) & 7);
                        if (own) mine |= 1u << l;
                        if (own || !(tree.size[c] * tree.size[c] < theta2 * d2[l])) open = true;
                    }
                    if (open) {
                        s_node[sp] = c;
                        s_inside[sp] = mine;
                        s_shift[sp] = shift - 3;
                        ++sp;
                    } else {
                        for (int l = 0; l < lanes; ++l) add(l, tree.mass[c], dx[l], dy[l], dz[l], d2[l]);
                    }
                } else {
                    for (std::int32_t q = Octree::leaf_head(c); q >= 0; q = tree.next[q]) {
                        for (int l = 0; l < lanes; ++l) {
                            const std::size_t i = first + l;
                            if (static_cast<std::size_t>(q) == i) continue;
                            const real dx = p.x[q] - p.x[i], dy = p.y[q] - p.y[i], dz = p.z[q] - p.z[i];
                            add(l, p.m[q], dx, dy, dz, dx * dx + dy * dy + dz * dz);
                        }
                    }
                }
            }
        }

        for (int l = 0; l < lanes; ++l) {
            const std::size_t i = first + l;
            p.ax[i] = prm.G * ax[l];
            p.ay[i] = prm.G * ay[l];
            p.az[i] = prm.G * az[l];
            p.cost[i] = count[l];
        }
    }
}

}  // namespace bh::cuda
