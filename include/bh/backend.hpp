// One time step is five stages; every backend implements the same five calls
// so the driver can time them separately.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "bh/octree.hpp"
#include "bh/types.hpp"

namespace bh {

struct Options {
    std::string backend = "seq";  // seq | omp | cuda
    std::string build   = "seq";  // tree build strategy (omp backend)
    std::string com     = "seq";  // centre-of-mass strategy (omp backend)
    std::string force   = "seq";  // force strategy (omp backend)
    std::string force_order = "morton";  // packed force SoA order for parallel force strategies
    int chunk = 0;                // 0: scheduling default; otherwise positive chunk size
    int threads = 0;              // 0 = OpenMP default
    bool reorder = false;         // keep the particle arrays in Morton order (omp backend)
};

struct StepStats {
    std::uint64_t nodes = 0;
    std::uint64_t interactions = 0;
    std::vector<std::uint64_t> thread_interactions;
    double load_imbalance = 1;     // max(Wp)/mean(Wp), 1 when all Wp are zero
    double force_order_s = 0, force_partition_s = 0, force_walk_s = 0;
    double reorder_s = 0;          // part of the build stage spent putting particles in Morton order
};

class Backend {
public:
    virtual ~Backend() = default;

    virtual void load(const Particles& p) = 0;

    // Each stage must be complete when it returns (a GPU backend synchronizes first).
    virtual void compute_bbox() = 0;
    virtual void build_tree() = 0;
    virtual void compute_com() = 0;
    virtual void compute_forces() = 0;
    virtual void integrate(real dt_kick, real dt_drift) = 0;  // v += a * dt_kick; x += v * dt_drift

    // Copies positions, velocities, accelerations and costs back to the host (not timed).
    virtual void store(Particles& out) = 0;

    virtual StepStats step_stats() const { return {}; }

    // Optional breakdown of the stages of the last time step, as (name, seconds):
    // for instance the host/device transfers inside the build stage. The list
    // has the same names in the same order every step.
    virtual std::vector<std::pair<std::string, double>> stage_parts() const { return {}; }
    virtual const Octree* host_tree() const { return nullptr; }  // nullptr if the tree is not on the host
    // The particle arrays the host tree indexes; nullptr if they are those store() returns.
    virtual const Particles* host_particles() const { return nullptr; }
};

std::unique_ptr<Backend> make_backend(const Options& opt, const Params& prm);

// Defined in src/cuda/, linked only with `make CUDA=1`.
std::unique_ptr<Backend> make_cuda_backend(const Options& opt, const Params& prm);

}  // namespace bh
