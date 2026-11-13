// CUDA backend, hybrid version: the particles live on the GPU; the bounding
// box, the force calculation and the integration run there. The tree is still
// built on the CPU (--build seq | lock) and its centre of mass computed there,
// then both are copied to the device every time step.
#include <chrono>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

#include <omp.h>

#include "bh/backend.hpp"
#include "bh/stages.hpp"
#include "kernels.hpp"

namespace bh {
namespace {

using cuda::DeviceBuffer;
using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double>(to - from).count();
}

class CudaBackend final : public Backend {
public:
    CudaBackend(const Options& opt, const Params& prm) : prm_(prm) {
        if (opt.build == "seq") build_ = build_tree_seq;
        else if (opt.build == "lock") build_ = build_tree_lock;
        else throw std::runtime_error("unknown tree build strategy '" + opt.build +
                                      "' for the cuda backend (available: seq, lock)");
        if (opt.force != "seq") throw std::runtime_error("--force strategies need --backend omp");
        if (opt.threads > 0) omp_set_num_threads(opt.threads);

        int devices = 0;
        BH_CUDA_CHECK(cudaGetDeviceCount(&devices));
        if (devices == 0) throw std::runtime_error("no CUDA device found");
        BH_CUDA_CHECK(cudaSetDevice(0));
    }

    void load(const Particles& p) override {
        host_ = p;
        const std::size_t n = p.size();
        x_.upload(p.x.data(), n);
        y_.upload(p.y.data(), n);
        z_.upload(p.z.data(), n);
        vx_.upload(p.vx.data(), n);
        vy_.upload(p.vy.data(), n);
        vz_.upload(p.vz.data(), n);
        ax_.upload(p.ax.data(), n);
        ay_.upload(p.ay.data(), n);
        az_.upload(p.az.data(), n);
        m_.upload(p.m.data(), n);
        cost_.upload(p.cost.data(), n);
    }

    void store(Particles& out) override {
        const std::size_t n = host_.size();
        x_.download(host_.x.data(), n);
        y_.download(host_.y.data(), n);
        z_.download(host_.z.data(), n);
        vx_.download(host_.vx.data(), n);
        vy_.download(host_.vy.data(), n);
        vz_.download(host_.vz.data(), n);
        ax_.download(host_.ax.data(), n);
        ay_.download(host_.ay.data(), n);
        az_.download(host_.az.data(), n);
        cost_.download(host_.cost.data(), n);
        out = host_;
    }

    void compute_bbox() override { box_ = cuda::bbox(particles(), scratch_); }

    void build_tree() override {
        const std::size_t n = host_.size();
        const auto t0 = Clock::now();
        x_.download(host_.x.data(), n);
        y_.download(host_.y.data(), n);
        z_.download(host_.z.data(), n);
        const auto t1 = Clock::now();
        build_(host_, box_, tree_);
        const auto t2 = Clock::now();
        const std::size_t nodes = static_cast<std::size_t>(tree_.num_nodes());
        child_.upload(tree_.child.data(), 8 * nodes);
        size_.upload(tree_.size.data(), nodes);
        next_.upload(tree_.next.data(), n);
        key_.upload(tree_.key.data(), n);
        const auto t3 = Clock::now();
        build_download_s_ = seconds(t0, t1);
        build_cpu_s_ = seconds(t1, t2);
        build_upload_s_ = seconds(t2, t3);
    }

    void compute_com() override {
        const auto t0 = Clock::now();
        com_seq(host_, tree_);
        const auto t1 = Clock::now();
        const std::size_t nodes = static_cast<std::size_t>(tree_.num_nodes());
        mass_.upload(tree_.mass.data(), nodes);
        comx_.upload(tree_.comx.data(), nodes);
        comy_.upload(tree_.comy.data(), nodes);
        comz_.upload(tree_.comz.data(), nodes);
        const auto t2 = Clock::now();
        com_cpu_s_ = seconds(t0, t1);
        com_upload_s_ = seconds(t1, t2);
    }

    void compute_forces() override {
        const cuda::TreeView tree{child_.data(), size_.data(), mass_.data(), comx_.data(),
                                  comy_.data(), comz_.data(), next_.data(),  key_.data()};
        cuda::forces(particles(), tree, prm_);
        cuda::sync("force calculation");
    }

    void integrate(real dt_kick, real dt_drift) override {
        cuda::integrate(particles(), dt_kick, dt_drift);
        cuda::sync("integration");
    }

    StepStats step_stats() const override {
        StepStats s;
        s.nodes = static_cast<std::uint64_t>(tree_.num_nodes() - tree_.blank_nodes);
        cost_.download(host_.cost.data(), host_.size());
        for (std::uint32_t c : host_.cost) s.interactions += c;
        return s;
    }

    // The hybrid flow splits into host work and transfers.
    std::vector<std::pair<std::string, double>> stage_parts() const override {
        return {{"build: positions to host", build_download_s_},
                {"build: cpu tree build", build_cpu_s_},
                {"build: tree to device", build_upload_s_},
                {"com: cpu centre of mass", com_cpu_s_},
                {"com: masses to device", com_upload_s_}};
    }

    const Octree* host_tree() const override { return &tree_; }

private:
    cuda::ParticleView particles() const {
        return {x_.data(),  y_.data(),  z_.data(),  vx_.data(), vy_.data(),   vz_.data(),
                ax_.data(), ay_.data(), az_.data(), m_.data(),  cost_.data(), static_cast<int>(host_.size())};
    }

    Params prm_;
    void (*build_)(const Particles&, const BBox&, Octree&) = nullptr;

    // Host side: the tree, and a copy of the particles for building it
    // (positions are refreshed every step; step_stats refreshes cost).
    mutable Particles host_;
    Octree tree_;
    BBox box_{};

    // Device side.
    DeviceBuffer<real> x_, y_, z_, vx_, vy_, vz_, ax_, ay_, az_, m_;
    DeviceBuffer<std::uint32_t> cost_;
    DeviceBuffer<std::int32_t> child_, next_;
    DeviceBuffer<std::uint64_t> key_;
    DeviceBuffer<real> size_, mass_, comx_, comy_, comz_;
    DeviceBuffer<real> scratch_;

    // Parts of the last build and centre-of-mass stages, in seconds.
    double build_download_s_ = 0, build_cpu_s_ = 0, build_upload_s_ = 0;
    double com_cpu_s_ = 0, com_upload_s_ = 0;
};

}  // namespace

std::unique_ptr<Backend> make_cuda_backend(const Options& opt, const Params& prm) {
    return std::make_unique<CudaBackend>(opt, prm);
}

}  // namespace bh
