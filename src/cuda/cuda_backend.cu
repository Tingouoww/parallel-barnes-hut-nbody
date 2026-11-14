// CUDA backend, hybrid version: the particles live on the GPU; the bounding
// box, the force calculation and the integration run there. The tree is still
// built on the CPU (--build seq | lock) and its centre of mass computed there,
// then both are copied to the device every time step.
//
// --force selects the force calculation, as options joined by '+':
//   seq        one thread per particle, each with its own stack (the default)
//   sort       put the particles in Morton order on the GPU every step, so
//              that the threads of a warp handle neighbouring particles
//   warp       warp-cooperative walk with one stack per warp
//   warp-ref   the host reference of the warp-cooperative walk (validation)
// for instance --force sort+warp.
#include <chrono>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <omp.h>

#include "bh/backend.hpp"
#include "bh/stages.hpp"
#include "kernels.hpp"
#include "primitives.hpp"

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
        for (std::size_t begin = 0; begin <= opt.force.size();) {
            std::size_t end = opt.force.find('+', begin);
            if (end == std::string::npos) end = opt.force.size();
            const std::string name = opt.force.substr(begin, end - begin);
            if (name == "sort") sort_ = true;
            else if (name == "warp") walk_ = Walk::warp;
            else if (name == "warp-ref") walk_ = Walk::warp_reference;
            else if (name != "seq")
                throw std::runtime_error("unknown force option '" + name + "' for the cuda backend "
                                         "(available: seq, sort, warp, warp-ref, joined by '+')");
            begin = end + 1;
        }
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
        m_.download(host_.m.data(), n);
        cost_.download(host_.cost.data(), n);
        out = host_;
    }

    void compute_bbox() override { box_ = cuda::bbox(particles(), scratch_); }

    void build_tree() override {
        const std::size_t n = host_.size();
        const auto start = Clock::now();
        if (sort_) sort_particles();
        const auto t0 = Clock::now();
        x_.download(host_.x.data(), n);
        y_.download(host_.y.data(), n);
        z_.download(host_.z.data(), n);
        if (sort_) m_.download(host_.m.data(), n);  // the masses moved with the particles
        const auto t1 = Clock::now();
        build_(host_, box_, tree_);
        const auto t2 = Clock::now();
        const std::size_t nodes = static_cast<std::size_t>(tree_.num_nodes());
        child_.upload(tree_.child.data(), 8 * nodes);
        size_.upload(tree_.size.data(), nodes);
        next_.upload(tree_.next.data(), n);
        key_.upload(tree_.key.data(), n);
        const auto t3 = Clock::now();
        build_sort_s_ = seconds(start, t0);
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
        if (walk_ == Walk::warp_reference) {
            // host_ has the positions (and masses) of this step from build_tree.
            const std::size_t n = host_.size();
            cuda::forces_warp_reference(host_, tree_, prm_);
            ax_.upload(host_.ax.data(), n);
            ay_.upload(host_.ay.data(), n);
            az_.upload(host_.az.data(), n);
            cost_.upload(host_.cost.data(), n);
            return;
        }
        if (walk_ == Walk::warp) cuda::forces_warp(particles(), tree, prm_);
        else cuda::forces(particles(), tree, prm_);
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
        return {{"build: sort particles (gpu)", build_sort_s_},
                {"build: positions to host", build_download_s_},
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

    // Puts the particles in Morton order: sorts (key, index) pairs, then
    // gathers every array that carries state from one step to the next.
    // Accelerations and costs are recomputed before they are read.
    void sort_particles() {
        const std::size_t n = host_.size();
        Octree root;
        root.set_root(box_);
        sort_key_.reserve(n);
        sort_index_.reserve(n);
        tmp_.reserve(n);
        cuda::morton_keys(particles(), root, sort_key_.data(), sort_index_.data());
        sorter_.sort(sort_key_.data(), sort_index_.data(), n);
        for (DeviceBuffer<real>* a : {&x_, &y_, &z_, &vx_, &vy_, &vz_, &m_}) {
            cuda::gather(a->data(), tmp_.data(), sort_index_.data(), static_cast<int>(n));
            a->swap(tmp_);
        }
        cuda::sync("particle sort");
    }

    Params prm_;
    bool sort_ = false;
    enum class Walk { independent, warp, warp_reference } walk_ = Walk::independent;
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

    // Particle sort.
    cuda::RadixSort sorter_;
    DeviceBuffer<std::uint64_t> sort_key_;
    DeviceBuffer<std::uint32_t> sort_index_;
    DeviceBuffer<real> tmp_;

    // Parts of the last build and centre-of-mass stages, in seconds.
    double build_sort_s_ = 0, build_download_s_ = 0, build_cpu_s_ = 0, build_upload_s_ = 0;
    double com_cpu_s_ = 0, com_upload_s_ = 0;
};

}  // namespace

std::unique_ptr<Backend> make_cuda_backend(const Options& opt, const Params& prm) {
    return std::make_unique<CudaBackend>(opt, prm);
}

}  // namespace bh
