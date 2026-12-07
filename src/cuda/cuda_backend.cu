// CUDA backend. The particles live on the GPU; the bounding box, the force
// calculation and the integration always run there.
//
// --build selects where the tree comes from:
//   gpu        built on the GPU from sorted Morton keys, centre of mass on the
//              GPU as well: a time step copies only the bounding box and the
//              node count to the host (and, for the statistics, the total
//              interaction count)
//   seq, lock  the hybrid flow: positions are copied to the host, the tree is
//              built and its centre of mass computed on the CPU, and both are
//              copied to the device, every time step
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
        // Options of the omp backend; here they would be ignored without notice.
        if (opt.com != "seq" || opt.reorder || opt.chunk != 0 || opt.force_order != "morton")
            throw std::runtime_error("--com, --reorder, --chunk and --force-order need --backend omp "
                                     "(the cuda backend's variants are chosen with --build and --force, "
                                     "e.g. --force sort for Morton order)");
        if (opt.build == "gpu") gpu_build_ = true;
        else if (opt.build == "seq") build_ = build_tree_seq;
        else if (opt.build == "lock") build_ = build_tree_lock;
        else throw std::runtime_error("unknown tree build strategy '" + opt.build +
                                      "' for the cuda backend (available: gpu, seq, lock)");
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
        if (sort_) {
            // id_[j]: the index in `p` of the particle now in slot j.
            std::vector<std::uint32_t> id(n);
            for (std::size_t i = 0; i < n; ++i) id[i] = static_cast<std::uint32_t>(i);
            id_.upload(id.data(), n);
        }
    }

    void store(Particles& out) override {
        const std::size_t n = host_.size();
        download_positions();
        vx_.download(host_.vx.data(), n);
        vy_.download(host_.vy.data(), n);
        vz_.download(host_.vz.data(), n);
        ax_.download(host_.ax.data(), n);
        ay_.download(host_.ay.data(), n);
        az_.download(host_.az.data(), n);
        cost_.download(host_.cost.data(), n);
        out = host_;
        if (!sort_) return;
        // Sorting moves the particles every step: put them back in the order
        // they were loaded in, so a particle keeps its index (validation
        // samples the same particles, --dump files can be compared).
        std::vector<std::uint32_t> id(n);
        id_.download(id.data(), n);
        for (std::size_t j = 0; j < n; ++j) {
            const std::uint32_t i = id[j];
            out.x[i] = host_.x[j]; out.y[i] = host_.y[j]; out.z[i] = host_.z[j];
            out.vx[i] = host_.vx[j]; out.vy[i] = host_.vy[j]; out.vz[i] = host_.vz[j];
            out.ax[i] = host_.ax[j]; out.ay[i] = host_.ay[j]; out.az[i] = host_.az[j];
            out.m[i] = host_.m[j]; out.cost[i] = host_.cost[j];
        }
    }

    // With sort, the tree indexes the particles in their sorted order, which
    // store() leaves in host_.
    const Particles* host_particles() const override { return sort_ ? &host_ : nullptr; }

    void compute_bbox() override { box_ = cuda::bbox(particles(), scratch_); }

    void build_tree() override {
        const std::size_t n = host_.size();
        const auto t0 = Clock::now();
        if (sort_ || gpu_build_) sort_keys();
        const auto t1 = Clock::now();
        if (gpu_build_) {
            Octree root;
            root.set_root(box_);
            builder_.build(sort_key_.data(), sort_ ? nullptr : sort_index_.data(), n, root, tree_dev_);
            cuda::sync("tree build");
        }
        const auto t2 = Clock::now();
        if (!gpu_build_) download_positions();
        const auto t3 = Clock::now();
        if (!gpu_build_) build_(host_, box_, tree_);
        const auto t4 = Clock::now();
        if (!gpu_build_) {
            const std::size_t nodes = static_cast<std::size_t>(tree_.num_nodes());
            tree_dev_.child.upload(tree_.child.data(), 8 * nodes);
            tree_dev_.size.upload(tree_.size.data(), nodes);
            tree_dev_.next.upload(tree_.next.data(), n);
            key_.upload(tree_.key.data(), n);
            tree_dev_.nodes = nodes;
        }
        const auto t5 = Clock::now();
        part_s_[kSort] = seconds(t0, t1);
        part_s_[kGpuBuild] = seconds(t1, t2);
        part_s_[kDownload] = seconds(t2, t3);
        part_s_[kCpuBuild] = seconds(t3, t4);
        part_s_[kUpload] = seconds(t4, t5);
    }

    void compute_com() override {
        const auto t0 = Clock::now();
        if (gpu_build_) {
            cuda::centre_of_mass(particles(), tree_dev_);
            cuda::sync("centre of mass");
        }
        const auto t1 = Clock::now();
        if (!gpu_build_) com_seq(host_, tree_);
        const auto t2 = Clock::now();
        if (!gpu_build_) {
            const std::size_t nodes = static_cast<std::size_t>(tree_.num_nodes());
            tree_dev_.mass.upload(tree_.mass.data(), nodes);
            tree_dev_.comx.upload(tree_.comx.data(), nodes);
            tree_dev_.comy.upload(tree_.comy.data(), nodes);
            tree_dev_.comz.upload(tree_.comz.data(), nodes);
        }
        const auto t3 = Clock::now();
        part_s_[kGpuCom] = seconds(t0, t1);
        part_s_[kCpuCom] = seconds(t1, t2);
        part_s_[kComUpload] = seconds(t2, t3);
    }

    void compute_forces() override {
        if (walk_ == Walk::warp_reference) {
            // The reference runs on the host: it needs the positions, the
            // masses and the tree of this step there.
            const std::size_t n = host_.size();
            if (gpu_build_) {
                download_positions();
                download_tree();
            }
            cuda::forces_warp_reference(host_, tree_, prm_);
            ax_.upload(host_.ax.data(), n);
            ay_.upload(host_.ay.data(), n);
            az_.upload(host_.az.data(), n);
            cost_.upload(host_.cost.data(), n);
            return;
        }
        const cuda::TreeView tree{tree_dev_.child.data(), tree_dev_.size.data(), tree_dev_.mass.data(),
                                  tree_dev_.comx.data(),  tree_dev_.comy.data(), tree_dev_.comz.data(),
                                  tree_dev_.next.data(),  particle_keys()};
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
        s.nodes = gpu_build_ ? tree_dev_.nodes
                             : static_cast<std::uint64_t>(tree_.num_nodes() - tree_.blank_nodes);
        // Added up on the GPU: only the total crosses to the host.
        s.interactions = cuda::total_cost(cost_.data(), static_cast<int>(host_.size()), cost_sum_);
        return s;
    }

    // Where the time of the build and centre-of-mass stages goes: GPU work,
    // host work and transfers. Parts that the chosen flow does not have are 0.
    std::vector<std::pair<std::string, double>> stage_parts() const override {
        return {{"build: keys and sort (gpu)", part_s_[kSort]},
                {"build: gpu tree build", part_s_[kGpuBuild]},
                {"build: positions to host", part_s_[kDownload]},
                {"build: cpu tree build", part_s_[kCpuBuild]},
                {"build: tree to device", part_s_[kUpload]},
                {"com: gpu centre of mass", part_s_[kGpuCom]},
                {"com: cpu centre of mass", part_s_[kCpuCom]},
                {"com: masses to device", part_s_[kComUpload]}};
    }

    // Only validation asks for the tree on the host; a tree built on the GPU
    // is copied there first.
    const Octree* host_tree() const override {
        if (gpu_build_) download_tree();
        return &tree_;
    }

private:
    enum Part { kSort, kGpuBuild, kDownload, kCpuBuild, kUpload, kGpuCom, kCpuCom, kComUpload, kParts };

    cuda::ParticleView particles() const {
        return {x_.data(),  y_.data(),  z_.data(),  vx_.data(), vy_.data(),   vz_.data(),
                ax_.data(), ay_.data(), az_.data(), m_.data(),  cost_.data(), static_cast<int>(host_.size())};
    }

    // Morton key of every particle, indexed by particle. After a sort that
    // reorders the particles, the sorted keys are in particle order.
    const std::uint64_t* particle_keys() const {
        return gpu_build_ && sort_ ? sort_key_.data() : key_.data();
    }

    // Computes the Morton keys and sorts (key, particle) pairs. With `sort`,
    // also puts the particles in that order: gathers every array that carries
    // state from one step to the next (accelerations and costs are recomputed
    // before they are read). Otherwise the GPU build keeps the keys in
    // particle order as well, for the force calculation.
    void sort_keys() {
        const std::size_t n = host_.size();
        Octree root;
        root.set_root(box_);
        sort_key_.reserve(n);
        sort_index_.reserve(n);
        cuda::morton_keys(particles(), root, sort_key_.data(), sort_index_.data());
        if (gpu_build_ && !sort_) {
            key_.reserve(n);
            BH_CUDA_CHECK(cudaMemcpy(key_.data(), sort_key_.data(), n * sizeof(std::uint64_t),
                                     cudaMemcpyDeviceToDevice));
        }
        sorter_.sort(sort_key_.data(), sort_index_.data(), n);
        if (sort_) {
            tmp_.reserve(n);
            for (DeviceBuffer<real>* a : {&x_, &y_, &z_, &vx_, &vy_, &vz_, &m_}) {
                cuda::gather(a->data(), tmp_.data(), sort_index_.data(), static_cast<int>(n));
                a->swap(tmp_);
            }
            id_tmp_.reserve(n);
            cuda::gather(id_.data(), id_tmp_.data(), sort_index_.data(), static_cast<int>(n));
            id_.swap(id_tmp_);
        }
        cuda::sync("particle sort");
    }

    // Positions, and the masses when sorting moves them with the particles.
    void download_positions() const {
        const std::size_t n = host_.size();
        x_.download(host_.x.data(), n);
        y_.download(host_.y.data(), n);
        z_.download(host_.z.data(), n);
        if (sort_) m_.download(host_.m.data(), n);
    }

    // Copies a tree built on the GPU into tree_.
    void download_tree() const {
        const std::size_t n = host_.size(), nodes = tree_dev_.nodes;
        tree_.set_root(box_);
        tree_.reserve_nodes(nodes);
        tree_.n_nodes = static_cast<std::int32_t>(nodes);
        tree_.blank_nodes = 0;
        tree_.parent_first = true;  // as build_tree_morton: nodes are numbered by run start, then depth
        tree_.next.resize(n);
        tree_.key.resize(n);
        tree_dev_.child.download(tree_.child.data(), 8 * nodes);
        tree_dev_.size.download(tree_.size.data(), nodes);
        tree_dev_.mass.download(tree_.mass.data(), nodes);
        tree_dev_.comx.download(tree_.comx.data(), nodes);
        tree_dev_.comy.download(tree_.comy.data(), nodes);
        tree_dev_.comz.download(tree_.comz.data(), nodes);
        tree_dev_.next.download(tree_.next.data(), n);
        if (sort_) sort_key_.download(tree_.key.data(), n);
        else key_.download(tree_.key.data(), n);
    }

    Params prm_;
    bool gpu_build_ = false;
    bool sort_ = false;
    enum class Walk { independent, warp, warp_reference } walk_ = Walk::independent;
    void (*build_)(const Particles&, const BBox&, Octree&) = nullptr;  // hybrid flow

    // Host side: a copy of the particles and of the tree. The hybrid flow
    // builds the tree here every step; with the GPU build they are only
    // refreshed for validation.
    mutable Particles host_;
    mutable Octree tree_;
    BBox box_{};

    // Device side.
    DeviceBuffer<real> x_, y_, z_, vx_, vy_, vz_, ax_, ay_, az_, m_;
    DeviceBuffer<std::uint32_t> cost_;
    cuda::DeviceTree tree_dev_;
    DeviceBuffer<std::uint64_t> key_;  // keys in particle order (see particle_keys)
    DeviceBuffer<real> scratch_;
    mutable DeviceBuffer<unsigned long long> cost_sum_;  // step_stats
    DeviceBuffer<std::uint32_t> id_, id_tmp_;            // with sort: original index of each slot

    // Sorting and the GPU build.
    cuda::RadixSort sorter_;
    cuda::TreeBuilder builder_;
    DeviceBuffer<std::uint64_t> sort_key_;
    DeviceBuffer<std::uint32_t> sort_index_;
    DeviceBuffer<real> tmp_;

    double part_s_[kParts] = {};  // seconds, last time step
};

}  // namespace

std::unique_ptr<Backend> make_cuda_backend(const Options& opt, const Params& prm) {
    return std::make_unique<CudaBackend>(opt, prm);
}

}  // namespace bh
