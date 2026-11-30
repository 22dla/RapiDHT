/*
 * Project: RapiDHT
 * File: include/rapidht/distributed.h
 * Brief: The 3D Hartley transform of a volume split across MPI processes (B-002).
 */

#ifndef RAPIDHT_DISTRIBUTED_H
#define RAPIDHT_DISTRIBUTED_H

#include <rapidht/config_flags.h>

#ifndef RAPIDHT_WITH_MPI
#error "<rapidht/distributed.h> needs RapiDHT built with -DRAPIDHT_WITH_MPI=ON."
#endif

#include <mpi.h>

#include <cstddef>
#include <memory>

namespace RapiDHT {

/**
 * @brief The true 3D DHT of a W x H x D volume held in z slabs by the
 *        processes of a communicator; CPU on every process.
 *
 * Process r of the communicator holds LocalDepth() whole xy planes, from plane
 * LocalDepthStart(): the elements LocalDepthStart() * W * H onwards of the
 * global volume, in the usual order i + W * (j + H * k). The split is as even
 * as it goes (D * r / P to D * (r + 1) / P), and a process may hold no plane
 * when there are more processes than planes.
 *
 * Each process transforms x and y on its planes, an all-to-all hands every
 * process whole lines along z for some rows y -- rows paired with their
 * mirrors H - y, so that the Bracewell correction needs no communication --
 * and a second all-to-all brings the spectrum back into the same slabs. The
 * result is what HartleyTransform computes for the whole volume, in place and
 * distributed as the input was; the conventions are its own (forward
 * unnormalised, inverse 1/N with N the global count, extents powers of two).
 *
 * Every call is collective: all processes of the communicator make it, in the
 * same order. The object duplicates the communicator, so its messages never
 * meet the caller's; destroy it before MPI_Finalize.
 *
 * Usage:
 * @code
 *   MPI_Init(&argc, &argv);
 *   {
 *       RapiDHT::DistributedHartleyTransform<float> ht(512, 512, 512);
 *       std::vector<float> slab(ht.LocalSize());
 *       // fill planes ht.LocalDepthStart() .. + ht.LocalDepth()
 *       ht.ForwardTransform(slab.data());
 *   }
 *   MPI_Finalize();
 * @endcode
 *
 * @tparam T float or double.
 */
template <typename T>
class DistributedHartleyTransform {
public:
    /**
     * @param width, height, depth The global extent, every one a power of two.
     * @param comm The processes that share the volume; duplicated.
     * @throws std::invalid_argument For an extent that is zero or not a power of two.
     * @throws std::runtime_error If MPI is not initialised.
     */
    DistributedHartleyTransform(size_t width, size_t height, size_t depth, MPI_Comm comm = MPI_COMM_WORLD);

    ~DistributedHartleyTransform();
    DistributedHartleyTransform(const DistributedHartleyTransform&) = delete;
    DistributedHartleyTransform& operator=(const DistributedHartleyTransform&) = delete;
    DistributedHartleyTransform(DistributedHartleyTransform&&) noexcept;
    DistributedHartleyTransform& operator=(DistributedHartleyTransform&&) noexcept;

    /// The forward transform of this process's slab, in place.
    void ForwardTransform(T* slab);

    /// The inverse, in place: the forward transform times 1 / (W * H * D).
    void InverseTransform(T* slab);

    /// The 1D transform along every axis, without the Bracewell pass, as
    /// HartleyTransform::ForwardSeparable.
    void ForwardSeparable(T* slab);

    /// Planes this process holds.
    size_t LocalDepth() const noexcept;

    /// The global index of the first of them.
    size_t LocalDepthStart() const noexcept;

    /// Elements this process holds: LocalDepth() * width * height.
    size_t LocalSize() const noexcept;

    int Rank() const noexcept;
    int Size() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> _impl;
};

} // namespace RapiDHT

#endif // RAPIDHT_DISTRIBUTED_H
