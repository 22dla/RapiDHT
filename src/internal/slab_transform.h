/*
 * Project: RapiDHT
 * File: src/internal/slab_transform.h
 * Brief: B-002 -- the distributed 3D transform on z slabs, with the
 *        communication passed in: MPI in DistributedHartleyTransform, threads
 *        in the tests.
 *
 * Every rank holds a slab of whole xy planes, z in [ZStart(r), ZStart(r + 1)).
 * The true 3D transform H = B S (S the 1D transform along every axis, B the
 * Bracewell combination of the eight mirror images (+-x, +-y, +-z)) runs as:
 *
 *   1. x and y on the local planes (a 2D separable transform each);
 *   2. all-to-all: rank s receives, from every rank, the rows y it owns in
 *      the pencil phase, for all z -- a block [yl][z][x];
 *   3. z on those rows (lines of length D);
 *   4. B, local: rows are owned in mirror pairs {y, H - y}, and x and z are
 *      whole, so every orbit of eight points sits on one rank;
 *   5. all-to-all back to the slabs.
 *
 * The output is distributed as the input, so the transform works in place on
 * the caller's slab. Two exchanges of the whole volume per transform; the
 * separable transform skips step 4.
 *
 * Internal and not installed: the public face is <rapidht/distributed.h>,
 * which needs MPI. This part does not, so it is tested without MPI.
 */

#ifndef RAPIDHT_INTERNAL_SLAB_TRANSFORM_H
#define RAPIDHT_INTERNAL_SLAB_TRANSFORM_H

#include <rapidht/transform.h>

#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

namespace RapiDHT {
namespace internal {

/// Who holds what: z slabs for the input and output, mirror pairs of rows
/// for the z pass. Both split as evenly as they go; a rank may hold none.
struct SlabLayout {
    size_t width = 0, height = 0, depth = 0;
    int size = 1;

    size_t ZStart(int rank) const { return depth * static_cast<size_t>(rank) / static_cast<size_t>(size); }
    size_t ZCount(int rank) const { return ZStart(rank + 1) - ZStart(rank); }

    /// Rows y the rank owns in the pencil phase: pairs p = 0..H/2 split into
    /// contiguous runs, each pair as p and then H - p (once if they coincide).
    std::vector<size_t> Rows(int rank) const;
};

/**
 * One all-to-all: element counts and offsets per peer rank, in elements of T,
 * as MPI_Alltoallv takes them. Collective -- every rank calls it once per
 * exchange, in the same order.
 */
template <typename T>
using SlabExchange = std::function<void(const T* send, const std::vector<size_t>& sendCounts,
    const std::vector<size_t>& sendOffsets, T* recv, const std::vector<size_t>& recvCounts,
    const std::vector<size_t>& recvOffsets)>;

/// What `rank` does of the distributed transform. Not thread-safe: one per rank.
template <typename T>
class SlabTransform {
public:
    /// @throws std::invalid_argument Unless every extent is positive and
    ///         0 <= rank < size. Any extents: the CPU passes take them (B-005).
    SlabTransform(size_t width, size_t height, size_t depth, int rank, int size);

    /// Transforms the slab in place: ZCount(rank) planes of width x height.
    /// `separable` leaves out the Bracewell pass; `scale` multiplies the
    /// result (1/N for the inverse).
    void Run(T* slab, bool separable, T scale, const SlabExchange<T>& exchange);

    const SlabLayout& Layout() const noexcept { return _layout; }
    int Rank() const noexcept { return _rank; }

private:
    void Bracewell(T* pencils) const;

    SlabLayout _layout;
    int _rank;
    std::vector<std::vector<size_t>> _rows; ///< Rows(s) for every rank s
    std::vector<long long> _localRow; ///< row y -> index in _rows[_rank], or -1
    HartleyTransform<T> _planes; ///< W x H: the x and y passes of one plane
    HartleyTransform<T> _columns; ///< W x D: the z pass of one row of pencils
    std::unique_ptr<HartleyTransform<T>> _whole; ///< W x H x D, one rank: no exchange at all
    std::vector<T> _send, _recv, _pencils;
};

} // namespace internal
} // namespace RapiDHT

#endif // RAPIDHT_INTERNAL_SLAB_TRANSFORM_H
