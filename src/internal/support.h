/*
 * Project: RapiDHT
 * File: src/internal/support.h
 * Brief: Small helpers shared between the translation units of the library.
 *
 * Not installed and not part of the public API.
 */

#ifndef RAPIDHT_INTERNAL_SUPPORT_H
#define RAPIDHT_INTERNAL_SUPPORT_H

#include <rapidht/config_flags.h>

#include <cstddef>
#include <stdexcept>

#ifdef RAPIDHT_WITH_MPI
#include <mpi.h>
#endif

namespace RapiDHT {
namespace internal {

/// Exact power-of-two test. The obvious alternative, comparing ceil(log2(n))
/// with floor(log2(n)), relies on floating point being exact at the boundary.
constexpr bool IsPowerOfTwo(size_t n) noexcept
{
    return n != 0 && (n & (n - 1)) == 0;
}

[[noreturn]] inline void ThrowGpuUnavailable()
{
    throw std::runtime_error(
        "RapiDHT was built without CUDA support (RAPIDHT_WITH_CUDA=OFF): "
        "Modes::GPU is unavailable. Reconfigure with -DRAPIDHT_WITH_CUDA=ON.");
}

#ifdef RAPIDHT_WITH_MPI
/*
 * Maps the element type onto its MPI datatype, for the exchanges of
 * DistributedHartleyTransform (B-002). A hardcoded MPI_DOUBLE once told MPI
 * that each float was eight bytes wide.
 */
template <typename T>
struct MpiDatatype;

template <>
struct MpiDatatype<float> {
    static MPI_Datatype value() { return MPI_FLOAT; }
};

template <>
struct MpiDatatype<double> {
    static MPI_Datatype value() { return MPI_DOUBLE; }
};
#endif

} // namespace internal
} // namespace RapiDHT

#endif // RAPIDHT_INTERNAL_SUPPORT_H
