/*
 * Project: RapiDHT
 * File: src/distributed.cpp
 * Brief: DistributedHartleyTransform -- SlabTransform with MPI_Alltoallv as its
 *        exchange (B-002). Compiled only with RAPIDHT_WITH_MPI.
 */

#include <rapidht/distributed.h>

#include "internal/slab_transform.h"
#include "internal/support.h"

#include <climits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace RapiDHT {

namespace {

void MpiCheck(int code, const char* what)
{
    if (code != MPI_SUCCESS) {
        char text[MPI_MAX_ERROR_STRING];
        int length = 0;
        MPI_Error_string(code, text, &length);
        throw std::runtime_error(std::string(what) + ": " + std::string(text, static_cast<size_t>(length)));
    }
}

/// MPI_Alltoallv counts and offsets are int: refuse, rather than wrap, a
/// share of the volume beyond 2^31 elements.
std::vector<int> ToInt(const std::vector<size_t>& values)
{
    std::vector<int> out(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        if (values[i] > static_cast<size_t>(INT_MAX)) {
            throw std::runtime_error("DistributedHartleyTransform: a share of the volume exceeds the "
                                     "2^31 elements an MPI_Alltoallv count can hold; use more processes.");
        }
        out[i] = static_cast<int>(values[i]);
    }
    return out;
}

} // namespace

template <typename T>
struct DistributedHartleyTransform<T>::Impl {
    MPI_Comm comm = MPI_COMM_NULL;
    std::unique_ptr<internal::SlabTransform<T>> slabs;
    size_t total = 0;

    ~Impl()
    {
        int finalized = 0;
        MPI_Finalized(&finalized);
        if (comm != MPI_COMM_NULL && !finalized) {
            MPI_Comm_free(&comm);
        }
    }

    void Run(T* slab, bool separable, T scale)
    {
        const MPI_Datatype type = internal::MpiDatatype<T>::value();
        slabs->Run(slab, separable, scale,
            [&](const T* send, const std::vector<size_t>& sendCounts, const std::vector<size_t>& sendOffsets, T* recv,
                const std::vector<size_t>& recvCounts, const std::vector<size_t>& recvOffsets) {
                const auto sc = ToInt(sendCounts), so = ToInt(sendOffsets);
                const auto rc = ToInt(recvCounts), ro = ToInt(recvOffsets);
                MpiCheck(MPI_Alltoallv(send, sc.data(), so.data(), type, recv, rc.data(), ro.data(), type, comm),
                    "MPI_Alltoallv");
            });
    }
};

template <typename T>
DistributedHartleyTransform<T>::DistributedHartleyTransform(size_t width, size_t height, size_t depth, MPI_Comm comm)
{
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (!initialized) {
        throw std::runtime_error("DistributedHartleyTransform: MPI is not initialised (call MPI_Init first).");
    }
    auto impl = std::make_unique<Impl>();
    MpiCheck(MPI_Comm_dup(comm, &impl->comm), "MPI_Comm_dup");
    int rank = 0, size = 1;
    MpiCheck(MPI_Comm_rank(impl->comm, &rank), "MPI_Comm_rank");
    MpiCheck(MPI_Comm_size(impl->comm, &size), "MPI_Comm_size");
    // Every process checks the same extent, so they all throw or none does.
    impl->slabs = std::make_unique<internal::SlabTransform<T>>(width, height, depth, rank, size);
    impl->total = width * height * depth;
    _impl = std::move(impl);
}

template <typename T>
DistributedHartleyTransform<T>::~DistributedHartleyTransform() = default;

template <typename T>
DistributedHartleyTransform<T>::DistributedHartleyTransform(DistributedHartleyTransform&&) noexcept = default;

template <typename T>
DistributedHartleyTransform<T>& DistributedHartleyTransform<T>::operator=(DistributedHartleyTransform&&) noexcept
    = default;

template <typename T>
void DistributedHartleyTransform<T>::ForwardTransform(T* slab)
{
    _impl->Run(slab, false, T(1));
}

template <typename T>
void DistributedHartleyTransform<T>::InverseTransform(T* slab)
{
    _impl->Run(slab, false, static_cast<T>(1.0 / static_cast<double>(_impl->total)));
}

template <typename T>
void DistributedHartleyTransform<T>::ForwardSeparable(T* slab)
{
    _impl->Run(slab, true, T(1));
}

template <typename T>
size_t DistributedHartleyTransform<T>::LocalDepth() const noexcept
{
    return _impl->slabs->Layout().ZCount(_impl->slabs->Rank());
}

template <typename T>
size_t DistributedHartleyTransform<T>::LocalDepthStart() const noexcept
{
    return _impl->slabs->Layout().ZStart(_impl->slabs->Rank());
}

template <typename T>
size_t DistributedHartleyTransform<T>::LocalSize() const noexcept
{
    const auto& layout = _impl->slabs->Layout();
    return LocalDepth() * layout.width * layout.height;
}

template <typename T>
int DistributedHartleyTransform<T>::Rank() const noexcept
{
    return _impl->slabs->Rank();
}

template <typename T>
int DistributedHartleyTransform<T>::Size() const noexcept
{
    return _impl->slabs->Layout().size;
}

template class DistributedHartleyTransform<float>;
template class DistributedHartleyTransform<double>;

} // namespace RapiDHT
