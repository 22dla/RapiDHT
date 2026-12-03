/*
 * Project: RapiDHT
 * File: tests/test_distributed.cpp
 * Brief: B-002 -- the distributed 3D transform without MPI: ranks are threads,
 *        the all-to-all a copy through shared memory between two barriers.
 *
 * The decomposition, both exchanges and the Bracewell step on mirror pairs of
 * rows run exactly as under MPI; only SlabExchange differs. Every rank's slab
 * is checked against the O(N^2) definition and the single-process transform,
 * on uneven splits and with more ranks than planes or row pairs.
 */

#include "internal/slab_transform.h"

#include <rapidht/transform.h>

#include <gtest/gtest.h>

#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "test_support.h"

using namespace RapiDHT;
using namespace RapiDHT::internal;
using namespace rapidht_test;

namespace {

/// A reusable barrier for `count` threads (std::barrier is C++20).
class Barrier {
public:
    explicit Barrier(int count): _count(count) { }

    void Wait()
    {
        std::unique_lock<std::mutex> lock(_mutex);
        const long long generation = _generation;
        if (++_arrived == _count) {
            _arrived = 0;
            ++_generation;
            _cv.notify_all();
        } else {
            _cv.wait(lock, [&] { return generation != _generation; });
        }
    }

private:
    std::mutex _mutex;
    std::condition_variable _cv;
    int _count;
    int _arrived = 0;
    long long _generation = 0;
};

/// MPI_Alltoallv between threads: each rank publishes what it sends, waits for
/// the others, copies its share out of every sender, waits again before the
/// senders may reuse their buffers.
template <typename T>
class ThreadExchange {
public:
    explicit ThreadExchange(int size): _barrier(size), _posted(static_cast<size_t>(size)) { }

    SlabExchange<T> For(int rank)
    {
        return [this, rank](const T* send, const std::vector<size_t>& sendCounts, const std::vector<size_t>& sendOffsets,
                   T* recv, const std::vector<size_t>& recvCounts, const std::vector<size_t>& recvOffsets) {
            _posted[static_cast<size_t>(rank)] = { send, &sendCounts, &sendOffsets };
            _barrier.Wait();
            const size_t me = static_cast<size_t>(rank);
            for (size_t s = 0; s < _posted.size(); ++s) {
                const Posted& from = _posted[s];
                const size_t count = (*from.counts)[me];
                if (count != recvCounts[s]) {
                    _mismatch = true; // checked by the test after the threads join
                } else if (count > 0) {
                    std::memcpy(recv + recvOffsets[s], from.data + (*from.offsets)[me], count * sizeof(T));
                }
            }
            _barrier.Wait();
        };
    }

    bool Mismatch() const { return _mismatch; }

private:
    struct Posted {
        const T* data = nullptr;
        const std::vector<size_t>* counts = nullptr;
        const std::vector<size_t>* offsets = nullptr;
    };
    Barrier _barrier;
    std::vector<Posted> _posted;
    bool _mismatch = false;
};

/// Runs the distributed transform of `global` on `size` threads and returns
/// the volume put back together from the slabs.
template <typename T>
std::vector<double> Distributed(
    const std::vector<double>& global, size_t w, size_t h, size_t d, int size, bool separable, bool inverse)
{
    ThreadExchange<T> exchange(size);
    std::vector<std::vector<T>> slabs(static_cast<size_t>(size));
    std::vector<std::thread> threads;
    std::vector<std::string> errors(static_cast<size_t>(size));
    const SlabLayout layout { w, h, d, size };
    for (int r = 0; r < size; ++r) {
        auto& slab = slabs[static_cast<size_t>(r)];
        const size_t z0 = layout.ZStart(r);
        slab = CastVector<T>(global.begin() + static_cast<std::ptrdiff_t>(z0 * w * h),
            global.begin() + static_cast<std::ptrdiff_t>((z0 + layout.ZCount(r)) * w * h));
        threads.emplace_back([&, r] {
            try {
                SlabTransform<T> transform(w, h, d, r, size);
                const T scale = inverse ? static_cast<T>(1.0 / static_cast<double>(w * h * d)) : T(1);
                transform.Run(slabs[static_cast<size_t>(r)].data(), separable, scale, exchange.For(r));
            } catch (const std::exception& e) {
                errors[static_cast<size_t>(r)] = e.what(); // a throwing rank would deadlock the rest; not expected
            }
        });
    }
    for (auto& t : threads) {
        t.join();
    }
    for (const auto& e : errors) {
        EXPECT_TRUE(e.empty()) << e;
    }
    EXPECT_FALSE(exchange.Mismatch()) << "a rank expected another count than its peer sent";
    std::vector<double> out;
    for (const auto& slab : slabs) {
        out.insert(out.end(), slab.begin(), slab.end());
    }
    return out;
}

template <typename T>
void ExpectMatchesSingleProcess(size_t w, size_t h, size_t d, double tolerance)
{
    const Dims dims = Dims::Of(w, h, d);
    const auto signal = MakeSignal(dims.Total());
    std::vector<double> truth = signal, separableTruth = signal;
    HartleyTransform<double>(w, h, d, Modes::CPU).ForwardTransform(truth.data());
    HartleyTransform<double>(w, h, d, Modes::CPU).ForwardSeparable(separableTruth.data());
    for (const int size : { 1, 2, 3, 4, 5, 8 }) {
        SCOPED_TRACE(std::to_string(w) + " x " + std::to_string(h) + " x " + std::to_string(d) + " on "
                     + std::to_string(size) + " ranks");
        ExpectClose(Distributed<T>(signal, w, h, d, size, false, false), truth, tolerance);
        ExpectClose(Distributed<T>(signal, w, h, d, size, true, false), separableTruth, tolerance);
        ExpectClose(Distributed<T>(truth, w, h, d, size, false, true), signal, tolerance);
    }
}

} // namespace

TEST(Distributed, LayoutCoversEveryPlaneAndPairsEveryRow)
{
    for (const size_t h : { size_t { 1 }, size_t { 2 }, size_t { 8 }, size_t { 16 } }) {
        for (const int size : { 1, 2, 3, 7, 20 }) {
            const SlabLayout layout { 4, h, 8, size };
            std::vector<int> owner(h, -1);
            size_t planes = 0;
            for (int r = 0; r < size; ++r) {
                EXPECT_EQ(layout.ZStart(r), planes);
                planes += layout.ZCount(r);
                for (const size_t y : layout.Rows(r)) {
                    ASSERT_LT(y, h);
                    EXPECT_EQ(owner[y], -1) << "row " << y << " owned twice";
                    owner[y] = r;
                }
            }
            EXPECT_EQ(planes, size_t { 8 });
            for (size_t y = 0; y < h; ++y) {
                EXPECT_NE(owner[y], -1) << "row " << y << " owned by nobody";
                EXPECT_EQ(owner[y], owner[(h - y) % h]) << "row " << y << " apart from its mirror";
            }
        }
    }
}

TEST(Distributed, MatchesDefinition)
{
    // Against the O(N^2) sum itself, not only against the CPU path.
    const size_t w = 8, h = 4, d = 4;
    const Dims dims = Dims::Of(w, h, d);
    const auto signal = MakeSignal(dims.Total());
    const auto truth = ReferenceDht(signal, dims);
    for (const int size : { 1, 3, 4 }) {
        SCOPED_TRACE(std::to_string(size) + " ranks");
        ExpectClose(Distributed<double>(signal, w, h, d, size, false, false), truth, 1e-12);
        ExpectClose(Distributed<float>(signal, w, h, d, size, false, false), truth, 2e-6);
    }
}

TEST(Distributed, MatchesSingleProcessOnUnequalExtents_Double)
{
    ExpectMatchesSingleProcess<double>(16, 8, 4, 1e-12);
    ExpectMatchesSingleProcess<double>(4, 16, 8, 1e-12);
    ExpectMatchesSingleProcess<double>(8, 2, 16, 1e-12);
    ExpectMatchesSingleProcess<double>(2, 2, 2, 1e-12);
    ExpectMatchesSingleProcess<double>(12, 6, 10, 1e-12); // B-005: any extents
    ExpectMatchesSingleProcess<double>(5, 7, 3, 1e-12);
}

TEST(Distributed, MatchesSingleProcessOnUnequalExtents_Float)
{
    ExpectMatchesSingleProcess<float>(16, 8, 4, 2e-6);
    ExpectMatchesSingleProcess<float>(32, 4, 8, 2e-6);
}

TEST(Distributed, RejectsBadExtentsAndRanks)
{
    EXPECT_THROW(SlabTransform<float>(8, 8, 0, 0, 2), std::invalid_argument);
    EXPECT_THROW(SlabTransform<float>(8, 8, 8, 2, 2), std::invalid_argument);
    EXPECT_THROW(SlabTransform<float>(8, 8, 8, 0, 0), std::invalid_argument);
}
